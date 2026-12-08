"""
rebar_checks.py
Structural helper functions for RC rectangular column rebar design.
Ported and polished from MATLAB.
Units: N, mm (consistent throughout).
"""
import numpy as np

import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. Number of distinct bar diameters on the section
# ----------------------------------------------------------------------
def difDiamSizesLayers(dbc):
    """
    Count distinct diameters in the array `dbc`.
    (Original MATLAB used the misleading name `vector` for the input.)
    """
    dbc = np.atleast_1d(np.asarray(dbc, dtype=float))
    dbsort = np.sort(dbc)
    nDiams = 1
    for i in range(len(dbsort) - 1):
        if dbsort[i] != dbsort[i + 1]:
            nDiams += 1
    return nDiams


# ----------------------------------------------------------------------
# 2. Min/max spacing (HK13 / HK code style)
# ----------------------------------------------------------------------
def sepMinMaxColsHK13(dbl, hagg=20.0):
    dbl = float(dbl)
    sepMin = float(np.ceil(max(20.0, dbl, hagg + 5.0)))
    sepMax = 800.0
    return sepMin, sepMax


# ----------------------------------------------------------------------
# 3. Rebar layout for a symmetric 3-diameter rectangular section
#    Returns: dispositionRebar (nb x 2), barDiamList (nb x 1),
#             sephor1, sepver1
# ----------------------------------------------------------------------
def distrRebarSym3Cols(b, h, rec, nb, nb2, nb3, db1, db2, db3, dvs):
    """
    rec: (Ccx, Ccy)  -- cover in x and y
    """
    Ccx, Ccy = rec
    bprima = b - 2 * Ccx - 2 * dvs
    hprima = h - 2 * Ccy - 2 * dvs

    dispositionRebar = np.zeros((nb, 2))
    barDiamList = np.zeros(nb)

    # --- 4 corner bars (db1) ---
    xl1 = np.linspace(-0.5 * bprima, 0.5 * bprima, 2)
    dispositionRebar[0:2, 0] = xl1
    dispositionRebar[0:2, 1] = 0.5 * hprima - 0.5 * db1
    dispositionRebar[2:4, 0] = xl1
    dispositionRebar[2:4, 1] = -0.5 * hprima + 0.5 * db1
    barDiamList[0:4] = db1

    # --- top & bottom intermediate bars (db2) ---
    # guard against zero denominator if nb2 == 0
    if nb2 > 0:
        sephor1 = round((bprima - 2 * db1 - nb2 * db2) / (2 + nb2 - 1), 1)
        if nb2 > 1:
            xl2 = np.linspace(-0.5 * bprima + db1 + sephor1,
                              0.5 * bprima - db1 - sephor1, nb2)
        else:
            xl2 = np.array([0.0])
        dispositionRebar[4:4 + nb2, 0] = xl2
        dispositionRebar[4:4 + nb2, 1] = 0.5 * hprima - 0.5 * db1
        dispositionRebar[4 + nb2:4 + 2 * nb2, 0] = xl2
        dispositionRebar[4 + nb2:4 + 2 * nb2, 1] = -0.5 * hprima + 0.5 * db1
        barDiamList[4:4 + 2 * nb2] = db2
    else:
        sephor1 = np.inf

    # --- side bars (db3) ---
    if nb3 > 0:
        sepver1 = round((hprima - 2 * db1 - nb3 * db3) / (2 + nb3 - 1), 1)
        if nb3 > 1:
            yl3 = np.linspace(-0.5 * hprima + db1 + sepver1,
                              0.5 * hprima - db1 - sepver1, nb3)
        else:
            yl3 = np.array([0.0])
        i0 = 4 + 2 * nb2
        dispositionRebar[i0:i0 + nb3, 1] = yl3
        dispositionRebar[i0:i0 + nb3, 0] = -0.5 * bprima + 0.5 * db3
        dispositionRebar[i0 + nb3:i0 + 2 * nb3, 1] = yl3
        dispositionRebar[i0 + nb3:i0 + 2 * nb3, 0] = 0.5 * bprima - 0.5 * db3
        barDiamList[i0:i0 + 2 * nb3] = db3
    else:
        sepver1 = np.inf

    return dispositionRebar, barDiamList, sephor1, sepver1


# ----------------------------------------------------------------------
# 4. Steel stress (perfect elastoplastic)
# ----------------------------------------------------------------------
def strRebarElas1(e, fy, Es):
    esy = fy / Es
    if abs(e) > esy:
        return fy * e / abs(e)
    return e * Es


# ----------------------------------------------------------------------
# 5. Concrete compression block (rotated section) -- numerical integration
#    Simplification: reuse the original trapezoidal logic but vectorized
#    via shapely-free polygon clipping is overkill; we keep the original
#    branching structure, just ported cleanly.
# ----------------------------------------------------------------------
def casoConcretoRecBlockRot(s, fcu, b, h, RotCornerSec, gamma):
    """
    Complete 1:1 port of casoConcretoRecBlockRot.m.
    """
    RotCornerSec = np.asarray(RotCornerSec, dtype=float)

    m1 = (RotCornerSec[0, 1] - RotCornerSec[1, 1]) / \
         (RotCornerSec[0, 0] - RotCornerSec[1, 0])
    m2 = (RotCornerSec[3, 1] - RotCornerSec[0, 1]) / \
         (RotCornerSec[3, 0] - RotCornerSec[0, 0])
    m3 = (RotCornerSec[2, 1] - RotCornerSec[1, 1]) / \
         (RotCornerSec[2, 0] - RotCornerSec[1, 0])
    m4 = (RotCornerSec[3, 1] - RotCornerSec[2, 1]) / \
         (RotCornerSec[3, 0] - RotCornerSec[2, 0])

    n = 100
    dh = s / n if s > 0 else 0.0
    areaCo = 0.0
    mc = 0.0

    # ===========================================================
    # CASE 1: 0 <= gamma < 90
    # ===========================================================
    if 0 <= gamma < 90:
        if RotCornerSec[0, 1] >= RotCornerSec[2, 1]:
            # --- case 1.1 ---
            sh1 = RotCornerSec[1, 1] - RotCornerSec[0, 1]
            sh2 = RotCornerSec[1, 1] - RotCornerSec[2, 1]
            y = RotCornerSec[1, 1] - s
            if s < sh1:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x1 - x3)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x2 - x3)*dh/2
                mc = areaCo*s
            else:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x2 - x4)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[1, 1] - xa
                if xa < sh1:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x1 - x3)*dh
                    mc += (x1 - x3)*dh*xa
                elif xa < sh2:
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x2 - x3)*dh
                    mc += (x2 - x3)*dh*xa
                else:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x2 - x4)*dh
                    mc += (x2 - x4)*dh*xa
        else:
            # --- case 1.2 ---
            sh1 = RotCornerSec[1, 1] - RotCornerSec[2, 1]
            sh2 = RotCornerSec[1, 1] - RotCornerSec[0, 1]
            y = RotCornerSec[1, 1] - s
            if s < sh1:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x1 - x3)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                areaCo = (x1 - x4)*dh/2
                mc = areaCo*s
            else:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x2 - x4)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[1, 1] - xa
                if xa < sh1:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x1 - x3)*dh
                    mc += (x1 - x3)*dh*xa
                elif xa < sh2:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    areaCo += (x1 - x4)*dh
                    mc += (x1 - x4)*dh*xa
                else:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x2 - x4)*dh
                    mc += (x2 - x4)*dh*xa

    # ===========================================================
    # CASE 2: 90 <= gamma < 180
    # ===========================================================
    elif 90 <= gamma < 180:
        if RotCornerSec[1, 1] >= RotCornerSec[3, 1]:
            # --- case 2.1 ---
            sh1 = RotCornerSec[2, 1] - RotCornerSec[1, 1]
            sh2 = RotCornerSec[2, 1] - RotCornerSec[3, 1]
            y = RotCornerSec[2, 1] - s
            if s < sh1:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x3 - x4)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                areaCo = (x1 - x4)*dh/2
                mc = areaCo*s
            else:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x1 - x2)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[2, 1] - xa
                if xa < sh1:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x3 - x4)*dh
                    mc += (x3 - x4)*dh*xa
                elif xa < sh2:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    areaCo += (x1 - x4)*dh
                    mc += (x1 - x4)*dh*xa
                else:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x1 - x2)*dh
                    mc += (x1 - x2)*dh*xa
        else:
            # --- case 2.2 ---
            sh1 = RotCornerSec[2, 1] - RotCornerSec[3, 1]
            sh2 = RotCornerSec[2, 1] - RotCornerSec[1, 1]
            y = RotCornerSec[2, 1] - s
            if s < sh1:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x2 - x4)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x2 - x3)*dh/2
                mc = areaCo*s
            else:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x1 - x3)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[2, 1] - xa
                if xa < sh1:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x3 - x4)*dh
                    mc += (x3 - x4)*dh*xa
                elif xa < sh2:
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x3 - x2)*dh
                    mc += (x3 - x2)*dh*xa
                else:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x1 - x2)*dh
                    mc += (x1 - x2)*dh*xa

    # ===========================================================
    # CASE 3: 180 <= gamma < 270
    # ===========================================================
    elif 180 <= gamma < 270:
        if RotCornerSec[2, 1] >= RotCornerSec[0, 1]:
            # --- case 3.1 ---
            sh1 = RotCornerSec[3, 1] - RotCornerSec[2, 1]
            sh2 = RotCornerSec[3, 1] - RotCornerSec[0, 1]
            y = RotCornerSec[3, 1] - s
            if s < sh1:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x4 - x2)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x3 - x2)*dh/2
                mc = areaCo*s
            else:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x3 - x1)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[3, 1] - xa
                if xa < sh1:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x4 - x2)*dh
                    mc += (x4 - x2)*dh*xa
                elif xa < sh2:
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x3 - x2)*dh
                    mc += (x3 - x2)*dh*xa
                else:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x3 - x1)*dh
                    mc += (x3 - x1)*dh*xa
        else:
            # --- case 3.2 ---
            sh1 = RotCornerSec[3, 1] - RotCornerSec[0, 1]
            sh2 = RotCornerSec[3, 1] - RotCornerSec[2, 1]
            y = RotCornerSec[3, 1] - s
            if s < sh1:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x4 - x2)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                areaCo = (x4 - x1)*dh/2
                mc = areaCo*s
            else:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x3 - x1)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[3, 1] - xa
                if xa < sh1:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x4 - x2)*dh
                    mc += (x4 - x2)*dh*xa
                elif xa < sh2:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    areaCo += (x4 - x1)*dh
                    mc += (x4 - x1)*dh*xa
                else:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x3 - x1)*dh
                    mc += (x3 - x1)*dh*xa

    # ===========================================================
    # CASE 4: 270 <= gamma <= 360
    # ===========================================================
    elif 270 <= gamma <= 360:
        if RotCornerSec[1, 1] >= RotCornerSec[3, 1]:
            # --- case 4.1 ---
            sh1 = RotCornerSec[0, 1] - RotCornerSec[1, 1]
            sh2 = RotCornerSec[0, 1] - RotCornerSec[3, 1]
            y = RotCornerSec[0, 1] - s
            if s < sh1:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x2 - x1)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x2 - x3)*dh/2
                mc = areaCo*s
            else:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x4 - x3)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[0, 1] - xa
                if xa < sh1:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x2 - x1)*dh
                    mc += (x2 - x1)*dh*xa
                elif xa < sh2:
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x2 - x3)*dh
                    mc += (x2 - x3)*dh*xa
                else:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x4 - x3)*dh
                    mc += (x4 - x3)*dh*xa
        else:
            # --- case 4.2 ---
            sh1 = RotCornerSec[0, 1] - RotCornerSec[3, 1]
            sh2 = RotCornerSec[0, 1] - RotCornerSec[1, 1]
            y = RotCornerSec[0, 1] - s
            if s < sh1:
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                x2 = RotCornerSec[0, 0] + 1/m2*(y - RotCornerSec[0, 1])
                areaCo = (x2 - x1)*dh/2
                mc = areaCo*s
            elif s < sh2:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x1 = RotCornerSec[1, 0] + 1/m1*(y - RotCornerSec[1, 1])
                areaCo = (x4 - x1)*dh/2
                mc = areaCo*s
            else:
                x4 = RotCornerSec[2, 0] + 1/m4*(y - RotCornerSec[2, 1])
                x3 = RotCornerSec[1, 0] + 1/m3*(y - RotCornerSec[1, 1])
                areaCo = (x4 - x3)*dh/2
                mc = areaCo*s
            for i in range(1, n):
                xa = dh*i
                ya = RotCornerSec[0, 1] - xa
                if xa < sh1:
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    x2 = RotCornerSec[0, 0] + 1/m2*(ya - RotCornerSec[0, 1])
                    areaCo += (x2 - x1)*dh
                    mc += (x2 - x1)*dh*xa
                elif xa < sh2:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x1 = RotCornerSec[1, 0] + 1/m1*(ya - RotCornerSec[1, 1])
                    areaCo += (x4 - x1)*dh
                    mc += (x4 - x1)*dh*xa
                else:
                    x4 = RotCornerSec[2, 0] + 1/m4*(ya - RotCornerSec[2, 1])
                    x3 = RotCornerSec[1, 0] + 1/m3*(ya - RotCornerSec[1, 1])
                    areaCo += (x4 - x3)*dh
                    mc += (x4 - x3)*dh*xa

    # ===========================================================
    # Common wrap-up
    # ===========================================================
    if areaCo == 0:
        areaCo = 1e-6
    yc = mc / areaCo

    ha = RotCornerSec[:, 1].max() - RotCornerSec[:, 1].min()
    if s > ha:
        areaCo = b * h
        yc = RotCornerSec[:, 1].max()

    frc = -0.45 * areaCo * fcu
    return frc, yc

# ----------------------------------------------------------------------
# 6. Rotate section corners and rebar for biaxial bending
# ----------------------------------------------------------------------
def rotReCol(Mux, Muy, dispositionRebar, b, h):
    alpha = np.degrees(np.arctan2(Mux, Muy))  # safer than atan(Mux/Muy)
    if (Muy <= 0 and Mux >= 0) or (Muy <= 0 and Mux <= 0):
        gamma = (90 - alpha) + 180
    else:
        gamma = 90 - alpha

    coordOrigSec = np.array([
        [ 0.5 * b,  0.5 * h],
        [-0.5 * b,  0.5 * h],
        [-0.5 * b, -0.5 * h],
        [ 0.5 * b, -0.5 * h],
    ])
    g = np.radians(gamma)
    c, s = np.cos(g), np.sin(g)

    newCoordCorners = np.empty_like(coordOrigSec)
    newCoordCorners[:, 0] =  c * coordOrigSec[:, 0] + s * coordOrigSec[:, 1]
    newCoordCorners[:, 1] = -s * coordOrigSec[:, 0] + c * coordOrigSec[:, 1]

    newdisp = np.empty_like(dispositionRebar)
    newdisp[:, 0] =  c * dispositionRebar[:, 0] + s * dispositionRebar[:, 1]
    newdisp[:, 1] = -s * dispositionRebar[:, 0] + c * dispositionRebar[:, 1]

    return newdisp, newCoordCorners, gamma


# ----------------------------------------------------------------------
# 7. Axial + bending resistance for a given neutral-axis depth
# ----------------------------------------------------------------------
def strElasBars1RecBlockColRot(x, fcu, h, b, fy, Es, distrRebar,
                               listRebarDiam, RotCornerSec,
                               depthRotCP, gamma):
    if fcu <= 60:
        ecu = 0.0035
    else:
        ecu = 0.0035 - 6e-5 * np.sqrt(fcu - 60)

    s = 0.9 * x
    hrot = 2 * depthRotCP
    s = min(s, hrot)

    frc, yc = casoConcretoRecBlockRot(s, fcu, b, h, RotCornerSec, gamma)

    nb = len(listRebarDiam)
    fst = 0.0
    Mrs = 0.0
    for i in range(nb):
        abi = np.pi / 4 * listRebarDiam[i] ** 2
        yi = distrRebar[i, 1]
        di = depthRotCP - yi
        e = ecu / x * (di - x)
        ss = strRebarElas1(e, fy, Es)
        fs = 0.87 * ss * abi
        fst += fs
        Mrs += fs * (di - depthRotCP)

    Mrc = frc * (yc - depthRotCP)
    Mr = Mrc + Mrs
    Fr = frc + fst
    return Mr, Fr


# ----------------------------------------------------------------------
# 8. Bisection for neutral-axis depth at given axial force fr
# ----------------------------------------------------------------------
def rootMrColSym3DiamRot(c1, c2, fr, Es, h, b, fcu, ea,
                         nb1, nb2, nb3, db1, db2, db3,
                         distrRebar, RotCornerSec, gamma):
    depthRotCP = RotCornerSec[:, 1].max()
    fy = Es * 0.00217

    listRebarDiam = np.concatenate([
        np.repeat(db1, nb1), np.repeat(db2, 2*nb2), np.repeat(db3, 2*nb3)])

    def f(cc):
        Mr, Fr = strElasBars1RecBlockColRot(
            cc, fcu, h, b, fy, Es, distrRebar,
            listRebarDiam, RotCornerSec, depthRotCP, gamma)
        return Mr, Fr, fr - Fr

    Mr1, Fr1, root1 = f(c1)
    Mr2, Fr2, root2 = f(c2)

    # guard: if roots have same sign, bisection will fail
    if root1 * root2 > 0:
        # pick midpoint; both ends are on the same side of fr
        c = 0.5 * (c1 + c2)
        Mrc, Frc, rootc = f(c)
        return c, Frc, Mrc

    denom = root1 - root2
    if abs(denom) < 1e-12:
        denom = 1e-12
    c = max(1e-3, c2 - root2 * (c1 - c2) / denom)
    c = min(c, 4 * depthRotCP)   # <-- clamp upper bound
    Mrc, Frc, rootc = f(c)

    cu = c2
    es = abs((c - cu) / c) if c != 0 else 1.0
    it = 0
    while es > ea and it < 200:
        it += 1
        if root1 * rootc < 0:
            c2 = c
            Mr2, Fr2, root2 = f(c2)
        else:
            c1 = c
            Mr1, Fr1, root1 = f(c1)
        cu = c
        denom = root1 - root2
        if abs(denom) < 1e-12:
            break
        c = max(1e-3, c2 - root2 * (c1 - c2) / denom)
        c = min(c, 4 * depthRotCP)
        Mrc, Frc, rootc = f(c)
        es = abs((c - cu) / c) if c != 0 else 1.0

    return c, Frc, Mrc
# ----------------------------------------------------------------------
# 9. Interaction diagram for the most critical biaxial load
# ----------------------------------------------------------------------
def InteracDiagAxColSym3Diam(npdiag, db3l, b, h, fy, fcu, Es,
                             nb1, nb2, nb3, distrRebar, Mux, Muy):
    db1, db2, db3 = db3l
    ab1 = db1 ** 2 * np.pi / 4
    ab2 = db2 ** 2 * np.pi / 4
    ab3 = db3 ** 2 * np.pi / 4
    As = 4 * ab1 + 2 * nb2 * ab2 + 2 * nb3 * ab3

    newdistrRebar, newCoordCorners, gamma = rotReCol(
        Mux, Muy, distrRebar, b, h)

    poc = 0.87 * As * fy + 0.45 * fcu * (b * h)
    pot = 0.87 * As * fy
    df = (poc + pot) / (npdiag - 1)

    diagram = np.zeros((npdiag, 3))
    neuAx = np.zeros(npdiag)

    diagram[0, 0] = -poc
    diagram[0, 1] = 1e-7
    neuAx[0] = 4 * newCoordCorners[:, 1].max()
    neuAx[-1] = 0.0

    for i in range(npdiag - 1):
        diagram[i + 1, 0] = -poc + (i + 1) * df
        fr = diagram[i + 1, 0]
        c, Fr, Mr = rootMrColSym3DiamRot(
            1.0, 4 * newCoordCorners[:, 1].max(), fr,
            Es, h, b, fcu, 1e-3, nb1, nb2, nb3,
            db1, db2, db3, newdistrRebar, newCoordCorners, gamma)
        diagram[i + 1, 1] = Mr
        neuAx[i + 1] = c
        diagram[i + 1, 2] = Mr / diagram[i + 1, 0] if diagram[i + 1, 0] != 0 else 0.0

    return diagram, pot, poc, neuAx, newdistrRebar, newCoordCorners, gamma


# --------------------------------------

# ----------------------------------------------------------------------
# 11. Main multi-load driver -> returns worst-case efficiency
# ----------------------------------------------------------------------
def multiDiagAxisColRecSym3Diam(b, h, loadConditions, db3, npdiag,
                                fy, fcu, Es, nb1, nb2, nb3, distrRebar):
    iloadmax = 0
    maxef = -np.inf
    nloads = loadConditions.shape[0]
    tablaEff = np.zeros((nloads, 5))
    best = {}

    for i in range(nloads):
        Pu, Mux, Muy = loadConditions[i, 1:4]
        (diagram, pot, poc, neuAx, newRebar, newCorners, gamma
         ) = InteracDiagAxColSym3Diam(
            npdiag, db3, b, h, fy, fcu, Es,
            nb1, nb2, nb3, distrRebar, Mux, Muy)

        Mxy = np.sqrt(Mux ** 2 + Muy ** 2)
        loadCond = np.array([1.0, Pu, Mxy])

        ef, tabEff_i, c = effColsRot1DirecLS(diagram, loadCond, neuAx)
        tablaEff[i, :] = tabEff_i[0, :]

        if ef > maxef:
            maxef = ef
            iloadmax = i
            best = dict(diagram=diagram, gamma=gamma,
                        cmax=c, load=loadCond)

    return (tablaEff, iloadmax,
            best.get("load"), best.get("gamma"),
            best.get("diagram"), best.get("cmax"))

# ----------------------------------------------------------------------
# effColsRot1DirecLS — 1:1 port of the MATLAB original
# ----------------------------------------------------------------------
def effColsRot1DirecLS(diagrama, rLoadConditions, neutrAx):
    """
    Robust efficiency computation: for each segment of the diagram,
    compute the intersection of the demand ray (through the origin
    with slope pu/mu) with the segment. Pick the segment whose
    intersection has the LARGEST |M|. Skips segments with |M| < eps.
    """
    rLoadConditions = np.asarray(rLoadConditions, dtype=float).ravel()
    pu, mu = rLoadConditions[1], rLoadConditions[2]
    if pu == 0: pu = 1e-12
    if mu == 0: mu = 1e-12

    tabEff = np.zeros((1, 5))
    tabEff[0, 0] = pu
    tabEff[0, 1] = mu

    P = diagrama[:, 0]
    M = diagrama[:, 1]
    npdiag = len(P)

    # Slope of the demand ray: P = k_dem * M
    k_dem = pu / mu

    # Skip segments with tiny |M| (spurious rows from failed bisection)
    eps_M = 1e-3 * max(np.max(np.abs(M)), 1.0)

    candidates = []
    for k in range(npdiag - 1):
        Pk, Pk1 = P[k], P[k+1]
        Mk, Mk1 = M[k], M[k+1]
        if abs(Mk) < eps_M and abs(Mk1) < eps_M:
            continue
        dP = Pk1 - Pk
        dM = Mk1 - Mk
        denom = dP - k_dem * dM
        if abs(denom) < 1e-15:
            continue
        t = (k_dem * Mk - Pk) / denom
        if 0.0 <= t <= 1.0:
            Pi = Pk + t * dP
            Mi = Mk + t * dM
            candidates.append((k, t, Pi, Mi,
                               (neutrAx[k] + neutrAx[k+1]) * 0.5))

    if not candidates:
        # Fallback: closest point on curve to the demand ray
        # (rare pathological case)
        distances = np.abs(P - k_dem * M) / np.sqrt(1 + k_dem**2)
        idx = int(np.argmin(distances))
        mr = abs(M[idx])
        pr = k_dem * mr
        c = float(neutrAx[idx])
    else:
        # Pick the intersection with the largest |M| — this is the
        # outermost point of the diagram, which is the capacity boundary
        candidates.sort(key=lambda x: -abs(x[3]))
        k, t, Pr, Mr, c = candidates[0]
        mr = abs(Mr)
        pr = k_dem * mr

    tabEff[0, 2] = pr
    tabEff[0, 3] = mr

    absP_max = max(np.max(np.abs(P)), 1e-12)
    absM_max = max(np.max(np.abs(M)), 1e-12)
    pun = pu / absP_max
    mun = mu / absM_max
    prn = pr / absP_max
    mrn = mr / absM_max
    denom = np.sqrt(prn**2 + mrn**2)
    ef = np.sqrt(pun**2 + mun**2) / denom if denom > 1e-12 else 1e10
    if not np.isfinite(ef):
        ef = 1e10
    tabEff[0, 4] = ef

    return float(ef), tabEff, float(c)

_DIAM_COLORS = {
    6: (1.0, 0.0, 0.0),       8: (0.0, 0.0, 1.0),
    10: (0.494, 0.184, 0.556), 12: (0.0, 0.7, 0.7),
    16: (0.0, 0.0, 0.0),      20: (1.0, 0.0, 1.0),
    25: (0.635, 0.078, 0.184), 32: (0.850, 0.325, 0.098),
    40: (0.466, 0.674, 0.188), 50: (0.7, 0.0, 1.0),
}


def plot_interac_diag_sec_rebar_cols(loadConditions, diagram,
                                     distrRebar, h, b, barDiamList,
                                     rotated_diagram=None,
                                     show=True, savepath=None,
                                     gamma=None):
    """
    Section plot + interaction diagrams.

    Two modes:
      (A) `diagram` is [Pn, Mn_x, Mn_y]  -> plots X-axis AND Y-axis
          panels (matches InteracDiagramsBiaxial3Diam + Figures 7/8).
      (B) `rotated_diagram` is [Pn, Mn_rot, ecc]  -> plots ONE rotated
          panel (matches multiDiagAxisColRecSym3Diam + PlotUniAx).

    The section is always drawn unrotated (b × h rectangle), as in
    PlotUniAxRecSecRebarCols.m / plotInteracDiagSecRebarCols.m.
    """
    loadConditions = np.asarray(loadConditions, dtype=float)
    distrRebar    = np.asarray(distrRebar, dtype=float)
    barDiamList   = np.asarray(barDiamList, dtype=float).ravel()
    figs = []

    # ---------------- Figure A: unrotated section ----------------
    fig_sec, ax_sec = plt.subplots(figsize=(6, 6))
    x = np.array([ 0.5*b,  0.5*b, -0.5*b, -0.5*b,  0.5*b])
    y = np.array([ 0.5*h, -0.5*h, -0.5*h,  0.5*h,  0.5*h])
    ax_sec.plot(x, y, "k-", linewidth=1.2, label="Section borders")

    for d in np.unique(barDiamList):
        mask = barDiamList == d
        xb, yb = distrRebar[mask, 0], distrRebar[mask, 1]
        c = _DIAM_COLORS.get(int(round(d)), (0.5, 0.5, 0.5))
        ax_sec.plot(xb, yb, "o", markersize=8,
                    markerfacecolor=c, markeredgecolor=c,
                    label=f"Bar Diam: {int(round(d))} mm")

    ax_sec.set_xlabel("Width")
    ax_sec.set_ylabel("Height")
    ax_sec.set_title("Rectangular Cross-Section")
    ax_sec.set_xlim(-(b + 20), b + 20)
    ax_sec.set_ylim(-(h + 20), h + 20)
    ax_sec.set_aspect("equal", adjustable="box")
    ax_sec.legend(loc="best", fontsize=8)
    ax_sec.grid(True, alpha=0.3)
    figs.append(fig_sec)

    # ---------------- Figure B: two-axis diagrams ----------------
    if diagram is not None:
        diagram = np.asarray(diagram, dtype=float)

        fig_x, ax_x = plt.subplots(figsize=(6, 5))
        ax_x.plot(diagram[:, 1], diagram[:, 0], "k-", label="Nominal")
        ax_x.plot(np.abs(loadConditions[:, 2]), loadConditions[:, 1],
                  "ro", markerfacecolor="red", label="Load Condition")
        xmax = diagram[diagram.shape[0] // 2, 1] * 2
        ax_x.set_xlim(0, max(xmax, 1e-6))
        ax_x.set_ylim(diagram[0, 0], diagram[-1, 0])
        ax_x.set_xlabel("Flexure moment Mx")
        ax_x.set_ylabel("Axial Force")
        ax_x.set_title("Interaction diagram Rebar - X")
        ax_x.grid(True, alpha=0.3)
        ax_x.legend(loc="best", fontsize=8)

        fig_y, ax_y = plt.subplots(figsize=(6, 5))
        ax_y.plot(diagram[:, 2], diagram[:, 0], "k-", label="Nominal")
        ax_y.plot(np.abs(loadConditions[:, 3]), loadConditions[:, 1],
                  "ro", markerfacecolor="red", label="Load Condition")
        xmax = diagram[diagram.shape[0] // 2, 2] * 2
        ax_y.set_xlim(0, max(xmax, 1e-6))
        ax_y.set_ylim(diagram[0, 0], diagram[-1, 0])
        ax_y.set_xlabel("Flexure moment My")
        ax_y.set_ylabel("Axial Force")
        ax_y.set_title("Interaction diagram Rebar - Y")
        ax_y.grid(True, alpha=0.3)
        ax_y.legend(loc="best", fontsize=8)

        figs.extend([fig_x, fig_y])

    # ---------------- Figure C: rotated diagram ----------------
    if rotated_diagram is not None:
        rd = np.asarray(rotated_diagram, dtype=float)
        Mxy = np.hypot(loadConditions[:, 2], loadConditions[:, 3])
        fig_r, ax_r = plt.subplots(figsize=(6, 5))
        ax_r.plot(rd[:, 1], rd[:, 0], "k-", label="Nominal")
        ax_r.plot(Mxy, loadConditions[:, 1], "ro",
                  markerfacecolor="red", label="Load Condition")
        xmax = rd[rd.shape[0] // 2, 1] * 2
        ax_r.set_xlim(0, max(xmax, 1e-6))
        ax_r.set_ylim(rd[0, 0], rd[-1, 0])
        ax_r.set_xlabel("|Mxy| (resultant)")
        ax_r.set_ylabel("Axial Force")
        title = "Interaction diagram - Rotated"
        if gamma is not None:
            title += f"  (rotation: {gamma:.2f}°)"
        ax_r.set_title(title)
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(loc="best", fontsize=8)
        figs.append(fig_r)

    if savepath is not None:
        for k, f in enumerate(figs):
            f.savefig(f"{savepath}_fig{k}.png", dpi=120,
                      bbox_inches="tight")
    if show:
        plt.show()
    return tuple(figs)

# ----------------------------------------------------------------------
# InteracDiagramsBiaxial3Diam  — line-by-line port
# ----------------------------------------------------------------------
def InteracDiagramsBiaxial3Diam(b, h, Cc, Es, npts, fcu,
                                barDiamList, distrRebar, loadConditions):
    """
    Two independent single-axis diagrams + Bresler efficiency.
    Returns (diagrama[Pn,Mn_x,Mn_y], eccxy, maxef, eficiencia, cxy, Mr).
    """
    if npts < 3:
        raise ValueError("npts must be >= 3")

    barDiamList = np.asarray(barDiamList, dtype=float).ravel()
    distrRebar_orig = np.asarray(distrRebar, dtype=float).copy()

    As = np.sum(barDiamList ** 2 * np.pi / 4)

    diagrama = np.zeros((npts, 3))
    cPtDiag  = np.zeros((npts, 2))
    eccxy    = np.zeros((npts, 2))

    fy = Es * 0.00217
    Ac = b * h
    pot = 0.87 * As * fy
    poc = 0.45 * fcu * Ac + 0.87 * fy * As
    df  = (pot + poc) / (npts - 1)

    diagrama[0, 0]  = -poc
    diagrama[-1, 0] =  pot
    cPtDiag[0, :] = 4 * h

    dims = [b, h]

    for ax in (1, 2):
        if ax == 2:
            b_ax = dims[1]
            h_ax = dims[0]
            distrRebar_ax = np.empty_like(distrRebar_orig)
            distrRebar_ax[:, 0] = -distrRebar_orig[:, 1]
            distrRebar_ax[:, 1] =  distrRebar_orig[:, 0]
        else:
            b_ax, h_ax = dims
            distrRebar_ax = distrRebar_orig

        for i in range(npts - 1):
            diagrama[i + 1, 0] = -poc + i * df
            fr = diagrama[i + 1, 0]
            c1, c2 = 0.001, 4 * h_ax

            c, Fr, Mr = rootMrColsRebar(
                c1, c2, fr, Es, fy, distrRebar_ax,
                barDiamList, h_ax, b_ax, fcu, 0.001)

            diagrama[i + 1, ax] = Mr
            cPtDiag[i + 1, ax - 1] = c
            eccxy[i + 1, ax - 1] = Mr / diagrama[i + 1, 0]

    loadConditions = np.asarray(loadConditions, dtype=float).copy()
    loadConditions[:, 2] = np.abs(loadConditions[:, 2])
    loadConditions[:, 3] = np.abs(loadConditions[:, 3])

    maxef, eficiencia, cxy, Mr = effRecColsLSBi2UniHK(
        diagrama, loadConditions, fcu, b, h, Cc, cPtDiag)

    return diagrama, eccxy, maxef, eficiencia, cxy, Mr

def rootMrColsRebar(c1, c2, fr, Es, fy, distrRebar,
                    listRebarDiam, h, b, fcu, ea):
    """
    Bisection for the neutral-axis depth at fixed axial force fr.
    Returns (c, Fr, Mr). Matches rootMrColsRebar.m.
    """
    def f(cc):
        Mr, Fr = strElasConcBarsRecBlockCols(
            cc, fcu, h, b, fy, Es, distrRebar, listRebarDiam)
        return Mr, Fr, fr - Fr

    Mr1, Fr1, root1 = f(c1)
    Mr2, Fr2, root2 = f(c2)

    c = max(1e-3, c2 - root2 * (c1 - c2) / (root1 - root2))
    Mrc, Frc, rootc = f(c)

    cu = c2
    es = abs((c - cu) / c)
    it1 = it2 = 0

    while es > ea and it1 < 100 and it2 < 100:
        if root1 * rootc < 0:
            c2 = c
            Mr2, Fr2, root2 = f(c2)
            it1 += 1
        elif root1 * rootc > 0:
            c1 = c
            Mr1, Fr1, root1 = f(c1)
            it2 += 1
        cu = c
        c = max(1e-3, c2 - root2 * (c1 - c2) / (root1 - root2))
        Mrc, Frc, rootc = f(c)
        es = abs((c - cu) / c)

    return c, Frc, Mrc

def casoConcretoRecBlock(s, fcu, b):
    """
    Unrotated rectangular compression block force.
    Matches MATLAB: returns frc (compression = negative sign).
    """
    return -0.45 * b * s * fcu


def strElasConcBarsRecBlockCols(x, fcu, h, b, fy, Es,
                                 distrRebar, listRebarDiam):
    """
    Line-by-line port of strElasConcBarsRecBlockCols.m.
    Sign convention: compression = negative Fr, positive Mr opposes
    the applied (Mux, Muy).
    """
    if fcu <= 60:
        ecu = 0.0035
    else:
        ecu = 0.0035 - 6e-5 * np.sqrt(fcu - 60)

    s = min(0.9 * x, h)
    frc = casoConcretoRecBlock(s, fcu, b)

    nb = len(listRebarDiam)
    fst = 0.0
    Mrs = 0.0
    for i in range(nb):
        abi = np.pi / 4 * listRebarDiam[i] ** 2
        yi = distrRebar[i, 1]
        di = 0.5 * h - yi
        e = ecu / x * (di - x)
        ss = strRebarElas1(e, fy, Es)
        fs = 0.87 * ss * abi
        fst += fs
        Mrs += fs * (di - h / 2)

    Mrc = frc * (s / 2 - h / 2)
    Mr = Mrc + Mrs
    Fr = frc + fst
    return Mr, Fr

def effRecColsLSBi2UniHK(diagrama, loadConditions, fcu, b, h, Cc, cPtsDiag):
    """
    1:1 port of effRecColsLSBi2UniHK.m.
    Returns (maxef, tabEff[nload,6], cxy, Mr_row).
    """
    hp = h - Cc
    bp = b - Cc
    cax = []
    maxef = -np.inf
    imax = 0
    nloads = loadConditions.shape[0]
    tabEff = np.zeros((nloads, 6))

    for j in range(nloads):
        pu  = loadConditions[j, 1]
        mux = loadConditions[j, 2]
        muy = loadConditions[j, 3]

        fbeta = fbetaNCols(pu, fcu, b, h)

        if mux / hp >= muy / bp:
            mux = mux + fbeta * hp / bp * muy
            ax = 1                 # X-axis diagram (col 1)
            mu = mux
        else:
            muy = muy + fbeta * bp / hp * mux
            ax = 2                 # Y-axis diagram (col 2)
            mu = muy

        tabEff[j, 0] = pu
        tabEff[j, 1] = mux
        tabEff[j, 2] = muy

        penu = 1.0 / (mu / pu)

        k = 0
        ydos  = diagrama[k,     0]
        ytres = diagrama[k + 1, 0]
        xdos  = diagrama[k,     ax]
        xtres = diagrama[k + 1, ax]
        pendos  = ydos  / xdos  if xdos  != 0 else np.inf
        pentres = ytres / xtres if xtres != 0 else np.inf

        while pendos < penu and pentres < penu:
            k += 1
            ydos  = diagrama[k,     0]
            ytres = diagrama[k + 1, 0]
            xdos  = diagrama[k,     ax]
            xtres = diagrama[k + 1, ax]
            pendos  = ydos  / xdos  if xdos  != 0 else np.inf
            pentres = ytres / xtres if xtres != 0 else np.inf
            if pendos < penu and pentres > penu:      # <-- STRICT <
                break

        mr = (((ydos - ytres) / (xtres - xdos)) * xtres + ytres) / \
             (pu / mu - ((ytres - ydos) / (xtres - xdos)))

        if mr > np.max(diagrama[:, ax]):
            k = int(np.argmax(diagrama[:, ax]))
            mr = float(diagrama[k, ax])
        if mr == 0:
            mr = 1e-5

        pr = pu / mu * mr

        tabEff[j, 3] = pr
        tabEff[j, 4] = mr

        ef = np.sqrt(pu ** 2 + mu ** 2) / np.sqrt(pr ** 2 + mr ** 2)
        if ef >= maxef:
            imax = j
            maxef = ef
        tabEff[j, 5] = ef

        cdos  = cPtsDiag[k,     ax - 1]
        ctres = cPtsDiag[k + 1, ax - 1]
        c = (cdos + ctres) * 0.5
        cax.append(c)

    cxy = cax[imax] if cax else np.nan
    Mr = tabEff[imax].copy()
    return float(maxef), tabEff, float(cxy), Mr

def fbetaNCols(pu, fcu, b, h):
    """
    Bresler biaxial interaction coefficient (HK-style).
    """
    Nbhfcu = abs(pu) / (b * h * fcu)

    if 0 <= Nbhfcu < 0.1:
        fbeta = 1 - 0.12 / 0.1 * Nbhfcu
    elif Nbhfcu < 0.2:
        fbeta = 0.88 - 0.11 / 0.1 * (Nbhfcu - 0.1)
    elif Nbhfcu < 0.3:
        fbeta = 0.77 - 0.12 / 0.1 * (Nbhfcu - 0.2)
    elif Nbhfcu < 0.4:
        fbeta = 0.65 - 0.12 / 0.1 * (Nbhfcu - 0.3)
    elif Nbhfcu < 0.5:
        fbeta = 0.53 - 0.11 / 0.1 * (Nbhfcu - 0.4)
    elif Nbhfcu < 0.6:
        fbeta = 0.42 - 0.12 / 0.1 * (Nbhfcu - 0.5)
    else:
        fbeta = 0.30
    return fbeta

# ----------------------------------------------------------------------
# Multi-story column helpers
# ----------------------------------------------------------------------
def anchorBondLenCols(fcu, db):
    """
    Development length according to Table 8.4 of CoP HK 2013.
    Returns Ldb = db * phi for each diameter.
    """
    fcu = float(fcu)
    db = np.asarray(db, dtype=float)

    if fcu == 25:
        fy = 500.0
        fbu = 0.5 * np.sqrt(25.0)
        fs = 0.87 * fy
        phi = fs / (4.0 * fbu)
    elif fcu == 30:
        phi = 40.0
    elif fcu == 35:
        phi = 38.0
    elif fcu == 40:
        phi = 35.0
    elif fcu == 45:
        phi = 33.0
    elif fcu == 50:
        phi = 31.0
    elif fcu >= 60:
        phi = 28.0
    else:
        # fallback for intermediate values (linear interpolation optional)
        phi = 40.0

    return db * phi

def WeightRebarMFColsRec(nb3LCol, nb3UCol, db3, ws, Hcol, fcu):
    """Weight of rebar in one storey, accounting for cuts and development length."""
    nb3LCol = np.asarray(nb3LCol, dtype=float)
    nb3UCol = np.asarray(nb3UCol, dtype=float)
    db3 = np.asarray(db3, dtype=float)
    nb2Cut = nb3LCol - nb3UCol

    Ldb = anchorBondLenCols(fcu, db3)

    Wnb2Cut = (nb2Cut[0] * db3[0]**2 * np.pi / 4 * (0.5 * Hcol + Ldb[0]) +
               2 * nb2Cut[1] * db3[1]**2 * np.pi / 4 * (0.5 * Hcol + Ldb[1]) +
               2 * nb2Cut[2] * db3[2]**2 * np.pi / 4 * (0.5 * Hcol + Ldb[2])) * ws

    AsUCol = (nb3LCol[0] * db3[0]**2 * np.pi / 4 +
              2 * nb3LCol[1] * db3[1]**2 * np.pi / 4 +
              2 * nb3LCol[2] * db3[2]**2 * np.pi / 4)
    Wnbkeep = AsUCol * Hcol * ws

    return float(Wnbkeep + Wnb2Cut)


def OptimAsCutsMSColsRec(bUpperCol, hUpperCol, dbcol, dhcol, fcuUpperCol, fy,
                         nb3LowCol, db3, loadsUpCol, distrRebarLowCol,
                         sepMax, pmin, pmax):
    """
    Maximum symmetric rebar cut for the upper column.
    Returns (optAs, nbnew3, EffOpt, PrOpt, MrOpt, OptDiagram, OptNA,
             OptDistrRebarNew, OptRebarLowCol2Cut, OptBarDiamListNew, cutFeasible)
    """
    sfacB = bUpperCol / (bUpperCol + dbcol)
    sfacH = hUpperCol / (hUpperCol + dhcol)
    distrRebarLowCol = np.asarray(distrRebarLowCol, dtype=float).copy()
    distrRebarLowCol[:, 0] *= sfacB
    distrRebarLowCol[:, 1] *= sfacH

    Es = fy / 0.00217
    Amin = pmin * bUpperCol * hUpperCol
    Amax = pmax * bUpperCol * hUpperCol

    AsLowCol = (nb3LowCol[0] * db3[0]**2 * np.pi / 4 +
                2 * nb3LowCol[1] * db3[1]**2 * np.pi / 4 +
                2 * nb3LowCol[2] * db3[2]**2 * np.pi / 4)
    As0 = AsLowCol

    nbLowCol2 = int(nb3LowCol[1])
    nbLowCol3 = int(nb3LowCol[2])
    ctb = 2 if nbLowCol2 % 2 == 0 else 1
    clr = 2 if nbLowCol3 % 2 == 0 else 1

    cutFeasible = False
    best = None

    for i in range(0, nbLowCol2 + 1, ctb):
        for j in range(0, nbLowCol3 + 1, clr):
            nbTB2Cut = i
            nbLR2Cut = j
            nb3Col = np.array([4, nbLowCol2 - nbTB2Cut, nbLowCol3 - nbLR2Cut])

            # redistribue (you already have redistRebarColSym3Diam in the module)
            (rebarLowCol2Cut, distrRebarNew, barDiamListNew,
             sepRebarTB, sepRebarLR) = redistRebarColSym3Diam(
                distrRebarLowCol, nbLowCol2, nbLowCol3, db3, nbTB2Cut, nbLR2Cut)

            As = (nb3Col[0] * db3[0]**2 * np.pi / 4 +
                  2 * nb3Col[1] * db3[1]**2 * np.pi / 4 +
                  2 * nb3Col[2] * db3[2]**2 * np.pi / 4)

            try:
                (tabEff, iloadmax, critLoad, gamma, diagram, NeutrAx) = multiDiagAxisColRecSym3Diam(
                    bUpperCol, hUpperCol, loadsUpCol, db3, 80, fy, fcuUpperCol,
                    Es, 4, nb3Col[1], nb3Col[2], distrRebarNew)
            except Exception as e:
                continue

            Eff = float(tabEff[iloadmax, 4])
            Pr = float(tabEff[iloadmax, 2])
            Mr = float(tabEff[iloadmax, 3])

            if (As < As0 and sepRebarTB <= sepMax and sepRebarLR <= sepMax
                    and As >= Amin and As <= Amax and Eff < 1.0):
                As0 = As
                best = dict(As=As, nb3=nb3Col, Eff=Eff, Pr=Pr, Mr=Mr,
                            diagram=diagram, NA=NeutrAx,
                            distr=distrRebarNew, cut=rebarLowCol2Cut,
                            diam=barDiamListNew)
                cutFeasible = True

    if not cutFeasible:
        # keep original design
        nbnew3 = np.asarray(nb3LowCol, dtype=int)
        OptDistrRebarNew = distrRebarLowCol
        OptRebarLowCol2Cut = np.zeros((distrRebarLowCol.shape[0], 1))
        OptBarDiamListNew = np.concatenate([
            np.full(nbnew3[0], db3[0]),
            np.full(2 * nbnew3[1], db3[1]),
            np.full(2 * nbnew3[2], db3[2]),
        ])
        try:

            (tabEff, iloadmax, critLoad, gamma, OptDiagram, NeutrAx) = multiDiagAxisColRecSym3Diam(
                bUpperCol, hUpperCol, loadsUpCol, db3, 80, fy, fcuUpperCol,
                Es, nbnew3[0], nbnew3[1], nbnew3[2], OptDistrRebarNew)

            EffOpt = float(tabEff[iloadmax, 4])
            PrOpt = float(tabEff[iloadmax, 2])
            MrOpt = float(tabEff[iloadmax, 3])
            OptNA = float(NeutrAx)
        except Exception:
            EffOpt = PrOpt = MrOpt = OptNA = 0.0
            OptDiagram = None
        optAs = AsLowCol
    else:
        optAs = best["As"]
        nbnew3 = best["nb3"]
        EffOpt = best["Eff"]
        PrOpt = best["Pr"]
        MrOpt = best["Mr"]
        OptDiagram = best["diagram"]
        OptNA = best["NA"]
        OptDistrRebarNew = best["distr"]
        OptRebarLowCol2Cut = best["cut"]
        OptBarDiamListNew = best["diam"]

    return (optAs, nbnew3, EffOpt, PrOpt, MrOpt, OptDiagram, OptNA,
            OptDistrRebarNew, OptRebarLowCol2Cut, OptBarDiamListNew, cutFeasible)


def MSColPRCRecSym3Diam(b, h, Cc, nb3Col1, db3, HCols, ws, fy, fcu,
                       loadConditions, rebarAvailable, sepMin, sepMax,
                       pmin, pmax):
    b = np.atleast_1d(np.asarray(b, dtype=float))
    h = np.atleast_1d(np.asarray(h, dtype=float))
    fcu = np.atleast_1d(np.asarray(fcu, dtype=float))
    HCols = np.atleast_1d(np.asarray(HCols, dtype=float))
    ncols = len(b)

    Ccx, Ccy = Cc
    dvs = 10.0
    Es = fy / 0.00217
    db3 = np.asarray(db3, dtype=float)

    nb3Cols = np.zeros((ncols + 1, 3), dtype=int)
    AsCols = np.zeros(ncols + 1)
    EffCols = np.full(ncols + 1, np.inf)
    distr_list = [None] * (ncols + 1)
    diam_list = [None] * (ncols + 1)
    diagram_list = [None] * (ncols + 1)

    # --- bottom column ---
    nb3Cols[0] = nb3Col1
    nb = int(nb3Cols[0, 0] + 2 * nb3Cols[0, 1] + 2 * nb3Cols[0, 2])
    nb1, nb2, nb3 = nb3Cols[0]

    ab1 = db3[0]**2 * np.pi / 4
    ab2 = db3[1]**2 * np.pi / 4
    ab3 = db3[2]**2 * np.pi / 4
    AsCols[0] = nb1 * ab1 + 2 * nb2 * ab2 + 2 * nb3 * ab3

    constr = 0
    amin = pmin * b[0] * h[0]
    amax = pmax * b[0] * h[0]
    if AsCols[0] < amin or AsCols[0] > amax:
        constr += 1

    try:
        dispRebar, barDiamList, sephor1, sepver1 = distrRebarSym3Cols(
            b[0], h[0], (Ccx, Ccy), nb, nb2, nb3, db3[0], db3[1], db3[2], dvs)
    except Exception:
        constr += 1
        sephor1 = sepver1 = 0.0
        dispRebar = barDiamList = None

    if sephor1 < sepMin or sepver1 < sepMin:
        constr += 1

    diagram = None
    try:
        (tabEff, iloadmax, _, _, diagram, _
         ) = multiDiagAxisColRecSym3Diam(
            b[0], h[0], loadConditions[:, :, 0], db3, 80, fy, fcu[0], Es,
            4, nb2, nb3, dispRebar)
        EffCols[0] = float(tabEff[iloadmax, 4])
        if EffCols[0] >= 1.0:
            constr += 1
    except Exception:
        constr += 1
        EffCols[0] = np.inf

    # always store bottom data (even if infeasible)
    distr_list[0] = dispRebar
    diam_list[0] = barDiamList
    diagram_list[0] = diagram

    if constr > 0:
        return dict(
            total_weight=np.inf,
            WsCols=np.full(ncols, np.inf),
            nb3Cols=nb3Cols,
            AsCols=AsCols,
            EffCols=EffCols,
            distr_list=distr_list,
            diam_list=diam_list,
            diagram_list=diagram_list,
            sephor1=sephor1,
            sepver1=sepver1,
            feasible=False,
        )

    # --- upper columns (only if bottom is feasible) ---
    WsCols = np.zeros(ncols)
    for i in range(1, ncols):
        dbcol = b[i - 1] - b[i]
        dhcol = h[i - 1] - h[i]
        (As_i, nb3_i, Eff_i, _, _, diagram_i, _,
         distr_i, cut_i, diam_i, cutFeasible
         ) = OptimAsCutsMSColsRec(
            b[i], h[i], dbcol, dhcol, fcu[i], fy,
            nb3Cols[i - 1], db3,
            loadConditions[:, :, i], distr_list[i - 1],
            sepMax, pmin, pmax)

        nb3Cols[i] = nb3_i
        AsCols[i] = As_i
        EffCols[i] = Eff_i
        distr_list[i] = distr_i
        diam_list[i] = diam_i
        diagram_list[i] = diagram_i

        Hcol = HCols[i - 1]
        fculow = fcu[i - 1]
        WsCols[i - 1] = WeightRebarMFColsRec(
            nb3Cols[i - 1], nb3_i, db3, ws, Hcol, fculow)

    # top of last column
    (As_top, nb3_top, Eff_top, _, _, diagram_top, _,
     distr_top, cut_top, diam_top, _
     ) = OptimAsCutsMSColsRec(
        b[-1], h[-1], 0.0, 0.0, fcu[-1], fy,
        nb3Cols[ncols - 1], db3,
        loadConditions[:, :, ncols], distr_list[ncols - 1],
        sepMax, pmin, pmax)

    nb3Cols[ncols] = nb3_top
    AsCols[ncols] = As_top
    EffCols[ncols] = Eff_top
    distr_list[ncols] = distr_top
    diam_list[ncols] = diam_top
    diagram_list[ncols] = diagram_top

    Hcol = HCols[-1]
    WsCols[-1] = WeightRebarMFColsRec(
        nb3Cols[ncols - 1], nb3_top, db3, ws, Hcol, fcu[-1])

    total_weight = float(np.sum(WsCols))

    return dict(
        total_weight=total_weight,
        WsCols=WsCols,
        nb3Cols=nb3Cols,
        AsCols=AsCols,
        EffCols=EffCols,
        distr_list=distr_list,
        diam_list=diam_list,
        diagram_list=diagram_list,
        sephor1=sephor1,
        sepver1=sepver1,
        feasible=True,
    )
def redistRebarColSym3Diam(distrRebarLowCol, nb2, nb3, db3,
                           nbTB2Cut, nbLR2Cut):
    """
    Redistribute bars after symmetric cuts for the upper column.
    Matches the logic of the original MATLAB function.
    """
    distrRebarLowCol = np.asarray(distrRebarLowCol, dtype=float)
    db1, db2, db3 = float(db3[0]), float(db3[1]), float(db3[2])

    nbTBnew = nb2 - nbTB2Cut
    nbLRnew = nb3 - nbLR2Cut

    # ---------- corners (unchanged) ----------
    distrRebarNew = distrRebarLowCol[:4].copy()

    # ---------- top & bottom intermediate bars ----------
    originalDistrTop = distrRebarLowCol[4:4 + nb2]
    originalDistrBot = distrRebarLowCol[4 + nb2:4 + 2 * nb2]

    rebarLowTopCol2Cut = np.zeros(nb2)
    rebarLowBotCol2Cut = np.zeros(nb2)

    if nb2 % 2 == 0:
        # even number of bars → cut even number, from outer bars inward
        res = nb2 - nbTB2Cut
        half = nbTB2Cut // 2
        if res > 0:
            newCoordTop = originalDistrTop[half:nb2 - half]
            newCoordBot = originalDistrBot[half:nb2 - half]
        else:
            newCoordTop = np.empty((0, 2))
            newCoordBot = np.empty((0, 2))

        rebarLowTopCol2Cut[:half] = 1
        rebarLowBotCol2Cut[:half] = 1
        rebarLowTopCol2Cut[nb2 - half:] = 1
        rebarLowBotCol2Cut[nb2 - half:] = 1

        if nb2 == 0 or res == 0:
            sepMaxRebarTB = abs(2 * distrRebarLowCol[0, 0])
        else:
            sepMaxRebarTB = abs(distrRebarLowCol[0, 0] - newCoordTop[0, 0])
    else:
        if nbTB2Cut % 2 == 1:
            # odd cut → remove from the center outward
            res = nb2 - nbTB2Cut
            half_keep = res // 2
            newCoordTop = np.delete(originalDistrTop, slice(half_keep, nb2 - half_keep), axis=0)
            newCoordBot = np.delete(originalDistrBot, slice(half_keep, nb2 - half_keep), axis=0)

            rebarLowTopCol2Cut[half_keep:nb2 - half_keep] = 1
            rebarLowBotCol2Cut[half_keep:nb2 - half_keep] = 1

            if res > 0:
                sepMaxRebarTB = abs(newCoordTop[half_keep - 1, 0] - newCoordTop[half_keep, 0])
            else:
                sepMaxRebarTB = abs(2 * distrRebarLowCol[0, 0])
        else:
            # even cut on odd number of bars → outer bars inward
            half = nbTB2Cut // 2
            newCoordTop = originalDistrTop[half:nb2 - half]
            newCoordBot = originalDistrBot[half:nb2 - half]

            rebarLowTopCol2Cut[:half] = 1
            rebarLowBotCol2Cut[:half] = 1
            rebarLowTopCol2Cut[nb2 - half:] = 1
            rebarLowBotCol2Cut[nb2 - half:] = 1

            if nbTB2Cut > 0:
                sepMaxRebarTB = abs(originalDistrTop[0, 0] - newCoordTop[0, 0])
            else:
                sepMaxRebarTB = abs(distrRebarLowCol[0, 0] - distrRebarLowCol[4, 0])

    if newCoordTop.size == 0:
        newCoordTop = np.empty((0, 2))
    if newCoordBot.size == 0:
        newCoordBot = np.empty((0, 2))

    distrRebarNew = np.vstack([distrRebarNew, newCoordTop, newCoordBot])
    rebarLowCol2Cut = np.concatenate([
        np.zeros(4),
        rebarLowTopCol2Cut,
        rebarLowBotCol2Cut
    ])

    # ---------- left & right intermediate bars ----------
    start_lr = 4 + 2 * nb2
    originalDistrLeft  = distrRebarLowCol[start_lr:start_lr + nb3]
    originalDistrRight = distrRebarLowCol[start_lr + nb3:start_lr + 2 * nb3]

    rebarLowLeftCol2Cut  = np.zeros(nb3)
    rebarLowRightCol2Cut = np.zeros(nb3)

    if nb3 % 2 == 0:
        res = nb3 - nbLR2Cut
        half = nbLR2Cut // 2
        if res > 0:
            newCoordLeft  = originalDistrLeft[half:nb3 - half]
            newCoordRight = originalDistrRight[half:nb3 - half]
        else:
            newCoordLeft  = np.empty((0, 2))
            newCoordRight = np.empty((0, 2))

        rebarLowLeftCol2Cut[:half] = 1
        rebarLowRightCol2Cut[:half] = 1
        rebarLowLeftCol2Cut[nb3 - half:] = 1
        rebarLowRightCol2Cut[nb3 - half:] = 1

        if nb3 == 0 or res == 0:
            sepMaxRebarLR = abs(2 * distrRebarLowCol[0, 1])
        else:
            sepMaxRebarLR = abs(originalDistrLeft[0, 1] - newCoordLeft[0, 1])
    else:
        if nbLR2Cut % 2 == 1:
            res = nb3 - nbLR2Cut
            half_keep = res // 2
            newCoordLeft  = np.delete(originalDistrLeft,  slice(half_keep, nb3 - half_keep), axis=0)
            newCoordRight = np.delete(originalDistrRight, slice(half_keep, nb3 - half_keep), axis=0)

            rebarLowLeftCol2Cut[half_keep:nb3 - half_keep] = 1
            rebarLowRightCol2Cut[half_keep:nb3 - half_keep] = 1

            if res > 0:
                sepMaxRebarLR = abs(newCoordLeft[half_keep - 1, 1] - newCoordLeft[half_keep, 1])
            else:
                sepMaxRebarLR = abs(2 * distrRebarLowCol[0, 1])
        else:
            half = nbLR2Cut // 2
            newCoordLeft  = originalDistrLeft[half:nb3 - half]
            newCoordRight = originalDistrRight[half:nb3 - half]

            rebarLowLeftCol2Cut[:half] = 1
            rebarLowRightCol2Cut[:half] = 1
            rebarLowLeftCol2Cut[nb3 - half:] = 1
            rebarLowRightCol2Cut[nb3 - half:] = 1

            if nbLR2Cut > 0:
                sepMaxRebarLR = abs(originalDistrLeft[0, 1] - newCoordLeft[0, 1])
            else:
                sepMaxRebarLR = abs(distrRebarLowCol[0, 1] - distrRebarLowCol[start_lr, 1])

    if newCoordLeft.size == 0:
        newCoordLeft = np.empty((0, 2))
    if newCoordRight.size == 0:
        newCoordRight = np.empty((0, 2))

    distrRebarNew = np.vstack([distrRebarNew, newCoordLeft, newCoordRight])
    rebarLowCol2Cut = np.concatenate([
        rebarLowCol2Cut,
        rebarLowLeftCol2Cut,
        rebarLowRightCol2Cut
    ])

    # pad cut array if needed
    if rebarLowCol2Cut.shape[0] != distrRebarLowCol.shape[0]:
        pad = distrRebarLowCol.shape[0] - rebarLowCol2Cut.shape[0]
        rebarLowCol2Cut = np.concatenate([rebarLowCol2Cut, np.zeros(pad)])

    # diameter list
    barDiamListNew = np.concatenate([
        np.full(4, db1),
        np.full(2 * nbTBnew, db2),
        np.full(2 * nbLRnew, db3),
    ])

    return (rebarLowCol2Cut.reshape(-1, 1),
            distrRebarNew,
            barDiamListNew,
            float(sepMaxRebarTB),
            float(sepMaxRebarLR))

def plot_uni_ax_rec_sec_rebar_cols(coord_corners, load_conditions, diagram,
                                   distr_rebar, b, h, bar_diam_list,
                                   gamma, fig_num, col_num, show=True):
    """
    Plot a rectangular column cross-section and its interaction diagram.
    Port of PlotUniAxRecSecRebarCols.m
    """
    import matplotlib.pyplot as plt

    coord_corners = np.asarray(coord_corners, dtype=float)
    if coord_corners.shape[0] == 4:
        coord_corners = np.vstack([coord_corners, coord_corners[0]])

    distr_rebar = np.asarray(distr_rebar, dtype=float)
    bar_diam_list = np.asarray(bar_diam_list, dtype=float).ravel()
    diagram = np.asarray(diagram, dtype=float)
    load_conditions = np.asarray(load_conditions, dtype=float)

    diam_colors = {
        6:  (1.0, 0.0, 0.0),
        8:  (0.0, 0.0, 1.0),
        10: (0.494, 0.184, 0.556),
        12: (0.0, 0.7, 0.7),
        16: (0.0, 0.0, 0.0),
        20: (1.0, 0.0, 1.0),
        25: (0.635, 0.078, 0.184),
        32: (0.850, 0.325, 0.098),
        40: (0.466, 0.674, 0.188),
        50: (0.7, 0.0, 1.0),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # --- cross-section ---
    ax1.plot(coord_corners[:, 0], coord_corners[:, 1], "k-", label="Section borders")
    for d in np.unique(bar_diam_list):
        mask = bar_diam_list == d
        c = diam_colors.get(int(round(d)), (0.5, 0.5, 0.5))
        ax1.plot(distr_rebar[mask, 0], distr_rebar[mask, 1], "o",
                 markerfacecolor=c, markeredgecolor=c,
                 label=f"Bar Diam: {int(round(d))} mm")
    ax1.set_xlabel("Width")
    ax1.set_ylabel("Height")
    ax1.set_title(f"Rectangular Column Cross-Section\nMS-Column section {col_num}")
    ax1.set_xlim(-(b + 20), b + 20)
    ax1.set_ylim(-(h + 5), h + 5)
    ax1.set_aspect("equal", adjustable="box")
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3)

    # --- interaction diagram ---
    ax2.plot(diagram[:, 1], diagram[:, 0], "k-", label="Nominal")
    ax2.plot(np.abs(load_conditions[:, 2]), load_conditions[:, 1],
             "ro", markerfacecolor="red", label="Load Condition")
    npts = diagram.shape[0]
    xmax = max(np.max(np.abs(load_conditions[:, 2])) * 1.2,
               diagram[npts // 2, 1] * 2)
    ax2.set_xlim(0, xmax)
    ax2.set_ylim(diagram[0, 0], diagram[-1, 0])
    ax2.set_xlabel("Flexure moment")
    ax2.set_ylabel("Axial Force")
    ax2.set_title(f"Interaction diagram Rebar - MS-Column section {col_num}\n"
                  f"Rotation: {gamma:.1f}°")
    ax2.grid(True)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    if show:
        plt.show()
    return fig