"""
test_sac_rebar_preference_multiload.py
Manual inference script for the multi-load preference-aware SAC agent.
"""
import numpy as np
from stable_baselines3 import SAC

from rebar_env_adaptive_sac_3trial_preference_multiLoadCase import AdaptiveRebarColumnEnvSAC


def main():
    # ---------- load model ----------
    model = SAC.load("sac_rebar_column_3trial_preference_multi")
    env = AdaptiveRebarColumnEnvSAC(
        rebar_available=(16., 20., 25., 32., 40., 50.),
        pmin=0.008, pmax=0.04,
        Ccx=50., Ccy=50., dvs=10.,
        fy=500., Es=200e3,
        npdiag=18,
        max_trials=5,
        max_loads=2,
    )
    base = env

    # ---------- manual case input ----------
    b = 400.0       # mm
    h = 300.0       # mm
    fcu = 30.0      # MPa

    Pu1 = -950e3    # N
    Mux1 = 50e6     # N·mm
    Muy1 = 90e6    # N·mm

    Pu2 = -1250e3   # N
    Mux2 = 104e6    # N·mm
    Muy2 = 40e6     # N·mm

    # preference: 0 = no restriction, 1 = all diameters equal, 2 = at most 2 different
    preference = 0

    # one or two loads
    case = dict(
        b=b, h=h, fcu=fcu,
        loads=[
            dict(Pu=Pu1, Mux=Mux1, Muy=Muy1),
            dict(Pu=Pu2, Mux=Mux2, Muy=Muy2),
        ],
        n_loads=2,
    )

    # ---------- inject case and preference ----------
    env.reset()
    base._case = case
    base._nbmaxX, base._nbmaxY = base._compute_nbmax(case["b"], case["h"])
    base._step_count = 0
    base._done = False
    base._prev_reward = 0.0
    base._prev_feasible = 0.0
    base._pref = preference

    # ---------- multi-trial inference (keep best) ----------
    best_reward = -np.inf
    best_info = None

    for trial in range(base.max_trials):
        obs = base._encode_obs()
        action, _ = model.predict(obs, deterministic=True)
        _, reward, terminated, _, info = env.step(action)

        if reward > best_reward:
            best_reward = reward
            best_info = info

        if terminated:
            break

    info = best_info

    # ---------- results ----------
    db1, db2, db3, nb1, nb2, nb3 = info["design"]
    print("\n========== Agent Design ==========")
    print(f"Preference = {preference}")
    print(f"n_loads    = {case['n_loads']}")
    print(f"db1 = {db1:.0f} mm")
    print(f"db2 = {db2:.0f} mm")
    print(f"db3 = {db3:.0f} mm")
    print(f"nb1 = {nb1} (corners)")
    print(f"nb2 = {nb2} (top-bottom)")
    print(f"nb3 = {nb3} (left-right)")
    print(f"As  = {info['As']:.1f} mm²")
    print(f"ρ   = {info['rho']:.4f}")
    print(f"Eff = {info['Eff']:.3f}")
    print(f"Feasible = {info['feasible']}")
    print(f"Best reward = {best_reward:+.3f}")

    if not info["feasible"] and "reasons" in info:
        print("\nViolations:")
        for r in info["reasons"]:
            print(f"  - {r}")

    print("==================================\n")


if __name__ == "__main__":
    main()