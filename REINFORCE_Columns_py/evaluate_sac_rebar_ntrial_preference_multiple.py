"""
evaluate_sac_preference_multiload.py
Evaluate the multi-load preference-aware SAC agent on three sheets
(using one load case per row).
"""
import time
import numpy as np
import pandas as pd

from stable_baselines3 import SAC
from rebar_env_adaptive_sac_3trial_preference_multiLoadCase import AdaptiveRebarColumnEnvSAC

ENV_KWARGS = dict(
    rebar_available=(16., 20., 25., 32., 40., 50.),
    pmin=0.008, pmax=0.04,
    Ccx=50., Ccy=50., dvs=10.,
    fy=500., Es=200e3,
    npdiag=18,
    max_trials=5,
    max_loads=2,
)

REWARD_WEIGHTS = dict(
    obj_scale=10.0, eff_denom=2.0,
    rho_lo_denom=0.008, rho_hi_denom=0.032,
    sep_denom=50.0, penalty_coef=3.0,
)

MODEL_PATH = "sac_rebar_column_3trial_preference_multi"
EXCEL_PATH = "Optimum_Rebar_Designs_HK_Nb_3Db.xlsx"

SHEETS = [
    {"name": "N_1000_1Diam", "pref": 1, "csv": "sac_eval_pref1_1Diam.csv"},
    {"name": "N_1000_2Diam", "pref": 2, "csv": "sac_eval_pref2_2Diam.csv"},
    {"name": "N_1000_3Diam", "pref": 0, "csv": "sac_eval_pref0_3Diam.csv"},
]


def n_unique_diameters(db1, db2, db3):
    return len({db1, db2, db3})


def complies_with_pref(pref, db1, db2, db3):
    n = n_unique_diameters(db1, db2, db3)
    if pref == 0:
        return True
    if pref == 1:
        return n == 1
    if pref == 2:
        return n <= 2
    return True


def evaluate_sheet(model, env, sheet_name, pref, csv_out):
    print(f"\n=== Evaluating sheet '{sheet_name}' with preference={pref} ===")
    df = pd.read_excel(EXCEL_PATH, sheet_name=sheet_name)
    n_cases = len(df)
    print(f"Found {n_cases} cases.")

    base = env.unwrapped
    pred_As, times = [], []
    n_feasible = 0
    n_compliant = 0
    n_both = 0

    for i, row in df.iterrows():
        case = dict(
            b=float(row.iloc[0]),
            h=float(row.iloc[1]),
            fcu=float(row.iloc[2]),
            loads=[dict(
                Pu=float(row.iloc[4]),
                Mux=float(row.iloc[7]),
                Muy=float(row.iloc[8]),
            )],
            n_loads=1,
        )

        env.reset()
        base._case = case
        base._nbmaxX, base._nbmaxY = base._compute_nbmax(case["b"], case["h"])
        base._step_count = 0
        base._done = False
        base._prev_reward = 0.0
        base._prev_feasible = 0.0
        base._pref = pref

        best_reward = -np.inf
        best_info = None

        t0 = time.perf_counter()
        for trial in range(base.max_trials):
            obs = base._encode_obs()
            action, _ = model.predict(obs, deterministic=True)
            _, reward, terminated, _, info = env.step(action)
            if reward > best_reward:
                best_reward = reward
                best_info = info
            if terminated:
                break
        times.append(time.perf_counter() - t0)

        info = best_info
        db1, db2, db3 = info["design"][0], info["design"][1], info["design"][2]
        pred_As.append(info["As"])

        feasible = bool(info.get("feasible", False))
        compliant = complies_with_pref(pref, db1, db2, db3)
        n_feasible += int(feasible)
        n_compliant += int(compliant)
        n_both += int(feasible and compliant)

        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{n_cases}  "
                  f"feas={n_feasible}  compl={n_compliant}  both={n_both}")

    print(f"Structural feasible : {n_feasible}/{n_cases} ({100*n_feasible/n_cases:.1f}%)")
    print(f"Preference compliant: {n_compliant}/{n_cases} ({100*n_compliant/n_cases:.1f}%)")
    print(f"Both                : {n_both}/{n_cases} ({100*n_both/n_cases:.1f}%)")

    out = df.copy()
    out["pred_As"] = pred_As
    out["inference_time_s"] = times
    out.to_csv(csv_out, index=False)
    print(f"Saved → {csv_out}")


def main():
    print("Creating environment...")
    env = AdaptiveRebarColumnEnvSAC(**ENV_KWARGS, reward_weights=REWARD_WEIGHTS)

    print(f"Loading model from '{MODEL_PATH}'...")
    model = SAC.load(MODEL_PATH, env=env)
    print("Model loaded.")

    for sheet in SHEETS:
        evaluate_sheet(model, env, sheet["name"], sheet["pref"], sheet["csv"])

    print("\nDone.")


if __name__ == "__main__":
    main()