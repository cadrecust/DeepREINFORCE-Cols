"""
sac_rebar_wrapper.py
Wrapper for the multi-load preference-aware SAC agent.
Call from MATLAB with b, h, fcu and vectors Pu, Mux, Muy.
"""
import numpy as np
from stable_baselines3 import SAC
from rebar_env_adaptive_sac_3trial_preference_multiLoadCase import AdaptiveRebarColumnEnvSAC

_MODEL = None
_ENV = None
MODEL_PATH = "/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/RL/ELEC6910J_hw1/FrozenLake/sac_rebar_column_3trial_preference_multi"

def _ensure_loaded():
    global _MODEL, _ENV
    if _MODEL is None:
        _ENV = AdaptiveRebarColumnEnvSAC(
            rebar_available=(16., 20., 25., 32., 40., 50.),
            pmin=0.008, pmax=0.04,
            Ccx=50., Ccy=50., dvs=10.,
            fy=500., Es=200e3,
            npdiag=18,
            max_trials=5,
            max_loads=2,
        )
        _MODEL = SAC.load(MODEL_PATH, env=_ENV)

def design_column(b, h, fcu, Pu, Mux, Muy, preference=0, max_trials=5):
    """
    Parameters
    ----------
    b, h : float
        Section dimensions in mm.
    fcu : float
        Concrete strength in MPa.
    Pu, Mux, Muy : array-like of length n_loads
        Axial load (N) and moments (N·mm) for each load case.
    preference : int
        0 = no restriction, 1 = all diameters equal, 2 = at most 2 different.
    max_trials : int
        Number of trials (best-of).

    Returns
    -------
    dict with keys:
        db1, db2, db3, nb1, nb2, nb3,
        As, rho, Eff, feasible, reward, reasons
    """
    _ensure_loaded()
    env = _ENV
    model = _MODEL

    Pu = np.atleast_1d(np.asarray(Pu, dtype=float)).ravel()
    Mux = np.atleast_1d(np.asarray(Mux, dtype=float)).ravel()
    Muy = np.atleast_1d(np.asarray(Muy, dtype=float)).ravel()
    n_loads = len(Pu)
    if not (len(Mux) == n_loads and len(Muy) == n_loads):
        raise ValueError("Pu, Mux and Muy must have the same length")

    load_dicts = [
        dict(Pu=float(Pu[i]), Mux=float(Mux[i]), Muy=float(Muy[i]))
        for i in range(n_loads)
    ]
    case = dict(
        b=float(b), h=float(h), fcu=float(fcu),
        loads=load_dicts,
        n_loads=n_loads,
    )

    env.reset()
    env._case = case
    env._nbmaxX, env._nbmaxY = env._compute_nbmax(case["b"], case["h"])
    env._step_count = 0
    env._done = False
    env._prev_reward = 0.0
    env._prev_feasible = 0.0
    env._pref = int(preference)
    env.max_trials = int(max_trials)

    best_reward = -np.inf
    best_info = None
    for _ in range(env.max_trials):
        obs = env._encode_obs()
        action, _ = model.predict(obs, deterministic=True)
        _, reward, terminated, _, info = env.step(action)
        if reward > best_reward:
            best_reward = reward
            best_info = info
        if terminated:
            break

    info = best_info
    db1, db2, db3, nb1, nb2, nb3 = info["design"]

    return dict(
        db1=float(db1), db2=float(db2), db3=float(db3),
        nb1=int(nb1), nb2=int(nb2), nb3=int(nb3),
        As=float(info["As"]),
        rho=float(info["rho"]),
        Eff=float(info["Eff"]),
        feasible=bool(info["feasible"]),
        reward=float(best_reward),
        reasons=list(info.get("reasons", [])),
    )


if __name__ == "__main__":
    # Self-test matching the attached script
    result = design_column(
        b=400.0, h=300.0, fcu=30.0,
        Pu=[-950e3, -1250e3],
        Mux=[50e6, 104e6],
        Muy=[90e6, 40e6],
        preference=0,
    )
    print(result)