"""
rebar_env_adaptive_sac.py
Gymnasium environment for adaptive RC column rebar design
with continuous action space (for SAC / DDPG / TD3).

Action: Box(5,)
  [db1, db2, db3, nb2, nb3]
  db*  ∈ [16, 50]   mm
  nb*  ∈ [0, 12]

The continuous actions are rounded/clamped to the nearest valid
discrete design before structural evaluation.
Episode length: up to 3 trials on the same case.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rebar_checks import (
    sepMinMaxColsHK13,
    distrRebarSym3Cols,
    multiDiagAxisColRecSym3Diam,
)


class AdaptiveRebarColumnEnvSAC(gym.Env):
    metadata = {"render_modes": ["human"]}

    DEFAULT_REWARD_WEIGHTS = dict(
        obj_scale=10.0,
        eff_denom=2.0,
        rho_lo_denom=0.008,
        rho_hi_denom=0.032,
        sep_denom=50.0,
        penalty_coef=3.0,
    )

    DEFAULT_CASE_GRID = dict(
        fcu    = [25., 30., 35., 40., 45.],
        b      = [250., 300., 350., 400., 450., 500., 550., 600., 650., 700.],
        h      = [250., 300., 350., 400., 450., 500., 550., 600., 650., 700.],
        poc100 = [10., 15., 20., 25., 30., 35., 40., 45., 50.],
        ex     = [20., 50., 100., 150., 200., 250.],
        ey     = [20., 50., 100., 150., 200., 250.],
    )

    def __init__(self,
                 max_loads=2,
                 rebar_available=(16., 20., 25., 32., 40., 50.),
                 pmin=0.008, pmax=0.04,
                 Ccx=50., Ccy=50., dvs=10.,
                 fy=500., Es=200e3,
                 npdiag=18,
                 case_grid=None,
                 reward_weights=None,
                 max_trials=5,
                 render_mode=None):
        super().__init__()

        self.rebar_available = np.sort(np.asarray(rebar_available, dtype=float))
        self.dbmin = float(self.rebar_available[0])
        self.dbmax = float(self.rebar_available[-1])
        self.pmin, self.pmax = pmin, pmax
        self.Ccx, self.Ccy, self.dvs = Ccx, Ccy, dvs
        self.fy, self.Es = fy, Es
        self.npdiag = npdiag
        self.max_trials = int(max_trials)
        self.render_mode = render_mode

        self.case_grid = (self.DEFAULT_CASE_GRID if case_grid is None
                          else dict(case_grid))
        for k, v in self.case_grid.items():
            self.case_grid[k] = np.asarray(v, dtype=float)

        self.rw = dict(self.DEFAULT_REWARD_WEIGHTS)
        self.rw["rho_lo_denom"] = pmin
        self.rw["rho_hi_denom"] = max(pmax - pmin, 1e-6)
        if reward_weights is not None:
            self.rw.update(reward_weights)

        self.max_loads = int(max_loads)
        # Observation

        # observation: b, h, fcu + 3 values per load + n_loads_norm + trial + prev_rew + prev_feas + pref
        n_obs = 3 + 3 * self.max_loads + 5
        low = np.zeros(n_obs, dtype=np.float32)
        high = np.ones(n_obs, dtype=np.float32)

        # load slots can be negative for Pu
        for i in range(self.max_loads):
            low[3 + 3 * i] = -0.5  # Pu
            high[3 + 3 * i] = 0.0
            high[3 + 3 * i + 1] = 0.5  # Mux
            high[3 + 3 * i + 2] = 0.5  # Muy

        # last 5: n_loads_norm, trial, prev_rew, prev_feas, pref
        low[-4] = -1.0  # prev_rew
        high[-4] = 1.0

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        # Continuous action space
        # [db1, db2, db3, nb2, nb3]
        self.action_space = spaces.Box(
            low=np.array([16., 16., 16., 0., 0.], dtype=np.float32),
            high=np.array([50., 50., 50., 12., 12.], dtype=np.float32),
            dtype=np.float32,
        )

        # Pre-compute global max_nb for clamping
        _max_nb2 = _max_nb3 = 0
        for b in self.case_grid["b"]:
            for h in self.case_grid["h"]:
                nx, ny = self._compute_nbmax(b, h)
                _max_nb2 = max(_max_nb2, nx)
                _max_nb3 = max(_max_nb3, ny)
        self._global_max_nb2 = int(_max_nb2)
        self._global_max_nb3 = int(_max_nb3)

        print(f"[AdaptiveRebarColumnEnvSAC] continuous action space "
              f"Box(5,), max_trials={self.max_trials}")

        self._eval_cache = {}
        self._reset_case()

    # ------------------------------------------------------------------
    def _compute_nbmax(self, b, h):
        sepMinDbmin, _ = sepMinMaxColsHK13(self.dbmin, 20.0)
        bpxy = b - 2*self.Ccx - 2*self.dvs - 2*sepMinDbmin - 2*self.dbmin
        hpxy = h - 2*self.Ccy - 2*self.dvs - 2*sepMinDbmin - 2*self.dbmin
        nbmaxX = int(np.fix((bpxy + sepMinDbmin) / (sepMinDbmin + self.dbmin)))
        nbmaxY = int(np.fix((hpxy + sepMinDbmin) / (sepMinDbmin + self.dbmin)))
        return max(0, nbmaxX), max(0, nbmaxY)

    def _sample_case_from_grid(self):
        rng = self.np_random
        g = self.case_grid
        b = float(g["b"][rng.integers(len(g["b"]))])
        h = float(g["h"][rng.integers(len(g["h"]))])
        fcu = float(g["fcu"][rng.integers(len(g["fcu"]))])

        n_loads = int(rng.integers(1, 3))  # 1 or 2 for now
        loads = []
        poc100s, exs, eys = [], [], []
        Pus, Muxs, Muys = [], [], []

        for _ in range(n_loads):
            poc100 = float(g["poc100"][rng.integers(len(g["poc100"]))])
            ex = float(g["ex"][rng.integers(len(g["ex"]))])
            ey = float(g["ey"][rng.integers(len(g["ey"]))])

            Pu = -(poc100 / 100.0) * 0.45 * fcu * b * h
            Mux = abs(Pu) * ex
            Muy = abs(Pu) * ey

            loads.append(dict(Pu=Pu, Mux=Mux, Muy=Muy))
            poc100s.append(poc100)
            exs.append(ex)
            eys.append(ey)
            Pus.append(Pu)
            Muxs.append(Mux)
            Muys.append(Muy)

        return dict(
            b=b, h=h, fcu=fcu,
            loads=loads,
            n_loads=n_loads,
            # keep the vectors so you can generalise later
            poc100=np.array(poc100s),
            ex=np.array(exs),
            ey=np.array(eys),
            Pu=np.array(Pus),
            Mux=np.array(Muxs),
            Muy=np.array(Muys),
        )

    def _reset_case(self):
        self._case = self._sample_case_from_grid()
        self._nbmaxX, self._nbmaxY = self._compute_nbmax(
            self._case["b"], self._case["h"])
        self._step_count = 0
        self._done = False
        self._prev_reward = 0.0
        self._prev_feasible = 0.0
        # preference: 0 = no restriction, 1 = all equal, 2 = at most 2 different
        self._pref = int(self.np_random.integers(0, 3))

    def _encode_obs(self):
        c = self._case
        pu_max = 0.45 * c["fcu"] * c["b"] * c["h"]
        Mx_cap = 0.45 * c["fcu"] * c["b"] * c["h"] ** 2
        My_cap = 0.45 * c["fcu"] * c["b"] ** 2 * c["h"]

        loads = list(c["loads"])
        while len(loads) < self.max_loads:
            loads.append(dict(Pu=0., Mux=0., Muy=0.))

        obs = [
            (c["b"] - 250.) / 450.,
            (c["h"] - 250.) / 450.,
            (c["fcu"] - 25.) / 20.,
        ]
        for ld in loads[:self.max_loads]:
            obs.extend([
                ld["Pu"] / pu_max,
                ld["Mux"] / Mx_cap,
                ld["Muy"] / My_cap,
            ])
        obs.extend([
            c["n_loads"] / float(self.max_loads),
            self._step_count / max(self.max_trials, 1),
            np.clip(self._prev_reward / 20.0, -1., 1.),
            float(self._prev_feasible),
            self._pref / 2.0,
        ])
        return np.array(obs, dtype=np.float32)

    def _hetero_penalty(self, db1, db2, db3):
        n_unique = len({db1, db2, db3})
        if self._pref == 1 and n_unique > 1:
            return 1.0
        if self._pref == 2 and n_unique > 2:
            return 0.5
        return 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_case()
        return self._encode_obs(), {}

    def _nearest_diameter(self, db_cont):
        """Snap continuous diameter to nearest available rebar size."""
        idx = np.argmin(np.abs(self.rebar_available - db_cont))
        return float(self.rebar_available[idx])

    # ------------------------------------------------------------------
    # _evaluate_design  (identical to your previous version)
    # ------------------------------------------------------------------
    def _evaluate_design(self, db1, db2, db3, nb2, nb3):
        c = self._case
        b, h, fcu = c["b"], c["h"], c["fcu"]

        info = dict(feasible=False, Eff=np.inf, As=0.0, rho=0.0, reward=0.0,
                    reasons=[], design=(db1, db2, db3, 4, nb2, nb3))

        ab1 = db1 ** 2 * np.pi / 4
        ab2 = db2 ** 2 * np.pi / 4
        ab3 = db3 ** 2 * np.pi / 4
        As = 4 * ab1 + 2 * nb2 * ab2 + 2 * nb3 * ab3
        rho = As / (b * h)
        info["As"] = As
        info["rho"] = rho

        viol = {}
        viol["rho_lo"] = max(0.0, self.pmin - rho)
        viol["rho_hi"] = max(0.0, rho - self.pmax)

        # ---- spacing (minimum only) ----
        nb_total = 4 + 2 * nb2 + 2 * nb3
        sepMin, _ = sepMinMaxColsHK13(max(db1, db2, db3), 20.0)
        try:
            dispRebar, barDiamList, sephor1, sepver1 = distrRebarSym3Cols(
                b, h, (self.Ccx, self.Ccy), nb_total, nb2, nb3,
                db1, db2, db3, self.dvs)
        except Exception as exc:
            info["reasons"].append(f"layout error: {exc!r}")
            viol.update(sep_lo_h=0.0, sep_lo_v=0.0, eff=0.0)
            info["violations"] = viol
            info["reward"] = -self.rw["penalty_coef"] * 10.0
            info["reward_components"] = dict(
                objective=0.0, penalty_total=info["reward"],
                eff=0.0, rho=0.0, spacing=0.0)
            return info

        info["sephor1"], info["sepver1"] = sephor1, sepver1

        def _safe_viol(val, lo):
            if not np.isfinite(val):
                return 0.0
            return max(0.0, lo - val)

        viol["sep_lo_h"] = _safe_viol(sephor1, sepMin)
        viol["sep_lo_v"] = _safe_viol(sepver1, sepMin)

        # ---- structural efficiency ----
        effs = []
        loadConditions = np.array([
            [1.0, load["Pu"], load["Mux"], load["Muy"]]
            for load in self._case["loads"]
        ])
        try:
            (tablaEff, iloadmax, critLoad, gamma, diagram, cmax
             ) = multiDiagAxisColRecSym3Diam(
                b, h, loadConditions, (db1, db2, db3), self.npdiag,
                self.fy, fcu, self.Es, 4, nb2, nb3, dispRebar)
            worst_Eff = float(tablaEff[iloadmax, 4])  # it already returns the critical one
        except Exception as exc:
            worst_Eff = np.inf
            info["reasons"].append(f"diagram error: {exc!r}")

        viol["eff"] = max(0.0, worst_Eff - 1.0)
        info["Eff"] = worst_Eff

        info["violations"] = viol
        info["reward_components"] = dict(
            objective=0.0, penalty_total=info["reward"],
            eff=0.0, rho=0.0, spacing=0.0)

        # Feasibility: min spacing, rho bounds, Eff <= 1
        # (maximum spacing is ignored)
        is_feasible = all(v == 0.0 for v in viol.values())
        info["feasible"] = is_feasible

        rw = self.rw

        if is_feasible:
            # Positive reward: larger when using less reinforcement
            obj = self.pmax - rho
            rw_weight = 100
            reward = rw_weight * obj
            info["reward_components"] = dict(
                objective=float(obj),
                penalty_total=0.0,
                eff=0.0,
                rho=0.0,
                spacing=0.0,
            )
        else:
            # Negative reward from constraint violations only
            p_eff = (viol["eff"] / rw["eff_denom"]) ** 2
            p_rho_lo = (viol["rho_lo"] / rw["rho_lo_denom"]) ** 2
            p_rho_hi = (viol["rho_hi"] / rw["rho_hi_denom"]) ** 2
            p_sep = sum((viol[k] / rw["sep_denom"]) ** 2
                        for k in ("sep_lo_h", "sep_lo_v"))
            penalty = p_eff + p_rho_lo + p_rho_hi + p_sep
            reward = -rw["penalty_coef"] * penalty
            info["reward_components"] = dict(
                objective=0.0,
                penalty_total=float(reward),
                eff=float(-rw["penalty_coef"] * p_eff),
                rho=float(-rw["penalty_coef"] * (p_rho_lo + p_rho_hi)),
                spacing=float(-rw["penalty_coef"] * p_sep),
            )
            info["reasons"] = [f"{k}={v:.4g}" for k, v in viol.items() if v > 0]

        info["reward"] = float(reward)
        info["reward"] = float(reward)
        hetero_pen = self._hetero_penalty(db1, db2, db3)
        reward = info["reward"] - hetero_pen
        info["reward"] = float(reward)
        if hetero_pen > 0:
            info["reasons"].append(f"hetero_violation={hetero_pen}")
        return info

    def _evaluate_design_cached(self, key, db1, db2, db3, nb2, nb3):
        if len(self._eval_cache) > 500_000:
            items = list(self._eval_cache.items())
            self._eval_cache = dict(items[len(items) // 4:])
        if key not in self._eval_cache:
            self._eval_cache[key] = self._evaluate_design(db1, db2, db3, nb2, nb3)
        return self._eval_cache[key]

    # ------------------------------------------------------------------
    def step(self, action):
        if self._done:
            raise RuntimeError("step() after episode end; call reset()")

        self._step_count += 1
        action = np.asarray(action, dtype=np.float32).ravel()

        # Snap continuous values to valid discrete design
        db1 = self._nearest_diameter(np.clip(action[0], 16., 50.))
        db2 = self._nearest_diameter(np.clip(action[1], 16., 50.))
        db3 = self._nearest_diameter(np.clip(action[2], 16., 50.))
        nb2 = int(np.clip(np.round(action[3]), 0, self._nbmaxX))
        nb3 = int(np.clip(np.round(action[4]), 0, self._nbmaxY))

        c = self._case
        loads_key = tuple(
            (round(ld["Pu"], 0), round(ld["Mux"], 0), round(ld["Muy"], 0))
            for ld in c["loads"]
        )
        key = (round(c["b"], 2), round(c["h"], 2), round(c["fcu"], 2),
               loads_key, db1, db2, db3, nb2, nb3)

        info = self._evaluate_design_cached(key, db1, db2, db3, nb2, nb3)
        info["trial"] = self._step_count

        terminated = (self._step_count >= self.max_trials)
        self._done = terminated

        # store outcome so the *next* observation can see it
        self._prev_reward = float(info["reward"])
        self._prev_feasible = float(info.get("feasible", False))

        return self._encode_obs(), float(info["reward"]), terminated, False, info

    def render(self):

        c = self._case
        print(f"[case] b={c['b']:.0f} h={c['h']:.0f} fcu={c['fcu']:.0f} "
              f"... n_loads={c['n_loads']} Pu0={c['Pu'][0]:.2e} ..."
              f"trial={self._step_count}/{self.max_trials}")

        return None

    def get_case(self):
        return dict(self._case)

    def get_nbmax(self):
        return int(self._nbmaxX), int(self._nbmaxY)