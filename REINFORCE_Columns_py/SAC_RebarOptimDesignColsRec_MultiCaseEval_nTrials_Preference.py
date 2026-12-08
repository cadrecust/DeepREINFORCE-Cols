"""
train_sac_rebar.py
Train SAC on the continuous-action rebar environment,
then evaluate on the known optimum designs and produce regression plots.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from rebar_env_adaptive_sac_3trial_preference_multiLoadCase import AdaptiveRebarColumnEnvSAC

# ============================================================
# ENV configuration
# ============================================================
ENV_KWARGS = dict(
    rebar_available=(16., 20., 25., 32., 40., 50.),
    pmin=0.008, pmax=0.04,
    Ccx=50., Ccy=50., dvs=10.,
    fy=500., Es=200e3,
    npdiag=18,
    max_trials=5,
)

REWARD_WEIGHTS = dict(
    obj_scale=10.0, eff_denom=2.0,
    rho_lo_denom=0.008, rho_hi_denom=0.032,
    sep_denom=50.0, penalty_coef=3.0,
)

EXCEL_PATH = "Optimum_Rebar_Designs_HK_Nb_3Db.xlsx"
SHEET_NAME = "N_1000_3Diam"


def make_env():
    env = AdaptiveRebarColumnEnvSAC(**ENV_KWARGS, reward_weights=REWARD_WEIGHTS)
    return Monitor(env)

from stable_baselines3.common.callbacks import BaseCallback

class RewardComponentsCallback(BaseCallback):
    """Log per-constraint reward breakdown to TensorBoard."""
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.accum = {k: [] for k in
                      ["objective", "penalty_total", "eff", "rho", "spacing"]}

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if isinstance(info, dict) and "reward_components" in info:
                for k, v in info["reward_components"].items():
                    if k in self.accum:
                        self.accum[k].append(float(v))
        return True

    def _on_rollout_end(self):
        for k, vals in self.accum.items():
            if vals:
                self.logger.record(f"reward/{k}_mean", float(np.mean(vals)))
                self.accum[k] = []
from collections import deque

class RollingRewardCallback(BaseCallback):
    """Save a PNG of the episode-reward curve every `plot_every` episodes."""
    def __init__(self, plot_every=5000, window=200,
                 save_path="./sac_reward_plot_3trial.png", verbose=0):
        super().__init__(verbose)
        self.plot_every = plot_every
        self.window = deque(maxlen=window)
        self.all_rewards = []
        self.save_path = save_path
        self.ep = 0

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if isinstance(info, dict) and "episode" in info:
                self.ep += 1
                r = float(info["episode"]["r"])
                self.window.append(r)
                self.all_rewards.append(r)

                if self.ep % self.plot_every == 0:
                    self._plot()
        return True

    def _plot(self):
        r = np.array(self.all_rewards)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(r, alpha=0.25, label="per-episode")
        w = 200
        if len(r) > w:
            rolling = np.convolve(r, np.ones(w)/w, mode="valid")
            ax.plot(range(w - 1, len(r)), rolling, "r-",
                    label=f"{w}-ep rolling mean")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.set_title(f"Training reward after {self.ep} episodes (SAC)")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        fig.savefig(self.save_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        if self.verbose:
            print(f"[RollingRewardCallback] saved {self.save_path}")
def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def plot_regression(y_true, y_pred, xlabel, ylabel, title, save_path):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, s=12, edgecolors="none", label="cases")

    lim_lo = min(y_true.min(), y_pred.min()) * 0.95
    lim_hi = max(y_true.max(), y_pred.max()) * 1.05
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1.2, label="y = x")

    # linear fit through origin (no intercept)
    if len(y_true) > 1 and np.sum(y_true ** 2) > 0:
        slope = np.sum(y_true * y_pred) / np.sum(y_true ** 2)
        fit_x = np.linspace(lim_lo, lim_hi, 100)
        ax.plot(fit_x, slope * fit_x, "r-", lw=1.5,
                label=f"fit: y = {slope:.3f}x")

    r2 = r2_score(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\nR² = {r2:.4f}   MAE = {mae:.1f}")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}  (R²={r2:.4f}, MAE={mae:.1f})")
    return r2, mae


def main():
    train_env = make_env()
    eval_env = make_env()

    print(f"obs space: {train_env.observation_space}")
    print(f"act space: {train_env.action_space}")

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], qf=[256, 256])),
        tensorboard_log="./sac_rebar_tensorboard_preference_multi/",
        verbose=0,
    )

    os.makedirs("./sac_rebar_ckpt/", exist_ok=True)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./sac_rebar_ckpt/",
        log_path="./sac_rebar_ckpt/",
        eval_freq=5_000,
        n_eval_episodes=50,
        deterministic=True,
    )
    # then, when you create the model / learn:
    reward_callback = RewardComponentsCallback()
    plot_callback = RollingRewardCallback(
        plot_every=5000,
        window=200,
        save_path="./sac_reward_plot_3trial.png",
        verbose=1,
    )

    desired_episodes = 200_000
    episode_length = 5
    total_timesteps = desired_episodes * episode_length

    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, reward_callback, plot_callback],
    )
    model.save("sac_rebar_column_3trial_preference_multi")
    print("Training finished. Model saved as sac_rebar_column")

    # final plot with all episodes
    plot_callback._plot()
    print(f"Final reward plot saved ({plot_callback.ep} episodes)")

    # ============================================================
    # Final evaluation on known optimum cases + regression plots
    # ============================================================
    print(f"\n=== Evaluation on cases from {EXCEL_PATH} [{SHEET_NAME}] ===")
    df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME)
    n_cases = len(df)
    print(f"Found {n_cases} cases.\n")

    true_As, pred_As = [], []
    true_tb, pred_tb = [], []
    true_lr, pred_lr = [], []
    rewards = []
    n_feasible = 0

    base = train_env.unwrapped   # AdaptiveRebarColumnEnvSAC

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

        # inject the known case
        # Reset the wrapped environment (clears Monitor's internal flag)
        # then inject the specific case from the Excel file
        train_env.reset()
        base._case = case
        base._nbmaxX, base._nbmaxY = base._compute_nbmax(case["b"], case["h"])
        base._step_count = 0
        base._done = False
        base._prev_reward = 0.0
        base._prev_feasible = 0.0
        base._pref = 0  # or 1 or 2


        best_reward = -np.inf
        best_info = None

        # run up to max_trials (3) steps on the same case
        for trial in range(base.max_trials):
            obs = base._encode_obs()
            action, _ = model.predict(obs, deterministic=True)
            _, reward, terminated, _, info = train_env.step(action)

            if reward > best_reward:
                best_reward = reward
                best_info = info

            if terminated:
                break

        # use the best design among the trials
        info = best_info
        db1, db2, db3, nb1, nb2, nb3 = info["design"]
        ab1 = db1 ** 2 * np.pi / 4
        ab2 = db2 ** 2 * np.pi / 4
        ab3 = db3 ** 2 * np.pi / 4
        pred_As.append(info["As"])
        pred_tb.append(nb1 * ab1 * 0.5 + 2 * nb2 * ab2)
        pred_lr.append(nb1 * ab1 * 0.5 + 2 * nb3 * ab3)

        # true optimum
        nb1_t = float(row.iloc[9])
        nb2_t = float(row.iloc[10])
        nb3_t = float(row.iloc[11])
        db1_t = float(row.iloc[12])
        db2_t = float(row.iloc[13])
        db3_t = float(row.iloc[14])
        ab1_t = db1_t ** 2 * np.pi / 4
        ab2_t = db2_t ** 2 * np.pi / 4
        ab3_t = db3_t ** 2 * np.pi / 4
        true_As.append(float(row.iloc[17]))
        true_tb.append(nb1_t * ab1_t * 0.5 + 2 * nb2_t * ab2_t)
        true_lr.append(nb1_t * ab1_t * 0.5 + 2 * nb3_t * ab3_t)

        rewards.append(best_reward)
        n_feasible += int(info["feasible"])

        if (i + 1) % 200 == 0:
            print(f"  processed {i + 1}/{n_cases}  "
                  f"feasible so far: {n_feasible}  "
                  f"mean best-reward: {np.mean(rewards):+.4f}")

    print(f"\nFeasible: {n_feasible}/{n_cases}  "
          f"mean best-reward: {np.mean(rewards):+.4f}")

    # ----- regression plots -----
    plot_regression(
        true_As, pred_As,
        xlabel="Optimum As (mm²)",
        ylabel="Agent As (mm²)",
        title="Total reinforcement area (SAC)",
        save_path="./regression_As_sac.png",
    )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 6))

    def _subplot(ax, yt, yp, title):
        yt = np.asarray(yt)
        yp = np.asarray(yp)
        ax.scatter(yt, yp, alpha=0.5, s=10, edgecolors="none")
        lo = min(yt.min(), yp.min()) * 0.95
        hi = max(yt.max(), yp.max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="y = x")
        if len(yt) > 1 and np.sum(yt ** 2) > 0:
            slope = np.sum(yt * yp) / np.sum(yt ** 2)
            fx = np.linspace(lo, hi, 80)
            ax.plot(fx, slope * fx, "r-", lw=1.5,
                    label=f"fit: {slope:.3f}x")
        r2 = r2_score(yt, yp)
        mae = np.mean(np.abs(yt - yp))
        ax.set_title(f"{title}\nR²={r2:.4f}  MAE={mae:.1f}")
        ax.set_xlabel("Optimum (mm²)")
        ax.set_ylabel("Agent (mm²)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", adjustable="box")
        return r2, mae

    _subplot(ax_l, true_tb, pred_tb, "Top-Bottom reinforcement (SAC)")
    _subplot(ax_r, true_lr, pred_lr, "Left-Right reinforcement (SAC)")
    fig.tight_layout()
    fig.savefig("./regression_tb_lr_sac.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("Saved ./regression_tb_lr_sac.png")


if __name__ == "__main__":
    main()