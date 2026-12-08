#!/usr/bin/env python3
"""
Training curves for SAC rebar optimization agent.
Plots the 5-trial run (using the provided preference data).
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.signal import savgol_filter
import numpy as np
from matplotlib.colors import to_rgb, to_hex

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.titlesize": 18,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Data directory containing the CSVs (relative to the script / project root)
DATA_DIR = Path("Learning_Curves_Data")

# Metric display name → exact CSV filename
METRICS = {
    "Episode Reward Mean":        "rew_mean_sac3trial_preference.csv",
    "Objective Mean":             "objective_mean_sac3trial_preference.csv",
    "Total Penalty Mean":         "reward_penalty_total_sac3trial_preference.csv",
    "Efficiency Reward":          "reward_eff_sac3trial_preference.csv",
    "ρ (Rho) Reward":             "reward_rho_sac3trial_preference.csv",
    "Spacing Reward":             "reward_spacing_sac3trial_preference.csv",
}

# Color palette (colorblind-friendly)
COLORS = sns.color_palette("deep", n_colors=len(METRICS))

def lighten_color(color, amount=0.45):
    """Lighten a color by mixing with white."""
    c = np.array(to_rgb(color))
    return to_hex(c * (1 - amount) + amount)

def smooth_values(y, window=7, poly=2):
    """Savitzky-Golay smoothing. Falls back gracefully if too few points."""
    y = np.asarray(y)
    if len(y) < window:
        window = len(y) if len(y) % 2 == 1 else len(y) - 1
        if window < 3:
            return y
    if window % 2 == 0:
        window -= 1
    return savgol_filter(y, window_length=window, polyorder=min(poly, window - 1))

def rolling_std(y, window=7):
    """Simple rolling standard deviation for the shaded band."""
    s = pd.Series(y)
    std = s.rolling(window=window, center=True, min_periods=1).std().fillna(0).values
    return std * 1.2

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_metric(filename: str) -> pd.DataFrame:
    """Load a single CSV by filename from DATA_DIR."""
    path = DATA_DIR / filename
    df = pd.read_csv(path)
    assert {"Step", "Value"}.issubset(df.columns), f"Missing columns in {path}"
    return df.sort_values("Step").reset_index(drop=True)

# Load the 5-trial data
data_5trial = {name: load_metric(fname) for name, fname in METRICS.items()}

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_combined(data, save_path: str = "training_curves_sac_5trial.png"):
    n = len(data)
    ncols = 2
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 3.8 * nrows), constrained_layout=True)
    axes = axes.flatten()

    style = {"ls": "-", "lw": 2.6, "label": "5-trial"}

    for ax, (name, df), color in zip(axes, data.items(), COLORS):
        pastel = lighten_color(color, 0.40)
        fill_color = lighten_color(color, 0.60)

        y_smooth = smooth_values(df["Value"].values)
        y_std = rolling_std(df["Value"].values)

        # Shaded band
        ax.fill_between(df["Step"], y_smooth - y_std, y_smooth + y_std,
                        color=fill_color, alpha=0.30, zorder=0, linewidth=0)

        # Smoothed trend only (no markers)
        ax.plot(df["Step"], y_smooth,
                color=pastel, linewidth=style["lw"], linestyle=style["ls"],
                alpha=0.95, zorder=1, solid_capstyle="round",
                label=style["label"])

        ax.set_title(name, fontweight="semibold", pad=8)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Mean value")
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        ax.legend(frameon=False, loc="best", fontsize=9)

        # Annotate final value
        final = df["Value"].iloc[-1]
        ax.annotate(f"5t: {final:.3f}", xy=(0.02, 0.02), xycoords="axes fraction",
                    fontsize=8, color=color, alpha=0.85)

    # Hide unused subplots
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("SAC – Rebar Optimization\n5-trial",
                 fontsize=16, fontweight="bold", y=1.03)
    fig.savefig(save_path, bbox_inches="tight")
    print(f"Saved combined figure → {save_path}")
    return fig

def plot_individuals(data, out_dir: str = "individual_plots_sac_5trial"):
    Path(out_dir).mkdir(exist_ok=True)
    style = {"ls": "-", "lw": 2.8, "label": "5-trial"}

    for (name, df), color in zip(data.items(), COLORS):
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        pastel = lighten_color(color, 0.40)
        fill_color = lighten_color(color, 0.60)

        y_smooth = smooth_values(df["Value"].values)
        y_std = rolling_std(df["Value"].values)

        ax.fill_between(df["Step"], y_smooth - y_std, y_smooth + y_std,
                        color=fill_color, alpha=0.32, zorder=0, linewidth=0)

        ax.plot(df["Step"], y_smooth,
                color=pastel, linewidth=style["lw"], linestyle=style["ls"],
                alpha=0.95, zorder=1, solid_capstyle="round",
                label=style["label"])

        ax.set_title(name, fontweight="semibold", pad=10)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Mean value")
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        ax.legend(frameon=False, loc="best")

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        path = Path(out_dir) / f"{safe_name}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved → {path}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def print_summary(data):
    print("\n" + "="*50)
    print("FINAL VALUES (SAC – 5-trial)")
    print("="*50)
    print(f"{'Metric':<28} {'5-trial':>12}")
    print("-"*50)
    for name, df in data.items():
        v = df["Value"].iloc[-1]
        print(f"{name:<28} {v:>12.4f}")
    print("="*50 + "\n")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print_summary(data_5trial)
    plot_combined(data_5trial, "training_curves_sac_5trial.png")
    plot_individuals(data_5trial, "individual_plots_sac_5trial")
    print("Done.")
    # plt.show()

