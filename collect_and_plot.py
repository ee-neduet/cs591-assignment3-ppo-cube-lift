import os
import json
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt

import pandas as pd

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# ---------------------------------------------------------------------- #
# Load all run results
# ---------------------------------------------------------------------- #
def load_all_runs(results_dir="results/raw_runs"):
    """
    Walk through results/raw_runs/ and collect metrics from each run folder.
    Each run folder should have info/training_metrics.json and info/eval_results.json.
    """
    all_runs = []

    for run_dir in sorted(glob.glob(os.path.join(results_dir, "*"))):
        # skip folders that don't match the expected naming pattern: {condition}_seed{number}
        folder_name = os.path.basename(run_dir)
        if not folder_name.endswith(tuple(f"_seed{s}" for s in range(100))):
            continue

        # load training metrics
        train_path = os.path.join(run_dir, "info", "training_metrics.json")
        eval_path = os.path.join(run_dir, "info", "eval_results.json")

        if not os.path.exists(train_path):
            continue

        with open(train_path) as f:
            train_metrics = json.load(f)

        run_data = {
            "run_dir": run_dir,
            "condition": train_metrics["condition"],
            "seed": train_metrics["seed"],
            "training_time_seconds": train_metrics["training_time_seconds"],
            "steps_per_second": train_metrics["steps_per_second"],
            "total_timesteps": train_metrics["total_timesteps"],
        }

        # load evaluation metrics if available
        if os.path.exists(eval_path):
            with open(eval_path) as f:
                eval_metrics = json.load(f)
            run_data["mean_return"] = eval_metrics["mean_return"]
            run_data["std_return"] = eval_metrics["std_return"]
            run_data["success_rate"] = eval_metrics["success_rate"]
            run_data["per_episode_returns"] = eval_metrics.get("per_episode_returns", [])
        else:
            run_data["mean_return"] = None
            run_data["std_return"] = None
            run_data["success_rate"] = None
            run_data["per_episode_returns"] = []

        # load the periodic evaluation progress (learning curve data from training)
        eval_progress_files = glob.glob(os.path.join(run_dir, "info", "eval_progress", "*.npz"))
        learning_curve = []
        learning_curve_timesteps = []
        if eval_progress_files:
            data = np.load(eval_progress_files[0], allow_pickle=True)
            learning_curve = data["results"].flatten().tolist()
            learning_curve_timesteps = data["timesteps"].tolist()
        run_data["learning_curve"] = learning_curve
        run_data["learning_curve_timesteps"] = learning_curve_timesteps

        # --- NEW: load TensorBoard training reward curve ---
        tb_files = glob.glob(os.path.join(run_dir, "tb_logs", "*", "events.out.tfevents.*"))
        run_data["tb_train_steps"] = []
        run_data["tb_train_returns"] = []
        run_data["tb_eval_steps"] = []
        run_data["tb_eval_returns"] = []
        if tb_files:
            try:
                ea = EventAccumulator(os.path.dirname(tb_files[0]))
                ea.Reload()
                # training reward curve
                train_events = ea.Scalars("rollout/ep_rew_mean")
                run_data["tb_train_steps"] = [e.step for e in train_events]
                run_data["tb_train_returns"] = [e.value for e in train_events]
                # evaluation reward curve
                eval_events = ea.Scalars("eval/mean_reward")
                run_data["tb_eval_steps"] = [e.step for e in eval_events]
                run_data["tb_eval_returns"] = [e.value for e in eval_events]
            except Exception as e:
                print(f"  WARNING: could not read TensorBoard for {run_dir}: {e}")

        all_runs.append(run_data)

    print(f"Loaded {len(all_runs)} runs from {results_dir}")
    for r in all_runs:
        print(f"  {r['condition']:10s} seed={r['seed']:2d} | "
              f"train_time={r['training_time_seconds']:.1f}s | "
              f"success={r['success_rate']}")

    return all_runs


# ---------------------------------------------------------------------- #
# Compute per-condition summary
# ---------------------------------------------------------------------- #
def compute_condition_summary(all_runs):
    """
    Group runs by condition and compute mean +/- std for each metric.
    """
    conditions = sorted(set(r["condition"] for r in all_runs))
    summary = []

    for cond in conditions:
        cond_runs = [r for r in all_runs if r["condition"] == cond]
        n = len(cond_runs)

        if any(r["mean_return"] is not None for r in cond_runs):
            returns = [r["mean_return"] for r in cond_runs if r["mean_return"] is not None]
            successes = [r["success_rate"] for r in cond_runs if r["success_rate"] is not None]
            train_times = [r["training_time_seconds"] for r in cond_runs]
        else:
            returns = []
            successes = []
            train_times = [r["training_time_seconds"] for r in cond_runs]

        summary.append({
            "condition": cond,
            "num_seeds": n,
            "mean_return": np.mean(returns) if returns else None,
            "std_return": np.std(returns) if returns else None,
            "mean_success_rate": np.mean(successes) if successes else None,
            "std_success_rate": np.std(successes) if successes else None,
            "mean_train_time": np.mean(train_times),
            "std_train_time": np.std(train_times),
        })

    return summary


# ---------------------------------------------------------------------- #
# Plot: learning curves per condition (seed-level + aggregate)
# ---------------------------------------------------------------------- #
def plot_learning_curves(all_runs, save_path="results/plots/learning_curves.png"):
    """
    Plot learning curve: evaluation return vs training timesteps.
    Faint lines = individual seeds, bold line = mean, shaded band = mean +/- 1 std.
    Uses the periodic evaluation data from EvalCallback during training.
    """
    conditions = sorted(set(r["condition"] for r in all_runs))
    colors = plt.cm.tab10(np.linspace(0, 1, len(conditions)))

    fig, ax = plt.subplots(figsize=(12, 7))

    for i, cond in enumerate(conditions):
        cond_runs = [r for r in all_runs if r["condition"] == cond]
        color = colors[i]

        valid_pairs = []
        for run in cond_runs:
            curve = run.get("learning_curve", [])
            timesteps = run.get("learning_curve_timesteps", [])
            if curve and timesteps:
                # faint individual seed line
                ax.plot(timesteps, curve, color=color, alpha=0.12, linewidth=0.8, label=None)
                valid_pairs.append((np.array(curve, dtype=float), np.array(timesteps, dtype=float)))

        # bold mean line + std band
        if valid_pairs:
            max_len = max(len(c) for c, _ in valid_pairs)
            padded = []
            for c, _ in valid_pairs:
                if len(c) < max_len:
                    c = np.concatenate([c, np.full(max_len - len(c), np.nan)])
                padded.append(c)
            stacked = np.vstack(padded)
            mean_curve = np.nanmean(stacked, axis=0)
            std_curve = np.nanstd(stacked, axis=0)

            ts = valid_pairs[0][1]
            if len(ts) < max_len:
                ts = np.concatenate([ts, np.full(max_len - len(ts), ts[-1])])

            # subtle std band
            ax.fill_between(ts, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.10, label=None)
            # bold mean line
            ax.plot(ts, mean_curve, color=color, linewidth=2.5, label=cond)

    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Evaluation Return")
    ax.set_title("Learning Curves: Evaluation Return vs Training Progress")
    ax.legend(loc="upper left", fontsize=9, ncol=3, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.text(0.5, 0.01,
             "Faint lines: individual seeds.  Bold line: arithmetic mean per condition.  "
             "Shaded band: mean +/- 1 std.  No smoothing.",
             ha="center", va="bottom", fontsize=8, style="italic")

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_auc(all_runs, save_path="results/plots/learning_auc.png"):
    """
    Bar chart of the area under the evaluation-return curve (AUC) per condition.
    Higher AUC = more total reward accumulated over training = better run.
    One bar per condition, with +/- 1 std error bars across seeds.
    """
    conditions = sorted(set(r["condition"] for r in all_runs))

    means = []
    stds = []
    for cond in conditions:
        cond_runs = [r for r in all_runs if r["condition"] == cond]
        aucs = []
        for run in cond_runs:
            curve = run.get("learning_curve", [])
            timesteps = run.get("learning_curve_timesteps", [])
            if curve and timesteps:
                c = np.array(curve, dtype=float)
                t = np.array(timesteps, dtype=float)
                aucs.append(np.sum((c[1:] + c[:-1]) * np.diff(t) / 2.0))
        if aucs:
            means.append(np.mean(aucs))
            stds.append(np.std(aucs))
        else:
            means.append(0)
            stds.append(0)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(conditions))
    width = 0.6
    bars = ax.bar(x, means, yerr=stds, capsize=5, width=width,
                  color="teal", alpha=0.8, edgecolor="k", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=0, fontsize=10)
    ax.set_ylabel("Area Under Curve (integrated eval return)")
    ax.set_title("Learning AUC per Condition (higher = better)")
    ax.grid(True, alpha=0.3, axis="y")

    for i, m in enumerate(means):
        ax.text(i, m + 5e6, f"{m/1e6:.1f}e6", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------- #
# Plot: bar chart of mean success rate with error bars
# ---------------------------------------------------------------------- #
def plot_success_rates(summary, save_path="results/plots/success_rates.png"):
    """
    Bar chart: mean success rate per condition.
    Individual seed values shown as dots on top of each bar.
    Y-axis capped at 1.0 (success rate is bounded [0, 1]).
    """
    conditions = [s["condition"] for s in summary]
    means = [s["mean_success_rate"] for s in summary]
    stds = [s["std_success_rate"] for s in summary]

    n = len(conditions)
    x = np.arange(n)

    colors = plt.cm.tab10(np.linspace(0, 1, n))

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # clipped error bars (can't exceed [0, 1])
    upper_err = [min(s, 1.0 - m) for m, s in zip(means, stds)]
    lower_err = stds

    bars = ax.bar(x, means, yerr=[lower_err, upper_err], capsize=5,
                  color=colors, alpha=0.85, edgecolor="k", linewidth=0.5, width=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("Success Rate")
    ax.set_title("Mean Success Rate per Condition (bar = mean, whiskers = +/-1 std)")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, alpha=0.3, axis="y")

    # value labels on top of bars
    for i, m in enumerate(means):
        ax.text(i, m + 0.03, f"{m:.2f}", ha="center", fontsize=10, fontweight="bold")

    # reference line at 1.0
    ax.axhline(y=1.0, color="grey", linestyle="--", alpha=0.5, linewidth=0.8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_returns(summary, save_path="results/plots/mean_returns.png"):
    """
    Bar chart: mean evaluation return per condition with +/- 1 std error bars.
    """
    conditions = [s["condition"] for s in summary]
    means = [s["mean_return"] for s in summary]
    stds = [s["std_return"] for s in summary]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(conditions))
    ax.bar(x, means, yerr=stds, capsize=5, color="coral", alpha=0.8, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("Mean Evaluation Return")
    ax.set_title("Mean Return per Condition")
    ax.grid(True, alpha=0.3, axis="y")

    for i, m in enumerate(means):
        if m is not None:
            ax.text(i, m + 1, f"{m:.1f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------- #
# Plot: training time per condition
# ---------------------------------------------------------------------- #
def plot_training_times(summary, save_path="results/plots/training_times.png"):
    """
    Bar chart: mean training wall-clock time per condition.
    """
    conditions = [s["condition"] for s in summary]
    means = [s["mean_train_time"] for s in summary]
    stds = [s["std_train_time"] for s in summary]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(conditions))
    ax.bar(x, means, yerr=stds, capsize=5, color="mediumpurple", alpha=0.8, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Wall-Clock Training Time per Condition (GPU)")
    ax.grid(True, alpha=0.3, axis="y")

    for i, m in enumerate(means):
        ax.text(i, m + 5, f"{m:.0f}s", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------- #
# NEW: Individual run reward curves (training + evaluation)
# ---------------------------------------------------------------------- #
def plot_individual_run_curves(all_runs, save_dir="results/plots/individual_runs"):
    """
    For each raw run, create a reward vs timesteps curve plot.
    Each plot shows TWO curves:
      - Training reward (from TensorBoard rollout/ep_rew_mean)
      - Evaluation reward (from TensorBoard eval/mean_reward)

    One PNG per run (25 total).
    """
    os.makedirs(save_dir, exist_ok=True)

    for run in all_runs:
        cond = run["condition"]
        seed = run["seed"]
        label = f"{cond}_seed{seed}"
        save_path = os.path.join(save_dir, f"reward_curve_{label}.png")

        # check if we have data
        has_train = len(run.get("tb_train_steps", [])) > 0
        has_eval = len(run.get("tb_eval_steps", [])) > 0

        if not has_train and not has_eval:
            print(f"  SKIP {label}: no TensorBoard data available")
            continue

        fig, ax = plt.subplots(figsize=(10, 6))

        # training curve (blue)
        if has_train:
            ax.plot(run["tb_train_steps"], run["tb_train_returns"],
                    color="steelblue", linewidth=1.2, alpha=0.8, label="Training (rollout mean)")

        # evaluation curve (red)
        if has_eval:
            ax.plot(run["tb_eval_steps"], run["tb_eval_returns"],
                    color="crimson", linewidth=1.5, alpha=0.9, label="Evaluation (periodic)")

        # styling
        ax.set_xlabel("Training Timesteps")
        ax.set_ylabel("Reward (episodic return)")
        ax.set_title(f"Reward Curves: {label}")
        ax.set_xlim(left=0)
        ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.3)

        # add summary info in the corner
        info_text = (
            f"Mean Return: {run.get('mean_return', 'N/A'):.1f}\n"
            f"Success Rate: {run.get('success_rate', 'N/A'):.2f}\n"
            f"Training Time: {run.get('training_time_seconds', 0):.0f}s"
        )
        ax.text(0.98, 0.95, info_text, transform=ax.transAxes,
                fontsize=8, verticalalignment="top", horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {save_path}")

    print(f"Individual run curves saved to: {save_dir}/")


# ---------------------------------------------------------------------- #
# NEW: Per-condition reward curves (5 seeds faint + mean bold)
# ---------------------------------------------------------------------- #
def plot_condition_curves(all_runs, save_dir="results/plots/condition_curves"):
    """
    For each condition (experiment), create a reward vs timesteps curve plot
    showing all 5 seeds as faint lines + 1 bold mean line + shaded std band.

    Two subplots per condition:
      (a) Training reward curve (from TensorBoard rollout/ep_rew_mean)
      (b) Evaluation reward curve (from TensorBoard eval/mean_reward)

    One PNG per condition (5 total).
    """
    os.makedirs(save_dir, exist_ok=True)

    conditions = sorted(set(r["condition"] for r in all_runs))
    colors = plt.cm.tab10(np.linspace(0, 1, len(conditions)))

    for cond_idx, cond in enumerate(conditions):
        cond_runs = [r for r in all_runs if r["condition"] == cond]
        color = colors[cond_idx]
        save_path = os.path.join(save_dir, f"reward_curve_{cond}.png")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

        # --- (a) Training curves ---
        train_pairs = []
        for run in cond_runs:
            steps = run.get("tb_train_steps", [])
            returns = run.get("tb_train_returns", [])
            if steps and returns:
                ax1.plot(steps, returns, color=color, alpha=0.15, linewidth=0.8, label=None)
                train_pairs.append((np.array(returns, dtype=float), np.array(steps, dtype=float)))

        if train_pairs:
            max_len = max(len(c) for c, _ in train_pairs)
            padded = []
            for c, _ in train_pairs:
                if len(c) < max_len:
                    c = np.concatenate([c, np.full(max_len - len(c), np.nan)])
                padded.append(c)
            stacked = np.vstack(padded)
            mean_curve = np.nanmean(stacked, axis=0)
            std_curve = np.nanstd(stacked, axis=0)
            ts = train_pairs[0][1]
            if len(ts) < max_len:
                ts = np.concatenate([ts, np.full(max_len - len(ts), ts[-1])])

            ax1.fill_between(ts, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.10, label=None)
            ax1.plot(ts, mean_curve, color=color, linewidth=2.5, label=f"mean ({cond})")

        ax1.set_ylabel("Training Reward")
        ax1.set_title(f"Reward Curves: {cond} (5 seeds)")
        ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)
        ax1.grid(True, alpha=0.3)

        # --- (b) Evaluation curves ---
        eval_pairs = []
        for run in cond_runs:
            steps = run.get("tb_eval_steps", [])
            returns = run.get("tb_eval_returns", [])
            if steps and returns:
                ax2.plot(steps, returns, color=color, alpha=0.15, linewidth=0.8, label=None)
                eval_pairs.append((np.array(returns, dtype=float), np.array(steps, dtype=float)))

        if eval_pairs:
            max_len = max(len(c) for c, _ in eval_pairs)
            padded = []
            for c, _ in eval_pairs:
                if len(c) < max_len:
                    c = np.concatenate([c, np.full(max_len - len(c), np.nan)])
                padded.append(c)
            stacked = np.vstack(padded)
            mean_curve = np.nanmean(stacked, axis=0)
            std_curve = np.nanstd(stacked, axis=0)
            ts = eval_pairs[0][1]
            if len(ts) < max_len:
                ts = np.concatenate([ts, np.full(max_len - len(ts), ts[-1])])

            ax2.fill_between(ts, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.10, label=None)
            ax2.plot(ts, mean_curve, color=color, linewidth=2.5, label=f"mean ({cond})")

        ax2.set_ylabel("Evaluation Reward")
        ax2.set_xlabel("Training Timesteps")
        ax2.legend(loc="upper left", fontsize=9, framealpha=0.9)
        ax2.grid(True, alpha=0.3)

        # caption
        fig.text(0.5, 0.01,
                 "Top: training reward (rollout mean).  Bottom: periodic evaluation reward.  "
                 "Faint lines: individual seeds.  Bold line: mean.  Shaded band: mean +/- 1 std.",
                 ha="center", va="bottom", fontsize=8, style="italic")

        plt.tight_layout(rect=[0, 0.04, 1, 1])
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {save_path}")

    print(f"Condition curves saved to: {save_dir}/")


# ---------------------------------------------------------------------- #
# Save CSV tables
# ---------------------------------------------------------------------- #
def save_csvs(all_runs, summary, results_dir="results"):
    """
    Save per-seed metrics and condition summary as CSV files.
    """
    # per-seed CSV
    rows = []
    for r in all_runs:
        rows.append({
            "condition": r["condition"],
            "seed": r["seed"],
            "mean_return": r["mean_return"],
            "std_return": r["std_return"],
            "success_rate": r["success_rate"],
            "training_time_seconds": r["training_time_seconds"],
            "steps_per_second": r["steps_per_second"],
        })
    df_per_seed = pd.DataFrame(rows)
    df_per_seed.to_csv(os.path.join(results_dir, "per_seed_metrics.csv"), index=False)
    print(f"Saved: {os.path.join(results_dir, 'per_seed_metrics.csv')}")

    # condition summary CSV
    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(os.path.join(results_dir, "condition_summary.csv"), index=False)
    print(f"Saved: {os.path.join(results_dir, 'condition_summary.csv')}")


# ---------------------------------------------------------------------- #
# Main
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    print("=" * 60)
    print("Collecting results and generating plots (NEW version)")
    print("=" * 60)
    print()

    all_runs = load_all_runs()

    if not all_runs:
        print("No runs found. Run training first.")
        exit(1)

    summary = compute_condition_summary(all_runs)

    print()
    print("Condition Summary:")
    print("-" * 60)
    for s in summary:
        print(f"  {s['condition']:10s} | n={s['num_seeds']} | "
              f"return={s['mean_return']:.2f}+/-{s['std_return']:.2f} | "
              f"success={s['mean_success_rate']:.2f}+/-{s['std_success_rate']:.2f} | "
              f"time={s['mean_train_time']:.0f}s")

    print()

    # ensure plots directory exists
    os.makedirs("results/plots", exist_ok=True)

    # --- Original plots ---
    print("Generating original plots...")
    plot_learning_curves(all_runs)
    plot_auc(all_runs)
    plot_success_rates(summary)
    plot_returns(summary)
    plot_training_times(summary)

    # --- NEW: Individual run curves ---
    print()
    print("Generating individual run reward curves (25 plots)...")
    plot_individual_run_curves(all_runs)

    # --- NEW: Per-condition curves ---
    print()
    print("Generating per-condition reward curves (5 plots)...")
    plot_condition_curves(all_runs)

    # save CSVs
    save_csvs(all_runs, summary)

    print()
    print("Done. Total plots generated:")
    print("  - 5 original plots (learning_curves, AUC, success_rates, mean_returns, training_times)")
    print("  - 25 individual run reward curves")
    print("  - 5 per-condition reward curves")
    print("  - 2 CSV tables")
    print("=" * 60)
