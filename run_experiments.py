import os
os.environ["MUJOCO_GL"] = "egl"  # use EGL instead of GLFW/OpenGL
import argparse
import subprocess
import csv

from train import CONDITIONS


# ---------------------------------------------------------------------- #
# Run matrix definition
# ---------------------------------------------------------------------- #
SEEDS = [11, 22, 33, 44, 55]  # required primary seeds (same as Project 2)
CONDITIONS_LIST = list(CONDITIONS.keys())  # base, lr_low, lr_high, ent_high, gamma_low
TOTAL_TIMESTEPS = 2_000_000
NUM_PARALLEL_ENVS = 16
EVAL_EPISODES = 20


# ---------------------------------------------------------------------- #
# Build the full run matrix
# ---------------------------------------------------------------------- #
def build_run_matrix():
    """
    Create one entry for every (condition, seed) pair.
    Total: 5 conditions x 5 seeds = 25 runs.
    """
    runs = []
    for cond in CONDITIONS_LIST:
        for seed in SEEDS:
            output_dir = f"results/raw_runs/{cond}_seed{seed}"
            runs.append({
                "condition": cond,
                "seed": seed,
                "output": output_dir,
            })
    return runs


# ---------------------------------------------------------------------- #
# Launch all runs sequentially
# ---------------------------------------------------------------------- #
def run_all(runs, dry_run=False):
    """
    Run each (condition, seed) pair in order.
    For each run:
        1. train.py --condition X --seed Y --output Z
        2. evaluate.py --model-dir Z --episodes 20 --output Z/info/eval_results.json
    """
    print(f"Run matrix: {len(runs)} total runs")
    print(f"  Conditions: {CONDITIONS_LIST}")
    print(f"  Seeds: {SEEDS}")
    print(f"  Timesteps: {TOTAL_TIMESTEPS}")
    print(f"  Parallel envs: {NUM_PARALLEL_ENVS}")
    print()

    for i, run in enumerate(runs):
        cond = run["condition"]
        seed = run["seed"]
        output = run["output"]

        print(f"[{i+1}/{len(runs)}] {cond} seed={seed}")
        print(f"  Output: {output}")

        if dry_run:
            print("  (dry run, skipping)")
            continue

        # --- train ---
        train_cmd = [
            "python", "train.py",
            "--condition", cond,
            "--seed", str(seed),
            "--output", output,
            "--timesteps", str(TOTAL_TIMESTEPS),
            "--num-envs", str(NUM_PARALLEL_ENVS),
        ]
        print(f"  Training: {' '.join(train_cmd)}")
        result = subprocess.run(train_cmd)
        if result.returncode != 0:
            print(f"  WARNING: training failed for {cond} seed={seed}")
            continue

        # --- evaluate ---
        eval_cmd = [
            "python", "evaluate.py",
            "--model-dir", output,
            "--episodes", str(EVAL_EPISODES),
            "--seed", str(seed),
            "--output", f"{output}/info/eval_results.json",
        ]
        print(f"  Evaluating: {' '.join(eval_cmd)}")
        result = subprocess.run(eval_cmd)
        if result.returncode != 0:
            print(f"  WARNING: evaluation failed for {cond} seed={seed}")

        print()

    print("All runs complete.")


# ---------------------------------------------------------------------- #
# Write run-manifest.csv
# ---------------------------------------------------------------------- #
def write_manifest(runs, path="run-manifest.csv"):
    """
    One row per run: condition, seed, timesteps, status, output path.
    """
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "seed", "total_timesteps", "status", "output_path"])
        writer.writeheader()
        for run in runs:
            writer.writerow({
                "condition": run["condition"],
                "seed": run["seed"],
                "total_timesteps": TOTAL_TIMESTEPS,
                "status": "pending",
                "output_path": run["output"],
            })
    print(f"Manifest written: {path} ({len(runs)} rows)")


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full experiment matrix")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--skip-manifest", action="store_true",
                        help="Do not write run-manifest.csv")
    args = parser.parse_args()

    runs = build_run_matrix()

    if not args.skip_manifest:
        write_manifest(runs)

    print()
    run_all(runs, dry_run=args.dry_run)
