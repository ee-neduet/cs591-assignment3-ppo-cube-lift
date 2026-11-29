import os
os.environ["MUJOCO_GL"] = "egl"  # use EGL instead of GLFW/OpenGL
import argparse
import time
import json

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from lift_env import make_env


# ---------------------------------------------------------------------- #
# Evaluation
# ---------------------------------------------------------------------- #
def evaluate(model_dir, num_episodes=20, seed=0):
    """
    Load a trained PPO model and evaluate it over num_episodes.
    Returns a dict with per-episode returns, steps, successes, and timing.
    """
    # load the model and normalizer
    policy_ppo = PPO.load(os.path.join(model_dir, "model"))
    eval_genv_for_norm = DummyVecEnv([make_env])
    vec_env = VecNormalize.load(os.path.join(model_dir, "vecnormalize.pkl"), eval_genv_for_norm)
    vec_env.training = False
    vec_env.norm_reward = False
    eval_genv_for_norm.close()

    print("Loaded model from:", model_dir)
    print(f"Evaluating over {num_episodes} episodes")
    print()

    # policy function: normalize obs, then predict
    def ppo_policy(in_state_obs):
        normalized_obs = vec_env.normalize_obs(in_state_obs)
        out_action, _ = policy_ppo.predict(normalized_obs, deterministic=True)
        return out_action

    # create a fresh evaluation environment (separate from training)
    eval_genv = make_env(seed=seed)

    episodes_returns = []
    steps_per_episode = []
    episode_successes = []

    start_time = time.perf_counter()

    for episode in range(num_episodes):
        state_obs, info = eval_genv.reset()
        truncated, terminated = False, False
        episode_return = 0.0
        steps_taken = 0
        ever_success = False

        while not (truncated or terminated):
            action = ppo_policy(state_obs)
            state_obs, reward, terminated, truncated, info = eval_genv.step(action)
            episode_return += reward
            steps_taken += 1
            if eval_genv._check_success():
                ever_success = True

        episodes_returns.append(episode_return)
        steps_per_episode.append(steps_taken)
        episode_successes.append(ever_success)

        print(f"  Episode {episode + 1}: Return = {episode_return:.2f}, Steps = {steps_taken}, Success = {ever_success}")

    end_time = time.perf_counter()
    evaluation_time = end_time - start_time

    eval_genv.close()

    # compute summary statistics
    mean_return = np.mean(episodes_returns)
    std_return = np.std(episodes_returns)
    median_return = np.median(episodes_returns)
    sem = std_return / np.sqrt(num_episodes)
    success_rate = np.mean(episode_successes)

    print()
    print(f"Mean Return: {mean_return:.2f} | Std: {std_return:.2f} | Median: {median_return:.2f} | SEM: {sem:.2f}")
    print(f"Success Rate: {success_rate:.2f} ({int(np.sum(episode_successes))}/{num_episodes})")
    print(f"Total Steps: {np.sum(steps_per_episode)} | Evaluation Time: {evaluation_time:.2f}s")

    return {
        "returns": episodes_returns,
        "steps_per_episode": steps_per_episode,
        "episode_successes": episode_successes,
        "mean_return": mean_return,
        "std_return": std_return,
        "median_return": median_return,
        "sem": sem,
        "success_rate": success_rate,
        "total_steps": int(np.sum(steps_per_episode)),
        "evaluation_time": evaluation_time,
    }


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained PPO model")
    parser.add_argument("--model-dir", type=str, required=True,
                        help="Path to the run directory (containing model/ and model/vecnormalize.pkl)")
    parser.add_argument("--episodes", type=int, default=20,
                        help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for the evaluation environment")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional: path to save results JSON")
    args = parser.parse_args()

    results = evaluate(
        model_dir=args.model_dir,
        num_episodes=args.episodes,
        seed=args.seed,
    )

    # save results if requested
    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        save_data = {
            "mean_return": results["mean_return"],
            "std_return": results["std_return"],
            "median_return": results["median_return"],
            "sem": results["sem"],
            "success_rate": results["success_rate"],
            "total_steps": results["total_steps"],
            "evaluation_time": results["evaluation_time"],
            "num_episodes": args.episodes,
            "per_episode_returns": results["returns"],
            "per_episode_steps": results["steps_per_episode"],
            "per_episode_successes": results["episode_successes"],
        }
        with open(args.output, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"Results saved to: {args.output}")
