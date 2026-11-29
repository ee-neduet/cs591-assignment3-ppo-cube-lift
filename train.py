import os
os.environ["MUJOCO_GL"] = "egl"  # use EGL instead of GLFW/OpenGL
import argparse
import time
import json

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from tqdm import tqdm

from lift_env import make_env


# ---------------------------------------------------------------------- #
# Condition configurations
# ---------------------------------------------------------------------- #
# Each condition changes exactly one hyperparameter from the BASE config.
# All other parameters remain identical so we can isolate the effect.

CONDITIONS = {
    "base": {
        "learning_rate": 3e-4,
        "ent_coef": 0.001,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "lr_low": {
        "learning_rate": 1e-4,
        "ent_coef": 0.001,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "lr_high": {
        "learning_rate": 1e-3,
        "ent_coef": 0.001,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "ent_high": {
        "learning_rate": 3e-4,
        "ent_coef": 0.01,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "gamma_low": {
        "learning_rate": 3e-4,
        "ent_coef": 0.001,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.95,  # overrides SHARED_PARAMS gamma=0.99
    },
}

# shared hyperparameters (same across all conditions)
SHARED_PARAMS = {
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "max_grad_norm": 0.5,
    "policy_kwargs": dict(net_arch=dict(pi_feat=[128, 128], vf_feat=[128, 128])),
}


# ---------------------------------------------------------------------- #
# Logging callback
# ---------------------------------------------------------------------- #
class CompactCallback(BaseCallback):
    def __init__(self, total_timesteps, log_every=50):
        super().__init__()
        self.pbar = tqdm(total=total_timesteps, desc="Training")
        self.log_every = log_every

    def _on_step(self) -> bool:
        self.pbar.update(self.training_env.num_envs)
        return True

    def _on_training_end(self) -> None:
        self.pbar.close()

    def _on_event(self, event):
        # event is called after each policy update
        if event.get("n_updates", 0) % self.log_every == 0:
            self.pbar.set_postfix(
                ep_rew=f"{event.get('ep_rew_mean', 0):.1f}",
                kl=f"{event.get('approx_kl', 0):.4f}",
            )


# ---------------------------------------------------------------------- #
# Main training function
# ---------------------------------------------------------------------- #
def train(condition, seed, output_dir, total_timesteps=2_000_000, num_parallel_envs=16):
    """
    Train one PPO model for a given condition and seed.
    Saves the model, VecNormalize stats, and a metrics JSON to output_dir.
    """
    # load condition config
    cond_params = CONDITIONS[condition]
    if cond_params is None:
        print(f"ERROR: unknown condition '{condition}'. Available: {list(CONDITIONS.keys())}")
        return

    # build the full PPO kwargs
    ppo_kwargs = {**SHARED_PARAMS, **cond_params}

    # create output directory
    os.makedirs(os.path.join(output_dir, "info"), exist_ok=True)

    # save the run configuration so we can verify later
    run_config = {
        "condition": condition,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "num_parallel_envs": num_parallel_envs,
        "ppo_params": ppo_kwargs,
        "torch_version": torch.__version__,
        "device": "cuda",
    }
    with open(os.path.join(output_dir, "info", "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)

    print(f"Training: condition={condition}, seed={seed}")
    print(f"  PPO params: {ppo_kwargs}")
    print(f"  Total timesteps: {total_timesteps}")
    print(f"  Parallel envs: {num_parallel_envs}")
    print(f"  Output: {output_dir}")
    print()

    # create vectorized environment
    vectorized_envs = [make_env for _ in range(num_parallel_envs)]
    vec_env = SubprocVecEnv(vectorized_envs)
    vec_env = VecMonitor(vec_env)
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        gamma=0.99,
    )

    print("Vectorized environment observation space:", vec_env.observation_space)
    print("Vectorized environment action space:", vec_env.action_space)
    print("Number of environments:", vec_env.num_envs)
    print()

    # define the PPO model
    policy_ppo = PPO(
        policy="MlpPolicy",
        env=vec_env,
        device="cuda",
        tensorboard_log=os.path.join(output_dir, "tb_logs"),
        seed=seed,
        verbose=1,
        **ppo_kwargs,
    )

    print("Policy network architecture:", policy_ppo.policy)
    print()

    # create a separate evaluation environment (single env, vectorized)
    # must be wrapped the same way as the training env for EvalCallback to sync normalization stats
    eval_env = SubprocVecEnv([make_env])
    eval_env = VecMonitor(eval_env)
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        gamma=0.99,
    )

    # EvalCallback evaluates the policy every eval_freq steps per environment
    # eval_freq=625 means: every 625 steps per env * 16 envs = every 10,000 total timesteps
    # over 2,000,000 timesteps that gives 200 evaluation points
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(output_dir, "best_model"),
        log_path=os.path.join(output_dir, "info", "eval_progress"),
        callback_on_new_best=None,
        n_eval_episodes=1,
        eval_freq=625,
    )

    # train
    start_time = time.perf_counter()

    policy_ppo.learn(
        total_timesteps=total_timesteps,
        tb_log_name=f"{condition}_seed{seed}",
        callback=[eval_callback, CompactCallback(total_timesteps=total_timesteps, log_every=50)],
    )

    # close the evaluation environment
    eval_env.close()

    end_time = time.perf_counter()
    training_time = end_time - start_time
    steps_per_second = total_timesteps / training_time

    print(f"Training complete: {training_time:.2f} seconds, {steps_per_second:.2f} steps/sec")
    print()

    # save model and normalizer at the top level of the run folder
    # policy_ppo.save(".../model") creates ".../model.zip"
    policy_ppo.save(os.path.join(output_dir, "model"))
    vec_env.save(os.path.join(output_dir, "vecnormalize.pkl"))
    vec_env.close()

    # record metrics
    metrics = {
        "condition": condition,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "training_time_seconds": training_time,
        "steps_per_second": steps_per_second,
        "gpu": "NVIDIA RTX 4000 Ada Generation (20 GB VRAM)",
        "cuda_version": torch.version.cuda,
    }
    with open(os.path.join(output_dir, "info", "training_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved to: {os.path.join(output_dir, 'model.zip')}")
    print(f"Metrics saved to: {os.path.join(output_dir, 'info', 'training_metrics.json')}")


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO on LiftTuned environment")
    parser.add_argument("--condition", type=str, required=True,
                        help="Condition label: " + ", ".join(CONDITIONS.keys()))
    parser.add_argument("--seed", type=int, required=True,
                        help="Random seed for this run")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for this run")
    parser.add_argument("--timesteps", type=int, default=2_000_000,
                        help="Total training timesteps")
    parser.add_argument("--num-envs", type=int, default=16,
                        help="Number of parallel environments")
    args = parser.parse_args()

    train(
        condition=args.condition,
        seed=args.seed,
        output_dir=args.output,
        total_timesteps=args.timesteps,
        num_parallel_envs=args.num_envs,
    )
