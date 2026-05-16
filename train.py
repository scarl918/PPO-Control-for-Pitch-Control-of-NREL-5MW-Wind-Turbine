"""
Wind Turbine RL Training Script - CORRECTED VERSION v2.3
=========================================================


LAPTOP-SAFE CONFIGURATION:
- n_envs=2 with DummyVecEnv: no subprocess overhead, single process
- torch.set_num_threads(2): leaves cores free for the OS
- total_timesteps=2_000_000: ~20-40 hrs on average laptop CPU
  Interrupt anytime with Ctrl+C - progress is saved automatically.
"""

import os
import sys
import numpy as np
import random
import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from env import WindTurbineEnv


# CONFIGURATION
class Config:
    # Training
    total_timesteps = 2_000_000
    # subprocess spawn cost that dominates at low env counts and burns
    # extra CPU threads, slowing training on a laptop.
    n_envs = 2
    seed = 42

    # PPO Hyperparameters
    learning_rate = 1e-4
    n_steps = 1024
    batch_size = 256
    n_epochs = 10
    gamma = 0.995
    gae_lambda = 0.95
    clip_range = 0.2
    ent_coef = 0.003
    vf_coef = 0.5
    max_grad_norm = 0.5

    policy_kwargs = dict(net_arch=[256, 256], activation_fn=torch.nn.ReLU)

    checkpoint_freq = 100_000
    eval_freq = 100_000
    n_eval_episodes = 5

    log_dir = "logs"
    models_dir = "models"
    tensorboard_dir = "runs"


# CALLBACKS
class WindTurbineCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_powers = []
        self.episode_cps = []
        self.episode_violations = []

    def _on_step(self) -> bool:
        if "infos" in self.locals:
            for info in self.locals["infos"]:
                if "power" in info:
                    self.episode_powers.append(info["power"])
                if "cp" in info:
                    self.episode_cps.append(info["cp"])
                if "safety_violation" in info:
                    self.episode_violations.append(int(info["safety_violation"]))

                if "episode" in info:
                    if self.episode_powers:
                        self.logger.record(
                            "custom/avg_power_kw", np.mean(self.episode_powers)
                        )
                        self.episode_powers = []
                    if self.episode_violations:
                        self.logger.record(
                            "custom/violation_rate_pct",
                            np.mean(self.episode_violations) * 100,
                        )
                        self.episode_violations = []
                    if self.episode_cps:
                        self.logger.record("custom/avg_cp", np.mean(self.episode_cps))
                        self.episode_cps = []
        return True


class SaveVecNormalizeOnBest(BaseCallback):
    def __init__(self, save_path, verbose=1):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            save_file = os.path.join(self.save_path, "best_model_vecnormalize.pkl")
            vec_env.save(save_file)
            if self.verbose > 0:
                print(f"✓ Saved matching VecNormalize: {save_file}")
        return True


class CurriculumCallback(BaseCallback):
    """
    Switch curriculum phase at switch_step timesteps.
    """

    def __init__(self, switch_step=500_000, verbose=1):
        super().__init__(verbose)
        self.switch_step = switch_step
        self.switched = False

    def _on_step(self) -> bool:
        if not self.switched and self.num_timesteps >= self.switch_step:
            try:
                # env_method calls through VecNormalize -> DummyVecEnv -> raw envs
                self.training_env.env_method("__setattr__", "curriculum_phase", 1)
                self.switched = True
                if self.verbose > 0:
                    print(
                        f"\n✓ Curriculum Phase 1 at {self.num_timesteps:,} steps"
                        f" - switching to full wind range"
                    )
            except Exception as e:
                # Non-fatal: log and continue. Phase 0 will persist but training won't crash.
                if self.verbose > 0:
                    print(f"Curriculum switch warning (non-fatal): {e}")
        return True


# ENVIRONMENT CREATION
def make_env(rank, mode="train", seed=0):
    def _init():
        env = WindTurbineEnv(mode=mode)
        env = Monitor(env)
        env.action_space.seed(seed + rank)
        env.observation_space.seed(seed + rank)
        env.reset(seed=seed + rank)
        return env

    return _init


def make_vec_env_raw(n_envs, mode="train", seed=0):
    # SubprocVecEnv is only worth it for n_envs >= 8 on a server with many cores.
    return DummyVecEnv([make_env(i, mode, seed) for i in range(n_envs)])


def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value

    return func


# TRAINING
def train():
    print("\n" + "=" * 70)
    print(" WIND TURBINE RL TRAINING - CORRECTED v2.3")
    print("=" * 70 + "\n")

    np.random.seed(Config.seed)
    random.seed(Config.seed)
    torch.manual_seed(Config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(Config.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    torch.set_num_threads(2)
    print("PyTorch threads: 2 (appropriate for DummyVecEnv on laptop)")

    os.makedirs(Config.log_dir, exist_ok=True)
    os.makedirs(Config.models_dir, exist_ok=True)
    os.makedirs(Config.tensorboard_dir, exist_ok=True)

    start_time = datetime.datetime.now()
    print(f"Training started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    print("Configuration:")
    print(f"  Total timesteps  : {Config.total_timesteps:,}")
    print(f"  Parallel envs    : {Config.n_envs} (DummyVecEnv)")
    print(f"  Rollout length   : {Config.n_steps}")
    print(f"  Policy network   : {Config.policy_kwargs['net_arch']}")
    print(f"  Eval episodes    : {Config.n_eval_episodes}")
    print(f"  Curriculum switch: 500,000 steps\n")

    # Environments
    train_env_raw = make_vec_env_raw(
        n_envs=Config.n_envs, mode="train", seed=Config.seed
    )
    eval_env_raw = make_vec_env_raw(n_envs=1, mode="test", seed=Config.seed + 1000)

    train_env = VecNormalize(
        train_env_raw,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=Config.gamma,
    )

    eval_env = VecNormalize(
        eval_env_raw,
        training=False,
        norm_reward=False,
        clip_obs=10.0,
        gamma=Config.gamma,
    )

    print(f"✓ Created {Config.n_envs} training environments (DummyVecEnv)")
    print(f"✓ Created 1 evaluation environment (test set)\n")

    # Model
    best_model_path = os.path.join(Config.models_dir, "best_model.zip")
    best_vecnorm_path = os.path.join(Config.models_dir, "best_model_vecnormalize.pkl")

    if os.path.exists(best_model_path) and os.path.exists(best_vecnorm_path):
        print(f"Resuming from best model checkpoint...")

        train_env_raw2 = make_vec_env_raw(
            n_envs=Config.n_envs, mode="train", seed=Config.seed
        )
        train_env = VecNormalize.load(best_vecnorm_path, train_env_raw2)
        train_env.training = True
        train_env.norm_reward = True
        train_env.clip_obs = 10.0
        train_env.gamma = Config.gamma

        model = PPO.load(best_model_path, env=train_env, device="auto")
        model.learning_rate = linear_schedule(Config.learning_rate)
        model.ent_coef = Config.ent_coef
        model.clip_range = lambda _: Config.clip_range
        model.tensorboard_log = Config.tensorboard_dir
        print(f"✓ Resumed from {best_model_path}\n")
    else:
        print("No checkpoint found, training from scratch...")
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=linear_schedule(Config.learning_rate),
            n_steps=Config.n_steps,
            batch_size=Config.batch_size,
            n_epochs=Config.n_epochs,
            gamma=Config.gamma,
            gae_lambda=Config.gae_lambda,
            clip_range=Config.clip_range,
            ent_coef=Config.ent_coef,
            vf_coef=Config.vf_coef,
            max_grad_norm=Config.max_grad_norm,
            policy_kwargs=Config.policy_kwargs,
            verbose=1,
            tensorboard_log=Config.tensorboard_dir,
            device="auto",
        )

    print(f"✓ PPO model initialized on {model.device}")
    print(f"  Parameters: {sum(p.numel() for p in model.policy.parameters()):,}\n")

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=Config.checkpoint_freq // Config.n_envs,
        save_path=Config.models_dir,
        name_prefix="ppo_turbine",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    save_vec_callback = SaveVecNormalizeOnBest(Config.models_dir)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=Config.models_dir,
        log_path=Config.log_dir,
        eval_freq=Config.eval_freq // Config.n_envs,
        n_eval_episodes=Config.n_eval_episodes,
        deterministic=True,
        render=False,
        callback_on_new_best=save_vec_callback,
    )

    custom_callback = WindTurbineCallback(verbose=0)
    curriculum_callback = CurriculumCallback(switch_step=500_000, verbose=1)

    callback = CallbackList(
        [
            checkpoint_callback,
            eval_callback,
            custom_callback,
            # curriculum_callback,
        ]
    )

    print("=" * 70)
    print(" STARTING TRAINING")
    print("=" * 70 + "\n")
    print(f"Monitor: tensorboard --logdir {Config.tensorboard_dir}\n")
    print("Estimated time on laptop:")
    print("  8-core CPU  : ~25-40 hours")
    print("  12-core CPU : ~18-28 hours")
    print("  GPU (any)   : ~8-15 hours")
    print("  Safe to interrupt with Ctrl+C at any time.\n")

    try:
        model.learn(
            total_timesteps=Config.total_timesteps,
            callback=callback,
            log_interval=10,
        )

        print("\n" + "=" * 70)
        print(" TRAINING COMPLETE")
        print("=" * 70 + "\n")

        # Sanity check
        train_env.training = False
        train_env.norm_reward = False
        obs = train_env.reset()
        powers, violations, steps = [], 0, 0

        for _ in range(500):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = train_env.step(action)
            if "power" in info[0]:
                powers.append(info[0]["power"])
            if info[0].get("safety_violation", False):
                violations += 1
            steps += 1
            if done[0]:
                break

        print(f"Sanity check - {steps} steps:")
        print(f"  Avg power : {np.mean(powers) if powers else 0:.0f} kW")
        print(f"  Violations: {violations}\n")

        train_env.training = True
        train_env.norm_reward = True

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print(" TRAINING INTERRUPTED - saving checkpoint")
        print("=" * 70 + "\n")
        interrupt_path = os.path.join(Config.models_dir, "ppo_turbine_interrupt")
        model.save(interrupt_path)
        train_env.save(os.path.join(Config.models_dir, "vec_normalize_interrupt.pkl"))
        print(f"✓ Model: {interrupt_path}.zip")
        print("✓ VecNormalize: vec_normalize_interrupt.pkl\n")
        train_env.close()
        eval_env.close()
        return

    # Save final
    final_path = os.path.join(Config.models_dir, "ppo_turbine_final")
    model.save(final_path)
    train_env.save(os.path.join(Config.models_dir, "vec_normalize.pkl"))
    print(f"✓ Final model  : {final_path}.zip")
    print("✓ VecNormalize : vec_normalize.pkl\n")

    train_env.close()
    eval_env.close()

    duration = datetime.datetime.now() - start_time
    print(f"Duration: {duration}\n")
    print("Next steps:")
    print("  tensorboard --logdir runs")
    print("  python src/evaluate.py\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=Config.total_timesteps)
    parser.add_argument("--n_envs", type=int, default=Config.n_envs)
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args()
    Config.total_timesteps = args.timesteps
    Config.n_envs = args.n_envs
    Config.seed = args.seed
    train()
