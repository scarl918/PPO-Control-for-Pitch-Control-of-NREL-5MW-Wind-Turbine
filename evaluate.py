"""
Wind Turbine Evaluation Script - CORRECTED VERSION v2.1

"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from scipy import stats
from scipy.stats import t as t_dist

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from env import WindTurbineEnv

try:
    import seaborn as sns

    sns.set_style("whitegrid")
except ImportError:
    pass

plt.rcParams["figure.dpi"] = 100


# PATH UTILITIES
def get_paths():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    return {
        "logs": os.path.join(project_root, "logs"),
        "models": os.path.join(project_root, "models"),
        "images": os.path.join(project_root, "images"),
    }


# BASELINE CONTROLLERS
class PIDController:
    def __init__(self, kp=0.8, ki=0.05, kd=0.1, target=12.1, max_integral=50):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.target = target
        self.prev_error = 0
        self.integral = 0
        self.max_integral = max_integral

    def compute(self, measurement, dt=1.0):
        error = measurement - self.target
        if measurement < self.target:
            self.integral = 0
            self.prev_error = error
            return 0.0  # no pitch action in Region 2

        self.integral += error * dt
        self.integral = np.clip(self.integral, -self.max_integral, self.max_integral)
        derivative = (error - self.prev_error) / dt
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        return output

    def reset(self):
        self.prev_error = 0
        self.integral = 0


class ConstantPitchController:
    def compute(self, measurement, dt=1.0):
        return 0.0

    def reset(self):
        pass


# STATISTICS
def confidence_interval(data, confidence=0.95):
    n = len(data)
    if n < 2:
        return 0.0
    se = np.std(data, ddof=1) / np.sqrt(n)
    margin = t_dist.ppf((1 + confidence) / 2, df=n - 1) * se
    return margin


# MODEL LOADING
def load_trained_model(models_dir):
    model_path = os.path.join(models_dir, "best_model.zip")
    vec_normalize_path = os.path.join(models_dir, "best_model_vecnormalize.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(vec_normalize_path):
        raise FileNotFoundError(
            f"VecNormalize stats not found: {vec_normalize_path}\n"
            f"Retrain after adding SaveVecNormalizeOnBest callback."
        )

    print(f"✓ Model: {model_path}")
    print(f"✓ VecNormalize: {vec_normalize_path}")
    model = PPO.load(model_path)
    return model, vec_normalize_path


def create_ppo_env(vec_normalize_path, mode="test", seed=42):
    """
    PPO evaluation environment: raw env + VecNormalize loaded from training.
    norm_reward=False so we see real kW values in info dicts.
    """
    env = WindTurbineEnv(mode=mode)
    env = DummyVecEnv([lambda: env])
    env = VecNormalize.load(vec_normalize_path, env)
    env.training = False
    env.norm_reward = False
    return env


def create_baseline_env(mode="test", seed=42):
    """
    FIX: Baseline controllers get a plain DummyVecEnv with no VecNormalize.
    Applying PPO's normalization stats to PID/constant observations would
    distort them and make the comparison unfair. Baselines only use the
    real rotor_speed from the info dict anyway, not the obs vector.
    """
    env = WindTurbineEnv(mode=mode)
    env = DummyVecEnv([lambda: env])
    return env


# EVALUATION
def evaluate_controller(env, controller, model=None, steps=5000, seed=42):
    """
    Evaluate one controller for `steps` steps. Returns metrics dict.

    Args:
        env      : VecNormalize env (PPO) or plain DummyVecEnv (baselines)
        controller: PIDController, ConstantPitchController, or None (PPO)
        model    : PPO model or None
        steps    : number of simulation steps
        seed     : unused here, seeding done at env creation
    """
    obs = env.reset()

    powers, wind_speeds, rotor_speeds, pitch_angles, cps = [], [], [], [], []
    r2_powers, r3_powers = [], []
    violations = 0
    catastrophic_failures = 0
    current_rpm = 12.1

    if controller is not None and hasattr(controller, "reset"):
        controller.reset()

    for step in range(steps):
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            pitch_change = controller.compute(current_rpm)
            action = np.array([[np.clip(pitch_change, -1.0, 1.0)]])

        obs, reward, done, info = env.step(action)
        info_dict = info[0] if isinstance(info, (list, tuple)) else info

        power = info_dict.get("power", 0)
        wind = info_dict.get("wind_speed", 0)

        powers.append(power)
        wind_speeds.append(wind)
        rotor_speeds.append(info_dict.get("rotor_speed", 0))
        pitch_angles.append(info_dict.get("pitch_angle", 0))
        cps.append(info_dict.get("cp", 0))

        # Split metrics by control region
        if info_dict.get("control_region", 2) == 2:
            r2_powers.append(power)
        else:
            r3_powers.append(power)

        current_rpm = info_dict.get("rotor_speed", current_rpm)

        if info_dict.get("safety_violation", False):
            violations += 1
        if info_dict.get("power_overload", False):
            catastrophic_failures += 1

        if done[0]:
            obs = env.reset()
            current_rpm = 12.1
            if controller is not None and hasattr(controller, "reset"):
                controller.reset()

    total_energy_kwh = np.sum(powers) / 3600.0

    return {
        "avg_power": np.mean(powers),
        "std_power": np.std(powers),
        "total_energy": total_energy_kwh,
        "avg_cp": np.mean(cps),
        "avg_rotor_speed": np.mean(rotor_speeds),
        "violation_rate": (violations / steps) * 100,
        "catastrophic_failures": catastrophic_failures,
        "avg_pitch": np.mean(pitch_angles),
        "pitch_std": np.std(pitch_angles),
        "r2_avg_power": np.mean(r2_powers) if r2_powers else 0,
        "r3_avg_power": np.mean(r3_powers) if r3_powers else 0,
        "r2_steps": len(r2_powers),
        "r3_steps": len(r3_powers),
        "powers": powers,
        "wind_speeds": wind_speeds,
        "rotor_speeds": rotor_speeds,
        "pitch_angles": pitch_angles,
        "cps": cps,
    }


# BENCHMARK
def run_benchmark_comparison(n_runs=20):
    print("\n" + "=" * 70)
    print(" BENCHMARK COMPARISON: PPO vs Baselines")
    print("=" * 75 + "\n")

    paths = get_paths()
    model, vec_normalize_path = load_trained_model(paths["models"])

    controllers = {
        "PPO Agent": {
            "model": model,
            "controller": None,
            "color": "#2ecc71",
            "uses_vecnorm": True,
        },
        "PID (Tuned)": {
            "model": None,
            "controller": PIDController(kp=0.8, ki=0.05, kd=0.1, target=12.1),
            "color": "#3498db",
            "uses_vecnorm": False,
        },
        "Constant Pitch (0)": {
            "model": None,
            "controller": ConstantPitchController(),
            "color": "#e74c3c",
            "uses_vecnorm": False,
        },
    }

    results = {}

    for name, config in controllers.items():
        print(f"\nEvaluating {name}...")
        run_results = []

        for run in range(n_runs):
            if config["uses_vecnorm"]:
                env = create_ppo_env(vec_normalize_path, mode="test", seed=42 + run)
            else:
                env = create_baseline_env(mode="test", seed=42 + run)

            metrics = evaluate_controller(
                env,
                controller=config["controller"],
                model=config["model"],
                steps=5000,
                seed=42 + run,
            )
            run_results.append(metrics)
            env.close()

        power_values = [r["avg_power"] for r in run_results]

        results[name] = {
            "avg_power_mean": np.mean(power_values),
            "avg_power_std": np.std(power_values),
            "avg_power_ci": confidence_interval(power_values),
            "violation_rate_mean": np.mean([r["violation_rate"] for r in run_results]),
            "violation_rate_std": np.std([r["violation_rate"] for r in run_results]),
            "avg_cp_mean": np.mean([r["avg_cp"] for r in run_results]),
            "avg_cp_std": np.std([r["avg_cp"] for r in run_results]),
            "total_energy_mean": np.mean([r["total_energy"] for r in run_results]),
            "total_energy_std": np.std([r["total_energy"] for r in run_results]),
            "runs": run_results,
            "color": config["color"],
        }

        d = results[name]
        print(
            f"  Avg Power   : {d['avg_power_mean']:.0f} kW  (95% CI +/-{d['avg_power_ci']:.0f})"
        )
        print(
            f"  Violations  : {d['violation_rate_mean']:.2f} +/- {d['violation_rate_std']:.2f} %"
        )
        print(f"  Avg Cp      : {d['avg_cp_mean']:.3f}")
        print(
            f"  Energy      : {d['total_energy_mean']:.1f} +/- {d['total_energy_std']:.1f} kWh"
        )

    # ── Results table ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" BENCHMARK RESULTS TABLE")
    print("=" * 70 + "\n")
    print(
        f"{'Controller':<25} {'Power (kW)':<24} {'Violations (%)':<20} {'Avg Cp':<10}"
    )
    print("-" * 75)

    for name, data in results.items():
        print(
            f"{name:<25} "
            f"{data['avg_power_mean']:>6.0f} +/-{data['avg_power_ci']:<8.0f} "
            f"{data['violation_rate_mean']:>6.2f} +/-{data['violation_rate_std']:<7.2f} "
            f"{data['avg_cp_mean']:>6.3f}"
        )

    print("=" * 75 + "\n")

    # ── Regional breakdown — now AFTER results is populated ────────
    print("Regional Performance Breakdown (first run per controller):")
    print(
        f"{'Controller':<25} {'R2 Power (kW)':<20} {'R3 Power (kW)':<20} {'R3 Steps %'}"
    )
    print("-" * 75)
    for name, data in results.items():
        r = data["runs"][0]
        total = r["r2_steps"] + r["r3_steps"]
        r3_pct = 100 * r["r3_steps"] / (total + 1e-6)
        print(
            f"{name:<25} "
            f"{r['r2_avg_power']:>10.0f}           "
            f"{r['r3_avg_power']:>10.0f}           "
            f"{r3_pct:.1f}%"
        )
    print("")

    # ── Statistical tests ──────────────────────────────────────────
    print("Statistical Significance Tests (Welch's t-test, PPO vs Baselines):")
    print("-" * 60)

    ppo_powers = [r["avg_power"] for r in results["PPO Agent"]["runs"]]

    for name in ["PID (Tuned)", "Constant Pitch (0)"]:
        baseline_powers = [r["avg_power"] for r in results[name]["runs"]]
        t_stat, p_value = stats.ttest_ind(ppo_powers, baseline_powers, equal_var=False)
        print(f"\nPPO vs {name}:")
        print(f"  t-statistic : {t_stat:.3f}")
        print(f"  p-value     : {p_value:.4f}")
        print(f"  Significant : {'YES (p<0.05)' if p_value < 0.05 else 'NO'}")

    print("")

    generate_comparison_plots(results, paths["images"])
    return results


# PLOTS
def generate_comparison_plots(results, images_dir):
    os.makedirs(images_dir, exist_ok=True)

    # Plot 1: Power box plot + violation bar
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    powers_data, labels, colors = [], [], []
    for name, data in results.items():
        powers_data.append([r["avg_power"] for r in data["runs"]])
        labels.append(name)
        colors.append(data["color"])

    bp = ax1.boxplot(powers_data, tick_labels=labels, patch_artist=True, widths=0.6)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax1.set_ylabel("Average Power Output (kW)", fontsize=12)
    ax1.set_title("Power Generation Comparison", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    violation_means = [d["violation_rate_mean"] for d in results.values()]
    violation_stds = [d["violation_rate_std"] for d in results.values()]
    x_pos = np.arange(len(labels))
    ax2.bar(
        x_pos, violation_means, yerr=violation_stds, color=colors, alpha=0.7, capsize=5
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Safety Violation Rate (%)", fontsize=12)
    ax2.set_title("Safety Performance Comparison", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "benchmark_comparison.png"), dpi=300)
    print(f"✓ Saved: benchmark_comparison.png")
    plt.close()

    # Plot 2: Time series (first run)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for name, data in results.items():
        run_data = data["runs"][0]
        time_s = np.arange(len(run_data["powers"]))

        axes[0].plot(
            time_s,
            run_data["powers"],
            label=name,
            color=data["color"],
            alpha=0.8,
            linewidth=1.5,
        )
        axes[1].plot(
            time_s,
            run_data["pitch_angles"],
            label=name,
            color=data["color"],
            alpha=0.8,
            linewidth=1.5,
        )
        axes[2].plot(
            time_s,
            run_data["rotor_speeds"],
            label=name,
            color=data["color"],
            alpha=0.8,
            linewidth=1.5,
        )

    axes[0].axhline(3600, color="red", linestyle="--", alpha=0.5, label="Rated power")
    axes[0].set_ylabel("Power (kW)", fontsize=11)
    axes[0].set_title("Control Performance Over Time", fontsize=13, fontweight="bold")
    axes[0].legend(loc="best", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Pitch Angle (deg)", fontsize=11)
    axes[1].legend(loc="best", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].axhline(14.0, color="red", linestyle="--", alpha=0.5, label="Safety limit")
    axes[2].set_ylabel("Rotor Speed (RPM)", fontsize=11)
    axes[2].set_xlabel("Time (seconds)", fontsize=11)
    axes[2].legend(loc="best", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, "time_series_comparison.png"), dpi=300)
    print(f"✓ Saved: time_series_comparison.png")
    plt.close()


# MAIN
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" WIND TURBINE EVALUATION - CORRECTED v2.1")
    print("=" * 70 + "\n")

    try:
        results = run_benchmark_comparison(n_runs=20)

        print("\n" + "=" * 70)
        print(" EVALUATION COMPLETE")
        print("=" * 70 + "\n")
        print("Outputs:")
        print("  benchmark_comparison.png")
        print("  time_series_comparison.png\n")
        print("Thesis metrics to report:")
        print("  Average power (kW) with 95% CI")
        print("  Safety violation rate (%)")
        print("  Power coefficient Cp")
        print("  Total energy (kWh)\n")

    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nTrain the model first:  python src/train.py\n")
