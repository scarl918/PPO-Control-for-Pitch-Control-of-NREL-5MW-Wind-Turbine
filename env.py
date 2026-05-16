"""
Wind Turbine Environment - VERSION 5.3
=======================================
"""

import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import numpy as np
import os
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator


class WindTurbineEnv(gym.Env):

    def __init__(self, mode="train", data_path=None):
        super(WindTurbineEnv, self).__init__()

        # PHYSICAL CONSTANTS (NREL 5MW Turbine)
        self.AIR_DENSITY = 1.225  # kg/m3
        self.ROTOR_RADIUS = 63.0  # m
        self.SWEPT_AREA = np.pi * self.ROTOR_RADIUS**2
        self.MOMENT_INERTIA = 35e6  # kg*m2
        self.GEARBOX_RATIO = 97.0
        self.GENERATOR_EFFICIENCY = 0.944

        self.curriculum_phase = 0

        self.DT = 1.0  # seconds per sim step
        self.SCADA_DT = 600.0  # seconds per SCADA sample

        # Operating limits
        self.rated_power = 3600.0  # kW
        self.rated_wind_speed = 13.0  # m/s
        self.cut_in_speed = 3.5  # m/s
        self.cut_out_speed = 25.0  # m/s
        self.min_pitch = 0.0  # degrees
        self.max_pitch = 90.0  # degrees
        self.max_rotor_speed = 14.0  # RPM
        self.rated_rotor_speed = 12.1  # RPM
        self.min_rotor_speed = 6.9  # RPM — start of MPPT region
        # FIX 2: tighter catastrophic trip (was 18.0 — too wide a gap)
        self.trip_rotor_speed = 16.0  # RPM — hard shutdown threshold

        self.LAMBDA_OPT = 7.5
        self.CP_MAX = 0.482
        self.PITCH_RATE_LIMIT = 8.0  # degrees/second

        # GENERATOR TORQUE COEFFICIENTS
        self.K_ROTOR = (
            0.5
            * self.AIR_DENSITY
            * self.SWEPT_AREA
            * self.ROTOR_RADIUS**3
            * (self.CP_MAX / self.LAMBDA_OPT**3)
        )
        self.K_GEN = self.K_ROTOR / (self.GEARBOX_RATIO**3)

        omega_rotor_rated = self.rated_rotor_speed * 2 * np.pi / 60.0
        omega_gen_rated = omega_rotor_rated * self.GEARBOX_RATIO
        self.RATED_GEN_TORQUE = (self.rated_power * 1000.0) / omega_gen_rated

        print(f"  K_rotor          = {self.K_ROTOR:.1f} N*m*s2")
        print(f"  K_gen            = {self.K_GEN:.3f} N*m*s2")
        print(f"  Rated gen torque = {self.RATED_GEN_TORQUE:.1f} N*m")

        # LOAD DATA
        self.mode = mode

        if data_path is None:
            possible_paths = [
                "data/sim_weather_clean.csv",
                "../data/sim_weather_clean.csv",
                Path(__file__).parent.parent / "data" / "sim_weather_clean.csv",
            ]
            data_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    data_path = path
                    break

        if data_path and os.path.exists(data_path):
            self.data = pd.read_csv(data_path)
            if "wind_speed" not in self.data.columns:
                raise ValueError("Missing 'wind_speed' column in data file.")
            self.data = self.data[
                (self.data["wind_speed"] >= 0) & (self.data["wind_speed"] <= 50)
            ].reset_index(drop=True)

            split_idx = int(0.8 * len(self.data))
            if mode == "train":
                self.data = self.data[:split_idx].reset_index(drop=True)
                print(f"  Training split   : {len(self.data)} samples")
            elif mode == "test":
                self.data = self.data[split_idx:].reset_index(drop=True)
                print(f"  Test split       : {len(self.data)} samples")

            self.max_idx = len(self.data) - 1
        else:
            print("  WARNING: Using synthetic wind data (data file not found)")
            self.data = pd.DataFrame({"wind_speed": np.random.uniform(5, 15, 1000)})
            self.max_idx = len(self.data) - 1

        self.sub_step = 0.0

        # GYM SPACES
        # Obs: [norm_wind, norm_rotor_speed, norm_pitch, norm_tsr]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.zeros(4, dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
            dtype=np.float32,
        )

        self._build_cp_table()
        print("  Environment ready.\n")

    def _build_cp_table(self):
        self.lambda_values = np.linspace(0.5, 20, 60)
        self.beta_values = np.linspace(0, 90, 37)
        self.cp_table = np.zeros((len(self.lambda_values), len(self.beta_values)))

        for i, lam in enumerate(self.lambda_values):
            for j, beta in enumerate(self.beta_values):
                if beta > 60:
                    cp = 0.01 * np.exp(-(beta - 60) / 10.0)
                else:
                    lambda_error = (lam - self.LAMBDA_OPT) / self.LAMBDA_OPT
                    beta_penalty = (beta / 60.0) ** 1.5
                    cp = (
                        self.CP_MAX
                        * np.exp(-2.5 * lambda_error**2)
                        * (1 - beta_penalty)
                    )
                self.cp_table[i, j] = np.clip(cp, 0.0, 0.59)

        self._cp_interp = RegularGridInterpolator(
            (self.lambda_values, self.beta_values),
            self.cp_table,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )

    def _get_cp(self, tip_speed_ratio, pitch_angle):
        tsr = np.clip(tip_speed_ratio, self.lambda_values[0], self.lambda_values[-1])
        beta = np.clip(pitch_angle, self.beta_values[0], self.beta_values[-1])
        return float(self._cp_interp([tsr, beta]))

    def _get_wind_interpolated(self):
        idx_low = int(self.current_idx)
        idx_high = min(idx_low + 1, self.max_idx)
        fraction = self.sub_step / self.SCADA_DT
        wind_low = self.data.iloc[idx_low]["wind_speed"]
        wind_high = self.data.iloc[idx_high]["wind_speed"]
        return wind_low + fraction * (wind_high - wind_low)

    def _get_equilibrium_rotor_speed(self, wind_speed):
        """Find the rotor RPM where aero torque equals generator torque."""
        if wind_speed < self.cut_in_speed:
            return self.min_rotor_speed

        for rpm in np.linspace(1.0, self.rated_rotor_speed, 500):
            omega = rpm * 2 * np.pi / 60.0
            tsr = (omega * self.ROTOR_RADIUS) / (wind_speed + 1e-6)
            cp = self._get_cp(tsr, 0.0)
            p_aero = 0.5 * self.AIR_DENSITY * self.SWEPT_AREA * wind_speed**3 * cp
            t_aero = p_aero / (omega + 1e-6)
            omega_gen = omega * self.GEARBOX_RATIO
            t_gen_rotor = self.K_GEN * omega_gen**2 * self.GEARBOX_RATIO
            if t_gen_rotor >= t_aero:
                # Found crossover — equilibrium is here
                return max(rpm * 0.85, 2.0)  # start slightly below equilibrium

        return self.rated_rotor_speed * 0.95

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._overspeed_steps = 0
        self.sub_step = 0.0
        self.episode_step = 0

        # Stratified sampling for both train and test modes
        # Test mode uses same distribution
        if np.random.random() < 0.60:
            high_wind_indices = self.data.index[
                self.data["wind_speed"] >= 12.0
            ].tolist()
            if high_wind_indices:
                valid = [i for i in high_wind_indices if i < self.max_idx - 200]
                self.current_idx = (
                    int(np.random.choice(valid))
                    if valid
                    else self._sample_valid_start()
                )
            else:
                self.current_idx = self._sample_valid_start()
        else:
            self.current_idx = self._sample_valid_start()

        wind_now = self._get_wind_interpolated()

        if wind_now > self.rated_wind_speed:
            # In Region 3, always start just below rated rotor speed
            # The equilibrium at high wind is above rated... dangerous for reset
            self.rotor_speed = self.rated_rotor_speed * 0.88  # ~10.6 RPM
            self.rotor_omega = self.rotor_speed * 2 * np.pi / 60.0
        else:
            equil_speed = self._get_equilibrium_rotor_speed(wind_now)
            self.rotor_speed = max(2.0, equil_speed)
            self.rotor_omega = self.rotor_speed * 2 * np.pi / 60.0

        if wind_now > self.rated_wind_speed:
            best_pitch = 35.0  # higher fallback for very high winds
            for pitch_test in np.linspace(20.0, 88.0, 50):  # wider search range
                tsr = (self.rotor_omega * self.ROTOR_RADIUS) / (wind_now + 1e-6)
                cp_test = self._get_cp(tsr, pitch_test)
                p_aero = (
                    0.5 * self.AIR_DENSITY * self.SWEPT_AREA * wind_now**3 * cp_test
                )
                t_aero = p_aero / (self.rotor_omega + 1e-6)
                t_gen_rotor = self.RATED_GEN_TORQUE * self.GEARBOX_RATIO
                net = t_aero - t_gen_rotor
                if net <= 0:
                    best_pitch = pitch_test
                    break
            # 5 degree safety margin above balance point
            # rotor decelerates slightly, giving agent time to respond
            self.current_pitch = min(best_pitch + 5.0, 88.0)
        else:
            self.current_pitch = 0.0

        return self._get_obs(), {}

    def _sample_valid_start(self):
        """Sample a start index where wind is above cut-in speed."""
        valid_indices = self.data.index[
            (self.data["wind_speed"] >= self.cut_in_speed)
            & (self.data.index < self.max_idx - 200)
        ].tolist()

        if valid_indices:
            return int(np.random.choice(valid_indices))
        else:
            return np.random.randint(0, max(1, self.max_idx - 200))

    def _get_obs(self):
        wind_speed = self._get_wind_interpolated()
        if wind_speed > 0.1:
            tip_speed_ratio = (self.rotor_omega * self.ROTOR_RADIUS) / wind_speed
        else:
            tip_speed_ratio = 0.0

        return np.array(
            [
                np.clip(wind_speed / 30.0, 0.0, 1.0),
                np.clip(self.rotor_speed / 20.0, 0.0, 1.0),
                self.current_pitch / 90.0,
                np.clip(tip_speed_ratio / 20.0, 0.0, 1.0),
            ],
            dtype=np.float32,
        )

    def step(self, action):
        wind_speed = self._get_wind_interpolated()

        # 1. PITCH ACTUATOR (rate-limited)
        desired_change = float(np.clip(action[0], -1.0, 1.0)) * 0.5
        max_change = self.PITCH_RATE_LIMIT * self.DT
        limited_change = np.clip(desired_change, -max_change, max_change)
        self.current_pitch = float(
            np.clip(self.current_pitch + limited_change, self.min_pitch, self.max_pitch)
        )

        # if (
        #     self.rotor_speed < self.rated_rotor_speed
        # ):  # entire Region 2 = below 12.1 RPM
        #     # In Region 2, high pitch kills Cp and stalls the rotor
        #     # Allow up to 30° for some flexibility but prevent destructive angles
        #     max_r2_pitch = 15.0 + 15.0 * (
        #         (self.rotor_speed - self.min_rotor_speed)
        #         / (self.rated_rotor_speed - self.min_rotor_speed)
        #     )
        #     # Scales from 15° at min_speed to 30° at rated_speed
        #     self.current_pitch = float(np.clip(self.current_pitch, 0.0, max_r2_pitch))

        wind_speed_now = wind_speed  # already computed above in step()
        in_deep_r2 = (self.rotor_speed < 9.0) and (
            wind_speed_now < self.rated_wind_speed
        )
        if in_deep_r2:
            max_r2_pitch = 15.0 + 15.0 * (
                (self.rotor_speed - self.min_rotor_speed)
                / (self.rated_rotor_speed - self.min_rotor_speed)
            )
            self.current_pitch = float(np.clip(self.current_pitch, 0.0, max_r2_pitch))

        # 2. AERODYNAMICS
        if wind_speed < self.cut_in_speed or wind_speed > self.cut_out_speed:
            power_aero = 0.0
            cp = 0.0
            tip_speed_ratio = 0.0
        else:
            tip_speed_ratio = (self.rotor_omega * self.ROTOR_RADIUS) / (
                wind_speed + 1e-6
            )
            cp = self._get_cp(tip_speed_ratio, self.current_pitch)
            power_aero = 0.5 * self.AIR_DENSITY * self.SWEPT_AREA * wind_speed**3 * cp

        # 3. GENERATOR TORQUE (smooth transition)
        omega_gen = self.rotor_omega * self.GEARBOX_RATIO

        transition_low = self.rated_rotor_speed * 0.97  # ~11.74 RPM
        transition_high = self.rated_rotor_speed * 1.03  # ~12.46 RPM

        t_mppt = self.K_GEN * omega_gen**2
        t_rated = self.RATED_GEN_TORQUE

        if self.rotor_speed <= transition_low:
            torque_gen_generator = t_mppt
        elif self.rotor_speed >= transition_high:
            torque_gen_generator = t_rated
        else:
            alpha = (self.rotor_speed - transition_low) / (
                transition_high - transition_low
            )
            torque_gen_generator = (1 - alpha) * t_mppt + alpha * t_rated

        torque_gen_rotor = torque_gen_generator * self.GEARBOX_RATIO

        # 4. ROTOR DYNAMICS
        torque_aero = power_aero / (self.rotor_omega + 1e-6)
        net_torque = torque_aero - torque_gen_rotor

        # Low-speed damping to prevent reverse spin
        if self.rotor_omega < 0.3:
            net_torque -= 1000.0 * self.rotor_omega

        alpha = net_torque / self.MOMENT_INERTIA
        self.rotor_omega = max(0.0, self.rotor_omega + alpha * self.DT)
        self.rotor_speed = self.rotor_omega * 60.0 / (2 * np.pi)

        # Single rotor floor — prevents permanent stall states
        if self.rotor_speed < 2.0:
            self.rotor_speed = 2.0
            self.rotor_omega = self.rotor_speed * 2 * np.pi / 60.0

        # Raw electrical power (before protection)
        power_gen = (
            torque_gen_generator * omega_gen * self.GENERATOR_EFFICIENCY
        ) / 1000.0  # kW

        # Inverter protection
        power_overload = power_gen > self.rated_power * 1.1
        power_output = 0.0 if power_overload else power_gen

        rotor_overspeed = self.rotor_speed > self.trip_rotor_speed

        # 5. REWARD
        reward = 0.0

        if self.rotor_speed < self.rated_rotor_speed:
            # Region 2: maximise Cp
            reward += 5.0 * (cp / self.CP_MAX)

            if tip_speed_ratio > 0 and self.episode_step > 100:
                lambda_error = abs(tip_speed_ratio - self.LAMBDA_OPT)
                reward -= 0.1 * lambda_error

            # Spinup shaping: reward rotor speed progress toward rated
            # Scales from 0 at min_rotor_speed to 1.0 at rated_rotor_speed
            spinup_progress = (self.rotor_speed - self.min_rotor_speed) / (
                self.rated_rotor_speed - self.min_rotor_speed
            )
            reward += 1.5 * np.clip(spinup_progress, 0.0, 1.0)

            # Pitch activity penalty only in Region 2
            reward -= 0.02 * abs(limited_change)

        else:
            # Region 3: regulate to rated power
            power_error = abs(power_gen - self.rated_power) / self.rated_power
            reward += 5.0 * (1.0 - power_error)

            if self.current_pitch < 10.0:
                reward -= 2.0 * (1.0 - self.current_pitch / 10.0)

        # Transition bonus
        speed_error = (
            abs(self.rotor_speed - self.rated_rotor_speed) / self.rated_rotor_speed
        )
        reward += 0.5 * np.exp(-3.0 * speed_error)

        # Progressive overspeed penalty
        if self.rotor_speed > self.max_rotor_speed:
            overspeed_margin = self.rotor_speed - self.max_rotor_speed
            reward -= 20.0 * overspeed_margin**2

        # 6. TERMINATION
        self.sub_step += self.DT
        if self.sub_step >= self.SCADA_DT:
            self.current_idx += 1
            self.sub_step = 0.0

        self.episode_step += 1
        time_limit_reached = self.episode_step >= 2000

        # Track consecutive overspeed steps
        if self.rotor_speed > self.trip_rotor_speed:
            self._overspeed_steps += 1
        else:
            self._overspeed_steps = 0

        # 10-step grace window — enough for pitch actuator to physically respond
        min_grace = 20 if self.episode_step < 50 else 10
        overspeed_timeout = self._overspeed_steps >= min_grace

        if rotor_overspeed and overspeed_timeout:
            reward -= 300.0
        if power_overload:
            reward -= 100.0

        catastrophic = (rotor_overspeed and overspeed_timeout) or power_overload

        terminated = (
            self.current_idx >= self.max_idx or catastrophic or time_limit_reached
        )

        # 7. INFO
        control_region = 2 if self.rotor_speed < self.rated_rotor_speed else 3

        info = {
            "power": power_output,
            "power_gen_actual": power_gen,
            "wind_speed": wind_speed,
            "rotor_speed": self.rotor_speed,
            "pitch_angle": self.current_pitch,
            "cp": cp,
            "tip_speed_ratio": tip_speed_ratio,
            "torque_aero_kNm": torque_aero / 1000.0,
            "torque_gen_kNm": torque_gen_rotor / 1000.0,
            "lambda_error": (
                abs(tip_speed_ratio - self.LAMBDA_OPT) if tip_speed_ratio > 0 else 0
            ),
            "safety_violation": self.rotor_speed > self.max_rotor_speed,
            "control_region": control_region,
            "power_overload": power_overload,
            "time_limit_reached": time_limit_reached,
        }

        return self._get_obs(), reward, terminated, False, info
