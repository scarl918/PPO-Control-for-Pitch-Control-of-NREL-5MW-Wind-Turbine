"""
Wind Turbine AI Controller — Streamlit Dashboard
=================================================
Compatible with env.py v5.3+ (4-dim obs, VecNormalize, smooth torque transition)

Observation space: [wind/30, rotor_speed/20, pitch/90, tsr/20]
Action space     : [-1, 1] (pitch rate command)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from env import WindTurbineEnv
except ImportError:
    from src.env import WindTurbineEnv

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wind Turbine AI Controller",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;600&display=swap');

html, body, [class*="css"] { font-family: 'Barlow', sans-serif; }
h1, h2, h3 { font-family: 'Share Tech Mono', monospace; letter-spacing: 0.05em; }

.metric-card {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px;
    text-align: center;
}
.metric-value { font-family: 'Share Tech Mono', monospace; font-size: 2rem; color: #58a6ff; }
.metric-label { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.1em; }
.status-ok  { color: #3fb950; }
.status-warn{ color: #d29922; }
.status-crit{ color: #f85149; }
.stButton > button {
    background: #238636; color: white; border: none;
    border-radius: 6px; font-family: 'Share Tech Mono', monospace;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Resource loading ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_env():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    models_dir = os.path.join(project_root, "models")

    model_path = os.path.join(models_dir, "best_model.zip")
    vecnorm_path = os.path.join(models_dir, "best_model_vecnormalize.pkl")

    if not os.path.exists(model_path):
        return None, None, None

    model = PPO.load(model_path)

    # Build a normalised env for inference
    raw_env = WindTurbineEnv(mode="test")
    vec_env = DummyVecEnv([lambda: raw_env])

    if os.path.exists(vecnorm_path):
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
    else:
        st.warning(
            "VecNormalize stats not found — observations will not be normalised."
        )

    return model, vec_env, raw_env


# ── Session state ───────────────────────────────────────────────────────────────
def _init_state():
    defaults = dict(
        history=dict(wind=[], power=[], pitch=[], rotor=[], cp=[], tsr=[]),
        step_count=0,
        obs=None,
        terminated=True,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Sidebar ─────────────────────────────────────────────────────────────────────
st.sidebar.title("🎮 Control Panel")

mode = st.sidebar.radio(
    "Simulation Mode", ["Manual Wind", "Storm Scenario", "Real Data"]
)

manual_wind = 10.0
if mode == "Manual Wind":
    manual_wind = st.sidebar.slider("Wind Speed (m/s)", 0.0, 25.0, 10.0, 0.5)
    st.sidebar.caption(
        "💡 Push past 13 m/s to watch the AI pitch up to regulate power."
    )

max_steps = st.sidebar.slider("Max history steps", 100, 2000, 500, 100)

col_a, col_b = st.sidebar.columns(2)
run_one = col_a.button("▶ Step")
auto_run = st.sidebar.checkbox("⚡ Auto-run (live)")
if col_b.button("↺ Reset"):
    st.session_state.history = dict(
        wind=[], power=[], pitch=[], rotor=[], cp=[], tsr=[]
    )
    st.session_state.step_count = 0
    st.session_state.obs = None
    st.session_state.terminated = True
    st.rerun()


# ── Storm scenario wind profile ─────────────────────────────────────────────────
def storm_wind(step: int) -> float:
    if step < 40:
        return 5.0 + step * 0.4  # ramp up to 21 m/s
    if step < 80:
        return 21.0  # hold
    if step < 120:
        return 21.0 - (step - 80) * 0.4  # ramp down
    return max(4.0, 5.0 + np.sin(step * 0.05) * 3)  # gusty tail


# ── Real data wind (cycles through test split) ──────────────────────────────────
@st.cache_data
def load_wind_data():
    for p in ["data/sim_weather_clean.csv", "../data/sim_weather_clean.csv"]:
        if os.path.exists(p):
            df = pd.read_csv(p)
            split = int(0.8 * len(df))
            return df["wind_speed"].iloc[split:].values
    return None


# ── Simulation step ─────────────────────────────────────────────────────────────
def do_step(model, vec_env, raw_env):
    h = st.session_state.history
    step = st.session_state.step_count

    # ── Inject wind into env data ───────────────────────────────────────────────
    if mode == "Manual Wind":
        w = manual_wind
    elif mode == "Storm Scenario":
        w = storm_wind(step)
    else:  # Real Data
        wind_arr = load_wind_data()
        if wind_arr is None:
            st.error("Wind data CSV not found.")
            return
        w = float(wind_arr[step % len(wind_arr)])

    # Overwrite env's data buffer with a synthetic constant-wind block
    # This is the correct way to inject arbitrary wind without re-instantiating env
    block = pd.DataFrame({"wind_speed": [w] * 50})
    raw_env.data = block
    raw_env.max_idx = 49
    raw_env.sub_step = 0.0

    # Reset or continue
    if st.session_state.terminated or st.session_state.obs is None:
        raw_env.current_idx = 0
        raw_env.episode_step = 0
        raw_env._overspeed_steps = 0
        # Set equilibrium rotor speed for current wind
        equil = raw_env._get_equilibrium_rotor_speed(w)
        raw_env.rotor_speed = max(2.0, min(equil, raw_env.rated_rotor_speed * 0.95))
        raw_env.rotor_omega = raw_env.rotor_speed * 2 * np.pi / 60.0
        raw_env.current_pitch = 0.0
        obs_raw, _ = raw_env._get_obs(), {}
        # Wrap obs for VecNormalize
        obs = vec_env.normalize_obs(obs_raw.reshape(1, -1))
        st.session_state.obs = obs
        st.session_state.terminated = False
    else:
        # Update env's wind without resetting physics
        raw_env.current_idx = 0
        obs = st.session_state.obs

    # ── Agent acts ──────────────────────────────────────────────────────────────
    action, _ = model.predict(obs, deterministic=True)
    obs_next, _, terminated, info = vec_env.step(action)
    info_dict = info[0] if isinstance(info, (list, tuple)) else info

    st.session_state.obs = obs_next
    st.session_state.terminated = (
        bool(terminated[0]) if hasattr(terminated, "__len__") else bool(terminated)
    )

    # ── Record history ──────────────────────────────────────────────────────────
    h["wind"].append(w)
    h["power"].append(info_dict.get("power", 0))
    h["pitch"].append(info_dict.get("pitch_angle", raw_env.current_pitch))
    h["rotor"].append(info_dict.get("rotor_speed", raw_env.rotor_speed))
    h["cp"].append(info_dict.get("cp", 0))
    h["tsr"].append(info_dict.get("tip_speed_ratio", 0))

    # Trim to max_steps
    for k in h:
        if len(h[k]) > max_steps:
            h[k] = h[k][-max_steps:]

    st.session_state.step_count += 1


# ── Main UI ─────────────────────────────────────────────────────────────────────
st.title("🌬️ Wind Turbine AI Controller")
st.markdown(
    "<p style='color:#8b949e;font-size:0.9rem;'>PPO agent — real-time pitch control · "
    "NREL 5MW reference turbine · Region 2/3 adaptive control</p>",
    unsafe_allow_html=True,
)

model, vec_env, raw_env = load_model_and_env()

if model is None:
    st.error(
        "❌ Model not found at `models/best_model.zip`. Train first with `python src/train.py`."
    )
    st.stop()

# Run step
if run_one or auto_run:
    do_step(model, vec_env, raw_env)
    if auto_run:
        time.sleep(0.15)
        st.rerun()

# ── KPI row ─────────────────────────────────────────────────────────────────────
h = st.session_state.history
has_data = len(h["wind"]) > 0

curr_wind = h["wind"][-1] if has_data else 0.0
curr_power = h["power"][-1] if has_data else 0.0
curr_pitch = h["pitch"][-1] if has_data else 0.0
curr_rotor = h["rotor"][-1] if has_data else 0.0
curr_cp = h["cp"][-1] if has_data else 0.0

rated_power = 3600.0
safety_rpm = 14.0

pct_power = curr_power / rated_power * 100
rotor_cls = "status-ok" if curr_rotor < safety_rpm else "status-crit"
power_cls = (
    "status-ok"
    if curr_power > 1000
    else ("status-warn" if curr_power > 0 else "status-crit")
)

k1, k2, k3, k4, k5 = st.columns(5)


def kpi_card(col, label, value, unit, css_class="status-ok"):
    col.markdown(
        f"""<div class='metric-card'>
        <div class='metric-label'>{label}</div>
        <div class='metric-value {css_class}'>{value}<span style='font-size:1rem;'>{unit}</span></div>
        </div>""",
        unsafe_allow_html=True,
    )


kpi_card(k1, "💨 Wind Speed", f"{curr_wind:.1f}", " m/s")
kpi_card(k2, "⚡ Power Output", f"{curr_power:.0f}", " kW", power_cls)
kpi_card(k3, "📐 Blade Pitch", f"{curr_pitch:.1f}", "°")
kpi_card(k4, "⚙️ Rotor Speed", f"{curr_rotor:.2f}", " RPM", rotor_cls)
kpi_card(
    k5,
    "🎯 Power Coeff",
    f"{curr_cp:.3f}",
    "",
    "status-ok" if curr_cp > 0.35 else "status-warn",
)

st.markdown("<br>", unsafe_allow_html=True)

# ── Status banner ────────────────────────────────────────────────────────────────
if not has_data:
    st.info("▶ Press **Step** or enable **Auto-run** to start the simulation.")
elif curr_rotor > safety_rpm:
    st.error(
        f"🚨 **OVER-SPEED ALERT** — Rotor at {curr_rotor:.2f} RPM (limit {safety_rpm} RPM). Agent applying emergency pitch."
    )
elif curr_wind > 13.0:
    st.warning(
        f"⚠️ **Region 3** — High wind ({curr_wind:.1f} m/s). Agent feathering to pitch {curr_pitch:.1f}° to cap power at rated."
    )
elif curr_wind < 3.5:
    st.info("💤 **Below cut-in wind speed.** Turbine in standby.")
else:
    eff = pct_power
    st.success(
        f"✅ **Region 2 — MPPT tracking** · Power: {curr_power:.0f} kW ({eff:.1f}% of rated) · Cp = {curr_cp:.3f}"
    )

# ── Charts ───────────────────────────────────────────────────────────────────────
st.markdown("### 📈 Live Telemetry")

c1, c2 = st.columns(2)
with c1:
    st.caption("Wind speed & blade pitch angle")
    if has_data:
        df1 = pd.DataFrame(
            {
                "Wind (m/s)": h["wind"],
                "Pitch (deg)": h["pitch"],
            }
        )
        st.line_chart(df1, height=220, color=["#58a6ff", "#f0883e"])

with c2:
    st.caption("Power output vs rated limit")
    if has_data:
        df2 = pd.DataFrame(
            {
                "Power (kW)": h["power"],
                "Rated (kW)": [rated_power] * len(h["power"]),
            }
        )
        st.line_chart(df2, height=220, color=["#3fb950", "#f85149"])

c3, c4 = st.columns(2)
with c3:
    st.caption("Rotor speed vs safety limit")
    if has_data:
        df3 = pd.DataFrame(
            {
                "Rotor (RPM)": h["rotor"],
                "Safety (RPM)": [safety_rpm] * len(h["rotor"]),
            }
        )
        st.line_chart(df3, height=220, color=["#d2a8ff", "#f85149"])

with c4:
    st.caption("Power coefficient Cp over time")
    if has_data:
        df4 = pd.DataFrame(
            {
                "Cp": h["cp"],
                "Cp_max": [0.482] * len(h["cp"]),
            }
        )
        st.line_chart(df4, height=220, color=["#79c0ff", "#484f58"])

# ── Raw data expander ────────────────────────────────────────────────────────────
with st.expander("📊 Raw telemetry data"):
    if has_data:
        df_raw = pd.DataFrame(h)
        df_raw.index.name = "step"
        st.dataframe(df_raw.tail(50).style.format("{:.3f}"), use_container_width=True)
    else:
        st.write("No data yet.")

# ── Footer ───────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='color:#484f58;font-size:0.75rem;text-align:center;'>"
    "PPO · Stable-Baselines3 · NREL 5MW Reference Turbine · "
    f"Step {st.session_state.step_count}</p>",
    unsafe_allow_html=True,
)
