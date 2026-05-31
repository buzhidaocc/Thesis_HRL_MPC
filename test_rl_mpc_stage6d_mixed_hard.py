import os
import time
import csv
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ur5e_dynamic_env import UR5eDynamicEnv


# ============================================================
# 1. Path configuration
# ============================================================
MODEL_DIR = "./models_rl_mpc_stage6d_mixed_hard"

STAGE6D_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage6d_mixed_hard_final.zip",
)

STAGE6D_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage6d_mixed_hard_interrupted.zip",
)

STAGE6D_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model",
    "best_model.zip",
)

VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)

RESULT_DIR = "./test_results"
os.makedirs(RESULT_DIR, exist_ok=True)

SUMMARY_CSV = os.path.join(
    RESULT_DIR,
    "stage6d_mixed_hard_two_regions_summary.csv",
)


# ============================================================
# 2. Test settings
# ============================================================
SUCCESS_THRESHOLD = 0.08
MAX_STEPS = 360
NUM_EPISODES = 100
DETERMINISTIC = True


TEST_REGIONS = [
    {
        "name": "stage6d_full_range",
        "description": "Full Stage6 target range",
        "target_x_range": (0.35, 0.58),
        "target_y_range": (-0.22, 0.22),
        "target_z_range": (0.30, 0.52),
    },
    {
        "name": "stage6d_occlusion_hard",
        "description": "Positive-y occlusion hard region",
        "target_x_range": (0.38, 0.56),
        "target_y_range": (0.08, 0.22),
        "target_z_range": (0.30, 0.52),
    },
]


# ============================================================
# 3. Model selection
# ============================================================
def choose_model_path():
    """
    优先测试 Stage6d final model。
    如果 final 不存在，再尝试 interrupted / best model。
    """
    candidates = [
        ("stage6d mixed-hard final", STAGE6D_FINAL_MODEL_PATH),
        ("stage6d mixed-hard interrupted", STAGE6D_INTERRUPTED_MODEL_PATH),
        ("stage6d mixed-hard best", STAGE6D_BEST_MODEL_PATH),
    ]

    for name, path in candidates:
        if os.path.exists(path):
            print(f"✅ Using {name}: {path}")
            return path

    raise FileNotFoundError(
        "没有找到 Stage6d 模型，请检查：\n"
        "./models_rl_mpc_stage6d_mixed_hard/"
    )


# ============================================================
# 4. Test environment
# ============================================================
def make_test_env(region_config):
    """
    Stage6d test env:
        randomize_target=True
        randomize_obstacle=True
        randomize_scenario=False
        success_threshold=0.08
        max_steps=360

    注意：
        ur5e_dynamic_env.py 应保持 Stage6 clean 设置：
        w_obs upper = 20000
        distance penalty = 3.0
        progress reward = 120.0
    """
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=SUCCESS_THRESHOLD,
        max_steps=MAX_STEPS,
    )

    env.target_x_range = region_config["target_x_range"]
    env.target_y_range = region_config["target_y_range"]
    env.target_z_range = region_config["target_z_range"]

    return env


def _vector_from_info(info, key, default=np.nan):
    value = info.get(key, None)

    if value is None:
        return np.array([default, default, default], dtype=float)

    arr = np.asarray(value, dtype=float).flatten()

    if arr.shape[0] < 3:
        padded = np.array([default, default, default], dtype=float)
        padded[: arr.shape[0]] = arr
        return padded

    return arr[:3]


# ============================================================
# 5. Single-region batch test
# ============================================================
def run_region_test(
    model_path,
    region_config,
    num_episodes=100,
    deterministic=True,
):
    region_name = region_config["name"]

    if not os.path.exists(VECNORM_PATH):
        raise FileNotFoundError(
            f"VecNormalize 文件不存在：{VECNORM_PATH}\n"
            "请确认 Stage6d 训练已经完成，并保存了 vec_normalize.pkl。"
        )

    raw_env = make_test_env(region_config)
    vec_env = DummyVecEnv([lambda: raw_env])

    vec_env = VecNormalize.load(VECNORM_PATH, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    print(f"✅ Loaded VecNormalize: {VECNORM_PATH}")

    model = PPO.load(
        model_path,
        env=vec_env,
        device="cpu",
    )

    result_csv = os.path.join(
        RESULT_DIR,
        f"{region_name}_batch_test.csv",
    )

    success_count = 0
    collision_count = 0
    timeout_count = 0
    unknown_count = 0

    episode_records = []

    print("\n" + "=" * 90)
    print(f"🚀 Starting Stage6d batch test: {region_name}")
    print(f"   description       = {region_config['description']}")
    print(f"   model             = {model_path}")
    print(f"   vecnormalize      = {VECNORM_PATH}")
    print(f"   episodes          = {num_episodes}")
    print(f"   deterministic     = {deterministic}")
    print(f"   success_threshold = {SUCCESS_THRESHOLD}")
    print(f"   max_steps         = {MAX_STEPS}")
    print(f"   target_x_range    = {region_config['target_x_range']}")
    print(f"   target_y_range    = {region_config['target_y_range']}")
    print(f"   target_z_range    = {region_config['target_z_range']}")
    print("   randomization     = target + obstacle parameters")
    print("   scenario_type     = fixed lateral crossing")
    print("=" * 90 + "\n")

    start_time = time.time()

    for ep in range(num_episodes):
        obs = vec_env.reset()

        done = False
        ep_reward = 0.0
        step_count = 0

        terminal_reason = "unknown"
        is_success = False

        final_dist = np.nan
        final_min_dist = np.nan
        final_u_norm = np.nan

        target_pos = np.array([np.nan, np.nan, np.nan], dtype=float)
        obs_pos = np.array([np.nan, np.nan, np.nan], dtype=float)

        scenario_type = -1
        obs_amp = np.nan
        obs_freq = np.nan

        while not done:
            action, _ = model.predict(
                obs,
                deterministic=deterministic,
            )

            obs, reward, dones, infos = vec_env.step(action)

            done = bool(dones[0])
            info = infos[0]

            ep_reward += float(reward[0])
            step_count += 1

            terminal_reason = info.get("terminal_reason", terminal_reason)
            is_success = bool(info.get("is_success", is_success))

            final_dist = float(info.get("dist_to_target", final_dist))
            final_min_dist = float(info.get("min_dist_to_arm", final_min_dist))
            final_u_norm = float(info.get("u_norm", final_u_norm))

            target_pos = _vector_from_info(info, "target_pos")
            obs_pos = _vector_from_info(info, "obs_pos")

            scenario_type = int(info.get("scenario_type", scenario_type))
            obs_amp = float(info.get("obs_amp", obs_amp))
            obs_freq = float(info.get("obs_freq", obs_freq))

        if terminal_reason == "success":
            success_count += 1
        elif terminal_reason == "collision":
            collision_count += 1
        elif terminal_reason == "timeout":
            timeout_count += 1
        else:
            unknown_count += 1

        record = {
            "region": region_name,
            "episode": ep + 1,
            "terminal_reason": terminal_reason,
            "is_success": int(is_success),
            "steps": step_count,
            "reward": ep_reward,
            "final_dist_to_target": final_dist,
            "final_min_dist_to_arm": final_min_dist,
            "final_u_norm": final_u_norm,
            "target_x": float(target_pos[0]),
            "target_y": float(target_pos[1]),
            "target_z": float(target_pos[2]),
            "obs_x": float(obs_pos[0]),
            "obs_y": float(obs_pos[1]),
            "obs_z": float(obs_pos[2]),
            "scenario_type": scenario_type,
            "obs_amp": obs_amp,
            "obs_freq": obs_freq,
            "success_threshold": SUCCESS_THRESHOLD,
            "max_steps": MAX_STEPS,
            "target_x_range": str(region_config["target_x_range"]),
            "target_y_range": str(region_config["target_y_range"]),
            "target_z_range": str(region_config["target_z_range"]),
            "model_path": model_path,
            "vecnormalize_path": VECNORM_PATH,
        }

        episode_records.append(record)

        print(
            f"[{ep + 1:03d}/{num_episodes}] "
            f"region={region_name:24s} | "
            f"result={terminal_reason:9s} | "
            f"steps={step_count:3d} | "
            f"reward={ep_reward:8.2f} | "
            f"dist={final_dist:.3f} | "
            f"min_obs={final_min_dist:.3f} | "
            f"target=({target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f}) | "
            f"obs_amp={obs_amp:.3f} | "
            f"obs_freq={obs_freq:.3f}"
        )

    elapsed = time.time() - start_time

    total = success_count + collision_count + timeout_count + unknown_count

    success_rate = success_count / total if total > 0 else 0.0
    collision_rate = collision_count / total if total > 0 else 0.0
    timeout_rate = timeout_count / total if total > 0 else 0.0
    unknown_rate = unknown_count / total if total > 0 else 0.0

    rewards = np.array([r["reward"] for r in episode_records], dtype=float)
    steps = np.array([r["steps"] for r in episode_records], dtype=float)
    dists = np.array([r["final_dist_to_target"] for r in episode_records], dtype=float)
    min_dists = np.array([r["final_min_dist_to_arm"] for r in episode_records], dtype=float)

    target_x = np.array([r["target_x"] for r in episode_records], dtype=float)
    target_y = np.array([r["target_y"] for r in episode_records], dtype=float)
    target_z = np.array([r["target_z"] for r in episode_records], dtype=float)

    obs_amp_arr = np.array([r["obs_amp"] for r in episode_records], dtype=float)
    obs_freq_arr = np.array([r["obs_freq"] for r in episode_records], dtype=float)

    summary = {
        "region": region_name,
        "description": region_config["description"],
        "model_path": model_path,
        "vecnormalize_path": VECNORM_PATH,
        "num_episodes": total,
        "success": success_count,
        "collision": collision_count,
        "timeout": timeout_count,
        "unknown": unknown_count,
        "success_rate": success_rate,
        "collision_rate": collision_rate,
        "timeout_rate": timeout_rate,
        "unknown_rate": unknown_rate,
        "mean_reward": float(np.nanmean(rewards)),
        "std_reward": float(np.nanstd(rewards)),
        "mean_steps": float(np.nanmean(steps)),
        "std_steps": float(np.nanstd(steps)),
        "mean_final_dist": float(np.nanmean(dists)),
        "std_final_dist": float(np.nanstd(dists)),
        "mean_final_min_obs": float(np.nanmean(min_dists)),
        "std_final_min_obs": float(np.nanstd(min_dists)),
        "target_x_mean": float(np.nanmean(target_x)),
        "target_y_mean": float(np.nanmean(target_y)),
        "target_z_mean": float(np.nanmean(target_z)),
        "obs_amp_mean": float(np.nanmean(obs_amp_arr)),
        "obs_freq_mean": float(np.nanmean(obs_freq_arr)),
        "elapsed_min": elapsed / 60.0,
        "success_threshold": SUCCESS_THRESHOLD,
        "max_steps": MAX_STEPS,
        "target_x_range": str(region_config["target_x_range"]),
        "target_y_range": str(region_config["target_y_range"]),
        "target_z_range": str(region_config["target_z_range"]),
    }

    print("\n" + "=" * 90)
    print(f"📊 Stage6d batch test summary: {region_name}")
    print(f"   total episodes      : {total}")
    print(f"   success             : {success_count}")
    print(f"   collision           : {collision_count}")
    print(f"   timeout             : {timeout_count}")
    print(f"   unknown             : {unknown_count}")
    print(f"   success_rate        : {success_rate:.3f}")
    print(f"   collision_rate      : {collision_rate:.3f}")
    print(f"   timeout_rate        : {timeout_rate:.3f}")
    print(f"   unknown_rate        : {unknown_rate:.3f}")
    print(f"   mean_reward         : {summary['mean_reward']:.2f} +/- {summary['std_reward']:.2f}")
    print(f"   mean_steps          : {summary['mean_steps']:.2f} +/- {summary['std_steps']:.2f}")
    print(f"   mean_final_dist     : {summary['mean_final_dist']:.3f} m")
    print(f"   mean_final_min_obs  : {summary['mean_final_min_obs']:.3f} m")
    print(
        "   target_mean         : "
        f"({summary['target_x_mean']:.3f}, "
        f"{summary['target_y_mean']:.3f}, "
        f"{summary['target_z_mean']:.3f})"
    )
    print(f"   obs_amp_mean        : {summary['obs_amp_mean']:.3f}")
    print(f"   obs_freq_mean       : {summary['obs_freq_mean']:.3f}")
    print(f"   elapsed             : {summary['elapsed_min']:.2f} min")
    print("=" * 90 + "\n")

    if episode_records:
        with open(result_csv, mode="w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(episode_records[0].keys()),
            )
            writer.writeheader()
            writer.writerows(episode_records)

        print(f"✅ Episode CSV saved to: {result_csv}")

    vec_env.close()

    return summary


# ============================================================
# 6. Main
# ============================================================
if __name__ == "__main__":
    model_path = choose_model_path()

    all_summaries = []

    for region in TEST_REGIONS:
        summary = run_region_test(
            model_path=model_path,
            region_config=region,
            num_episodes=NUM_EPISODES,
            deterministic=DETERMINISTIC,
        )
        all_summaries.append(summary)

    with open(SUMMARY_CSV, mode="w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_summaries[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_summaries)

    print("\n" + "=" * 90)
    print("✅ Stage6d two-region tests finished.")
    print(f"✅ Summary CSV saved to: {SUMMARY_CSV}")
    print("=" * 90 + "\n")