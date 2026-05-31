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
MODEL_DIR = "./models_rl_mpc_stage6_obstacle_random"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_50k.zip",
)

VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)

RESULT_DIR = "./test_results"
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# 2. Test env
# ============================================================
def make_test_env(success_threshold=0.08):
    return UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=success_threshold,
        max_steps=360,
    )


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
# 3. One batch test
# ============================================================
def run_one_test(
    success_threshold=0.08,
    num_episodes=100,
    deterministic=True,
):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    raw_env = make_test_env(success_threshold=success_threshold)
    vec_env = DummyVecEnv([lambda: raw_env])

    if os.path.exists(VECNORM_PATH):
        vec_env = VecNormalize.load(VECNORM_PATH, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"✅ Loaded VecNormalize: {VECNORM_PATH}")
    else:
        print("⚠️ VecNormalize not found. Raw observations will be used.")

    model = PPO.load(
        MODEL_PATH,
        env=vec_env,
        device="cpu",
    )

    result_csv = os.path.join(
        RESULT_DIR,
        f"stage6_continued_50k_threshold_{success_threshold:.2f}_test.csv",
    )

    success_count = 0
    collision_count = 0
    timeout_count = 0
    unknown_count = 0
    episode_records = []

    print("\n" + "=" * 80)
    print("🚀 Stage6 threshold comparison test")
    print(f"   model             = {MODEL_PATH}")
    print(f"   success_threshold = {success_threshold}")
    print(f"   episodes          = {num_episodes}")
    print(f"   deterministic     = {deterministic}")
    print("   env               = target random + obstacle random + fixed lateral scenario")
    print("   max_steps         = 360")
    print("=" * 80 + "\n")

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
            "episode": ep + 1,
            "success_threshold": success_threshold,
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
        }

        episode_records.append(record)

        print(
            f"[{ep + 1:03d}/{num_episodes}] "
            f"th={success_threshold:.2f} | "
            f"result={terminal_reason:9s} | "
            f"steps={step_count:3d} | "
            f"dist={final_dist:.3f} | "
            f"min_obs={final_min_dist:.3f} | "
            f"target=({target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f})"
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

    summary = {
        "success_threshold": success_threshold,
        "total": total,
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
        "mean_final_min_obs": float(np.nanmean(min_dists)),
        "elapsed_min": elapsed / 60.0,
    }

    print("\n" + "=" * 80)
    print(f"📊 Test summary | success_threshold = {success_threshold:.2f}")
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
    print(f"   elapsed             : {summary['elapsed_min']:.2f} min")
    print("=" * 80 + "\n")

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
# 4. Main
# ============================================================
if __name__ == "__main__":
    summaries = []

    # Test A: strict threshold
    summaries.append(
        run_one_test(
            success_threshold=0.08,
            num_episodes=100,
            deterministic=True,
        )
    )

    # Test B: relaxed threshold
    summaries.append(
        run_one_test(
            success_threshold=0.10,
            num_episodes=100,
            deterministic=True,
        )
    )

    summary_csv = os.path.join(
        RESULT_DIR,
        "stage6_continued_50k_threshold_compare_summary.csv",
    )

    with open(summary_csv, mode="w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summaries[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summaries)

    print(f"\n✅ Summary CSV saved to: {summary_csv}")