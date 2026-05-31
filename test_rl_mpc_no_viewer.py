import os
import time
import csv
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ur5e_dynamic_env import UR5eDynamicEnv


# ============================================================
# 1. 路径配置
# ============================================================
MODEL_DIR = "./models_rl_mpc_stage5_target_random"

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model", "best_model.zip")
FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage5_target_random_final.zip",
)
INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage5_target_random_interrupted.zip",
)

VECNORM_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")

RESULT_DIR = "./test_results"
RESULT_CSV = os.path.join(RESULT_DIR, "stage5_target_random_batch_test_results.csv")

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# 2. 创建测试环境
# ============================================================
def make_test_env():
    env = UR5eDynamicEnv()
    return env


# ============================================================
# 3. 选择模型
# ============================================================
def choose_model_path():
    # 建议优先测试 final model，因为你前面的实验里 stage5 final 比 best 稳
    if os.path.exists(FINAL_MODEL_PATH):
        print(f"✅ 使用 stage5 final model: {FINAL_MODEL_PATH}")
        return FINAL_MODEL_PATH

    if os.path.exists(BEST_MODEL_PATH):
        print(f"✅ 使用 stage5 best model: {BEST_MODEL_PATH}")
        return BEST_MODEL_PATH

    if os.path.exists(INTERRUPTED_MODEL_PATH):
        print(f"✅ 使用 stage5 interrupted model: {INTERRUPTED_MODEL_PATH}")
        return INTERRUPTED_MODEL_PATH

    raise FileNotFoundError("没有找到可测试的 Stage 5 模型。")


# ============================================================
# 4. 批量测试函数：无 viewer
# ============================================================
def batch_test_model(num_episodes=50, deterministic=True, sleep_time=0.0):
    model_path = choose_model_path()

    raw_env = make_test_env()
    vec_env = DummyVecEnv([lambda: raw_env])

    if os.path.exists(VECNORM_PATH):
        vec_env = VecNormalize.load(VECNORM_PATH, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"✅ 加载 VecNormalize: {VECNORM_PATH}")
    else:
        print("⚠️ 未找到 VecNormalize 文件，将直接使用原始观测。")

    model = PPO.load(
        model_path,
        env=vec_env,
        device="cpu",
    )

    success_count = 0
    collision_count = 0
    timeout_count = 0
    unknown_count = 0

    episode_records = []

    print("\n" + "=" * 70)
    print("🚀 开始批量测试 RL + MPC")
    print(f"   episodes = {num_episodes}")
    print(f"   deterministic = {deterministic}")
    print(f"   model = {model_path}")
    print("=" * 70 + "\n")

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

            if "terminal_reason" in info:
                terminal_reason = info["terminal_reason"]

            if "is_success" in info:
                is_success = bool(info["is_success"])

            if "dist_to_target" in info:
                final_dist = float(info["dist_to_target"])

            if "min_dist_to_arm" in info:
                final_min_dist = float(info["min_dist_to_arm"])

            if "u_norm" in info:
                final_u_norm = float(info["u_norm"])

            if sleep_time > 0:
                time.sleep(sleep_time)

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
            "terminal_reason": terminal_reason,
            "is_success": int(is_success),
            "steps": step_count,
            "reward": ep_reward,
            "final_dist_to_target": final_dist,
            "final_min_dist_to_arm": final_min_dist,
            "final_u_norm": final_u_norm,
        }

        episode_records.append(record)

        print(
            f"[{ep + 1:03d}/{num_episodes}] "
            f"result={terminal_reason:9s} | "
            f"steps={step_count:3d} | "
            f"reward={ep_reward:8.2f} | "
            f"dist={final_dist:.3f} | "
            f"min_obs={final_min_dist:.3f}"
        )

    elapsed = time.time() - start_time

    total = success_count + collision_count + timeout_count + unknown_count

    success_rate = success_count / total if total > 0 else 0.0
    collision_rate = collision_count / total if total > 0 else 0.0
    timeout_rate = timeout_count / total if total > 0 else 0.0

    rewards = np.array([r["reward"] for r in episode_records], dtype=float)
    steps = np.array([r["steps"] for r in episode_records], dtype=float)
    dists = np.array([r["final_dist_to_target"] for r in episode_records], dtype=float)
    min_dists = np.array([r["final_min_dist_to_arm"] for r in episode_records], dtype=float)

    print("\n" + "=" * 70)
    print("📊 批量测试统计")
    print(f"   total episodes: {total}")
    print(f"   success: {success_count}")
    print(f"   collision: {collision_count}")
    print(f"   timeout: {timeout_count}")
    print(f"   unknown: {unknown_count}")
    print(f"   success_rate: {success_rate:.3f}")
    print(f"   collision_rate: {collision_rate:.3f}")
    print(f"   timeout_rate: {timeout_rate:.3f}")
    print(f"   mean_reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"   mean_steps: {np.mean(steps):.2f} ± {np.std(steps):.2f}")
    print(f"   mean_final_dist: {np.nanmean(dists):.3f} m")
    print(f"   mean_final_min_obs: {np.nanmean(min_dists):.3f} m")
    print(f"   elapsed: {elapsed / 60.0:.2f} min")
    print("=" * 70 + "\n")

    # 保存 CSV
    with open(RESULT_CSV, mode="w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "episode",
                "terminal_reason",
                "is_success",
                "steps",
                "reward",
                "final_dist_to_target",
                "final_min_dist_to_arm",
                "final_u_norm",
            ],
        )
        writer.writeheader()
        writer.writerows(episode_records)

    print(f"✅ 测试结果已保存到: {RESULT_CSV}")

    vec_env.close()


# ============================================================
# 5. 程序入口
# ============================================================
if __name__ == "__main__":
    batch_test_model(
        num_episodes=50,
        deterministic=True,
        sleep_time=0.0,
    )