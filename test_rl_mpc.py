import os
import time
import numpy as np
import mujoco.viewer

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ur5e_dynamic_env import UR5eDynamicEnv


# ============================================================
# 1. 路径配置
# ============================================================
MODEL_DIR = "./models_rl_mpc_stage6_obstacle_random"

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model", "best_model.zip")
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "ppo_ur5e_rl_mpc_stage6_obstacle_random_final.zip")
INTERRUPTED_MODEL_PATH = os.path.join(MODEL_DIR, "ppo_ur5e_rl_mpc_stage6_obstacle_random_interrupted.zip")
VECNORM_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")


# ============================================================
# 2. 创建测试环境
# ============================================================
def make_test_env():
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=0.08,
        max_steps=340,
    )
    return env


# def choose_model_path():
#     if os.path.exists(BEST_MODEL_PATH):
#         print(f"✅ 使用 best model: {BEST_MODEL_PATH}")
#         return BEST_MODEL_PATH

#     if os.path.exists(FINAL_MODEL_PATH):
#         print(f"✅ 使用 final model: {FINAL_MODEL_PATH}")
#         return FINAL_MODEL_PATH

#     if os.path.exists(INTERRUPTED_MODEL_PATH):
#         print(f"✅ 使用 interrupted model: {INTERRUPTED_MODEL_PATH}")
#         return INTERRUPTED_MODEL_PATH

#     raise FileNotFoundError(
#         "没有找到可测试的模型，请检查 models_rl_mpc_100k 文件夹。"
#     )
def choose_model_path():
    if os.path.exists(FINAL_MODEL_PATH):
        print(f"✅ 使用 stage4 final model: {FINAL_MODEL_PATH}")
        return FINAL_MODEL_PATH

    if os.path.exists(BEST_MODEL_PATH):
        print(f"✅ 使用 stage4 best model: {BEST_MODEL_PATH}")
        return BEST_MODEL_PATH

    if os.path.exists(INTERRUPTED_MODEL_PATH):
        print(f"✅ 使用 stage4 interrupted model: {INTERRUPTED_MODEL_PATH}")
        return INTERRUPTED_MODEL_PATH

    raise FileNotFoundError("没有找到可测试的 Stage 4 模型。")


# ============================================================
# 3. 测试函数
# ============================================================
def test_model(num_episodes=10, deterministic=True):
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

    print("\n" + "=" * 70)
    print("🚀 开始可视化测试 RL + MPC")
    print(f"   episodes = {num_episodes}")
    print(f"   deterministic = {deterministic}")
    print("=" * 70 + "\n")

    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        for ep in range(num_episodes):
            obs = vec_env.reset()

            done = False
            ep_reward = 0.0
            step_count = 0
            terminal_reason = "unknown"
            final_dist = None
            final_min_dist = None

            while not done and viewer.is_running():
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

                if "dist_to_target" in info:
                    final_dist = info["dist_to_target"]

                if "min_dist_to_arm" in info:
                    final_min_dist = info["min_dist_to_arm"]

                viewer.sync()

                # 按真实时间稍微放慢一点，方便观察
                time.sleep(0.01)

            if terminal_reason == "success":
                success_count += 1
            elif terminal_reason == "collision":
                collision_count += 1
            elif terminal_reason == "timeout":
                timeout_count += 1

            print("\n" + "-" * 60)
            print(f"Episode {ep + 1}/{num_episodes}")
            print(f"   result: {terminal_reason}")
            print(f"   steps: {step_count}")
            print(f"   reward: {ep_reward:.2f}")
            if final_dist is not None:
                print(f"   final dist_to_target: {final_dist:.3f} m")
            if final_min_dist is not None:
                print(f"   final min_dist_to_arm: {final_min_dist:.3f} m")
            print("-" * 60)

            if not viewer.is_running():
                break

    total = success_count + collision_count + timeout_count

    if total > 0:
        success_rate = success_count / total
    else:
        success_rate = 0.0

    print("\n" + "=" * 70)
    print("📊 测试统计")
    print(f"   total episodes: {total}")
    print(f"   success: {success_count}")
    print(f"   collision: {collision_count}")
    print(f"   timeout: {timeout_count}")
    print(f"   success_rate: {success_rate:.3f}")
    print("=" * 70 + "\n")

    vec_env.close()


# ============================================================
# 4. 程序入口
# ============================================================
if __name__ == "__main__":
    test_model(
        num_episodes=10,
        deterministic=True,
    )