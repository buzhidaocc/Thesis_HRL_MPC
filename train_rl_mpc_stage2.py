import os
import time
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy

from ur5e_dynamic_env import UR5eDynamicEnv


# ============================================================
# 1. 路径配置
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage2"
MODEL_DIR = "./models_rl_mpc_stage2"
BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

# 第一阶段模型路径
STAGE1_MODEL_DIR = "./models_rl_mpc_100k"
STAGE1_BEST_MODEL_PATH = os.path.join(
    STAGE1_MODEL_DIR,
    "best_model",
    "best_model.zip",
)
STAGE1_FINAL_MODEL_PATH = os.path.join(
    STAGE1_MODEL_DIR,
    "ppo_ur5e_rl_mpc_100k_final.zip",
)
STAGE1_VECNORM_PATH = os.path.join(
    STAGE1_MODEL_DIR,
    "vec_normalize.pkl",
)

# 第二阶段保存路径
STAGE2_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage2_final",
)
STAGE2_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage2_interrupted",
)
STAGE2_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. 自定义回调：统计成功率、碰撞率、超时率
# ============================================================
class SuccessRateCallback(BaseCallback):
    def __init__(self, check_freq=2048, window_size=100, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.window_size = window_size
        self.episode_successes = []
        self.episode_reasons = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for done, info in zip(dones, infos):
            if done:
                if "is_success" in info:
                    self.episode_successes.append(float(info["is_success"]))

                if "terminal_reason" in info:
                    self.episode_reasons.append(info["terminal_reason"])

        if self.n_calls % self.check_freq == 0 and len(self.episode_successes) > 0:
            recent_successes = self.episode_successes[-self.window_size:]
            recent_reasons = self.episode_reasons[-self.window_size:]

            num_recent = len(recent_successes)
            success_rate = float(np.mean(recent_successes))

            success_count = recent_reasons.count("success")
            collision_count = recent_reasons.count("collision")
            timeout_count = recent_reasons.count("timeout")

            self.logger.record("rollout/success_rate_custom", success_rate)
            self.logger.record("rollout/success_count_recent", success_count)
            self.logger.record("rollout/collision_count_recent", collision_count)
            self.logger.record("rollout/timeout_count_recent", timeout_count)

            if self.verbose:
                print("\n" + "=" * 60)
                print(f"📊 Step: {self.num_timesteps}")
                print(f"   最近{num_recent}回合 success_rate: {success_rate:.3f}")
                print(
                    f"   success: {success_count}, "
                    f"collision: {collision_count}, "
                    f"timeout: {timeout_count}"
                )
                print("=" * 60 + "\n")

        return True


# ============================================================
# 3. 创建环境
# ============================================================
def make_train_env():
    env = UR5eDynamicEnv()
    env = Monitor(env, filename=os.path.join(LOG_DIR, "monitor_train.csv"))
    return env


def make_eval_env():
    env = UR5eDynamicEnv()
    env = Monitor(env, filename=os.path.join(LOG_DIR, "monitor_eval.csv"))
    return env


# ============================================================
# 4. 自动选择第一阶段模型
# ============================================================
def choose_stage1_model_path():
    if os.path.exists(STAGE1_BEST_MODEL_PATH):
        print(f"✅ 加载第一阶段 best model: {STAGE1_BEST_MODEL_PATH}")
        return STAGE1_BEST_MODEL_PATH

    if os.path.exists(STAGE1_FINAL_MODEL_PATH):
        print(f"✅ 加载第一阶段 final model: {STAGE1_FINAL_MODEL_PATH}")
        return STAGE1_FINAL_MODEL_PATH

    raise FileNotFoundError(
        "没有找到第一阶段模型，请检查 ./models_rl_mpc_100k 文件夹。"
    )


# ============================================================
# 5. 第二阶段继续训练
# ============================================================
def continue_train_stage2(extra_timesteps=100_000):
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = choose_stage1_model_path()

    # ------------------------------------------------------------
    # 5.1 创建训练环境并加载 VecNormalize
    # ------------------------------------------------------------
    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(STAGE1_VECNORM_PATH):
        train_env = VecNormalize.load(STAGE1_VECNORM_PATH, train_env)
        print(f"✅ 加载第一阶段 VecNormalize: {STAGE1_VECNORM_PATH}")
    else:
        print("⚠️ 未找到第一阶段 VecNormalize，将重新创建。")
        train_env = VecNormalize(
            train_env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=0.99,
        )

    train_env.training = True
    train_env.norm_reward = True

    # ------------------------------------------------------------
    # 5.2 创建评估环境
    # ------------------------------------------------------------
    eval_env = DummyVecEnv([make_eval_env])

    if os.path.exists(STAGE1_VECNORM_PATH):
        eval_env = VecNormalize.load(STAGE1_VECNORM_PATH, eval_env)
    else:
        eval_env = VecNormalize(
            eval_env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
            gamma=0.99,
        )

    eval_env.training = False
    eval_env.norm_reward = False
    eval_env.obs_rms = train_env.obs_rms

    # ------------------------------------------------------------
    # 5.3 加载 PPO 模型
    # ------------------------------------------------------------
    model = PPO.load(
        model_path,
        env=train_env,
        device="auto",
    )

    # ------------------------------------------------------------
    # 5.4 第二阶段：降低探索，降低学习率
    # ------------------------------------------------------------
    # 第一阶段 ent_coef=0.01 偏探索；
    # 第二阶段改为 0.001，让 deterministic policy 更稳定。
    model.ent_coef = 0.001

    # SB3 加载后直接改 learning_rate 字段不一定影响 optimizer，
    # 所以这里手动更新 optimizer 的学习率。
    new_lr = 1e-4
    model.learning_rate = new_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr

    print("\n" + "=" * 70)
    print("🔧 第二阶段 PPO 参数")
    print(f"   learning_rate = {new_lr}")
    print(f"   ent_coef      = {model.ent_coef}")
    print(f"   extra_steps   = {extra_timesteps}")
    print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 5.5 回调函数
    # ------------------------------------------------------------
    success_callback = SuccessRateCallback(
        check_freq=2048,
        window_size=100,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_rl_mpc_stage2_checkpoint",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=BEST_MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=10_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    callbacks = [
        success_callback,
        checkpoint_callback,
        eval_callback,
    ]

    # ------------------------------------------------------------
    # 5.6 开始继续训练
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("🚀 开始第二阶段继续训练 RL + MPC")
    print(f"   load_model = {model_path}")
    print(f"   extra_timesteps = {extra_timesteps}")
    print(f"   log_dir = {LOG_DIR}")
    print(f"   model_dir = {MODEL_DIR}")
    print("=" * 70 + "\n")

    start_time = time.time()

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_STAGE2",
        )

        elapsed = time.time() - start_time

        model.save(STAGE2_FINAL_MODEL_PATH)
        train_env.save(STAGE2_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ 第二阶段训练完成")
        print(f"   用时: {elapsed / 60.0:.2f} 分钟")
        print(f"   最终模型: {STAGE2_FINAL_MODEL_PATH}.zip")
        print(f"   VecNormalize: {STAGE2_VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("⚠️ 检测到 Ctrl+C，正在保存第二阶段中断模型...")
        print("=" * 70 + "\n")

        model.save(STAGE2_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE2_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ 第二阶段中断模型已保存")
        print(f"   模型: {STAGE2_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   VecNormalize: {STAGE2_VECNORM_PATH}")
        print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 5.7 训练后简单评估
    # ------------------------------------------------------------
    try:
        eval_env.obs_rms = train_env.obs_rms
        eval_env.training = False
        eval_env.norm_reward = False

        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=10,
            deterministic=True,
        )

        print("\n" + "=" * 70)
        print("📈 第二阶段当前模型评估结果")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"⚠️ 评估阶段出错，但模型已经保存：{e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 6. 入口
# ============================================================
if __name__ == "__main__":
    continue_train_stage2(extra_timesteps=100_000)