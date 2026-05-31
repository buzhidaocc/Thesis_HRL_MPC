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
# 1. 路径配置：Stage 4
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage4"
MODEL_DIR = "./models_rl_mpc_stage4"
BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ------------------------------------------------------------
# Stage 3 模型路径：使用 Stage 3 final model 作为起点
# ------------------------------------------------------------
STAGE3_MODEL_DIR = "./models_rl_mpc_stage3"

STAGE3_FINAL_MODEL_PATH = os.path.join(
    STAGE3_MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage3_final.zip",
)

STAGE3_BEST_MODEL_PATH = os.path.join(
    STAGE3_MODEL_DIR,
    "best_model",
    "best_model.zip",
)

STAGE3_INTERRUPTED_MODEL_PATH = os.path.join(
    STAGE3_MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage3_interrupted.zip",
)

STAGE3_VECNORM_PATH = os.path.join(
    STAGE3_MODEL_DIR,
    "vec_normalize.pkl",
)


# ------------------------------------------------------------
# Stage 4 保存路径
# ------------------------------------------------------------
STAGE4_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage4_final",
)

STAGE4_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage4_interrupted",
)

STAGE4_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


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

    # 不在这里强行改 success_threshold，避免和环境文件不一致。
    # 请确认 ur5e_dynamic_env.py 中已经设置：
    # self.success_threshold = 0.08

    env = Monitor(env, filename=os.path.join(LOG_DIR, "monitor_train.csv"))
    return env


def make_eval_env():
    env = UR5eDynamicEnv()

    # 同样请确认 ur5e_dynamic_env.py 中 success_threshold = 0.08

    env = Monitor(env, filename=os.path.join(LOG_DIR, "monitor_eval.csv"))
    return env


# ============================================================
# 4. 选择 Stage 3 起点模型
# ============================================================
def choose_stage3_model_path():
    """
    Stage 4 起点建议使用：
        ./models_rl_mpc_stage3/ppo_ur5e_rl_mpc_stage3_final.zip

    因为你之前的批量测试中 Stage 3 final 在 0.10m 阈值下表现稳定。
    """
    if os.path.exists(STAGE3_FINAL_MODEL_PATH):
        print(f"✅ 使用 Stage 3 final model: {STAGE3_FINAL_MODEL_PATH}")
        return STAGE3_FINAL_MODEL_PATH

    if os.path.exists(STAGE3_BEST_MODEL_PATH):
        print(f"⚠️ 未找到 Stage 3 final，使用 Stage 3 best model: {STAGE3_BEST_MODEL_PATH}")
        return STAGE3_BEST_MODEL_PATH

    if os.path.exists(STAGE3_INTERRUPTED_MODEL_PATH):
        print(f"⚠️ 未找到 Stage 3 final/best，使用 Stage 3 interrupted model: {STAGE3_INTERRUPTED_MODEL_PATH}")
        return STAGE3_INTERRUPTED_MODEL_PATH

    raise FileNotFoundError(
        "没有找到 Stage 3 模型。请检查 ./models_rl_mpc_stage3 文件夹。"
    )


# ============================================================
# 5. 设置 PPO 学习率
# ============================================================
def set_optimizer_learning_rate(model, new_lr):
    """
    SB3 加载模型后，直接 model.learning_rate = new_lr
    不一定能完全更新 optimizer，所以这里手动改 optimizer。
    """
    model.learning_rate = new_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 6. Stage 4 继续训练
# ============================================================
def train_stage4(extra_timesteps=50_000):
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = choose_stage3_model_path()

    # ------------------------------------------------------------
    # 6.1 创建训练环境并加载 Stage 3 VecNormalize
    # ------------------------------------------------------------
    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(STAGE3_VECNORM_PATH):
        train_env = VecNormalize.load(STAGE3_VECNORM_PATH, train_env)
        print(f"✅ 加载 Stage 3 VecNormalize: {STAGE3_VECNORM_PATH}")
    else:
        print("⚠️ 未找到 Stage 3 VecNormalize，将重新创建。")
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
    # 6.2 创建评估环境
    # ------------------------------------------------------------
    eval_env = DummyVecEnv([make_eval_env])

    if os.path.exists(STAGE3_VECNORM_PATH):
        eval_env = VecNormalize.load(STAGE3_VECNORM_PATH, eval_env)
        print(f"✅ 评估环境加载 Stage 3 VecNormalize: {STAGE3_VECNORM_PATH}")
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
    # 6.3 加载 PPO 模型
    # ------------------------------------------------------------
    model = PPO.load(
        model_path,
        env=train_env,
        device="cpu",
    )

    # ------------------------------------------------------------
    # 6.4 Stage 4 参数：0.08m 精度提升阶段
    # ------------------------------------------------------------
    # 从 0.10m 收紧到 0.08m，难度进一步增加。
    # 这里保持较小学习率，同时保留少量探索。
    new_lr = 1e-4
    new_ent_coef = 0.003

    model.ent_coef = new_ent_coef
    set_optimizer_learning_rate(model, new_lr)

    print("\n" + "=" * 70)
    print("🔧 Stage 4 PPO 参数")
    print("   请确认 ur5e_dynamic_env.py 中 success_threshold = 0.08")
    print(f"   learning_rate = {new_lr}")
    print(f"   ent_coef      = {model.ent_coef}")
    print(f"   extra_steps   = {extra_timesteps}")
    print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 6.5 回调
    # ------------------------------------------------------------
    success_callback = SuccessRateCallback(
        check_freq=2048,
        window_size=100,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_rl_mpc_stage4_checkpoint",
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
    # 6.6 开始训练
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("🚀 开始 Stage 4 继续训练 RL + MPC")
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
            tb_log_name="PPO_RL_MPC_STAGE4",
        )

        elapsed = time.time() - start_time

        model.save(STAGE4_FINAL_MODEL_PATH)
        train_env.save(STAGE4_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ Stage 4 训练完成")
        print(f"   用时: {elapsed / 60.0:.2f} 分钟")
        print(f"   最终模型: {STAGE4_FINAL_MODEL_PATH}.zip")
        print(f"   VecNormalize: {STAGE4_VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("⚠️ 检测到 Ctrl+C，正在保存 Stage 4 中断模型...")
        print("=" * 70 + "\n")

        model.save(STAGE4_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE4_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ Stage 4 中断模型已保存")
        print(f"   模型: {STAGE4_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   VecNormalize: {STAGE4_VECNORM_PATH}")
        print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 6.7 训练后简单评估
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
        print("📈 Stage 4 当前模型评估结果")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"⚠️ 评估阶段出错，但模型已经保存：{e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 7. 程序入口
# ============================================================
if __name__ == "__main__":
    train_stage4(extra_timesteps=50_000)