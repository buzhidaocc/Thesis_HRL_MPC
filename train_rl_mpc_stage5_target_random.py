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
# 1. 路径配置：Stage5 target random
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage5_target_random"
MODEL_DIR = "./models_rl_mpc_stage5_target_random"
BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. Stage4 起点模型
# ============================================================
STAGE4_MODEL_DIR = "./models_rl_mpc_stage4"

STAGE4_FINAL_MODEL_PATH = os.path.join(
    STAGE4_MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage4_final.zip",
)

STAGE4_BEST_MODEL_PATH = os.path.join(
    STAGE4_MODEL_DIR,
    "best_model",
    "best_model.zip",
)

STAGE4_INTERRUPTED_MODEL_PATH = os.path.join(
    STAGE4_MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage4_interrupted.zip",
)

STAGE4_VECNORM_PATH = os.path.join(
    STAGE4_MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 3. Stage5 保存路径
# ============================================================
STAGE5_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage5_target_random_final",
)

STAGE5_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage5_target_random_interrupted",
)

STAGE5_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 4. 自定义回调：统计成功率、碰撞率、超时率
# ============================================================
class SuccessRateCallback(BaseCallback):
    def __init__(self, check_freq=2048, window_size=100, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.window_size = window_size

        self.episode_successes = []
        self.episode_reasons = []

        self.episode_target_x = []
        self.episode_target_y = []
        self.episode_target_z = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for done, info in zip(dones, infos):
            if done:
                if "is_success" in info:
                    self.episode_successes.append(float(info["is_success"]))

                if "terminal_reason" in info:
                    self.episode_reasons.append(info["terminal_reason"])

                if "target_pos" in info:
                    p_target = np.asarray(info["target_pos"], dtype=float).flatten()
                    if p_target.shape[0] >= 3:
                        self.episode_target_x.append(float(p_target[0]))
                        self.episode_target_y.append(float(p_target[1]))
                        self.episode_target_z.append(float(p_target[2]))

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

            if len(self.episode_target_x) > 0:
                recent_x = self.episode_target_x[-self.window_size:]
                recent_y = self.episode_target_y[-self.window_size:]
                recent_z = self.episode_target_z[-self.window_size:]

                self.logger.record("rollout/target_x_mean", float(np.mean(recent_x)))
                self.logger.record("rollout/target_y_mean", float(np.mean(recent_y)))
                self.logger.record("rollout/target_z_mean", float(np.mean(recent_z)))

            if self.verbose:
                print("\n" + "=" * 70)
                print(f"📊 Stage5 target-random step: {self.num_timesteps}")
                print(f"   最近{num_recent}回合 success_rate: {success_rate:.3f}")
                print(
                    f"   success: {success_count}, "
                    f"collision: {collision_count}, "
                    f"timeout: {timeout_count}"
                )
                print("=" * 70 + "\n")

        return True


# ============================================================
# 5. 创建训练/评估环境
# ============================================================
def make_train_env():
    """
    Stage5：只随机目标点。

    randomize_target=True
    randomize_obstacle=False
    randomize_scenario=False

    障碍物仍保持固定正弦轨迹：
        x = 0.4
        y = 0.2 * sin(1.5t)
        z = 0.4
    """
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=False,
        randomize_scenario=False,
        success_threshold=0.08,
        max_steps=320,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_train.csv"),
    )


def make_eval_env():
    """
    评估环境与训练环境保持一致：
    只随机目标点，不随机障碍物参数和场景类型。
    """
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=False,
        randomize_scenario=False,
        success_threshold=0.08,
        max_steps=320,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_eval.csv"),
    )


# ============================================================
# 6. 选择 Stage4 起点模型
# ============================================================
def choose_stage4_model_path():
    """
    优先加载 Stage4 final model。
    你之前 Stage4 final model 在 0.08m 阈值下表现最好。
    """
    if os.path.exists(STAGE4_FINAL_MODEL_PATH):
        print(f"✅ 使用 Stage4 final model: {STAGE4_FINAL_MODEL_PATH}")
        return STAGE4_FINAL_MODEL_PATH

    if os.path.exists(STAGE4_BEST_MODEL_PATH):
        print(f"⚠️ 未找到 Stage4 final，使用 Stage4 best model: {STAGE4_BEST_MODEL_PATH}")
        return STAGE4_BEST_MODEL_PATH

    if os.path.exists(STAGE4_INTERRUPTED_MODEL_PATH):
        print(
            "⚠️ 未找到 Stage4 final/best，"
            f"使用 Stage4 interrupted model: {STAGE4_INTERRUPTED_MODEL_PATH}"
        )
        return STAGE4_INTERRUPTED_MODEL_PATH

    raise FileNotFoundError(
        "没有找到 Stage4 模型，请检查 ./models_rl_mpc_stage4 文件夹。"
    )


# ============================================================
# 7. 设置 PPO 学习率
# ============================================================
def set_optimizer_learning_rate(model, new_lr):
    """
    SB3 加载模型后，直接 model.learning_rate = new_lr
    不一定完全更新 optimizer，所以这里手动改 optimizer。
    """
    model.learning_rate = new_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 8. Stage5 训练函数
# ============================================================
def train_stage5_target_random(extra_timesteps=100_000):
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = choose_stage4_model_path()

    # ------------------------------------------------------------
    # 8.1 创建训练环境并加载 Stage4 VecNormalize
    # ------------------------------------------------------------
    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(STAGE4_VECNORM_PATH):
        train_env = VecNormalize.load(STAGE4_VECNORM_PATH, train_env)
        print(f"✅ 加载 Stage4 VecNormalize: {STAGE4_VECNORM_PATH}")
    else:
        print("⚠️ 未找到 Stage4 VecNormalize，将重新创建。")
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
    # 8.2 创建评估环境
    # ------------------------------------------------------------
    eval_env = DummyVecEnv([make_eval_env])

    if os.path.exists(STAGE4_VECNORM_PATH):
        eval_env = VecNormalize.load(STAGE4_VECNORM_PATH, eval_env)
        print(f"✅ 评估环境加载 Stage4 VecNormalize: {STAGE4_VECNORM_PATH}")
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
    # 8.3 加载 PPO 模型
    # ------------------------------------------------------------
    model = PPO.load(
        model_path,
        env=train_env,
        device="cpu",
    )

    # ------------------------------------------------------------
    # 8.4 Stage5 参数
    # ------------------------------------------------------------
    # 只随机目标点，比 Stage4 难度略高。
    # 学习率稍小，保留一点探索。
    new_lr = 7e-5
    new_ent_coef = 0.004

    model.ent_coef = new_ent_coef
    set_optimizer_learning_rate(model, new_lr)

    print("\n" + "=" * 70)
    print("🚀 Stage5 target-random RL + MPC training")
    print(f"   load_model      = {model_path}")
    print(f"   extra_timesteps = {extra_timesteps}")
    print(f"   learning_rate   = {new_lr}")
    print(f"   ent_coef        = {model.ent_coef}")
    print("   randomization   = target only")
    print("   obstacle        = fixed sinusoidal trajectory")
    print("   scenario_type   = fixed lateral crossing")
    print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 8.5 回调函数
    # ------------------------------------------------------------
    success_callback = SuccessRateCallback(
        check_freq=2048,
        window_size=100,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_rl_mpc_stage5_target_random_checkpoint",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=BEST_MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=10_000,
        n_eval_episodes=20,
        deterministic=True,
        render=False,
    )

    callbacks = [
        success_callback,
        checkpoint_callback,
        eval_callback,
    ]

    # ------------------------------------------------------------
    # 8.6 开始训练
    # ------------------------------------------------------------
    start_time = time.time()

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_STAGE5_TARGET_RANDOM",
        )

        elapsed = time.time() - start_time

        model.save(STAGE5_FINAL_MODEL_PATH)
        train_env.save(STAGE5_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ Stage5 target-random training finished")
        print(f"   elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"   model           = {STAGE5_FINAL_MODEL_PATH}.zip")
        print(f"   vecnormalize    = {STAGE5_VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("⚠️ Stage5 target-random training interrupted, saving...")
        print("=" * 70 + "\n")

        model.save(STAGE5_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE5_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ Stage5 interrupted model saved")
        print(f"   model        = {STAGE5_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   vecnormalize = {STAGE5_VECNORM_PATH}")
        print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 8.7 训练后简单评估
    # ------------------------------------------------------------
    try:
        eval_env.obs_rms = train_env.obs_rms
        eval_env.training = False
        eval_env.norm_reward = False

        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=20,
            deterministic=True,
            render=False,
        )

        print("\n" + "=" * 70)
        print("📈 Stage5 target-random evaluation")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"⚠️ 评估阶段出错，但模型已经保存：{e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 9. 程序入口
# ============================================================
if __name__ == "__main__":
    train_stage5_target_random(extra_timesteps=100_000)