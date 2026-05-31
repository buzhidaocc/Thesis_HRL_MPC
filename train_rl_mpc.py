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
LOG_DIR = "./logs_rl_mpc_100k"
MODEL_DIR = "./models_rl_mpc_100k"
BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "ppo_ur5e_rl_mpc_100k_final")
INTERRUPTED_MODEL_PATH = os.path.join(MODEL_DIR, "ppo_ur5e_rl_mpc_interrupted")
VECNORM_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")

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
# 4. 训练函数
# ============================================================
def train_100k():
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    # ------------------------------------------------------------
    # 4.1 创建训练环境
    # ------------------------------------------------------------
    train_env = DummyVecEnv([make_train_env])

    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    # ------------------------------------------------------------
    # 4.2 创建评估环境
    # ------------------------------------------------------------
    eval_env = DummyVecEnv([make_eval_env])

    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
    )

    # 评估环境使用训练环境的归一化统计
    eval_env.obs_rms = train_env.obs_rms
    eval_env.training = False
    eval_env.norm_reward = False

    # ------------------------------------------------------------
    # 4.3 PPO 模型配置
    # ------------------------------------------------------------
    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        net_arch=dict(
            pi=[256, 256],
            vf=[256, 256],
        ),
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.03,
        policy_kwargs=policy_kwargs,
        tensorboard_log=LOG_DIR,
        verbose=1,
        seed=seed,
        device="auto",
    )

    # ------------------------------------------------------------
    # 4.4 回调
    # ------------------------------------------------------------
    success_callback = SuccessRateCallback(
        check_freq=2048,
        window_size=100,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_rl_mpc_100k_checkpoint",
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
    # 4.5 开始训练
    # ------------------------------------------------------------
    total_timesteps = 100_000

    print("\n" + "=" * 70)
    print("🚀 开始训练 RL + MPC 动态避障策略")
    print(f"   total_timesteps = {total_timesteps}")
    print(f"   log_dir = {LOG_DIR}")
    print(f"   model_dir = {MODEL_DIR}")
    print("=" * 70 + "\n")

    start_time = time.time()

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
            tb_log_name="PPO_RL_MPC_100K",
        )

        elapsed = time.time() - start_time

        model.save(FINAL_MODEL_PATH)
        train_env.save(VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ 10万步训练完成")
        print(f"   用时: {elapsed / 60.0:.2f} 分钟")
        print(f"   最终模型: {FINAL_MODEL_PATH}.zip")
        print(f"   VecNormalize: {VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("⚠️ 检测到 Ctrl+C，中断训练，正在保存当前模型...")
        print("=" * 70 + "\n")

        model.save(INTERRUPTED_MODEL_PATH)
        train_env.save(VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ 中断模型已保存")
        print(f"   模型: {INTERRUPTED_MODEL_PATH}.zip")
        print(f"   VecNormalize: {VECNORM_PATH}")
        print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 4.6 简单评估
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
        print("📈 当前模型评估结果")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"⚠️ 评估阶段出错，但模型已经保存：{e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 5. 从 checkpoint 继续训练，可选
# ============================================================
def continue_train(
    model_path="./models_rl_mpc_100k/ppo_ur5e_rl_mpc_100k_final.zip",
    vecnorm_path="./models_rl_mpc_100k/vec_normalize.pkl",
    extra_timesteps=50_000,
):
    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(vecnorm_path):
        train_env = VecNormalize.load(vecnorm_path, train_env)
        train_env.training = True
        train_env.norm_reward = True
    else:
        train_env = VecNormalize(
            train_env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=0.99,
        )

    model = PPO.load(
        model_path,
        env=train_env,
        device="auto",
    )

    success_callback = SuccessRateCallback(
        check_freq=2048,
        window_size=100,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_rl_mpc_continue_checkpoint",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    print("\n" + "=" * 70)
    print("🔁 继续训练 RL + MPC 模型")
    print(f"   load model: {model_path}")
    print(f"   extra_timesteps: {extra_timesteps}")
    print("=" * 70 + "\n")

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=[success_callback, checkpoint_callback],
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_continue",
        )

        continue_model_path = os.path.join(
            MODEL_DIR,
            "ppo_ur5e_rl_mpc_continue_final",
        )

        model.save(continue_model_path)
        train_env.save(VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ 继续训练完成")
        print(f"   模型保存到: {continue_model_path}.zip")
        print(f"   VecNormalize: {VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n⚠️ 继续训练被中断，正在保存当前模型...")
        model.save(INTERRUPTED_MODEL_PATH)
        train_env.save(VECNORM_PATH)
        print(f"✅ 已保存: {INTERRUPTED_MODEL_PATH}.zip")

    train_env.close()


# ============================================================
# 6. 程序入口
# ============================================================
if __name__ == "__main__":
    train_100k()

    # 如果想继续训练，注释上面的 train_100k()，打开下面这一行：
    # continue_train()