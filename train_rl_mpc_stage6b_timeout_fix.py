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
# 1. Path configuration: Stage6b timeout-fix fine-tuning
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage6b_timeout_fix"
MODEL_DIR = "./models_rl_mpc_stage6_obstacle_random"

BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model_stage6b_timeout_fix")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints_stage6b_timeout_fix")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. Existing Stage6 model paths
# ============================================================
STAGE6_CONTINUED_50K_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_50k.zip",
)

STAGE6_CONTINUED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued.zip",
)

STAGE6_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_final.zip",
)

STAGE6_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model",
    "best_model.zip",
)

STAGE6_CONTINUE_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model_continue",
    "best_model.zip",
)

STAGE6_CONTINUE_50K_BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model_continue_50k",
    "best_model.zip",
)

STAGE6_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_interrupted.zip",
)

STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_interrupted.zip",
)

STAGE6_CONTINUED_50K_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_50k_interrupted.zip",
)

STAGE6B_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6b_timeout_fix_final",
)

STAGE6B_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6b_timeout_fix_interrupted",
)

STAGE6_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 3. Callback
# ============================================================
class SuccessRateCallback(BaseCallback):
    def __init__(self, check_freq=2048, window_size=100, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.window_size = window_size

        self.episode_successes = []
        self.episode_reasons = []
        self.episode_obs_amp = []
        self.episode_obs_freq = []
        self.episode_final_dist = []
        self.episode_min_obs = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for done, info in zip(dones, infos):
            if done:
                if "is_success" in info:
                    self.episode_successes.append(float(info["is_success"]))

                if "terminal_reason" in info:
                    self.episode_reasons.append(info["terminal_reason"])

                if "obs_amp" in info:
                    self.episode_obs_amp.append(float(info["obs_amp"]))

                if "obs_freq" in info:
                    self.episode_obs_freq.append(float(info["obs_freq"]))

                if "dist_to_target" in info:
                    self.episode_final_dist.append(float(info["dist_to_target"]))

                if "min_dist_to_arm" in info:
                    self.episode_min_obs.append(float(info["min_dist_to_arm"]))

        if self.n_calls % self.check_freq == 0 and self.episode_successes:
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

            if self.episode_obs_amp:
                recent_amp = self.episode_obs_amp[-self.window_size:]
                self.logger.record("rollout/obs_amp_mean", float(np.mean(recent_amp)))

            if self.episode_obs_freq:
                recent_freq = self.episode_obs_freq[-self.window_size:]
                self.logger.record("rollout/obs_freq_mean", float(np.mean(recent_freq)))

            if self.episode_final_dist:
                recent_dist = self.episode_final_dist[-self.window_size:]
                self.logger.record("rollout/final_dist_mean", float(np.mean(recent_dist)))

            if self.episode_min_obs:
                recent_min_obs = self.episode_min_obs[-self.window_size:]
                self.logger.record("rollout/min_obs_mean", float(np.mean(recent_min_obs)))

            if self.verbose:
                print("\n" + "=" * 70)
                print(f"Stage6b timeout-fix step: {self.num_timesteps}")
                print(f"recent {num_recent} episodes success_rate: {success_rate:.3f}")
                print(
                    f"success: {success_count}, "
                    f"collision: {collision_count}, "
                    f"timeout: {timeout_count}"
                )
                print("=" * 70 + "\n")

        return True


# ============================================================
# 4. Environment
# ============================================================
def make_train_env():
    """
    Stage6b:
        random target
        random obstacle trajectory parameters
        fixed scenario type: lateral crossing

    注意：
        ur5e_dynamic_env.py 已经修改为：
        - w_obs upper bound = 15000
        - distance penalty = 4.0
        - progress reward = 150.0
    """
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=0.08,
        max_steps=360,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_train.csv"),
    )


def make_eval_env():
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=0.08,
        max_steps=360,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_eval.csv"),
    )


# ============================================================
# 5. Model selection
# ============================================================
def choose_stage6_model_path():
    """
    优先从最新的 Stage6 continued 50k 模型开始。
    如果不存在，再依次回退。
    """
    candidates = [
        ("stage6 continued 50k", STAGE6_CONTINUED_50K_MODEL_PATH),
        ("stage6 continued 50k best", STAGE6_CONTINUE_50K_BEST_MODEL_PATH),
        ("stage6 continued", STAGE6_CONTINUED_MODEL_PATH),
        ("stage6 continued best", STAGE6_CONTINUE_BEST_MODEL_PATH),
        ("stage6 final", STAGE6_FINAL_MODEL_PATH),
        ("stage6 best", STAGE6_BEST_MODEL_PATH),
        ("stage6 continued 50k interrupted", STAGE6_CONTINUED_50K_INTERRUPTED_MODEL_PATH),
        ("stage6 continued interrupted", STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH),
        ("stage6 interrupted", STAGE6_INTERRUPTED_MODEL_PATH),
    ]

    for name, path in candidates:
        if os.path.exists(path):
            print(f"✅ Using {name}: {path}")
            return path

    raise FileNotFoundError(
        "No Stage6 model was found. Please check ./models_rl_mpc_stage6_obstacle_random."
    )


# ============================================================
# 6. PPO learning-rate helper
# ============================================================
def set_optimizer_learning_rate(model, new_lr):
    model.learning_rate = new_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 7. Stage6b training
# ============================================================
def train_stage6b_timeout_fix(extra_timesteps=50_000):
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = choose_stage6_model_path()

    # ------------------------------------------------------------
    # 7.1 Train env + VecNormalize
    # ------------------------------------------------------------
    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(STAGE6_VECNORM_PATH):
        train_env = VecNormalize.load(STAGE6_VECNORM_PATH, train_env)
        print(f"✅ Loaded Stage6 VecNormalize: {STAGE6_VECNORM_PATH}")
    else:
        print("⚠️ Stage6 VecNormalize not found. Creating a new one.")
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
    # 7.2 Eval env + VecNormalize
    # ------------------------------------------------------------
    eval_env = DummyVecEnv([make_eval_env])

    if os.path.exists(STAGE6_VECNORM_PATH):
        eval_env = VecNormalize.load(STAGE6_VECNORM_PATH, eval_env)
        print(f"✅ Loaded Stage6 VecNormalize for eval: {STAGE6_VECNORM_PATH}")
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
    # 7.3 Load model
    # ------------------------------------------------------------
    model = PPO.load(
        model_path,
        env=train_env,
        device="cpu",
    )

    # ------------------------------------------------------------
    # 7.4 Fine-tuning hyperparameters
    # ------------------------------------------------------------
    # Stage6b 目标是减少 timeout，不是重新大范围探索。
    # 因此学习率小一点，熵系数也保持较低。
    new_lr = 5e-5
    new_ent_coef = 0.003

    model.ent_coef = new_ent_coef
    set_optimizer_learning_rate(model, new_lr)

    print("\n" + "=" * 70)
    print("🚀 Stage6b timeout-fix RL + MPC training")
    print(f"   load_model      = {model_path}")
    print(f"   extra_timesteps = {extra_timesteps}")
    print(f"   learning_rate   = {new_lr}")
    print(f"   ent_coef        = {model.ent_coef}")
    print("   randomization   = target + obstacle parameters")
    print("   scenario_type   = fixed lateral crossing")
    print("   success_th      = 0.08")
    print("   max_steps       = 360")
    print("   env changes     = stronger target reward + lower w_obs upper bound")
    print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 7.5 Callbacks
    # ------------------------------------------------------------
    callbacks = [
        SuccessRateCallback(
            check_freq=2048,
            window_size=100,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=10_000,
            save_path=CHECKPOINT_DIR,
            name_prefix="ppo_rl_mpc_stage6b_timeout_fix_checkpoint",
            save_replay_buffer=False,
            save_vecnormalize=True,
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=BEST_MODEL_DIR,
            log_path=LOG_DIR,
            eval_freq=10_000,
            n_eval_episodes=20,
            deterministic=True,
            render=False,
        ),
    ]

    # ------------------------------------------------------------
    # 7.6 Learn
    # ------------------------------------------------------------
    start_time = time.time()

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_STAGE6B_TIMEOUT_FIX",
        )

        elapsed = time.time() - start_time

        model.save(STAGE6B_FINAL_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ Stage6b timeout-fix training finished")
        print(f"   elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"   model           = {STAGE6B_FINAL_MODEL_PATH}.zip")
        print(f"   vecnormalize    = {STAGE6_VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("⚠️ Stage6b timeout-fix training interrupted, saving...")
        print("=" * 70 + "\n")

        model.save(STAGE6B_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("✅ Stage6b interrupted model saved")
        print(f"   model        = {STAGE6B_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   vecnormalize = {STAGE6_VECNORM_PATH}")
        print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # 7.7 Evaluation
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
        print("📈 Stage6b timeout-fix evaluation")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"⚠️ Evaluation failed, but model has been saved: {e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 8. Main
# ============================================================
if __name__ == "__main__":
    train_stage6b_timeout_fix(extra_timesteps=50_000)