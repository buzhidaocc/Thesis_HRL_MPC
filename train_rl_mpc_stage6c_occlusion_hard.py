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
# 1. Path configuration: Stage6c occlusion hard training
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage6c_occlusion_hard"
MODEL_DIR = "./models_rl_mpc_stage6_obstacle_random"

BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model_stage6c_occlusion_hard")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints_stage6c_occlusion_hard")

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

STAGE6B_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6b_timeout_fix_final.zip",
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


# ============================================================
# 3. Stage6c save paths
# ============================================================
STAGE6C_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6c_occlusion_hard_final",
)

STAGE6C_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6c_occlusion_hard_interrupted",
)

STAGE6_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 4. Occlusion hard-region setting
# ============================================================
# 失败样本主要集中在 target_y > 0.10。
# 该区域更可能让动态红球处于机械臂到目标点的运动通道中，
# 因此这里将其定义为 occlusion hard region。
HARD_TARGET_X_RANGE = (0.38, 0.56)
HARD_TARGET_Y_RANGE = (0.08, 0.22)
HARD_TARGET_Z_RANGE = (0.30, 0.52)

SUCCESS_THRESHOLD = 0.08
MAX_STEPS = 360


# ============================================================
# 5. Callback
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

                if "target_pos" in info:
                    p_target = np.asarray(info["target_pos"], dtype=float).flatten()
                    if p_target.shape[0] >= 3:
                        self.episode_target_x.append(float(p_target[0]))
                        self.episode_target_y.append(float(p_target[1]))
                        self.episode_target_z.append(float(p_target[2]))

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

            if self.episode_target_x:
                tx = self.episode_target_x[-self.window_size:]
                ty = self.episode_target_y[-self.window_size:]
                tz = self.episode_target_z[-self.window_size:]

                self.logger.record("rollout/target_x_mean", float(np.mean(tx)))
                self.logger.record("rollout/target_y_mean", float(np.mean(ty)))
                self.logger.record("rollout/target_z_mean", float(np.mean(tz)))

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
                print("\n" + "=" * 80)
                print(f"Stage6c occlusion-hard step: {self.num_timesteps}")
                print(f"recent {num_recent} episodes success_rate: {success_rate:.3f}")
                print(
                    f"success: {success_count}, "
                    f"collision: {collision_count}, "
                    f"timeout: {timeout_count}"
                )

                if self.episode_target_y:
                    recent_y = self.episode_target_y[-self.window_size:]
                    print(
                        f"target_y recent mean: {np.mean(recent_y):.3f}, "
                        f"min: {np.min(recent_y):.3f}, "
                        f"max: {np.max(recent_y):.3f}"
                    )

                if self.episode_final_dist:
                    recent_dist = self.episode_final_dist[-self.window_size:]
                    print(f"final_dist recent mean: {np.mean(recent_dist):.3f}")

                if self.episode_min_obs:
                    recent_min_obs = self.episode_min_obs[-self.window_size:]
                    print(f"min_obs recent mean: {np.mean(recent_min_obs):.3f}")

                print("=" * 80 + "\n")

        return True


# ============================================================
# 6. Environment creation
# ============================================================
def _configure_occlusion_hard_region(env):
    """
    只在训练脚本中覆盖目标点采样范围。
    不修改 ur5e_dynamic_env.py，方便后续继续做完整范围测试。
    """
    env.target_x_range = HARD_TARGET_X_RANGE
    env.target_y_range = HARD_TARGET_Y_RANGE
    env.target_z_range = HARD_TARGET_Z_RANGE
    return env


def make_train_env():
    """
    Stage6c occlusion hard:
        - target is sampled in positive-y occlusion hard region
        - obstacle trajectory parameters are randomized
        - scenario type remains fixed lateral crossing
    """
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=SUCCESS_THRESHOLD,
        max_steps=MAX_STEPS,
    )

    env = _configure_occlusion_hard_region(env)

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_train.csv"),
    )


def make_eval_env():
    """
    Eval during training also uses occlusion hard region.
    After training, run separate tests on:
        1. full Stage6 target range
        2. occlusion hard target range
    """
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=SUCCESS_THRESHOLD,
        max_steps=MAX_STEPS,
    )

    env = _configure_occlusion_hard_region(env)

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_eval.csv"),
    )


# ============================================================
# 7. Model selection
# ============================================================
def choose_start_model_path():
    """
    Stage6c 建议从 Stage6 continued_50k 开始，而不是 Stage6b。
    Stage6b 没有明显降低 timeout，所以这里只把它作为 fallback。
    """
    candidates = [
        ("stage6 continued 50k final", STAGE6_CONTINUED_50K_MODEL_PATH),
        ("stage6 continued 50k best", STAGE6_CONTINUE_50K_BEST_MODEL_PATH),
        ("stage6 continued final", STAGE6_CONTINUED_MODEL_PATH),
        ("stage6 continued best", STAGE6_CONTINUE_BEST_MODEL_PATH),
        ("stage6 final", STAGE6_FINAL_MODEL_PATH),
        ("stage6 best", STAGE6_BEST_MODEL_PATH),
        ("stage6b timeout-fix final", STAGE6B_FINAL_MODEL_PATH),
        ("stage6 continued 50k interrupted", STAGE6_CONTINUED_50K_INTERRUPTED_MODEL_PATH),
        ("stage6 continued interrupted", STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH),
        ("stage6 interrupted", STAGE6_INTERRUPTED_MODEL_PATH),
    ]

    for name, path in candidates:
        if os.path.exists(path):
            print(f"✅ Using start model: {name}: {path}")
            return path

    raise FileNotFoundError(
        "No Stage6 model found. Please check ./models_rl_mpc_stage6_obstacle_random."
    )


# ============================================================
# 8. PPO learning-rate helper
# ============================================================
def set_optimizer_learning_rate(model, new_lr):
    model.learning_rate = new_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 9. Stage6c training
# ============================================================
def train_stage6c_occlusion_hard(extra_timesteps=50_000):
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = choose_start_model_path()

    # ------------------------------------------------------------
    # 9.1 Train env + VecNormalize
    # ------------------------------------------------------------
    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(STAGE6_VECNORM_PATH):
        train_env = VecNormalize.load(STAGE6_VECNORM_PATH, train_env)
        print(f"✅ Loaded VecNormalize: {STAGE6_VECNORM_PATH}")
    else:
        print("⚠️ VecNormalize not found. Creating a new one.")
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
    # 9.2 Eval env + VecNormalize
    # ------------------------------------------------------------
    eval_env = DummyVecEnv([make_eval_env])

    if os.path.exists(STAGE6_VECNORM_PATH):
        eval_env = VecNormalize.load(STAGE6_VECNORM_PATH, eval_env)
        print(f"✅ Loaded VecNormalize for eval: {STAGE6_VECNORM_PATH}")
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
    # 9.3 Load PPO model
    # ------------------------------------------------------------
    model = PPO.load(
        model_path,
        env=train_env,
        device="cpu",
    )

    # ------------------------------------------------------------
    # 9.4 Fine-tuning hyperparameters
    # ------------------------------------------------------------
    # 遮挡困难区域补训，不建议大学习率。
    # 保持小步更新，避免破坏原有完整范围策略。
    new_lr = 5e-5
    new_ent_coef = 0.003

    model.ent_coef = new_ent_coef
    set_optimizer_learning_rate(model, new_lr)

    print("\n" + "=" * 80)
    print("🚀 Stage6c occlusion-hard training")
    print(f"   load_model      = {model_path}")
    print(f"   extra_timesteps = {extra_timesteps}")
    print(f"   learning_rate   = {new_lr}")
    print(f"   ent_coef        = {model.ent_coef}")
    print(f"   success_th      = {SUCCESS_THRESHOLD}")
    print(f"   max_steps       = {MAX_STEPS}")
    print("   randomization   = occlusion-hard positive-y target + obstacle parameters")
    print("   scenario_type   = fixed lateral crossing")
    print(f"   target_x_range  = {HARD_TARGET_X_RANGE}")
    print(f"   target_y_range  = {HARD_TARGET_Y_RANGE}")
    print(f"   target_z_range  = {HARD_TARGET_Z_RANGE}")
    print("=" * 80 + "\n")

    # ------------------------------------------------------------
    # 9.5 Callbacks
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
            name_prefix="ppo_rl_mpc_stage6c_occlusion_hard_checkpoint",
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
    # 9.6 Learn
    # ------------------------------------------------------------
    start_time = time.time()

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_STAGE6C_OCCLUSION_HARD",
        )

        elapsed = time.time() - start_time

        model.save(STAGE6C_FINAL_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 80)
        print("✅ Stage6c occlusion-hard training finished")
        print(f"   elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"   model           = {STAGE6C_FINAL_MODEL_PATH}.zip")
        print(f"   vecnormalize    = {STAGE6_VECNORM_PATH}")
        print("=" * 80 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 80)
        print("⚠️ Stage6c occlusion-hard training interrupted, saving...")
        print("=" * 80 + "\n")

        model.save(STAGE6C_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 80)
        print("✅ Stage6c interrupted model saved")
        print(f"   model        = {STAGE6C_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   vecnormalize = {STAGE6_VECNORM_PATH}")
        print("=" * 80 + "\n")

    # ------------------------------------------------------------
    # 9.7 Evaluation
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

        print("\n" + "=" * 80)
        print("📈 Stage6c occlusion-hard evaluation")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"⚠️ Evaluation failed, but model has been saved: {e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 10. Main
# ============================================================
if __name__ == "__main__":
    train_stage6c_occlusion_hard(extra_timesteps=50_000)