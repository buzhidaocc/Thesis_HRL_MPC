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
# 1. Stage6d mixed-hard path configuration
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage6d_mixed_hard"
MODEL_DIR = "./models_rl_mpc_stage6d_mixed_hard"
BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. Clean Stage6 starting point
# ============================================================
START_MODEL_PATH = "./final_models/stage6_clean/stage6_clean_model.zip"
START_VECNORM_PATH = "./final_models/stage6_clean/stage6_clean_vecnormalize.pkl"


# ============================================================
# 3. Stage6d save paths
# ============================================================
STAGE6D_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage6d_mixed_hard_final",
)

STAGE6D_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage6d_mixed_hard_interrupted",
)

STAGE6D_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 4. Stage6d task setting
# ============================================================
SUCCESS_THRESHOLD = 0.08
MAX_STEPS = 360

# 70% 完整 Stage6 范围
FULL_TARGET_X_RANGE = (0.35, 0.58)
FULL_TARGET_Y_RANGE = (-0.22, 0.22)
FULL_TARGET_Z_RANGE = (0.30, 0.52)

# 30% 遮挡困难区域
HARD_TARGET_X_RANGE = (0.38, 0.56)
HARD_TARGET_Y_RANGE = (0.08, 0.22)
HARD_TARGET_Z_RANGE = (0.30, 0.52)

# hard region 采样概率
HARD_REGION_PROB = 0.30


# ============================================================
# 5. Mixed-hard environment wrapper
# ============================================================
class MixedHardUR5eEnv(UR5eDynamicEnv):
    """
    Stage6d mixed-hard environment.

    每个 episode reset 时：
        70% 概率使用完整 Stage6 目标范围
        30% 概率使用正 y 遮挡困难区域

    其他设置保持 Stage6：
        randomize_target=True
        randomize_obstacle=True
        randomize_scenario=False
        success_threshold=0.08
        max_steps=360

    注意：
        ur5e_dynamic_env.py 必须是 Stage6 clean 版本：
        w_obs upper = 20000
        distance penalty = 3.0
        progress reward = 120.0
    """

    def __init__(self, hard_region_prob=0.30):
        super().__init__(
            randomize_target=True,
            randomize_obstacle=True,
            randomize_scenario=False,
            success_threshold=SUCCESS_THRESHOLD,
            max_steps=MAX_STEPS,
        )

        self.hard_region_prob = float(hard_region_prob)
        self.current_region_name = "unknown"

    def _set_full_region(self):
        self.target_x_range = FULL_TARGET_X_RANGE
        self.target_y_range = FULL_TARGET_Y_RANGE
        self.target_z_range = FULL_TARGET_Z_RANGE
        self.current_region_name = "full"

    def _set_hard_region(self):
        self.target_x_range = HARD_TARGET_X_RANGE
        self.target_y_range = HARD_TARGET_Y_RANGE
        self.target_z_range = HARD_TARGET_Z_RANGE
        self.current_region_name = "occlusion_hard"

    def reset(self, seed=None, options=None):
        # 使用 gymnasium 的 np_random。reset 前如果还没初始化，则父类 reset 会初始化。
        # 这里先用 np.random 作为 fallback，避免极端情况下 self.np_random 尚未创建。
        rng_value = np.random.rand()
        if hasattr(self, "np_random") and self.np_random is not None:
            rng_value = float(self.np_random.random())

        if rng_value < self.hard_region_prob:
            self._set_hard_region()
        else:
            self._set_full_region()

        obs, info = super().reset(seed=seed, options=options)

        info["region_name"] = self.current_region_name
        info["hard_region_prob"] = self.hard_region_prob
        info["target_x_range"] = self.target_x_range
        info["target_y_range"] = self.target_y_range
        info["target_z_range"] = self.target_z_range

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        info["region_name"] = self.current_region_name
        info["hard_region_prob"] = self.hard_region_prob
        info["target_x_range"] = self.target_x_range
        info["target_y_range"] = self.target_y_range
        info["target_z_range"] = self.target_z_range

        return obs, reward, terminated, truncated, info


# ============================================================
# 6. Callback
# ============================================================
class SuccessRateCallback(BaseCallback):
    def __init__(self, check_freq=2048, window_size=100, verbose=1):
        super().__init__(verbose)

        self.check_freq = check_freq
        self.window_size = window_size

        self.episode_successes = []
        self.episode_reasons = []
        self.episode_regions = []

        self.episode_target_x = []
        self.episode_target_y = []
        self.episode_target_z = []

        self.episode_final_dist = []
        self.episode_min_obs = []

        self.episode_obs_amp = []
        self.episode_obs_freq = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for done, info in zip(dones, infos):
            if done:
                if "is_success" in info:
                    self.episode_successes.append(float(info["is_success"]))

                if "terminal_reason" in info:
                    self.episode_reasons.append(info["terminal_reason"])

                self.episode_regions.append(info.get("region_name", "unknown"))

                if "target_pos" in info:
                    p_target = np.asarray(info["target_pos"], dtype=float).flatten()
                    if p_target.shape[0] >= 3:
                        self.episode_target_x.append(float(p_target[0]))
                        self.episode_target_y.append(float(p_target[1]))
                        self.episode_target_z.append(float(p_target[2]))

                if "dist_to_target" in info:
                    self.episode_final_dist.append(float(info["dist_to_target"]))

                if "min_dist_to_arm" in info:
                    self.episode_min_obs.append(float(info["min_dist_to_arm"]))

                if "obs_amp" in info:
                    self.episode_obs_amp.append(float(info["obs_amp"]))

                if "obs_freq" in info:
                    self.episode_obs_freq.append(float(info["obs_freq"]))

        if self.n_calls % self.check_freq == 0 and self.episode_successes:
            recent_successes = self.episode_successes[-self.window_size:]
            recent_reasons = self.episode_reasons[-self.window_size:]
            recent_regions = self.episode_regions[-self.window_size:]

            num_recent = len(recent_successes)
            success_rate = float(np.mean(recent_successes))

            success_count = recent_reasons.count("success")
            collision_count = recent_reasons.count("collision")
            timeout_count = recent_reasons.count("timeout")

            hard_count = recent_regions.count("occlusion_hard")
            full_count = recent_regions.count("full")

            self.logger.record("rollout/success_rate_custom", success_rate)
            self.logger.record("rollout/success_count_recent", success_count)
            self.logger.record("rollout/collision_count_recent", collision_count)
            self.logger.record("rollout/timeout_count_recent", timeout_count)
            self.logger.record("rollout/full_region_count_recent", full_count)
            self.logger.record("rollout/hard_region_count_recent", hard_count)

            if self.episode_target_y:
                recent_x = self.episode_target_x[-self.window_size:]
                recent_y = self.episode_target_y[-self.window_size:]
                recent_z = self.episode_target_z[-self.window_size:]

                self.logger.record("rollout/target_x_mean", float(np.mean(recent_x)))
                self.logger.record("rollout/target_y_mean", float(np.mean(recent_y)))
                self.logger.record("rollout/target_z_mean", float(np.mean(recent_z)))

            if self.episode_final_dist:
                recent_dist = self.episode_final_dist[-self.window_size:]
                self.logger.record("rollout/final_dist_mean", float(np.mean(recent_dist)))

            if self.episode_min_obs:
                recent_min_obs = self.episode_min_obs[-self.window_size:]
                self.logger.record("rollout/min_obs_mean", float(np.mean(recent_min_obs)))

            if self.episode_obs_amp:
                recent_amp = self.episode_obs_amp[-self.window_size:]
                self.logger.record("rollout/obs_amp_mean", float(np.mean(recent_amp)))

            if self.episode_obs_freq:
                recent_freq = self.episode_obs_freq[-self.window_size:]
                self.logger.record("rollout/obs_freq_mean", float(np.mean(recent_freq)))

            if self.verbose:
                print("\n" + "=" * 80)
                print(f"Stage6d mixed-hard step: {self.num_timesteps}")
                print(f"recent {num_recent} episodes success_rate: {success_rate:.3f}")
                print(
                    f"success: {success_count}, "
                    f"collision: {collision_count}, "
                    f"timeout: {timeout_count}"
                )
                print(f"regions: full={full_count}, hard={hard_count}")

                if self.episode_target_y:
                    recent_y = self.episode_target_y[-self.window_size:]
                    print(
                        f"target_y recent mean={np.mean(recent_y):.3f}, "
                        f"min={np.min(recent_y):.3f}, "
                        f"max={np.max(recent_y):.3f}"
                    )

                if self.episode_final_dist:
                    recent_dist = self.episode_final_dist[-self.window_size:]
                    print(f"final_dist recent mean={np.mean(recent_dist):.3f}")

                if self.episode_min_obs:
                    recent_min_obs = self.episode_min_obs[-self.window_size:]
                    print(f"min_obs recent mean={np.mean(recent_min_obs):.3f}")

                print("=" * 80 + "\n")

        return True


# ============================================================
# 7. Environment creation
# ============================================================
def make_train_env():
    env = MixedHardUR5eEnv(
        hard_region_prob=HARD_REGION_PROB,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_train.csv"),
    )


def make_eval_env():
    env = MixedHardUR5eEnv(
        hard_region_prob=HARD_REGION_PROB,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_eval.csv"),
    )


# ============================================================
# 8. PPO learning-rate helper
# ============================================================
def set_optimizer_learning_rate(model, new_lr):
    model.learning_rate = new_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 9. Sanity checks
# ============================================================
def sanity_check_start_files():
    if not os.path.exists(START_MODEL_PATH):
        raise FileNotFoundError(
            f"Start model not found:\n{START_MODEL_PATH}\n"
            "请先确认 final_models/stage6_clean/stage6_clean_model.zip 是否存在。"
        )

    if not os.path.exists(START_VECNORM_PATH):
        raise FileNotFoundError(
            f"Start VecNormalize not found:\n{START_VECNORM_PATH}\n"
            "请先确认 final_models/stage6_clean/stage6_clean_vecnormalize.pkl 是否存在。"
        )

    print(f"✅ Start model found: {START_MODEL_PATH}")
    print(f"✅ Start VecNormalize found: {START_VECNORM_PATH}")


# ============================================================
# 10. Stage6d training
# ============================================================
def train_stage6d_mixed_hard(extra_timesteps=50_000):
    sanity_check_start_files()

    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    # ------------------------------------------------------------
    # 10.1 Train env + VecNormalize
    # ------------------------------------------------------------
    train_env = DummyVecEnv([make_train_env])

    train_env = VecNormalize.load(
        START_VECNORM_PATH,
        train_env,
    )
    train_env.training = True
    train_env.norm_reward = True

    print(f"✅ Loaded start VecNormalize: {START_VECNORM_PATH}")

    # ------------------------------------------------------------
    # 10.2 Eval env + VecNormalize
    # ------------------------------------------------------------
    eval_env = DummyVecEnv([make_eval_env])

    eval_env = VecNormalize.load(
        START_VECNORM_PATH,
        eval_env,
    )
    eval_env.training = False
    eval_env.norm_reward = False
    eval_env.obs_rms = train_env.obs_rms

    print(f"✅ Loaded start VecNormalize for eval: {START_VECNORM_PATH}")

    # ------------------------------------------------------------
    # 10.3 Load PPO model
    # ------------------------------------------------------------
    model = PPO.load(
        START_MODEL_PATH,
        env=train_env,
        device="cpu",
    )

    # ------------------------------------------------------------
    # 10.4 Fine-tuning hyperparameters
    # ------------------------------------------------------------
    new_lr = 3e-5
    new_ent_coef = 0.002

    model.ent_coef = new_ent_coef
    set_optimizer_learning_rate(model, new_lr)

    print("\n" + "=" * 80)
    print("🚀 Stage6d mixed-hard training")
    print(f"   start_model      = {START_MODEL_PATH}")
    print(f"   start_vecnorm    = {START_VECNORM_PATH}")
    print(f"   save_dir         = {MODEL_DIR}")
    print(f"   extra_timesteps  = {extra_timesteps}")
    print(f"   learning_rate    = {new_lr}")
    print(f"   ent_coef         = {model.ent_coef}")
    print(f"   success_th       = {SUCCESS_THRESHOLD}")
    print(f"   max_steps        = {MAX_STEPS}")
    print(f"   hard_region_prob = {HARD_REGION_PROB}")
    print("   randomization    = target + obstacle parameters")
    print("   scenario_type    = fixed lateral crossing")
    print(f"   full_x_range     = {FULL_TARGET_X_RANGE}")
    print(f"   full_y_range     = {FULL_TARGET_Y_RANGE}")
    print(f"   full_z_range     = {FULL_TARGET_Z_RANGE}")
    print(f"   hard_x_range     = {HARD_TARGET_X_RANGE}")
    print(f"   hard_y_range     = {HARD_TARGET_Y_RANGE}")
    print(f"   hard_z_range     = {HARD_TARGET_Z_RANGE}")
    print("=" * 80 + "\n")

    # ------------------------------------------------------------
    # 10.5 Callbacks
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
            name_prefix="stage6d_mixed_hard_checkpoint",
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
    # 10.6 Learn
    # ------------------------------------------------------------
    start_time = time.time()

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_STAGE6D_MIXED_HARD",
        )

        elapsed = time.time() - start_time

        model.save(STAGE6D_FINAL_MODEL_PATH)
        train_env.save(STAGE6D_VECNORM_PATH)

        print("\n" + "=" * 80)
        print("✅ Stage6d mixed-hard training finished")
        print(f"   elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"   model           = {STAGE6D_FINAL_MODEL_PATH}.zip")
        print(f"   vecnormalize    = {STAGE6D_VECNORM_PATH}")
        print("=" * 80 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 80)
        print("⚠️ Stage6d mixed-hard training interrupted, saving...")
        print("=" * 80 + "\n")

        model.save(STAGE6D_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE6D_VECNORM_PATH)

        print("\n" + "=" * 80)
        print("✅ Stage6d interrupted model saved")
        print(f"   model        = {STAGE6D_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   vecnormalize = {STAGE6D_VECNORM_PATH}")
        print("=" * 80 + "\n")

    # ------------------------------------------------------------
    # 10.7 Evaluation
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
        print("📈 Stage6d mixed-hard evaluation")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"⚠️ Evaluation failed, but model has been saved: {e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 11. Main
# ============================================================
if __name__ == "__main__":
    train_stage6d_mixed_hard(extra_timesteps=50_000)