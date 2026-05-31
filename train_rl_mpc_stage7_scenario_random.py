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
# 1. Stage7 path configuration
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage7_scenario_random"
MODEL_DIR = "./models_rl_mpc_stage7_scenario_random"

BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. Start from Stage6d mixed-hard
# ============================================================
START_MODEL_PATH = "./models_rl_mpc_stage6d_mixed_hard/stage6d_mixed_hard_final.zip"
START_VECNORM_PATH = "./models_rl_mpc_stage6d_mixed_hard/vec_normalize.pkl"


# ============================================================
# 3. Stage7 save paths
# ============================================================
STAGE7_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage7_scenario_random_final",
)

STAGE7_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage7_scenario_random_interrupted",
)

STAGE7_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 4. Stage7 task setting
# ============================================================
SUCCESS_THRESHOLD = 0.08
MAX_STEPS = 360

# 80% 完整 Stage6 范围
FULL_TARGET_X_RANGE = (0.35, 0.58)
FULL_TARGET_Y_RANGE = (-0.22, 0.22)
FULL_TARGET_Z_RANGE = (0.30, 0.52)

# 20% high-risk positive-y region
# 注意：Stage7 开启 randomize_scenario=True 后，
# 该区域不再单纯叫 occlusion hard，而是 high-risk target region。
HARD_TARGET_X_RANGE = (0.38, 0.56)
HARD_TARGET_Y_RANGE = (0.08, 0.22)
HARD_TARGET_Z_RANGE = (0.30, 0.52)

HARD_REGION_PROB = 0.20

EXTRA_TIMESTEPS = 100_000

# 小步微调，避免破坏 Stage6d 已有能力
NEW_LR = 3e-5
NEW_ENT_COEF = 0.002


# ============================================================
# 5. Stage7 environment wrapper
# ============================================================
class Stage7ScenarioRandomEnv(UR5eDynamicEnv):
    """
    Stage7:
        - 单障碍物
        - 目标点随机
        - 障碍物幅值 / 频率 / 相位 / base 随机
        - scenario_type 随机：0 横向穿越，1 斜向穿越，2 目标附近穿越
        - 80% full target range
        - 20% high-risk positive-y target region

    注意：
        ur5e_dynamic_env.py 应保持 Stage6 clean 设置：
        w_obs upper = 20000
        distance penalty = 3.0
        progress reward = 120.0
    """

    def __init__(self, hard_region_prob=0.20):
        super().__init__(
            randomize_target=True,
            randomize_obstacle=True,
            randomize_scenario=True,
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
        self.current_region_name = "high_risk_positive_y"

    def reset(self, seed=None, options=None):
        # 先初始化随机源。这里使用 np_random，避免和全局 np.random 混乱。
        if hasattr(self, "np_random") and self.np_random is not None:
            r = float(self.np_random.random())
        else:
            r = float(np.random.rand())

        if r < self.hard_region_prob:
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
class Stage7StatsCallback(BaseCallback):
    def __init__(self, check_freq=2048, window_size=100, verbose=1):
        super().__init__(verbose)

        self.check_freq = check_freq
        self.window_size = window_size

        self.episode_successes = []
        self.episode_reasons = []
        self.episode_regions = []
        self.episode_scenarios = []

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

                self.episode_reasons.append(info.get("terminal_reason", "unknown"))
                self.episode_regions.append(info.get("region_name", "unknown"))
                self.episode_scenarios.append(int(info.get("scenario_type", -1)))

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
            recent_scenarios = self.episode_scenarios[-self.window_size:]

            num_recent = len(recent_successes)
            success_rate = float(np.mean(recent_successes))

            success_count = recent_reasons.count("success")
            collision_count = recent_reasons.count("collision")
            timeout_count = recent_reasons.count("timeout")
            unknown_count = recent_reasons.count("unknown")

            full_count = recent_regions.count("full")
            hard_count = recent_regions.count("high_risk_positive_y")

            scenario0_count = recent_scenarios.count(0)
            scenario1_count = recent_scenarios.count(1)
            scenario2_count = recent_scenarios.count(2)

            self.logger.record("rollout/success_rate_custom", success_rate)
            self.logger.record("rollout/success_count_recent", success_count)
            self.logger.record("rollout/collision_count_recent", collision_count)
            self.logger.record("rollout/timeout_count_recent", timeout_count)
            self.logger.record("rollout/unknown_count_recent", unknown_count)

            self.logger.record("rollout/full_region_count_recent", full_count)
            self.logger.record("rollout/hard_region_count_recent", hard_count)

            self.logger.record("rollout/scenario0_lateral_count", scenario0_count)
            self.logger.record("rollout/scenario1_diagonal_count", scenario1_count)
            self.logger.record("rollout/scenario2_near_target_count", scenario2_count)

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
                print("\n" + "=" * 90)
                print(f"Stage7 scenario-random step: {self.num_timesteps}")
                print(f"recent {num_recent} episodes success_rate: {success_rate:.3f}")
                print(
                    f"success: {success_count}, "
                    f"collision: {collision_count}, "
                    f"timeout: {timeout_count}, "
                    f"unknown: {unknown_count}"
                )
                print(f"regions: full={full_count}, high_risk={hard_count}")
                print(
                    f"scenarios: "
                    f"lateral={scenario0_count}, "
                    f"diagonal={scenario1_count}, "
                    f"near_target={scenario2_count}"
                )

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

                print("=" * 90 + "\n")

        return True


# ============================================================
# 7. Environment creation
# ============================================================
def make_train_env():
    env = Stage7ScenarioRandomEnv(
        hard_region_prob=HARD_REGION_PROB,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_train.csv"),
    )


def make_eval_env():
    env = Stage7ScenarioRandomEnv(
        hard_region_prob=HARD_REGION_PROB,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_eval.csv"),
    )


# ============================================================
# 8. PPO helper
# ============================================================
def constant_schedule(value):
    def schedule(_progress_remaining):
        return value
    return schedule


def set_optimizer_learning_rate(model, new_lr):
    """
    SB3 中仅改 optimizer param_group 有时不够，
    因为 learn() 过程中还会用 lr_schedule 更新学习率。
    这里同时修改 learning_rate、lr_schedule 和 optimizer。
    """
    model.learning_rate = new_lr
    model.lr_schedule = constant_schedule(new_lr)

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 9. Sanity checks
# ============================================================
def sanity_check_start_files():
    if not os.path.exists(START_MODEL_PATH):
        raise FileNotFoundError(
            f"Start model not found:\n{START_MODEL_PATH}\n"
            "请先确认 Stage6d 模型是否存在。"
        )

    if not os.path.exists(START_VECNORM_PATH):
        raise FileNotFoundError(
            f"Start VecNormalize not found:\n{START_VECNORM_PATH}\n"
            "请先确认 Stage6d VecNormalize 是否存在。"
        )

    print(f"✅ Start model found: {START_MODEL_PATH}")
    print(f"✅ Start VecNormalize found: {START_VECNORM_PATH}")


# ============================================================
# 10. Stage7 training
# ============================================================
def train_stage7_scenario_random(extra_timesteps=EXTRA_TIMESTEPS):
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
    model.ent_coef = NEW_ENT_COEF
    set_optimizer_learning_rate(model, NEW_LR)

    print("\n" + "=" * 90)
    print("🚀 Stage7 scenario-random training")
    print(f"   start_model       = {START_MODEL_PATH}")
    print(f"   start_vecnorm     = {START_VECNORM_PATH}")
    print(f"   save_dir          = {MODEL_DIR}")
    print(f"   extra_timesteps   = {extra_timesteps}")
    print(f"   learning_rate     = {NEW_LR}")
    print(f"   ent_coef          = {model.ent_coef}")
    print(f"   success_th        = {SUCCESS_THRESHOLD}")
    print(f"   max_steps         = {MAX_STEPS}")
    print(f"   hard_region_prob  = {HARD_REGION_PROB}")
    print("   obstacle_num      = 1")
    print("   randomize_target  = True")
    print("   randomize_obstacle= True")
    print("   randomize_scenario= True")
    print("   scenarios         = 0 lateral, 1 diagonal, 2 near-target")
    print(f"   full_x_range      = {FULL_TARGET_X_RANGE}")
    print(f"   full_y_range      = {FULL_TARGET_Y_RANGE}")
    print(f"   full_z_range      = {FULL_TARGET_Z_RANGE}")
    print(f"   hard_x_range      = {HARD_TARGET_X_RANGE}")
    print(f"   hard_y_range      = {HARD_TARGET_Y_RANGE}")
    print(f"   hard_z_range      = {HARD_TARGET_Z_RANGE}")
    print("=" * 90 + "\n")

    # ------------------------------------------------------------
    # 10.5 Callbacks
    # ------------------------------------------------------------
    callbacks = [
        Stage7StatsCallback(
            check_freq=2048,
            window_size=100,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=10_000,
            save_path=CHECKPOINT_DIR,
            name_prefix="stage7_scenario_random_checkpoint",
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
            tb_log_name="PPO_RL_MPC_STAGE7_SCENARIO_RANDOM",
        )

        elapsed = time.time() - start_time

        model.save(STAGE7_FINAL_MODEL_PATH)
        train_env.save(STAGE7_VECNORM_PATH)

        print("\n" + "=" * 90)
        print("✅ Stage7 scenario-random training finished")
        print(f"   elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"   model           = {STAGE7_FINAL_MODEL_PATH}.zip")
        print(f"   vecnormalize    = {STAGE7_VECNORM_PATH}")
        print("=" * 90 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 90)
        print("⚠️ Stage7 scenario-random training interrupted, saving...")
        print("=" * 90 + "\n")

        model.save(STAGE7_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE7_VECNORM_PATH)

        print("\n" + "=" * 90)
        print("✅ Stage7 interrupted model saved")
        print(f"   model        = {STAGE7_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   vecnormalize = {STAGE7_VECNORM_PATH}")
        print("=" * 90 + "\n")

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

        print("\n" + "=" * 90)
        print("📈 Stage7 scenario-random evaluation")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 90 + "\n")

    except Exception as e:
        print(f"⚠️ Evaluation failed, but model has been saved: {e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 11. Main
# ============================================================
if __name__ == "__main__":
    train_stage7_scenario_random(extra_timesteps=EXTRA_TIMESTEPS)