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
# 1. Stage7b path configuration
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage7b_scenario2_focus"
MODEL_DIR = "./models_rl_mpc_stage7b_scenario2_focus"

BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. Start from Stage7 final
# ============================================================
START_MODEL_PATH = "./models_rl_mpc_stage7_scenario_random/stage7_scenario_random_final.zip"
START_VECNORM_PATH = "./models_rl_mpc_stage7_scenario_random/vec_normalize.pkl"


# ============================================================
# 3. Stage7b save paths
# ============================================================
STAGE7B_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage7b_scenario2_focus_final",
)

STAGE7B_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stage7b_scenario2_focus_interrupted",
)

STAGE7B_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 4. Stage7b task setting
# ============================================================
SUCCESS_THRESHOLD = 0.08
MAX_STEPS = 360

EXTRA_TIMESTEPS = 50_000
NEW_LR = 3e-5
NEW_ENT_COEF = 0.002

# Exactly 50% scenario2, 25% scenario0, 25% scenario1.
SCENARIO2_PROB = 0.50


# ============================================================
# 5. Stage7b environment
# ============================================================
class Stage7bScenario2FocusEnv(UR5eDynamicEnv):
    """
    Stage7b:
        - Continue from Stage7 final.
        - Focus on scenario_type=2 near-target crossing.
        - Keep scenario0/1 as replay distribution to reduce forgetting.

    Important:
        Override _sample_obstacle_params(), not reset(). The parent reset()
        calls _sample_obstacle_params(), so this is the correct hook.
    """

    def __init__(self, scenario2_prob=SCENARIO2_PROB):
        super().__init__(
            randomize_target=True,
            randomize_obstacle=True,
            randomize_scenario=True,
            success_threshold=SUCCESS_THRESHOLD,
            max_steps=MAX_STEPS,
        )
        self.scenario2_prob = float(scenario2_prob)

    def _sample_obstacle_params(self, p_target):
        if not self.randomize_obstacle:
            self.obs_amp = 0.20
            self.obs_freq = 1.5
            self.obs_phase = 0.0
            self.obs_base = np.array([0.4, 0.0, 0.4], dtype=np.float64)
            self.scenario_type = 0
            return

        self.obs_amp = float(self.np_random.uniform(*self.obs_amp_range))
        self.obs_freq = float(self.np_random.uniform(*self.obs_freq_range))
        self.obs_phase = float(self.np_random.uniform(*self.obs_phase_range))

        if float(self.np_random.random()) < self.scenario2_prob:
            self.scenario_type = 2
        else:
            self.scenario_type = int(self.np_random.choice([0, 1]))

        base_x = self.np_random.uniform(*self.obs_base_x_range)
        base_y = self.np_random.uniform(*self.obs_base_y_range)
        base_z = self.np_random.uniform(*self.obs_base_z_range)
        self.obs_base = np.array([base_x, base_y, base_z], dtype=np.float64)

        if self.scenario_type == 2:
            self.obs_base = np.array(
                [
                    np.clip(
                        p_target[0] - 0.06,
                        self.obs_base_x_range[0],
                        self.obs_base_x_range[1],
                    ),
                    p_target[1],
                    np.clip(
                        p_target[2],
                        self.obs_base_z_range[0],
                        self.obs_base_z_range[1],
                    ),
                ],
                dtype=np.float64,
            )

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        # Mild scenario2 shaping: reduce collision and target-near timeout.
        if self.scenario_type == 2:
            dist = float(info.get("dist_to_target", np.inf))
            min_obs = float(info.get("min_dist_to_arm", np.inf))

            if min_obs < self.warning_dist:
                reward -= (self.warning_dist - min_obs) * 15.0
            if min_obs < self.danger_dist:
                reward -= (self.danger_dist - min_obs) * 50.0

            if dist < 0.16:
                reward += (0.16 - dist) * 5.0
            if dist < 0.11:
                reward += (0.11 - dist) * 12.0

            if truncated and info.get("terminal_reason") == "timeout":
                reward -= 40.0

        info["scenario2_prob"] = self.scenario2_prob
        return obs, float(reward), terminated, truncated, info


# ============================================================
# 6. Callback
# ============================================================
class Stage7bStatsCallback(BaseCallback):
    def __init__(self, check_freq=2048, window_size=100, verbose=1):
        super().__init__(verbose)
        self.check_freq = int(check_freq)
        self.window_size = int(window_size)

        self.episode_successes = []
        self.episode_reasons = []
        self.episode_scenarios = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for done, info in zip(dones, infos):
            if not done:
                continue

            if "is_success" in info:
                self.episode_successes.append(float(info["is_success"]))
            self.episode_reasons.append(info.get("terminal_reason", "unknown"))
            self.episode_scenarios.append(int(info.get("scenario_type", -1)))

        if self.n_calls % self.check_freq == 0 and self.episode_successes:
            recent_successes = self.episode_successes[-self.window_size:]
            recent_reasons = self.episode_reasons[-self.window_size:]
            recent_scenarios = self.episode_scenarios[-self.window_size:]

            success_rate = float(np.mean(recent_successes))
            success_count = recent_reasons.count("success")
            collision_count = recent_reasons.count("collision")
            timeout_count = recent_reasons.count("timeout")

            scenario0_count = recent_scenarios.count(0)
            scenario1_count = recent_scenarios.count(1)
            scenario2_count = recent_scenarios.count(2)

            scenario2_success = [
                s for s, sc in zip(recent_successes, recent_scenarios) if sc == 2
            ]
            scenario2_success_rate = (
                float(np.mean(scenario2_success)) if scenario2_success else np.nan
            )

            self.logger.record("rollout/success_rate_custom", success_rate)
            self.logger.record("rollout/success_count_recent", success_count)
            self.logger.record("rollout/collision_count_recent", collision_count)
            self.logger.record("rollout/timeout_count_recent", timeout_count)
            self.logger.record("rollout/scenario0_count_recent", scenario0_count)
            self.logger.record("rollout/scenario1_count_recent", scenario1_count)
            self.logger.record("rollout/scenario2_count_recent", scenario2_count)
            self.logger.record("rollout/scenario2_success_rate", scenario2_success_rate)

            if self.verbose:
                print("\n" + "-" * 80)
                print(f"Stage7b step: {self.num_timesteps}")
                print(f"recent success_rate: {success_rate:.3f}")
                print(
                    "recent reasons: "
                    f"success={success_count}, "
                    f"collision={collision_count}, "
                    f"timeout={timeout_count}"
                )
                print(
                    "recent scenarios: "
                    f"s0={scenario0_count}, "
                    f"s1={scenario1_count}, "
                    f"s2={scenario2_count}"
                )
                print(f"scenario2 success_rate: {scenario2_success_rate:.3f}")
                print("-" * 80 + "\n")

        return True


# ============================================================
# 7. Environment helpers
# ============================================================
def make_train_env():
    env = Stage7bScenario2FocusEnv(scenario2_prob=SCENARIO2_PROB)
    return Monitor(env, filename=os.path.join(LOG_DIR, "monitor_train.csv"))


def make_eval_env():
    env = Stage7bScenario2FocusEnv(scenario2_prob=SCENARIO2_PROB)
    return Monitor(env, filename=os.path.join(LOG_DIR, "monitor_eval.csv"))


# ============================================================
# 8. PPO helpers
# ============================================================
def constant_schedule(value):
    def schedule(_progress_remaining):
        return value

    return schedule


def set_optimizer_learning_rate(model, new_lr):
    model.learning_rate = new_lr
    model.lr_schedule = constant_schedule(new_lr)

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


def sanity_check_start_files():
    if not os.path.exists(START_MODEL_PATH):
        raise FileNotFoundError(f"Start model not found:\n{START_MODEL_PATH}")

    if not os.path.exists(START_VECNORM_PATH):
        raise FileNotFoundError(f"Start VecNormalize not found:\n{START_VECNORM_PATH}")

    print(f"Start model found: {START_MODEL_PATH}")
    print(f"Start VecNormalize found: {START_VECNORM_PATH}")


# ============================================================
# 9. Training
# ============================================================
def train_stage7b(extra_timesteps=EXTRA_TIMESTEPS):
    sanity_check_start_files()

    np.random.seed(42)
    torch.manual_seed(42)

    train_env = DummyVecEnv([make_train_env])
    train_env = VecNormalize.load(START_VECNORM_PATH, train_env)
    train_env.training = True
    train_env.norm_reward = True

    eval_env = DummyVecEnv([make_eval_env])
    eval_env = VecNormalize.load(START_VECNORM_PATH, eval_env)
    eval_env.training = False
    eval_env.norm_reward = False
    eval_env.obs_rms = train_env.obs_rms

    model = PPO.load(
        START_MODEL_PATH,
        env=train_env,
        device="cpu",
    )

    model.ent_coef = NEW_ENT_COEF
    set_optimizer_learning_rate(model, NEW_LR)

    print("\n" + "=" * 90)
    print("Stage7b scenario2-focus training")
    print(f"   start_model       = {START_MODEL_PATH}")
    print(f"   start_vecnorm     = {START_VECNORM_PATH}")
    print(f"   save_dir          = {MODEL_DIR}")
    print(f"   extra_timesteps   = {extra_timesteps}")
    print(f"   learning_rate     = {NEW_LR}")
    print(f"   ent_coef          = {model.ent_coef}")
    print(f"   success_th        = {SUCCESS_THRESHOLD}")
    print(f"   max_steps         = {MAX_STEPS}")
    print(f"   scenario2_prob    = {SCENARIO2_PROB}")
    print("   scenario mix      = 50% s2, 25% s0, 25% s1")
    print("=" * 90 + "\n")

    callbacks = [
        Stage7bStatsCallback(
            check_freq=2048,
            window_size=100,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=10_000,
            save_path=CHECKPOINT_DIR,
            name_prefix="stage7b_scenario2_focus_checkpoint",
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

    start_time = time.time()

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_STAGE7B_SCENARIO2_FOCUS",
        )

        elapsed = time.time() - start_time

        model.save(STAGE7B_FINAL_MODEL_PATH)
        train_env.save(STAGE7B_VECNORM_PATH)

        print("\n" + "=" * 90)
        print("Stage7b training finished")
        print(f"   elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"   model           = {STAGE7B_FINAL_MODEL_PATH}.zip")
        print(f"   vecnormalize    = {STAGE7B_VECNORM_PATH}")
        print("=" * 90 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 90)
        print("Stage7b training interrupted, saving...")
        print("=" * 90 + "\n")

        model.save(STAGE7B_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE7B_VECNORM_PATH)

        print("\n" + "=" * 90)
        print("Stage7b interrupted model saved")
        print(f"   model        = {STAGE7B_INTERRUPTED_MODEL_PATH}.zip")
        print(f"   vecnormalize = {STAGE7B_VECNORM_PATH}")
        print("=" * 90 + "\n")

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
        print("Stage7b evaluation")
        print(f"   mean_reward = {mean_reward:.2f}")
        print(f"   std_reward  = {std_reward:.2f}")
        print("=" * 90 + "\n")

    except Exception as e:
        print(f"Evaluation failed, but model has been saved: {e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 10. Main
# ============================================================
if __name__ == "__main__":
    train_stage7b(extra_timesteps=EXTRA_TIMESTEPS)
