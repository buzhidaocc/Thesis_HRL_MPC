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
# 1. Path configuration: continue Stage6 obstacle random
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage6_obstacle_random_continue"
MODEL_DIR = "./models_rl_mpc_stage6_obstacle_random"
BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model_continue")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints_continue")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. Stage6 existing model paths
# ============================================================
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

STAGE6_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_interrupted.zip",
)

STAGE6_CONTINUED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued",
)

STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_interrupted",
)

STAGE6_VECNORM_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")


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

            if self.verbose:
                print("\n" + "=" * 70)
                print(f"Stage6 continue step: {self.num_timesteps}")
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
    return Monitor(
        UR5eDynamicEnv(
            randomize_target=True,
            randomize_obstacle=True,
            randomize_scenario=False,
            success_threshold=0.08,
            max_steps=340,
        ),
        filename=os.path.join(LOG_DIR, "monitor_train.csv"),
    )


def make_eval_env():
    return Monitor(
        UR5eDynamicEnv(
            randomize_target=True,
            randomize_obstacle=True,
            randomize_scenario=False,
            success_threshold=0.08,
            max_steps=340,
        ),
        filename=os.path.join(LOG_DIR, "monitor_eval.csv"),
    )


# ============================================================
# 5. Model selection
# ============================================================
def choose_stage6_model_path():
    if os.path.exists(STAGE6_CONTINUED_MODEL_PATH + ".zip"):
        print(f"Using Stage6 continued model: {STAGE6_CONTINUED_MODEL_PATH}.zip")
        return STAGE6_CONTINUED_MODEL_PATH + ".zip"

    if os.path.exists(STAGE6_FINAL_MODEL_PATH):
        print(f"Using Stage6 final model: {STAGE6_FINAL_MODEL_PATH}")
        return STAGE6_FINAL_MODEL_PATH

    if os.path.exists(STAGE6_CONTINUE_BEST_MODEL_PATH):
        print(f"Using Stage6 continue best model: {STAGE6_CONTINUE_BEST_MODEL_PATH}")
        return STAGE6_CONTINUE_BEST_MODEL_PATH

    if os.path.exists(STAGE6_BEST_MODEL_PATH):
        print(f"Using Stage6 best model: {STAGE6_BEST_MODEL_PATH}")
        return STAGE6_BEST_MODEL_PATH

    if os.path.exists(STAGE6_INTERRUPTED_MODEL_PATH):
        print(f"Using Stage6 interrupted model: {STAGE6_INTERRUPTED_MODEL_PATH}")
        return STAGE6_INTERRUPTED_MODEL_PATH

    raise FileNotFoundError(
        "No Stage6 model was found. Please check ./models_rl_mpc_stage6_obstacle_random."
    )


def set_optimizer_learning_rate(model, new_lr):
    model.learning_rate = new_lr
    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 6. Continue training
# ============================================================
def continue_train_stage6(extra_timesteps=50_000):
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = choose_stage6_model_path()

    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(STAGE6_VECNORM_PATH):
        train_env = VecNormalize.load(STAGE6_VECNORM_PATH, train_env)
        print(f"Loaded Stage6 VecNormalize: {STAGE6_VECNORM_PATH}")
    else:
        print("Stage6 VecNormalize not found. Creating a new one.")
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

    eval_env = DummyVecEnv([make_eval_env])

    if os.path.exists(STAGE6_VECNORM_PATH):
        eval_env = VecNormalize.load(STAGE6_VECNORM_PATH, eval_env)
        print(f"Loaded Stage6 VecNormalize for eval: {STAGE6_VECNORM_PATH}")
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

    model = PPO.load(
        model_path,
        env=train_env,
        device="cpu",
    )

    new_lr = 5e-5
    new_ent_coef = 0.004

    model.ent_coef = new_ent_coef
    set_optimizer_learning_rate(model, new_lr)

    print("\n" + "=" * 70)
    print("Continue Stage6 obstacle-random RL + MPC training")
    print(f"load_model      = {model_path}")
    print(f"extra_timesteps = {extra_timesteps}")
    print(f"learning_rate   = {new_lr}")
    print(f"ent_coef        = {model.ent_coef}")
    print("randomization   = target + obstacle parameters")
    print("scenario_type   = fixed lateral crossing")
    print("=" * 70 + "\n")

    callbacks = [
        SuccessRateCallback(check_freq=2048, window_size=100, verbose=1),
        CheckpointCallback(
            save_freq=10_000,
            save_path=CHECKPOINT_DIR,
            name_prefix="ppo_rl_mpc_stage6_continue_checkpoint",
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
            tb_log_name="PPO_RL_MPC_STAGE6_CONTINUE",
        )

        elapsed = time.time() - start_time
        model.save(STAGE6_CONTINUED_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("Stage6 continue training finished")
        print(f"elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"model           = {STAGE6_CONTINUED_MODEL_PATH}.zip")
        print(f"vecnormalize    = {STAGE6_VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        model.save(STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("Stage6 continue training interrupted and saved")
        print(f"model        = {STAGE6_CONTINUED_INTERRUPTED_MODEL_PATH}.zip")
        print(f"vecnormalize = {STAGE6_VECNORM_PATH}")
        print("=" * 70 + "\n")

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
        print("Stage6 continue evaluation")
        print(f"mean_reward = {mean_reward:.2f}")
        print(f"std_reward  = {std_reward:.2f}")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"Evaluation failed, but the model has already been saved: {e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 7. Entry point
# ============================================================
if __name__ == "__main__":
    continue_train_stage6(extra_timesteps=50_000)
