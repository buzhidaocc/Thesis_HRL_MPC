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
# 1. Path configuration: Stage6 obstacle random
# ============================================================
LOG_DIR = "./logs_rl_mpc_stage6_obstacle_random"
MODEL_DIR = "./models_rl_mpc_stage6_obstacle_random"
BEST_MODEL_DIR = os.path.join(MODEL_DIR, "best_model")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# 2. Stage5 warm-start model
# ============================================================
STAGE5_MODEL_DIR = "./models_rl_mpc_stage5_target_random"

STAGE5_FINAL_MODEL_PATH = os.path.join(
    STAGE5_MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage5_target_random_final.zip",
)

STAGE5_BEST_MODEL_PATH = os.path.join(
    STAGE5_MODEL_DIR,
    "best_model",
    "best_model.zip",
)

STAGE5_INTERRUPTED_MODEL_PATH = os.path.join(
    STAGE5_MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage5_target_random_interrupted.zip",
)

STAGE5_VECNORM_PATH = os.path.join(
    STAGE5_MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 3. Stage6 save paths
# ============================================================
STAGE6_FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_final",
)

STAGE6_INTERRUPTED_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "ppo_ur5e_rl_mpc_stage6_obstacle_random_interrupted",
)

STAGE6_VECNORM_PATH = os.path.join(
    MODEL_DIR,
    "vec_normalize.pkl",
)


# ============================================================
# 4. Callback: success/collision/timeout statistics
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
                recent_x = self.episode_target_x[-self.window_size:]
                recent_y = self.episode_target_y[-self.window_size:]
                recent_z = self.episode_target_z[-self.window_size:]
                self.logger.record("rollout/target_x_mean", float(np.mean(recent_x)))
                self.logger.record("rollout/target_y_mean", float(np.mean(recent_y)))
                self.logger.record("rollout/target_z_mean", float(np.mean(recent_z)))

            if self.episode_obs_amp:
                recent_amp = self.episode_obs_amp[-self.window_size:]
                self.logger.record("rollout/obs_amp_mean", float(np.mean(recent_amp)))

            if self.episode_obs_freq:
                recent_freq = self.episode_obs_freq[-self.window_size:]
                self.logger.record("rollout/obs_freq_mean", float(np.mean(recent_freq)))

            if self.verbose:
                print("\n" + "=" * 70)
                print(f"Stage6 obstacle-random step: {self.num_timesteps}")
                print(f"recent {num_recent} episodes success_rate: {success_rate:.3f}")
                print(
                    f"success: {success_count}, "
                    f"collision: {collision_count}, "
                    f"timeout: {timeout_count}"
                )
                print("=" * 70 + "\n")

        return True


# ============================================================
# 5. Train/eval environments
# ============================================================
def make_train_env():
    """
    Stage6:
        random target
        random obstacle trajectory parameters
        fixed scenario type: lateral crossing
    """
    env = UR5eDynamicEnv(
        randomize_target=True,
        randomize_obstacle=True,
        randomize_scenario=False,
        success_threshold=0.08,
        max_steps=340,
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
        max_steps=340,
    )

    return Monitor(
        env,
        filename=os.path.join(LOG_DIR, "monitor_eval.csv"),
    )


# ============================================================
# 6. Stage5 model selection
# ============================================================
def choose_stage5_model_path():
    if os.path.exists(STAGE5_FINAL_MODEL_PATH):
        print(f"Using Stage5 final model: {STAGE5_FINAL_MODEL_PATH}")
        return STAGE5_FINAL_MODEL_PATH

    if os.path.exists(STAGE5_BEST_MODEL_PATH):
        print(f"Stage5 final not found, using best model: {STAGE5_BEST_MODEL_PATH}")
        return STAGE5_BEST_MODEL_PATH

    if os.path.exists(STAGE5_INTERRUPTED_MODEL_PATH):
        print(
            "Stage5 final/best not found, using interrupted model: "
            f"{STAGE5_INTERRUPTED_MODEL_PATH}"
        )
        return STAGE5_INTERRUPTED_MODEL_PATH

    raise FileNotFoundError(
        "No Stage5 model was found. Please check ./models_rl_mpc_stage5_target_random."
    )


# ============================================================
# 7. PPO learning-rate helper
# ============================================================
def set_optimizer_learning_rate(model, new_lr):
    model.learning_rate = new_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


# ============================================================
# 8. Stage6 training
# ============================================================
def train_stage6_obstacle_random(extra_timesteps=180_000):
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_path = choose_stage5_model_path()

    train_env = DummyVecEnv([make_train_env])

    if os.path.exists(STAGE5_VECNORM_PATH):
        train_env = VecNormalize.load(STAGE5_VECNORM_PATH, train_env)
        print(f"Loaded Stage5 VecNormalize: {STAGE5_VECNORM_PATH}")
    else:
        print("Stage5 VecNormalize not found. Creating a new one.")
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

    if os.path.exists(STAGE5_VECNORM_PATH):
        eval_env = VecNormalize.load(STAGE5_VECNORM_PATH, eval_env)
        print(f"Loaded Stage5 VecNormalize for eval: {STAGE5_VECNORM_PATH}")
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

    # Obstacle randomization is harder than Stage5, so keep a small learning
    # rate and slightly more exploration.
    new_lr = 7e-5
    new_ent_coef = 0.005

    model.ent_coef = new_ent_coef
    set_optimizer_learning_rate(model, new_lr)

    print("\n" + "=" * 70)
    print("Stage6 obstacle-random RL + MPC training")
    print(f"load_model      = {model_path}")
    print(f"extra_timesteps = {extra_timesteps}")
    print(f"learning_rate   = {new_lr}")
    print(f"ent_coef        = {model.ent_coef}")
    print("randomization   = target + obstacle parameters")
    print("scenario_type   = fixed lateral crossing")
    print("=" * 70 + "\n")

    success_callback = SuccessRateCallback(
        check_freq=2048,
        window_size=100,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_rl_mpc_stage6_obstacle_random_checkpoint",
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

    start_time = time.time()

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
            tb_log_name="PPO_RL_MPC_STAGE6_OBSTACLE_RANDOM",
        )

        elapsed = time.time() - start_time

        model.save(STAGE6_FINAL_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("Stage6 obstacle-random training finished")
        print(f"elapsed minutes = {elapsed / 60.0:.2f}")
        print(f"model           = {STAGE6_FINAL_MODEL_PATH}.zip")
        print(f"vecnormalize    = {STAGE6_VECNORM_PATH}")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("Stage6 obstacle-random training interrupted, saving...")
        print("=" * 70 + "\n")

        model.save(STAGE6_INTERRUPTED_MODEL_PATH)
        train_env.save(STAGE6_VECNORM_PATH)

        print("\n" + "=" * 70)
        print("Stage6 interrupted model saved")
        print(f"model        = {STAGE6_INTERRUPTED_MODEL_PATH}.zip")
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
        print("Stage6 obstacle-random evaluation")
        print(f"mean_reward = {mean_reward:.2f}")
        print(f"std_reward  = {std_reward:.2f}")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"Evaluation failed, but the model has already been saved: {e}")

    train_env.close()
    eval_env.close()


# ============================================================
# 9. Entry point
# ============================================================
if __name__ == "__main__":
    train_stage6_obstacle_random(extra_timesteps=100_000)
