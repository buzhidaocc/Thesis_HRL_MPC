from ur5e_env import UR5eDynamicEnv
from stable_baselines3 import PPO
import os

if __name__ == "__main__":
    env = UR5eDynamicEnv()
    log_dir = "./ppo_ur5e_tensorboard/"

    print("🔄 正在加载预训练模型 [ppo_ur5e_obstacle_master]...")
    # 加载上一次训练好的模型，并绑定到当前环境
    model = PPO.load("ppo_ur5e_obstacle_master", env=env, tensorboard_log=log_dir)
    
    # 【可选】稍微降低学习率，因为我们现在是在做精细微调
    # model.learning_rate = 1e-4

    print("🚀 开始第二阶段强化微调训练 (30万步)...")
    # reset_num_timesteps=False 使得 TensorBoard 的图表会接着上一次的曲线继续画
    model.learn(total_timesteps=300000, reset_num_timesteps=False, progress_bar=True)
    
    # 保存为最终的毕业模型
    model.save("ppo_ur5e_obstacle_master_final")
    print("✅ 第二阶段训练完成，已保存为 ppo_ur5e_obstacle_master_final.zip")