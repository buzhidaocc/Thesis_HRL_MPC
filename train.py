from ur5e_env import UR5eDynamicEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
import os

if __name__ == "__main__":
    # 1. 实例化环境
    env = UR5eDynamicEnv()
    
    # 2. 创建日志目录
    log_dir = "./ppo_ur5e_tensorboard/"
    os.makedirs(log_dir, exist_ok=True)
    
    # 3. 初始化 PPO 神经网络
    # MlpPolicy: 多层感知机策略网络
    # verbose=1: 打印训练信息
    model = PPO("MlpPolicy", 
                env, 
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                gamma=0.99,
                verbose=1, 
                tensorboard_log=log_dir)
    
    print("🚀 开始训练战术调参网络...")
    
    # 4. 开始训练 (先跑 15 万步试试水，如果效果好可以加大到 50 万步)
    model.learn(total_timesteps=150000, progress_bar=True)
    
    # 5. 保存训练好的模型
    model.save("ppo_ur5e_obstacle_master")
    print("✅ 训练完成，模型已保存为 ppo_ur5e_obstacle_master.zip")