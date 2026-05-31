import mujoco.viewer
import time
import numpy as np
from ur5e_env import UR5eDynamicEnv
from stable_baselines3 import PPO

if __name__ == "__main__":
    # 1. 实例化环境
    env = UR5eDynamicEnv()
    
    # 2. 加载训练好的 PPO 模型
    try:
        model = PPO.load("ppo_ur5e_obstacle_master")
        print("✅ 成功加载预训练模型！")
    except Exception as e:
        print("❌ 未找到模型，请先运行 train.py 进行训练。")
        exit()

    # 3. 初始化环境
    obs, _ = env.reset()

    # 4. 启动 MuJoCo 可视化界面
    # 我们直接从 env 里提取 model 和 data 进行渲染，非常优雅
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        print("🎮 开始实时推理测试...")
        
        while viewer.is_running():
            step_start = time.time()

            # PPO 大脑根据当前观察(obs)，给出最佳的 MPC 权重(action)
            # deterministic=True 表示使用最优策略，不加探索噪声
            action, _states = model.predict(obs, deterministic=True)
            
            # 环境执行该动作，并返回新的状态
            obs, reward, terminated, truncated, info = env.step(action)
            
            # 同步画面
            viewer.sync()

            # 如果机械臂抓到了绿球，或者不幸撞毁，重置场景继续演示
            if terminated or truncated:
                if info.get('is_success'):
                    print("🏆 抓取成功！重置场景...")
                else:
                    print("💥 发生碰撞或超时！重置场景...")
                obs, _ = env.reset()
                time.sleep(0.5) # 稍微停顿一下方便观察

            # 保持现实时间同步 (env.step 中固定为 0.05s)
            time_until_next_step = 0.05 - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)