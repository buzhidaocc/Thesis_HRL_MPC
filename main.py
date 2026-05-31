import mujoco
import mujoco.viewer
import numpy as np
import time

from mpc_controller import KinematicMPC


# ============================================================
# 1. 工具函数
# ============================================================
def clamp_q_to_limits(q, q_min, q_max, margin=1e-3):
    q = np.asarray(q, dtype=float).flatten()
    return np.minimum(np.maximum(q, q_min + margin), q_max - margin)


def make_avoidance_reference(p_target, current_ee, p_obs, min_dist_to_arm):
    """
    构造临时绕行参考点。

    说明：
    - 只有机械臂真正接近障碍物时才启用。
    - 不是硬约束，只是给 MPC 一个更明确的绕行方向。
    - 这版偏移量比之前小，避免目标点被过早带偏。
    """
    p_ref = p_target.copy()

    # 中等接近障碍物：轻微侧向绕行
    if min_dist_to_arm < 0.22:
        side = np.sign(current_ee[1] - p_obs[1])
        if abs(side) < 1e-6:
            side = 1.0

        p_ref[1] += side * 0.12
        p_ref[2] += 0.05

    # 非常接近障碍物：稍微加强绕行
    if min_dist_to_arm < 0.14:
        side = np.sign(current_ee[1] - p_obs[1])
        if abs(side) < 1e-6:
            side = 1.0

        p_ref[1] += side * 0.10
        p_ref[2] += 0.05

    return p_ref


# ============================================================
# 2. 加载 MuJoCo 模型
# ============================================================
model_path = "universal_robots_ur5e/scene.xml"
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

obs_body_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "obstacle"
)

target_body_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "target"
)

if obs_body_id == -1:
    raise ValueError("未找到 body: obstacle")

if target_body_id == -1:
    raise ValueError("未找到 body: target")

obs_mocap_id = model.body_mocapid[obs_body_id]


# ============================================================
# 3. 初始化 MPC
# ============================================================
mpc = KinematicMPC(nq=6, N=20, dt=0.05)

# 适配 RL 阶段：不启用避障硬约束。
# 这里假设你的 mpc_controller.py 已经没有 obstacle subject_to。
# 如果控制器里仍有 use_hard_constraint 变量，也强制关掉。
if hasattr(mpc, "use_hard_constraint"):
    mpc.use_hard_constraint = False

# 调小避障距离，避免红球较远时就强烈避障
mpc.safe_dist = 0.22
mpc.critical_dist = 0.11

# 初始舒适姿态
q_rest_pose = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])

# 使用 MPC 内部关节限制
JOINT_MIN = mpc.q_min.copy()
JOINT_MAX = mpc.q_max.copy()


# ============================================================
# 4. 权重配置：目标优先 + 近距离强避障
# ============================================================
# 默认模式：优先到达目标，只保留温和避障
WEIGHTS_DEFAULT = [80.0, 0.06, 1200.0, 0.15]

# 靠近障碍物：提高避障权重，但仍保持较强目标吸引
WEIGHTS_NEAR_OBS = [70.0, 0.04, 4000.0, 0.08]

# 紧急避障：强避障，弱姿态约束
WEIGHTS_EMERGENCY = [40.0, 0.03, 12000.0, 0.03]

# 接近目标：提高目标精度，避障权重不过大，避免目标附近停住
WEIGHTS_PRECISE = [120.0, 0.05, 2000.0, 0.08]


# ============================================================
# 5. 启动 viewer
# ============================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    # ------------------------------------------------------------
    # 初始化机器人状态
    # ------------------------------------------------------------
    data.qpos[:6] = clamp_q_to_limits(q_rest_pose, JOINT_MIN, JOINT_MAX)
    data.ctrl[:6] = data.qpos[:6]
    mujoco.mj_forward(model, data)

    mpc._reset_hotstart(data.qpos[:6])

    step_count = 0
    last_p_obs = None
    reached_target_counter = 0

    while viewer.is_running():
        step_start = time.time()
        step_count += 1
        t = data.time

        # ========================================================
        # 5.1 更新动态障碍物
        # ========================================================
        if obs_mocap_id != -1:
            data.mocap_pos[obs_mocap_id][0] = 0.4
            data.mocap_pos[obs_mocap_id][1] = 0.2 * np.sin(t * 1.5)
            data.mocap_pos[obs_mocap_id][2] = 0.4

        mujoco.mj_forward(model, data)

        # ========================================================
        # 5.2 获取当前状态
        # ========================================================
        q_curr = data.qpos[:6].copy()
        q_curr = clamp_q_to_limits(q_curr, JOINT_MIN, JOINT_MAX)

        # 如果仿真状态轻微越界，同步夹回
        data.qpos[:6] = q_curr
        mujoco.mj_forward(model, data)

        p_target = data.xpos[target_body_id].copy()
        p_obs = data.xpos[obs_body_id].copy()

        current_ee = mpc.get_current_ee_position(q_curr)
        dist_to_target = np.linalg.norm(current_ee - p_target)

        # 核心：使用整条机械臂到障碍物的最小距离
        min_dist_to_arm = mpc.get_min_distance_to_obstacle(q_curr, p_obs)

        # ========================================================
        # 5.3 估计障碍物速度
        # ========================================================
        if last_p_obs is None:
            v_obs = np.zeros(3)
        else:
            v_obs = (p_obs - last_p_obs) / mpc.dt

        last_p_obs = p_obs.copy()

        # 限幅，避免数值噪声导致速度异常
        v_obs = np.clip(v_obs, -1.0, 1.0)

        # ========================================================
        # 5.4 到达目标后的稳定逻辑
        # ========================================================
        if dist_to_target < 0.05 and min_dist_to_arm > 0.14:
            reached_target_counter += 1
        else:
            reached_target_counter = 0

        if reached_target_counter > 20:
            data.ctrl[:6] = q_curr
            mujoco.mj_step(model, data)
            viewer.sync()
            continue

        # ========================================================
        # 5.5 根据全连杆距离选择软代价权重
        # ========================================================
        if min_dist_to_arm < 0.13:
            current_weights = WEIGHTS_EMERGENCY
            mode = "EMERGENCY"

        elif min_dist_to_arm < 0.22:
            current_weights = WEIGHTS_NEAR_OBS
            mode = "NEAR_OBS"

        elif dist_to_target < 0.08:
            current_weights = WEIGHTS_PRECISE
            mode = "PRECISE"

        else:
            current_weights = WEIGHTS_DEFAULT
            mode = "DEFAULT"

        # ========================================================
        # 5.6 生成临时绕行目标
        # ========================================================
        # 注意：只有 min_dist_to_arm < 0.22 时才开始绕行
        if min_dist_to_arm < 0.22:
            p_ref = make_avoidance_reference(
                p_target=p_target,
                current_ee=current_ee,
                p_obs=p_obs,
                min_dist_to_arm=min_dist_to_arm,
            )
        else:
            p_ref = p_target.copy()

        # ========================================================
        # 5.7 获取参考姿态
        # ========================================================
        q_rest = mpc.get_safe_rest_pose(q_curr, p_target)

        # ========================================================
        # 5.8 求解 MPC
        # ========================================================
        u_cmd = mpc.solve(
            q_curr=q_curr,
            p_target=p_ref,
            p_obs=p_obs,
            q_rest=q_rest,
            weights=current_weights,
            v_obs=v_obs,
        )

        # ========================================================
        # 5.9 输出控制
        # ========================================================
        u_cmd = np.asarray(u_cmd, dtype=float).flatten()
        u_cmd = np.clip(u_cmd, -mpc.v_max, mpc.v_max)

        q_cmd = q_curr + u_cmd * mpc.dt
        q_cmd = clamp_q_to_limits(q_cmd, JOINT_MIN, JOINT_MAX)

        # 极近距离时做执行层速度缩放。
        # 这不是硬约束，只是为了避免仿真里一步扫过障碍物。
        if min_dist_to_arm < 0.12:
            q_cmd = q_curr + 0.35 * (q_cmd - q_curr)
            q_cmd = clamp_q_to_limits(q_cmd, JOINT_MIN, JOINT_MAX)

        # 默认假设 XML actuator 是 position actuator
        data.ctrl[:6] = q_cmd

        # 如果你的 XML 使用 velocity actuator，请改成：
        # data.ctrl[:6] = u_cmd

        # ========================================================
        # 5.10 推进仿真
        # ========================================================
        mujoco.mj_step(model, data)
        viewer.sync()

        # ========================================================
        # 5.11 打印日志
        # ========================================================
        if step_count % 250 == 0:
            print(
                f"\n📊 step={step_count} | mode={mode}\n"
                f"   q = [{q_curr[0]:.2f}, {q_curr[1]:.2f}, {q_curr[2]:.2f}, "
                f"{q_curr[3]:.2f}, {q_curr[4]:.2f}, {q_curr[5]:.2f}]\n"
                f"   dist_target={dist_to_target:.3f} m | "
                f"min_dist_arm_obs={min_dist_to_arm:.3f} m | "
                f"u_norm={np.linalg.norm(u_cmd):.3f}\n"
                f"   p_target={p_target.round(3)} | "
                f"p_ref={p_ref.round(3)} | "
                f"p_obs={p_obs.round(3)} | "
                f"v_obs={v_obs.round(3)}"
            )

        # ========================================================
        # 5.12 实时同步
        # ========================================================
        elapsed = time.time() - step_start
        sleep_time = model.opt.timestep - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)
            