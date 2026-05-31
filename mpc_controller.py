import casadi as ca
import numpy as np


class KinematicMPC:
    """
    RL 友好版 Kinematic MPC 控制器

    特点：
    1. 不使用避障硬约束。
    2. 避障全部通过连续软代价实现。
    3. 保留状态递推、速度限制、关节限制等必要约束。
    4. 支持动态障碍物速度预测。
    5. 提供全连杆到障碍物最小距离计算，方便环境奖励和终止条件使用。
    """

    def __init__(self, nq=6, N=20, dt=0.05):
        self.nq = nq
        self.N = N
        self.dt = dt

        self.opti = ca.Opti()

        # ============================================================
        # 1. 决策变量
        # ============================================================
        # Q: 预测时域内的关节角，shape = nq x (N+1)
        # U: 预测时域内的关节速度，shape = nq x N
        self.Q = self.opti.variable(self.nq, self.N + 1)
        self.U = self.opti.variable(self.nq, self.N)

        # ============================================================
        # 2. 外部参数
        # ============================================================
        self.q_curr = self.opti.parameter(self.nq, 1)
        self.p_target = self.opti.parameter(3, 1)

        # 动态障碍物预测轨迹，shape = 3 x N
        self.p_obs_seq = self.opti.parameter(3, self.N)

        # 权重参数
        self.w_target = self.opti.parameter(1, 1)
        self.w_smooth = self.opti.parameter(1, 1)
        self.w_obs = self.opti.parameter(1, 1)
        self.w_posture = self.opti.parameter(1, 1)

        # 参考姿态
        self.q_rest = self.opti.parameter(self.nq, 1)

        # ============================================================
        # 3. UR5e DH 参数
        # ============================================================
        self.dh = {
            "d1": 0.1625,
            "a2": -0.425,
            "a3": -0.3922,
            "d4": 0.1267,
            "d5": 0.0997,
            "d6": 0.0996,
        }

        # ============================================================
        # 4. 避障距离设置：全部为软约束
        # ============================================================
        # safe_dist:
        #   软安全距离。进入这个范围后产生二次避障代价。
        #
        # critical_dist:
        #   临界距离。进入这个范围后额外产生更强的高阶惩罚。
        #
        # 注意：
        #   这里不再使用 obstacle hard constraint。
        #   也就是不再写 self.opti.subject_to(dist_sq >= xxx)。
        self.safe_dist = 0.20
        self.critical_dist = 0.10

        # ============================================================
        # 5. 关节限位与速度限位
        # ============================================================
        # 这里仍然保留关节限位，它属于物理可行性约束，不是避障硬约束。
        # 关节2适当收紧，防止肩关节翻到 -pi 附近。
        self.q_min = np.array([-6.28, -2.85, -3.14, -6.28, -6.28, -6.28])
        self.q_max = np.array([ 6.28, -0.60,  3.14,  6.28,  6.28,  6.28])

        # 最大关节速度 rad/s
        self.v_max = 1.2

        # 热启动缓存
        self.last_Q = np.zeros((self.nq, self.N + 1))
        self.last_U = np.zeros((self.nq, self.N))

        # 求解状态记录
        self.solve_count = 0
        self.fail_count = 0
        self.max_consecutive_fails = 5
        self.divergence_threshold = 0.5

        self._build_nlp()
        self._setup_solver()

    # ============================================================
    # CasADi 符号正运动学
    # ============================================================
    def _fk(self, q):
        t1, t2, t3, t4, t5, t6 = q[0], q[1], q[2], q[3], q[4], q[5]

        def rotZ_transZ(theta, d):
            return ca.vertcat(
                ca.horzcat(ca.cos(theta), -ca.sin(theta), 0, 0),
                ca.horzcat(ca.sin(theta),  ca.cos(theta), 0, 0),
                ca.horzcat(0,              0,             1, d),
                ca.horzcat(0,              0,             0, 1),
            )

        def rotX_transX(alpha, a):
            return ca.vertcat(
                ca.horzcat(1, 0,              0,             a),
                ca.horzcat(0, ca.cos(alpha), -ca.sin(alpha), 0),
                ca.horzcat(0, ca.sin(alpha),  ca.cos(alpha), 0),
                ca.horzcat(0, 0,              0,             1),
            )

        T01 = rotZ_transZ(t1, self.dh["d1"]) @ rotX_transX(ca.pi / 2, 0)
        T12 = rotZ_transZ(t2, 0) @ rotX_transX(0, self.dh["a2"])
        T23 = rotZ_transZ(t3, 0) @ rotX_transX(0, self.dh["a3"])
        T34 = rotZ_transZ(t4, self.dh["d4"]) @ rotX_transX(ca.pi / 2, 0)
        T45 = rotZ_transZ(t5, self.dh["d5"]) @ rotX_transX(-ca.pi / 2, 0)
        T56 = rotZ_transZ(t6, self.dh["d6"]) @ rotX_transX(0, 0)

        T02 = T01 @ T12
        T03 = T02 @ T23
        T04 = T03 @ T34
        T06 = T04 @ T45 @ T56

        p_shoulder = T01[0:3, 3]
        p_elbow = T03[0:3, 3]
        p_wrist = T04[0:3, 3]
        p_ee = T06[0:3, 3]

        return p_shoulder, p_elbow, p_wrist, p_ee

    # ============================================================
    # NumPy 数值正运动学
    # ============================================================
    def _fk_numerical(self, q):
        q = np.asarray(q, dtype=float).flatten()
        t1, t2, t3, t4, t5, t6 = q[0], q[1], q[2], q[3], q[4], q[5]

        def rotZ_transZ(theta, d):
            return np.array([
                [np.cos(theta), -np.sin(theta), 0, 0],
                [np.sin(theta),  np.cos(theta), 0, 0],
                [0,              0,             1, d],
                [0,              0,             0, 1],
            ])

        def rotX_transX(alpha, a):
            return np.array([
                [1, 0,              0,             a],
                [0, np.cos(alpha), -np.sin(alpha), 0],
                [0, np.sin(alpha),  np.cos(alpha), 0],
                [0, 0,              0,             1],
            ])

        T01 = rotZ_transZ(t1, self.dh["d1"]) @ rotX_transX(np.pi / 2, 0)
        T12 = rotZ_transZ(t2, 0) @ rotX_transX(0, self.dh["a2"])
        T23 = rotZ_transZ(t3, 0) @ rotX_transX(0, self.dh["a3"])
        T34 = rotZ_transZ(t4, self.dh["d4"]) @ rotX_transX(np.pi / 2, 0)
        T45 = rotZ_transZ(t5, self.dh["d5"]) @ rotX_transX(-np.pi / 2, 0)
        T56 = rotZ_transZ(t6, self.dh["d6"]) @ rotX_transX(0, 0)

        T02 = T01 @ T12
        T03 = T02 @ T23
        T04 = T03 @ T34
        T06 = T04 @ T45 @ T56

        return T01[0:3, 3], T03[0:3, 3], T04[0:3, 3], T06[0:3, 3]

    # ============================================================
    # 点到线段距离平方：符号版
    # ============================================================
    def _capsule_dist_sq(self, pA, pB, p_obs):
        AB = pB - pA
        AO = p_obs - pA

        t = ca.dot(AO, AB) / (ca.dot(AB, AB) + 1e-8)
        t_clamped = ca.fmax(0.0, ca.fmin(1.0, t))

        p_closest = pA + t_clamped * AB
        return ca.sumsqr(p_obs - p_closest)

    # ============================================================
    # 给某个预测状态添加全连杆软避障代价
    # ============================================================
    def _add_obstacle_cost(self, cost, q, p_obs):
        p_sh, p_el, p_wr, p_ee = self._fk(q)

        segments = [
            (p_sh, p_el),  # 大臂
            (p_el, p_wr),  # 小臂
            (p_wr, p_ee),  # 腕部到末端
        ]

        for pA, pB in segments:
            dist_sq = self._capsule_dist_sq(pA, pB, p_obs)
            dist = ca.sqrt(dist_sq + 1e-8)

            # --------------------------------------------------------
            # 1. 普通软避障代价
            # --------------------------------------------------------
            # 进入 safe_dist 后开始产生连续惩罚。
            obs_penalty = ca.fmax(0.0, self.safe_dist - dist) ** 2
            cost += self.w_obs * obs_penalty

            # --------------------------------------------------------
            # 2. 临界距离强惩罚
            # --------------------------------------------------------
            # 仍然是软代价，不是硬约束。
            # 作用：减少机械臂贴脸穿过障碍物的倾向。
            critical_penalty = ca.fmax(0.0, self.critical_dist - dist) ** 4
            cost += 8.0 * self.w_obs * critical_penalty

            # 这里明确不写：
            # self.opti.subject_to(dist_sq >= something)
            # 因此没有避障硬约束。

        return cost

    # ============================================================
    # 构建 NLP
    # ============================================================
    def _build_nlp(self):
        cost = 0

        # 初始状态约束：必要约束，保留
        self.opti.subject_to(self.Q[:, 0] == self.q_curr)

        for k in range(self.N):
            # 离散关节运动学：必要约束，保留
            self.opti.subject_to(
                self.Q[:, k + 1] == self.Q[:, k] + self.U[:, k] * self.dt
            )

            # 速度限制：必要约束，保留
            self.opti.subject_to(
                self.opti.bounded(-self.v_max, self.U[:, k], self.v_max)
            )

            # 关节角限制：必要约束，保留
            self.opti.subject_to(
                self.opti.bounded(self.q_min, self.Q[:, k + 1], self.q_max)
            )

            p_sh, p_el, p_wr, p_ee = self._fk(self.Q[:, k])
            p_obs_k = self.p_obs_seq[:, k]

            # 全连杆软避障
            cost = self._add_obstacle_cost(cost, self.Q[:, k], p_obs_k)

            # 末端追踪目标
            cost += self.w_target * ca.sumsqr(p_ee - self.p_target)

            # 控制能量/平滑
            cost += self.w_smooth * ca.sumsqr(self.U[:, k])

            # 控制变化率，减少抖动
            if k > 0:
                cost += 0.03 * self.w_smooth * ca.sumsqr(
                    self.U[:, k] - self.U[:, k - 1]
                )

            # 姿态正则：温和，不要压制目标到达
            posture_error = self.Q[:, k] - self.q_rest
            joint_weights = np.array([0.2, 0.6, 0.4, 0.2, 0.2, 0.1])
            cost += self.w_posture * ca.sumsqr(
                posture_error * joint_weights.reshape(-1, 1)
            )

            # 关节2靠近下限的软惩罚，不是硬约束
            q2 = self.Q[1, k]
            q2_margin_penalty = ca.fmax(0.0, -2.55 - q2) ** 2
            cost += 80.0 * q2_margin_penalty

        # 终端目标代价
        p_ee_terminal = self._fk(self.Q[:, self.N])[3]
        cost += 4.0 * self.w_target * ca.sumsqr(p_ee_terminal - self.p_target)

        # 终端软避障代价
        cost = self._add_obstacle_cost(
            cost,
            self.Q[:, self.N],
            self.p_obs_seq[:, self.N - 1],
        )

        self.opti.minimize(cost)

    # ============================================================
    # 求解器配置
    # ============================================================
    def _setup_solver(self):
        p_opts = {
            "expand": True,
            "print_time": False,
        }

        s_opts = {
            "max_iter": 160,
            "print_level": 0,
            "sb": "yes",
            "tol": 1e-3,
            "acceptable_tol": 1e-3,
            "acceptable_iter": 5,
        }

        self.opti.solver("ipopt", p_opts, s_opts)

    # ============================================================
    # 热启动重置
    # ============================================================
    def _reset_hotstart(self, q_curr):
        q_curr = np.asarray(q_curr, dtype=float).flatten()
        self.last_Q = np.tile(q_curr.reshape(-1, 1), (1, self.N + 1))
        self.last_U = np.zeros((self.nq, self.N))
        self.fail_count = 0

    # ============================================================
    # 检查热启动是否明显发散
    # ============================================================
    def _check_divergence(self, q_curr, p_target):
        if self.solve_count < 2:
            return False

        q_curr = np.asarray(q_curr, dtype=float).flatten()
        p_target = np.asarray(p_target, dtype=float).flatten()

        last_ee = self._fk_numerical(self.last_Q[:, -1])[3]
        last_pred_error = np.linalg.norm(last_ee - p_target)

        curr_ee = self._fk_numerical(q_curr)[3]
        curr_error = np.linalg.norm(curr_ee - p_target)

        if last_pred_error > self.divergence_threshold:
            return True

        if curr_error > 0.1 and last_pred_error > curr_error * 1.8:
            return True

        return False

    # ============================================================
    # 主求解接口
    # ============================================================
    def solve(self, q_curr, p_target, p_obs, q_rest, weights, v_obs=None):
        """
        q_curr: 当前关节角，shape=(6,)
        p_target: 当前 MPC 追踪目标，shape=(3,)
        p_obs: 当前障碍物位置，shape=(3,)
        q_rest: 参考姿态，shape=(6,)
        weights: [w_target, w_smooth, w_obs, w_posture]
        v_obs: 障碍物速度，shape=(3,)
        """
        self.solve_count += 1

        q_curr = np.asarray(q_curr, dtype=float).flatten()
        p_target = np.asarray(p_target, dtype=float).flatten()
        p_obs = np.asarray(p_obs, dtype=float).flatten()
        q_rest = np.asarray(q_rest, dtype=float).flatten()
        weights = np.asarray(weights, dtype=float).flatten()

        if v_obs is None:
            v_obs = np.zeros(3)
        else:
            v_obs = np.asarray(v_obs, dtype=float).flatten()

        if weights.shape[0] < 4:
            raise ValueError("weights 必须是 [w_target, w_smooth, w_obs, w_posture]")

        # 当前状态如果已经超过 MPC 内部关节限制，先夹回边界内
        q_curr = np.minimum(np.maximum(q_curr, self.q_min + 1e-3), self.q_max - 1e-3)

        # 热启动发散检测
        if self._check_divergence(q_curr, p_target):
            self.fail_count += 1
            if self.fail_count >= 3:
                self._reset_hotstart(q_curr)
        else:
            self.fail_count = max(0, self.fail_count - 1)

        # 构造动态障碍物预测轨迹
        p_obs_seq = np.zeros((3, self.N))
        for k in range(self.N):
            p_obs_seq[:, k] = p_obs + v_obs * self.dt * k

        # 设置参数
        self.opti.set_value(self.q_curr, q_curr.reshape(-1, 1))
        self.opti.set_value(self.p_target, p_target.reshape(-1, 1))
        self.opti.set_value(self.p_obs_seq, p_obs_seq)
        self.opti.set_value(self.q_rest, q_rest.reshape(-1, 1))

        # 权重限幅
        # 这里给 RL 留出比较大的调节空间。
        w_target = float(np.clip(weights[0], 5.0, 200.0))
        w_smooth = float(np.clip(weights[1], 0.01, 0.50))
        w_obs = float(np.clip(weights[2], 0.0, 30000.0))
        w_posture = float(np.clip(weights[3], 0.0, 0.80))

        self.opti.set_value(self.w_target, w_target)
        self.opti.set_value(self.w_smooth, w_smooth)
        self.opti.set_value(self.w_obs, w_obs)
        self.opti.set_value(self.w_posture, w_posture)

        # 热启动
        self.opti.set_initial(self.Q, self.last_Q)
        self.opti.set_initial(self.U, self.last_U)

        try:
            sol = self.opti.solve()

            self.last_Q = sol.value(self.Q)
            self.last_U = sol.value(self.U)

            u_cmd = self.last_U[:, 0]
            u_cmd = np.clip(u_cmd, -self.v_max, self.v_max)

            self.fail_count = 0

            if self.solve_count % 50 == 0:
                ee_now = self._fk_numerical(q_curr)[3]
                dist_goal = np.linalg.norm(ee_now - p_target)
                min_dist = self.get_min_distance_to_obstacle(q_curr, p_obs)
                print(
                    f"MPC #{self.solve_count} 正常求解 | "
                    f"dist_ref={dist_goal:.3f} | "
                    f"min_obs={min_dist:.3f} | "
                    f"q2={q_curr[1]:.2f} | "
                    f"u_norm={np.linalg.norm(u_cmd):.3f} | "
                    f"weights=[{w_target:.1f}, {w_smooth:.3f}, {w_obs:.1f}, {w_posture:.3f}]"
                )

            return u_cmd

        except Exception as e:
            self.fail_count += 1

            print(
                f"⚠️ MPC 求解失败 {self.fail_count}/{self.max_consecutive_fails}: "
                f"{str(e)[:120]}"
            )

            if self.fail_count >= self.max_consecutive_fails:
                print("🚧 MPC 连续求解失败，重置热启动。")
                self._reset_hotstart(q_curr)

            # 失败时返回温和的回正速度，不直接输出随机动作
            u_safe = 0.5 * (q_rest - q_curr)
            u_safe = np.clip(u_safe, -0.3, 0.3)
            return u_safe

    # ============================================================
    # 安全参考姿态
    # ============================================================
    def get_safe_rest_pose(self, q_curr, p_target=None):
        q_curr = np.asarray(q_curr, dtype=float).flatten()

        default_rest = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
        safe_rest = default_rest.copy()

        # q2/q3 给一点跟随当前值的弹性，但不允许后翻太狠
        safe_rest[1] = np.clip(q_curr[1], -2.20, -0.90)
        safe_rest[2] = np.clip(q_curr[2], 0.80, 2.40)

        return safe_rest

    # ============================================================
    # 当前末端位置
    # ============================================================
    def get_current_ee_position(self, q):
        q = np.asarray(q, dtype=float).flatten()
        return self._fk_numerical(q)[3]

    # ============================================================
    # 数值计算：当前机械臂全连杆到障碍物的最小距离
    # ============================================================
    def get_min_distance_to_obstacle(self, q, p_obs):
        q = np.asarray(q, dtype=float).flatten()
        p_obs = np.asarray(p_obs, dtype=float).flatten()

        p_sh, p_el, p_wr, p_ee = self._fk_numerical(q)

        def segment_dist(A, B, P):
            AB = B - A
            AP = P - A
            t = np.clip(
                np.dot(AP, AB) / (np.dot(AB, AB) + 1e-8),
                0.0,
                1.0,
            )
            closest = A + t * AB
            return np.linalg.norm(P - closest)

        d1 = segment_dist(p_sh, p_el, p_obs)
        d2 = segment_dist(p_el, p_wr, p_obs)
        d3 = segment_dist(p_wr, p_ee, p_obs)

        return min(d1, d2, d3)