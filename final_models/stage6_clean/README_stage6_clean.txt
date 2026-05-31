Stage6 clean final checkpoint

Model:
stage6_clean_model.zip

VecNormalize:
stage6_clean_vecnormalize.pkl

Original source:
./models_rl_mpc_stage6_obstacle_random/ppo_ur5e_rl_mpc_stage6_obstacle_random_continued_50k.zip
./models_rl_mpc_stage6_obstacle_random/vec_normalize_stage6_continued_50k_recovered.pkl

Environment setting:
randomize_target=True
randomize_obstacle=True
randomize_scenario=False
success_threshold=0.08
max_steps=360

Target range:
x = (0.35, 0.58)
y = (-0.22, 0.22)
z = (0.30, 0.52)

MPC/RL setting:
w_obs range = [500, 20000]
distance penalty = 3.0
progress reward = 120.0

100-episode no-viewer test result:
success = 86
collision = 1
timeout = 13
success_rate = 0.860
collision_rate = 0.010
timeout_rate = 0.130
mean_final_dist = 0.094 m
mean_final_min_obs = 0.249 m

Notes:
Timeouts are mainly concentrated in positive-y occlusion-like target regions.
Stage6b and Stage6c fine-tuning attempts are not used as final checkpoints.
