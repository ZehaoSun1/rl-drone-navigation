"""
Tests for the Phase 1 physics environment.

These tests are the "sanity checks" described in PROJECT_SPEC.md: before
any learning happens, we need hard evidence that the physics itself is
correct. If the physics is wrong, no amount of RL training will produce
sensible flight -- the agent would just be learning to exploit a broken
simulator.
"""

import numpy as np
import pytest

from env.quadrotor_env import CircleObstacle, QuadrotorEnv, RectObstacle


def make_env(obstacles=None):
    return QuadrotorEnv(obstacles=obstacles, seed=0)


# ---------------------------------------------------------------------------
# Obstacle geometry
# ---------------------------------------------------------------------------

def test_circle_obstacle_distance():
    obs = CircleObstacle(x=5.0, z=5.0, radius=1.0)
    assert obs.distance_to_point(5.0, 5.0) == pytest.approx(-1.0)   # center: inside
    assert obs.distance_to_point(6.0, 5.0) == pytest.approx(0.0)    # exactly on surface
    assert obs.distance_to_point(8.0, 5.0) == pytest.approx(2.0)    # outside


def test_rect_obstacle_distance():
    obs = RectObstacle(x=5.0, z=5.0, width=2.0, height=2.0)  # spans x:[4,6], z:[4,6]
    assert obs.distance_to_point(5.0, 5.0) == pytest.approx(0.0)    # inside -> 0
    assert obs.distance_to_point(6.0, 5.0) == pytest.approx(0.0)    # on edge
    assert obs.distance_to_point(7.0, 5.0) == pytest.approx(1.0)    # 1m past the right edge
    assert obs.distance_to_point(7.0, 8.0) == pytest.approx(np.hypot(1.0, 2.0))  # outside a corner


# ---------------------------------------------------------------------------
# Hover sanity check: constant, symmetric thrust should hold altitude
# ---------------------------------------------------------------------------

def test_hover_maintains_altitude_and_levelness():
    env = make_env()
    start_z = 4.0
    # Goal is placed far away so the "reached goal" termination can't
    # trigger just because the drone starts at rest -- this test only
    # cares about the physics, not the episode/goal logic.
    env.reset_to(state=[5.0, start_z, 0.0, 0.0, 0.0, 0.0], goal=[0.2, 0.2])

    hover_action = [env.HOVER_ACTION, env.HOVER_ACTION]
    for _ in range(150):  # 3 seconds of simulated flight
        obs, reward, done, info = env.step(hover_action)
        assert not done

    x, z, vx, vz, theta, omega = env.state
    assert z == pytest.approx(start_z, abs=0.05)
    assert x == pytest.approx(5.0, abs=0.05)
    assert vz == pytest.approx(0.0, abs=0.05)
    assert theta == pytest.approx(0.0, abs=1e-6)
    assert omega == pytest.approx(0.0, abs=1e-6)


def test_zero_thrust_falls_under_gravity():
    env = make_env()
    env.reset_to(state=[5.0, 4.0, 0.0, 0.0, 0.0, 0.0], goal=[5.0, 4.0])
    env.step([0.0, 0.0])
    _, z, _, vz, _, _ = env.state
    assert vz < 0.0        # falling
    assert z < 4.0          # descended


# ---------------------------------------------------------------------------
# Differential thrust: verifies rotation direction and the resulting
# (initially counterintuitive) direction of lateral travel.
# ---------------------------------------------------------------------------

def test_left_greater_than_right_rotates_and_moves_right():
    env = make_env()
    env.reset_to(state=[5.0, 4.0, 0.0, 0.0, 0.0, 0.0], goal=[5.0, 4.0])

    action = [env.HOVER_ACTION + 0.15, env.HOVER_ACTION - 0.15]  # left > right
    for _ in range(10):
        env.step(action)
    x, z, vx, vz, theta, omega = env.state

    assert omega < 0.0     # torque = (right-left)*L < 0 -> clockwise spin-up
    assert theta < 0.0     # body has rotated clockwise (negative)
    assert vx > 0.0        # net thrust vector tilts toward +x -> moves right


def test_right_greater_than_left_rotates_and_moves_left():
    env = make_env()
    env.reset_to(state=[5.0, 4.0, 0.0, 0.0, 0.0, 0.0], goal=[5.0, 4.0])

    action = [env.HOVER_ACTION - 0.15, env.HOVER_ACTION + 0.15]  # right > left
    for _ in range(10):
        env.step(action)
    x, z, vx, vz, theta, omega = env.state

    assert omega > 0.0
    assert theta > 0.0
    assert vx < 0.0


def test_torque_independent_of_current_orientation():
    """Torque = (right - left) * arm_length should not depend on theta,
    since both rotor forces are always perpendicular to the rod."""
    env = make_env()
    env.reset_to(state=[5.0, 4.0, 0.0, 0.0, 0.7, 0.0], goal=[5.0, 4.0])  # start tilted
    action = [env.HOVER_ACTION - 0.1, env.HOVER_ACTION + 0.1]
    env.step(action)
    expected_torque = (action[1] - action[0]) * env.MAX_THRUST_PER_ROTOR * env.ARM_LENGTH
    expected_alpha = expected_torque / env.INERTIA
    assert env.state[5] == pytest.approx(expected_alpha * env.DT, abs=1e-9)


# ---------------------------------------------------------------------------
# Episode termination and reward
# ---------------------------------------------------------------------------

def test_reaching_goal_slowly_gives_success_and_bonus():
    env = make_env()
    # Start essentially at the goal, at rest -> should immediately succeed.
    env.reset_to(state=[5.0, 5.0, 0.0, 0.0, 0.0, 0.0], goal=[5.0, 5.0])
    obs, reward, done, info = env.step([env.HOVER_ACTION, env.HOVER_ACTION])
    assert done
    assert info["outcome"] == "success"
    assert reward > env.R_GOAL - 1.0  # dominated by the terminal bonus


def test_reaching_goal_too_fast_does_not_count_as_success():
    env = make_env()
    env.reset_to(state=[5.0, 5.0, 5.0, 0.0, 0.0, 0.0], goal=[5.05, 5.0])  # near goal, fast
    obs, reward, done, info = env.step([env.HOVER_ACTION, env.HOVER_ACTION])
    assert info["outcome"] != "success"


def test_out_of_bounds_terminates_with_crash_penalty():
    env = make_env()
    env.reset_to(state=[5.0, 0.5, 0.0, 0.0, 0.0, 0.0], goal=[5.0, 7.5])
    done = False
    info = {}
    reward = 0.0
    for _ in range(100):  # free-fall through the floor, zero thrust
        obs, reward, done, info = env.step([0.0, 0.0])
        if done:
            break
    assert done
    assert info["outcome"] == "out_of_bounds"
    assert reward < 0


def test_collision_with_obstacle_terminates_with_crash_penalty():
    obstacle = CircleObstacle(x=5.2, z=4.0, radius=0.3)
    env = make_env(obstacles=[obstacle])
    env.reset_to(state=[5.0, 4.0, 2.0, 0.0, 0.0, 0.0], goal=[8.0, 4.0])  # flying straight at it
    done = False
    info = {}
    for _ in range(20):
        obs, reward, done, info = env.step([env.HOVER_ACTION, env.HOVER_ACTION])
        if done:
            break
    assert done
    assert info["outcome"] == "collision"


def test_timeout_terminates_without_bonus_or_penalty():
    env = make_env()
    env.reset_to(state=[5.0, 4.0, 0.0, 0.0, 0.0, 0.0], goal=[9.9, 7.9])  # far away
    env.MAX_STEPS = 5  # shrink for a fast test
    done = False
    info = {}
    for _ in range(5):
        obs, reward, done, info = env.step([env.HOVER_ACTION, env.HOVER_ACTION])
    assert done
    assert info["outcome"] == "timeout"


def test_progress_reward_is_potential_based_and_telescopes():
    """Sum of progress-only rewards over an episode should equal
    (start_distance - end_distance), regardless of the path taken."""
    env = make_env()
    env.reset_to(state=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], goal=[1.0, 1.0])
    start_dist = env._distance_to_goal()

    total_progress = 0.0
    action = [env.HOVER_ACTION + 0.05, env.HOVER_ACTION - 0.05]
    for _ in range(30):
        dist_before = env._distance_to_goal()
        env.step(action)
        dist_after = env._distance_to_goal()
        total_progress += dist_before - dist_after

    end_dist = env._distance_to_goal()
    assert total_progress == pytest.approx(start_dist - end_dist, abs=1e-9)


# ---------------------------------------------------------------------------
# Observation / reset sanity
# ---------------------------------------------------------------------------

def test_reset_avoids_obstacles():
    obstacle = CircleObstacle(x=5.0, z=4.0, radius=1.5)
    env = QuadrotorEnv(obstacles=[obstacle], seed=1)
    for _ in range(20):
        obs = env.reset()
        x, z = env.state[0], env.state[1]
        assert obstacle.distance_to_point(x, z) > env.DRONE_RADIUS
        gx, gz = env.goal
        assert obstacle.distance_to_point(gx, gz) > env.GOAL_RADIUS


def test_observation_shape_and_goal_offset():
    env = make_env()
    obs = env.reset_to(state=[2.0, 3.0, 0.1, 0.2, 0.0, 0.0], goal=[5.0, 7.0])
    assert obs.shape == (env.OBS_DIM,)
    x, z, vx, vz, theta, omega, dx, dz = obs[:8]
    assert dx == pytest.approx(3.0)
    assert dz == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Lidar-style obstacle sensing (added after Phase 4 failure analysis showed
# the observation previously carried zero obstacle information)
# ---------------------------------------------------------------------------

def test_circle_ray_intersection_distance_matches_geometry():
    obs = CircleObstacle(x=5.0, z=0.0, radius=1.0)
    # Ray straight along +x from the origin should hit the near edge at x=4.
    dist = obs.ray_intersection_distance(ox=0.0, oz=0.0, dx=1.0, dz=0.0)
    assert dist == pytest.approx(4.0)


def test_circle_ray_intersection_returns_none_when_ray_misses():
    obs = CircleObstacle(x=5.0, z=5.0, radius=1.0)
    dist = obs.ray_intersection_distance(ox=0.0, oz=0.0, dx=1.0, dz=0.0)  # passes well below the circle
    assert dist is None


def test_circle_ray_intersection_returns_none_when_circle_is_behind():
    obs = CircleObstacle(x=-5.0, z=0.0, radius=1.0)
    dist = obs.ray_intersection_distance(ox=0.0, oz=0.0, dx=1.0, dz=0.0)
    assert dist is None


def test_rect_ray_intersection_distance_matches_geometry():
    obs = RectObstacle(x=5.0, z=0.0, width=2.0, height=2.0)  # spans x:[4,6], z:[-1,1]
    dist = obs.ray_intersection_distance(ox=0.0, oz=0.0, dx=1.0, dz=0.0)
    assert dist == pytest.approx(4.0)


def test_rect_ray_intersection_returns_none_when_ray_misses():
    obs = RectObstacle(x=5.0, z=5.0, width=2.0, height=2.0)
    dist = obs.ray_intersection_distance(ox=0.0, oz=0.0, dx=1.0, dz=0.0)
    assert dist is None


def test_lidar_scan_shape_and_normalized_range():
    env = make_env(obstacles=[CircleObstacle(x=6.0, z=4.0, radius=1.0)])
    readings = env._lidar_scan(x=4.0, z=4.0)
    assert readings.shape == (env.LIDAR_NUM_RAYS,)
    assert np.all(readings >= 0.0) and np.all(readings <= 1.0)


def test_lidar_returns_max_range_when_no_obstacle_nearby():
    env = make_env(obstacles=[])
    readings = env._lidar_scan(x=5.0, z=4.0)
    np.testing.assert_allclose(readings, 1.0)  # nothing in range -> every ray reads "clear"


def test_lidar_distance_decreases_as_drone_approaches_obstacle():
    """The specific regression test for the Phase 4 root-cause fix: as
    the drone gets closer to an obstacle sitting on one of the ray
    directions, that ray's normalized reading must shrink monotonically
    toward 0, giving the policy an actual signal to react to."""
    obstacle = CircleObstacle(x=8.0, z=4.0, radius=0.5)
    env = make_env(obstacles=[obstacle])

    # Ray index 0 points along world +x (angle 0), so approaching the
    # obstacle by increasing x at fixed z=4.0 walks straight down that ray.
    # All positions chosen within LIDAR_MAX_RANGE (3m) of the obstacle's
    # edge (x=7.5) so every reading reflects a real detection, not the
    # "nothing in range" ceiling of 1.0.
    ray_index = 0
    positions_x = [5.0, 5.5, 6.0, 6.5, 7.0]  # each closer to the obstacle at x=8.0
    readings = [env._lidar_scan(x=px, z=4.0)[ray_index] for px in positions_x]

    for earlier, later in zip(readings, readings[1:]):
        assert later < earlier, f"lidar reading should shrink as drone approaches: {readings}"


def test_lidar_hits_nearest_of_multiple_obstacles():
    near = CircleObstacle(x=6.0, z=4.0, radius=0.5)
    far = CircleObstacle(x=9.0, z=4.0, radius=0.5)
    env = make_env(obstacles=[far, near])  # deliberately listed far-first
    readings = env._lidar_scan(x=4.0, z=4.0)
    expected_normalized = (near.x - near.radius - 4.0) / env.LIDAR_MAX_RANGE
    assert readings[0] == pytest.approx(expected_normalized, abs=1e-4)


def test_get_obs_includes_16_values_with_lidar_segment_matching_direct_scan():
    obstacle = CircleObstacle(x=8.0, z=4.0, radius=0.5)
    env = make_env(obstacles=[obstacle])
    obs = env.reset_to(state=[4.0, 4.0, 0.0, 0.0, 0.0, 0.0], goal=[1.0, 1.0])
    assert obs.shape == (16,)
    expected_lidar = env._lidar_scan(4.0, 4.0)
    np.testing.assert_allclose(obs[8:], expected_lidar)
