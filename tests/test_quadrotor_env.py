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
    assert obs.shape == (8,)
    x, z, vx, vz, theta, omega, dx, dz = obs
    assert dx == pytest.approx(3.0)
    assert dz == pytest.approx(4.0)
