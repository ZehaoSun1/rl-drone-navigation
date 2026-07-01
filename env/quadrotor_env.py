"""
Custom 2D planar quadrotor environment, built from scratch (no OpenAI
Gym / Gymnasium dependency).

Physical model
--------------
The drone is a rigid rod of length 2*ARM_LENGTH with a rotor at each end.
Each rotor produces a thrust force that always points along the drone's
own "up" direction (perpendicular to the rod) -- it rotates together with
the body. This is what makes the system underactuated: there are only two
scalar controls (left thrust, right thrust) but three degrees of freedom
(x, z, theta). The drone cannot move sideways without first rotating to
point its thrust vector sideways, which is the central control challenge
of quadrotor flight.

Sign conventions
-----------------
theta is the body's rotation angle in the standard counter-clockwise-
positive math convention, measured from vertical. At theta = 0 the body
is level and thrust points straight up. The right rotor sits at body-frame
offset (+ARM_LENGTH, 0), the left rotor at (-ARM_LENGTH, 0).

A subtlety worth internalizing: increasing LEFT thrust relative to right
makes the drone roll so its right side dips and its thrust vector tilts
toward +x -- i.e. left > right makes it move RIGHT. This is exactly how
a real quadrotor rolls to translate, and it is validated explicitly in
tests/test_quadrotor_env.py.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class CircleObstacle:
    x: float
    z: float
    radius: float

    def distance_to_point(self, px: float, pz: float) -> float:
        """Signed distance from the obstacle surface to (px, pz); negative = inside."""
        return float(np.hypot(px - self.x, pz - self.z) - self.radius)


@dataclass
class RectObstacle:
    x: float       # center x
    z: float       # center z
    width: float
    height: float

    def distance_to_point(self, px: float, pz: float) -> float:
        """Distance from the rectangle surface to (px, pz); 0 if inside."""
        half_w, half_h = self.width / 2.0, self.height / 2.0
        dx = max(abs(px - self.x) - half_w, 0.0)
        dz = max(abs(pz - self.z) - half_h, 0.0)
        return float(np.hypot(dx, dz))


class QuadrotorEnv:
    """A minimal reset()/step() interface, in the same spirit as Gym's
    API, but implemented independently -- there is no external RL
    environment library involved anywhere in this class."""

    # ---- physical constants ----
    GRAVITY = 9.81            # m/s^2
    MASS = 1.0                # kg
    ARM_LENGTH = 0.2          # m, center-of-mass to each rotor
    INERTIA = 0.05            # kg*m^2, moment of inertia about center of mass
    DRAG_COEF = 0.15          # N per (m/s), simple linear drag
    DT = 0.02                 # s, integration timestep (50 Hz)

    # Thrust-to-weight ratio of 1.5 gives enough control authority to
    # both climb and tilt for lateral motion; below ~1.0 the drone
    # could never even counteract gravity.
    THRUST_TO_WEIGHT = 1.5
    MAX_THRUST_PER_ROTOR = THRUST_TO_WEIGHT * MASS * GRAVITY / 2.0
    HOVER_ACTION = (MASS * GRAVITY / 2.0) / MAX_THRUST_PER_ROTOR  # normalized action that exactly hovers

    # ---- world / task constants ----
    WORLD_WIDTH = 10.0
    WORLD_HEIGHT = 8.0
    DRONE_RADIUS = 0.15       # collision radius of the drone body
    GOAL_RADIUS = 0.3
    GOAL_SPEED_LIMIT = 0.5    # m/s -- must be "arriving", not just passing through
    MAX_STEPS = 500

    # ---- reward weights (see PROJECT_SPEC.md Phase 1 discussion) ----
    W_PROGRESS = 1.0     # potential-based shaping toward the goal
    W_TIME = 0.01        # per-step cost, discourages loitering
    W_EFFORT = 0.001     # penalizes jittery/max-thrust control
    R_GOAL = 100.0       # terminal bonus for a successful arrival
    R_CRASH = -100.0     # terminal penalty for collision / out of bounds

    def __init__(self, obstacles: Optional[List] = None, seed: Optional[int] = None):
        self.obstacles = obstacles if obstacles is not None else []
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(6, dtype=np.float64)   # [x, z, vx, vz, theta, omega]
        self.goal = np.zeros(2, dtype=np.float64)
        self.steps = 0
        self._prev_dist = 0.0

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def _sample_free_point(self, margin: float) -> Tuple[float, float]:
        """Rejection-sample a point at least `margin` away from every obstacle."""
        for _ in range(1000):
            x = self.rng.uniform(margin, self.WORLD_WIDTH - margin)
            z = self.rng.uniform(margin, self.WORLD_HEIGHT - margin)
            if all(obs.distance_to_point(x, z) > margin for obs in self.obstacles):
                return x, z
        raise RuntimeError("Could not find a free point -- obstacles too dense for this world size.")

    def reset(self) -> np.ndarray:
        start_x, start_z = self._sample_free_point(margin=self.DRONE_RADIUS * 2)
        goal_x, goal_z = self._sample_free_point(margin=self.GOAL_RADIUS)
        self.goal = np.array([goal_x, goal_z])
        self.state = np.array([start_x, start_z, 0.0, 0.0, 0.0, 0.0])
        self.steps = 0
        self._prev_dist = self._distance_to_goal()
        return self._get_obs()

    def reset_to(self, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Force a specific state/goal -- used by tests and the physics
        validation script, where we need exact, repeatable conditions
        rather than a random reset."""
        self.state = np.array(state, dtype=np.float64)
        self.goal = np.array(goal, dtype=np.float64)
        self.steps = 0
        self._prev_dist = self._distance_to_goal()
        return self._get_obs()

    def _distance_to_goal(self) -> float:
        x, z = self.state[0], self.state[1]
        return float(np.hypot(x - self.goal[0], z - self.goal[1]))

    def _get_obs(self) -> np.ndarray:
        # The observation includes the goal *offset* (dx, dz) rather than
        # making the network infer it from two separate absolute
        # positions -- this is standard practice and makes the task
        # translation-invariant, which is much easier to learn.
        x, z, vx, vz, theta, omega = self.state
        dx = self.goal[0] - x
        dz = self.goal[1] - z
        return np.array([x, z, vx, vz, theta, omega, dx, dz], dtype=np.float32)

    def step(self, action) -> Tuple[np.ndarray, float, bool, dict]:
        left, right = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0)
        left_thrust = left * self.MAX_THRUST_PER_ROTOR
        right_thrust = right * self.MAX_THRUST_PER_ROTOR

        x, z, vx, vz, theta, omega = self.state

        total_thrust = left_thrust + right_thrust
        # Body "up" direction (0, 1) rotated by theta into world frame.
        fx = -total_thrust * np.sin(theta) - self.DRAG_COEF * vx
        fz = total_thrust * np.cos(theta) - self.MASS * self.GRAVITY - self.DRAG_COEF * vz
        ax = fx / self.MASS
        az = fz / self.MASS

        # Torque about the center of mass depends only on the thrust
        # difference and the arm length -- it does not depend on the
        # current orientation theta, since both rotor forces are always
        # perpendicular to the rod.
        torque = (right_thrust - left_thrust) * self.ARM_LENGTH
        alpha = torque / self.INERTIA

        # Semi-implicit (symplectic) Euler: update velocities first, then
        # use the *new* velocities to update position. Much more stable
        # than plain (explicit) Euler for oscillatory systems like this.
        vx += ax * self.DT
        vz += az * self.DT
        omega += alpha * self.DT
        x += vx * self.DT
        z += vz * self.DT
        theta += omega * self.DT

        self.state = np.array([x, z, vx, vz, theta, omega])
        self.steps += 1

        reward, done, info = self._compute_reward_and_done(left, right)
        return self._get_obs(), reward, done, info

    def _compute_reward_and_done(self, left: float, right: float) -> Tuple[float, bool, dict]:
        x, z, vx, vz, theta, omega = self.state
        dist = self._distance_to_goal()
        speed = float(np.hypot(vx, vz))

        # 1. Progress shaping (potential-based: phi(s) = -distance_to_goal).
        # Telescopes to (final_dist - start_dist) over an episode, so it
        # rewards the *outcome* without biasing the agent toward any
        # particular path.
        reward = self.W_PROGRESS * (self._prev_dist - dist)
        self._prev_dist = dist

        # 2. Time penalty -- without this, the telescoping property above
        # means loitering forever near the goal costs nothing.
        reward -= self.W_TIME

        # 3. Control-effort penalty -- discourages jittery, max-thrust
        # control in favor of smoother, more physically plausible flight.
        reward -= self.W_EFFORT * (left ** 2 + right ** 2)

        done = False
        info = {"outcome": "running"}

        out_of_bounds = not (0.0 <= x <= self.WORLD_WIDTH and 0.0 <= z <= self.WORLD_HEIGHT)
        collided = any(obs.distance_to_point(x, z) <= self.DRONE_RADIUS for obs in self.obstacles)
        reached_goal = dist <= self.GOAL_RADIUS and speed <= self.GOAL_SPEED_LIMIT

        if reached_goal:
            reward += self.R_GOAL
            done = True
            info["outcome"] = "success"
        elif collided or out_of_bounds:
            reward += self.R_CRASH
            done = True
            info["outcome"] = "collision" if collided else "out_of_bounds"
        elif self.steps >= self.MAX_STEPS:
            done = True
            info["outcome"] = "timeout"

        return float(reward), done, info
