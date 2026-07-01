"""
Phase 1 manual control demo.

Flies the drone through a hand-scripted (open-loop) sequence of rotor
commands -- no RL, no feedback controller navigating toward a goal -- and
renders the result as an animated GIF. The point is to show the physics
engine responding believably to control inputs in an environment that
contains obstacles, before any learning is introduced in later phases.

Each "maneuver" below is a pair of opposite thrust-imbalance pulses of
equal magnitude and duration. Because torque is proportional to the
thrust difference (see env/quadrotor_env.py), an imbalance pulse followed
by its exact negation always returns the angular velocity (omega) to
zero -- but leaves a net *residual* tilt, which is what lets the drone
hold a bank angle and cruise sideways. Repeating the negated pair again
later removes that residual tilt and returns the drone to level flight.
This doublet/relevel pattern is hand-tuned here (by simulating ahead of
time), not computed by any onboard controller -- it is the scripted
equivalent of stick movements a human pilot would make.

A small symmetric thrust "boost" (equal on both rotors, so it adds no
torque) is applied during sustained banks to counteract the real
aerodynamic fact that a tilted rotor thrust vector has a smaller vertical
component (lift ~ cos(theta)) -- without it the drone gently sinks while
banked, exactly as a real quadrotor would.

As required by CLAUDE.md: plt.show() is never called; the figure is
saved and closed.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle

from env.quadrotor_env import CircleObstacle, QuadrotorEnv, RectObstacle

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# (steps, differential d, symmetric boost b) -> action = [H + d + b, H - d + b]
FLIGHT_PLAN = [
    (25, 0.0, 0.0),                          # settle into hover
    (12, 0.035, 0.0), (12, -0.035, 0.0),     # bank cycle 1 -> residual rightward tilt
    (45, 0.0, 0.022),                        # cruise 1 (lift-compensated)
    (12, -0.035, 0.0), (12, 0.035, 0.0),     # relevel cycle 1
    (15, 0.0, 0.0),                          # brief level coast
    (12, 0.035, 0.0), (12, -0.035, 0.0),     # bank cycle 2
    (45, 0.0, 0.022),                        # cruise 2
    (12, -0.035, 0.0), (12, 0.035, 0.0),     # relevel cycle 2
    (15, 0.0, 0.0),                          # coast
    (16, -0.05, 0.0), (16, 0.05, 0.0),       # brake cycle -> opposite residual tilt
    (25, 0.0, 0.022),                        # hold brake tilt to bleed off speed
    (16, 0.05, 0.0), (16, -0.05, 0.0),       # relevel after braking (mirrors brake cycle)
    (30, 0.0, 0.0),                          # coast off remaining speed under drag
    (20, 0.0, 0.0),                          # final hover settle
]

START_STATE = [1.0, 4.5, 0.0, 0.0, 0.0, 0.0]
GOAL = [8.5, 5.5]   # not targeted by the scripted pilot -- just a scene marker

OBSTACLES = [
    CircleObstacle(x=3.5, z=2.5, radius=1.0),
    CircleObstacle(x=6.0, z=7.0, radius=0.9),
    RectObstacle(x=8.2, z=2.6, width=1.6, height=1.6),
]


def simulate():
    env = QuadrotorEnv(obstacles=OBSTACLES)
    env.reset_to(state=START_STATE, goal=GOAL)
    hover = env.HOVER_ACTION

    states = [env.state.copy()]
    actions = [(hover, hover)]
    for steps, d, boost in FLIGHT_PLAN:
        left, right = hover + d + boost, hover - d + boost
        for _ in range(steps):
            env.step([left, right])
            states.append(env.state.copy())
            actions.append((left, right))

    return env, np.array(states), np.array(actions)


def render_gif(env, states, actions, frame_stride=3, fps=25):
    fig, ax = plt.subplots(figsize=(9, 7.2))
    ax.set_xlim(0, env.WORLD_WIDTH)
    ax.set_ylim(0, env.WORLD_HEIGHT)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("Phase 1: manual scripted control inputs in an obstacle environment")

    for obs in OBSTACLES:
        if isinstance(obs, CircleObstacle):
            ax.add_patch(Circle((obs.x, obs.z), obs.radius, color="firebrick", alpha=0.6))
        else:
            ax.add_patch(Rectangle(
                (obs.x - obs.width / 2, obs.z - obs.height / 2),
                obs.width, obs.height, color="firebrick", alpha=0.6,
            ))

    ax.add_patch(Circle(tuple(env.goal), env.GOAL_RADIUS, color="gold", alpha=0.5, label="goal"))

    trail_line, = ax.plot([], [], color="steelblue", linewidth=1.0, alpha=0.6)
    body_line, = ax.plot([], [], color="black", linewidth=3.0)
    rotor_l = ax.scatter([], [], color="tab:blue", s=40, zorder=5)
    rotor_r = ax.scatter([], [], color="tab:orange", s=40, zorder=5)
    thrust_l, = ax.plot([], [], color="tab:blue", linewidth=2.0)
    thrust_r, = ax.plot([], [], color="tab:orange", linewidth=2.0)
    time_text = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top")

    frame_indices = list(range(0, len(states), frame_stride))
    thrust_arrow_scale = 1.2  # meters of arrow length per unit of MAX_THRUST_PER_ROTOR-normalized thrust

    def rotor_positions(x, z, theta):
        # Rotate the body-frame rotor offsets (+-ARM_LENGTH, 0) into world frame.
        c, s = np.cos(theta), np.sin(theta)
        right = np.array([x + env.ARM_LENGTH * c, z + env.ARM_LENGTH * s])
        left = np.array([x - env.ARM_LENGTH * c, z - env.ARM_LENGTH * s])
        return left, right

    def update(frame_num):
        i = frame_indices[frame_num]
        x, z, vx, vz, theta, omega = states[i]
        left_action, right_action = actions[i]
        left_pos, right_pos = rotor_positions(x, z, theta)

        body_line.set_data([left_pos[0], right_pos[0]], [left_pos[1], right_pos[1]])
        rotor_l.set_offsets([left_pos])
        rotor_r.set_offsets([right_pos])

        # Body "up" direction (perpendicular to the rod), used to draw
        # each rotor's thrust vector.
        up = np.array([-np.sin(theta), np.cos(theta)])
        thrust_l.set_data(
            [left_pos[0], left_pos[0] + up[0] * left_action * thrust_arrow_scale],
            [left_pos[1], left_pos[1] + up[1] * left_action * thrust_arrow_scale],
        )
        thrust_r.set_data(
            [right_pos[0], right_pos[0] + up[0] * right_action * thrust_arrow_scale],
            [right_pos[1], right_pos[1] + up[1] * right_action * thrust_arrow_scale],
        )

        trail_line.set_data(states[:i + 1, 0], states[:i + 1, 1])
        time_text.set_text(f"t = {i * env.DT:.2f}s")
        return body_line, rotor_l, rotor_r, thrust_l, thrust_r, trail_line, time_text

    anim = FuncAnimation(fig, update, frames=len(frame_indices), blit=False)
    out_path = os.path.join(RESULTS_DIR, "phase1_manual_control_demo.gif")
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close("all")
    print(f"[manual control demo] saved {out_path} ({len(frame_indices)} frames)")


if __name__ == "__main__":
    env, states, actions = simulate()
    print(f"Simulated {len(states)} steps ({len(states) * env.DT:.2f}s of flight)")
    print(f"x range: [{states[:,0].min():.2f}, {states[:,0].max():.2f}]  (world width {env.WORLD_WIDTH})")
    print(f"z range: [{states[:,1].min():.2f}, {states[:,1].max():.2f}]  (world height {env.WORLD_HEIGHT})")
    print(f"max |theta|: {np.degrees(np.abs(states[:,4])).max():.2f} deg")
    render_gif(env, states, actions)
