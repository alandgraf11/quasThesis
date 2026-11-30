import numpy as np
import matplotlib.pyplot as plt
from itertools import count
from time import perf_counter

from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def quaternion_to_rotation_matrix(q):
    """
    Convert scalar-first quaternion [qw, qx, qy, qz]
    into a 3x3 body-to-world rotation matrix.
    """
    q = np.asarray(q, dtype=float).reshape(4)

    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.eye(3)

    qw, qx, qy, qz = q / norm

    return np.array([
        [
            1 - 2 * (qy**2 + qz**2),
            2 * (qx*qy - qw*qz),
            2 * (qx*qz + qw*qy),
        ],
        [
            2 * (qx*qy + qw*qz),
            1 - 2 * (qx**2 + qz**2),
            2 * (qy*qz - qw*qx),
        ],
        [
            2 * (qx*qz - qw*qy),
            2 * (qy*qz + qw*qx),
            1 - 2 * (qx**2 + qy**2),
        ],
    ])


def create_hopper_geometry():
    """
    Create a rocket-like vehicle in the body frame.

    Body +Z points toward the nose.
    """

    radius = 0.28
    body_length = 0.90
    nose_length = 0.42
    nozzle_length = 0.16
    nozzle_radius = 0.18
    fin_height = 0.28
    fin_length = 0.38
    n = 24

    vertices = []
    faces = []

    # --------------------------------------------------------------
    # Main cylindrical body
    # --------------------------------------------------------------

    rear_ring = []
    front_ring = []

    for i in range(n):
        theta = 2.0 * np.pi * i / n

        rear_ring.append(len(vertices))
        vertices.append([
            radius * np.cos(theta),
            radius * np.sin(theta),
            0.0,
        ])

        front_ring.append(len(vertices))
        vertices.append([
            radius * np.cos(theta),
            radius * np.sin(theta),
            body_length,
        ])

    for i in range(n):
        j = (i + 1) % n
        faces.append([
            rear_ring[i],
            rear_ring[j],
            front_ring[j],
            front_ring[i],
        ])

    rear_center = len(vertices)
    vertices.append([0.0, 0.0, 0.0])

    for i in range(n):
        j = (i + 1) % n
        faces.append([
            rear_center,
            rear_ring[j],
            rear_ring[i],
        ])

    # --------------------------------------------------------------
    # Nose cone
    # --------------------------------------------------------------

    nose_tip = len(vertices)
    vertices.append([0.0, 0.0, body_length + nose_length])

    for i in range(n):
        j = (i + 1) % n
        faces.append([
            front_ring[i],
            front_ring[j],
            nose_tip,
        ])

    # --------------------------------------------------------------
    # Engine nozzle
    # --------------------------------------------------------------

    nozzle_outer_ring = []

    for i in range(n):
        theta = 2.0 * np.pi * i / n

        nozzle_outer_ring.append(len(vertices))
        vertices.append([
            nozzle_radius * np.cos(theta),
            nozzle_radius * np.sin(theta),
            -nozzle_length,
        ])

    for i in range(n):
        j = (i + 1) % n
        faces.append([
            rear_ring[i],
            nozzle_outer_ring[i],
            nozzle_outer_ring[j],
            rear_ring[j],
        ])

    nozzle_center = len(vertices)
    vertices.append([0.0, 0.0, -nozzle_length])

    for i in range(n):
        j = (i + 1) % n
        faces.append([
            nozzle_center,
            nozzle_outer_ring[i],
            nozzle_outer_ring[j],
        ])

    # --------------------------------------------------------------
    # Three fins
    # --------------------------------------------------------------

    fin_start_z = 0.08
    fin_end_z = fin_start_z + fin_length
    thickness = 0.035
    inner_radius = radius * 0.90
    outer_radius = radius + fin_height

    for k in range(3):
        theta = 2.0 * np.pi * k / 3.0

        radial = np.array([
            np.cos(theta),
            np.sin(theta),
            0.0,
        ])

        tangential = np.array([
            -np.sin(theta),
            np.cos(theta),
            0.0,
        ])

        p0 = radial * inner_radius + np.array(
            [0.0, 0.0, fin_start_z]
        ) + tangential * thickness

        p1 = radial * inner_radius + np.array(
            [0.0, 0.0, fin_end_z]
        ) + tangential * thickness

        p2 = radial * outer_radius + np.array(
            [0.0, 0.0, fin_start_z + 0.05]
        ) + tangential * thickness

        p3 = radial * outer_radius + np.array(
            [0.0, 0.0, fin_end_z - 0.08]
        ) + tangential * thickness

        p4 = radial * inner_radius + np.array(
            [0.0, 0.0, fin_start_z]
        ) - tangential * thickness

        p5 = radial * inner_radius + np.array(
            [0.0, 0.0, fin_end_z]
        ) - tangential * thickness

        p6 = radial * outer_radius + np.array(
            [0.0, 0.0, fin_start_z + 0.05]
        ) - tangential * thickness

        p7 = radial * outer_radius + np.array(
            [0.0, 0.0, fin_end_z - 0.08]
        ) - tangential * thickness

        idx = []

        for p in [p0, p1, p2, p3, p4, p5, p6, p7]:
            idx.append(len(vertices))
            vertices.append(p)

        faces.extend([
            [idx[0], idx[1], idx[3], idx[2]],
            [idx[4], idx[6], idx[7], idx[5]],
            [idx[1], idx[5], idx[7], idx[3]],
            [idx[0], idx[2], idx[6], idx[4]],
            [idx[2], idx[3], idx[7], idx[6]],
        ])

    return np.asarray(vertices), faces


def animate_hopper(
    states,
    dt=None,
    time=None,
    trail=True,
    show_body_axes=True,
    scale=4.0,
    t_fault=None,
    fault_name=None,
    ghost=None,
    speeds=(0.5, 1, 2, 4, 8, 16),
):
    """
    Animate a lander trajectory (state layout: p, v, q, w, u, ...) with playback controls:
    play/pause (button or space bar), speed buttons and a time slider to scroll back and forth.

    Parameters
    ----------
    states : ndarray
        Shape (N, n_states) or (N, n_states, 1); p (0:3), v (3:6) and q (6:10) are used.
    dt : float
        Time between consecutive state samples [s] (uniform grid). Give either dt or time.
    time : ndarray
        Time of each state [s]; may be uneven (a fault run joins two OCP grids).
    trail : bool
        Show the flown trajectory (gray before the fault, red after it).
    show_body_axes : bool
        Show body-fixed coordinate axes.
    scale : float
        Size factor for the drawn vehicle (1.0 -> about 1.5 m tall; 4.0 -> lander size).
    t_fault, fault_name :
        Fault time [s] and name; shown in the info text once the playback passes t_fault.
    ghost : ndarray
        Optional positions (M, 3) of the nominal after the fault, drawn faint and dashed.
    speeds : tuple
        Playback speeds offered as buttons (1 = real time).

    Returns
    -------
    fig : matplotlib Figure
    animation : FuncAnimation (keep a reference while the window is open)
    """

    states = np.asarray(states, dtype=float)

    # Normalize simulator/OCP state dimensions.
    if states.ndim == 3 and states.shape[-1] == 1:
        states = states[:, :, 0]

    if states.ndim != 2 or states.shape[1] < 13:
        raise ValueError(f"Expected states with shape (N, >=13) or (N, >=13, 1), got {states.shape}")
    if len(states) == 0:
        raise ValueError("States cannot be empty.")
    if not np.all(np.isfinite(states[:, :13])):
        raise ValueError("States contain NaN or infinite values.")

    if time is None:
        if dt is None or not np.isfinite(dt) or dt <= 0:
            raise ValueError("give a finite, positive dt or a time array")
        t = dt * np.arange(len(states))
    else:
        t = np.asarray(time, dtype=float).ravel()
        if len(t) != len(states) or np.any(np.diff(t) < 0):
            raise ValueError("time must have one non-decreasing entry per state")

    positions = states[:, 0:3]
    t_start, t_end = t[0], t[-1]

    def state_at(tq):
        # state at playback time tq: linear between the nodes, quaternion re-normalised
        if len(t) == 1:
            return states[0], 0
        k = int(np.clip(np.searchsorted(t, tq, side="right") - 1, 0, len(t) - 2))
        h = t[k + 1] - t[k]
        w = 0.0 if h <= 0 else float(np.clip((tq - t[k]) / h, 0.0, 1.0))
        s = (1 - w) * states[k] + w * states[k + 1]
        s[6:10] /= np.linalg.norm(s[6:10])
        return s, k

    # --------------------------------------------------------------
    # Geometry
    # --------------------------------------------------------------

    vertices_body, faces = create_hopper_geometry()
    vertices_body = vertices_body * scale

    # --------------------------------------------------------------
    # Figure: 3D view left, info text right, controls at the bottom
    # --------------------------------------------------------------

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_axes([0.0, 0.13, 0.78, 0.85], projection="3d")

    ax.set_title("Lander")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")

    # Keep the camera limits fixed for the whole animation.
    rocket_size = 1.8 * scale
    all_pos = positions if ghost is None else np.vstack([positions, np.asarray(ghost)[:, 0:3]])
    mins = all_pos.min(axis=0) - rocket_size / 2
    maxs = all_pos.max(axis=0) + rocket_size / 2
    center = (mins + maxs) / 2
    span = max(np.max(maxs - mins), rocket_size) * 1.2
    x_lim = (center[0] - span / 2, center[0] + span / 2)
    y_lim = (center[1] - span / 2, center[1] + span / 2)
    z_lo = min(0.0, mins[2]) - 0.03 * span        # ground (z = 0) near the bottom of the box
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_zlim(z_lo, z_lo + span)
    ax.set_box_aspect((1, 1, 1))

    # ground layer at z = 0, touchdown point, and a drop line from the vehicle down to the ground
    gx, gy = np.meshgrid(x_lim, y_lim)
    ax.plot_surface(gx, gy, np.zeros_like(gx), color="tan", alpha=0.25, shade=False, zorder=0)
    ax.plot([positions[-1, 0]], [positions[-1, 1]], [0.0], marker="x", color="k", markersize=8,
            linestyle="none", label="touchdown")
    drop_line, = ax.plot([], [], [], color="k", linestyle=":", linewidth=1.0)
    ground_dot, = ax.plot([], [], [], marker="o", color="k", markersize=3, linestyle="none")

    # --------------------------------------------------------------
    # Trajectory: flown part before / after the fault, faint nominal without the fault
    # --------------------------------------------------------------

    trail_pre = trail_post = None
    if trail:
        trail_pre, = ax.plot([], [], [], color="gray", alpha=0.7, linewidth=1.5)
        trail_post, = ax.plot([], [], [], color="tab:red", alpha=0.8, linewidth=1.5)
    if ghost is not None:
        g = np.asarray(ghost)
        ax.plot(g[:, 0], g[:, 1], g[:, 2], color="gray", alpha=0.35, linewidth=1.0, linestyle="--")

    # --------------------------------------------------------------
    # Rocket body and body-fixed axes
    # --------------------------------------------------------------

    body = Poly3DCollection([], alpha=0.82, facecolor="tab:blue", edgecolor="black", linewidth=0.6)
    ax.add_collection3d(body)

    body_axes = []
    if show_body_axes:
        body_axes = [
            ax.plot([], [], [], color="red", linewidth=2)[0],
            ax.plot([], [], [], color="green", linewidth=2)[0],
            ax.plot([], [], [], color="blue", linewidth=3)[0],
        ]

    # info text on the right: time, position, velocity, playback speed, fault
    info_text = fig.text(0.79, 0.90, "", family="monospace", fontsize=10, va="top")
    fault_text = fig.text(0.79, 0.62, "", family="monospace", fontsize=10, va="top", color="tab:red")

    # --------------------------------------------------------------
    # Playback controls
    # --------------------------------------------------------------

    play = {"on": True, "speed": 1.0, "t": t_start, "wall": None, "from_code": False}

    ax_slider = fig.add_axes([0.16, 0.075, 0.60, 0.03])
    slider = Slider(ax_slider, "t [s]", t_start, t_end if t_end > t_start else t_start + 1e-6,
                    valinit=t_start)

    ax_play = fig.add_axes([0.02, 0.07, 0.08, 0.045])
    btn_play = Button(ax_play, "pause")

    speed_btns = []
    for i, sp in enumerate(speeds):
        ax_b = fig.add_axes([0.16 + i * 0.07, 0.012, 0.06, 0.04])
        speed_btns.append((sp, Button(ax_b, f"{sp:g}x")))

    def mark_speed():
        for sp, b in speed_btns:
            b.color = "lightskyblue" if sp == play["speed"] else "0.85"
            b.ax.set_facecolor(b.color)

    def set_speed(sp):
        play["speed"] = sp
        mark_speed()
        render(play["t"])

    for sp, b in speed_btns:
        b.on_clicked(lambda _event, sp=sp: set_speed(sp))
    mark_speed()

    def toggle(_event=None):
        play["on"] = not play["on"]
        play["wall"] = None
        btn_play.label.set_text("pause" if play["on"] else "play")
        fig.canvas.draw_idle()

    btn_play.on_clicked(toggle)
    fig.canvas.mpl_connect("key_press_event", lambda e: toggle() if e.key == " " else None)

    def on_slider(val):
        if play["from_code"]:
            return
        play["t"] = val                 # user dragged the slider: jump there (playback goes on from here)
        render(val)

    slider.on_changed(on_slider)

    # --------------------------------------------------------------
    # Drawing one time
    # --------------------------------------------------------------

    def render(tq):
        state, k = state_at(tq)
        position = state[0:3]
        R = quaternion_to_rotation_matrix(state[6:10])   # body -> world

        vertices_world = vertices_body @ R.T + position
        body.set_verts([vertices_world[face] for face in faces])

        if show_body_axes:
            axis_length = 0.85 * scale
            for i, axis_line in enumerate(body_axes):
                endpoint = position + R[:, i] * axis_length
                axis_line.set_data([position[0], endpoint[0]], [position[1], endpoint[1]])
                axis_line.set_3d_properties([position[2], endpoint[2]])

        if trail:
            pts = np.vstack([positions[:k + 1], position])
            tp = np.append(t[:k + 1], tq)
            n_pre = len(pts) if t_fault is None else int(np.sum(tp <= t_fault))
            pre = pts[:max(n_pre, 1)]
            post = pts[max(n_pre - 1, 0):] if n_pre < len(pts) else pts[:0]
            trail_pre.set_data(pre[:, 0], pre[:, 1])
            trail_pre.set_3d_properties(pre[:, 2])
            trail_post.set_data(post[:, 0], post[:, 1])
            trail_post.set_3d_properties(post[:, 2])

        drop_line.set_data([position[0], position[0]], [position[1], position[1]])
        drop_line.set_3d_properties([0.0, position[2]])
        ground_dot.set_data([position[0]], [position[1]])
        ground_dot.set_3d_properties([0.0])

        v = state[3:6]
        info_text.set_text(
            f"t   = {tq:8.1f} s\n\n"
            f"x   = {position[0]:8.1f} m\n"
            f"y   = {position[1]:8.1f} m\n"
            f"z   = {position[2]:8.1f} m\n\n"
            f"v_x = {v[0]:8.2f} m/s\n"
            f"v_y = {v[1]:8.2f} m/s\n"
            f"v_z = {v[2]:8.2f} m/s\n\n"
            f"speed {play['speed']:g}x" + ("" if play["on"] else "  (paused)"))
        if t_fault is not None and tq >= t_fault:
            fault_text.set_text(f"FAULT at {t_fault:.1f} s\n{fault_name or ''}")
        elif t_fault is not None:
            fault_text.set_text(f"fault at {t_fault:.1f} s")
        else:
            fault_text.set_text("")

        play["from_code"] = True
        slider.set_val(tq)
        play["from_code"] = False
        fig.canvas.draw_idle()

    # --------------------------------------------------------------
    # Timer: advance the playback time by speed x wall-clock time
    # --------------------------------------------------------------

    def update(_frame):
        now = perf_counter()
        if play["on"]:
            if play["wall"] is not None:
                play["t"] += play["speed"] * (now - play["wall"])
                if play["t"] > t_end:
                    play["t"] = t_start      # loop
            play["wall"] = now
        render(play["t"])
        return []

    animation = FuncAnimation(fig, update, frames=count(), interval=40, blit=False,
                              cache_frame_data=False)

    # the widgets must stay referenced, or they stop reacting
    fig._playback_widgets = (slider, btn_play, speed_btns)
    return fig, animation


def visualize_3d(states, dt=None, time=None, trail=True, show_body_axes=True, scale=4.0,
                 t_fault=None, fault_name=None, ghost=None):
    """
    Display the lander animation with playback controls (see animate_hopper).
    Give either dt (uniform grid) or time (one entry per state).
    """

    fig, animation = animate_hopper(
        states=states,
        dt=dt,
        time=time,
        trail=trail,
        show_body_axes=show_body_axes,
        scale=scale,
        t_fault=t_fault,
        fault_name=fault_name,
        ghost=ghost,
    )

    plt.show()

    return fig, animation
