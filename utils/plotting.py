import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from utils.quaternion import q_to_euler


# Line styles for the series inside one subplot: each series has its own dash pattern and width and
# is drawn thinner and on top of the one before, so two lines lying on each other both stay visible.
STYLES = [
    dict(linestyle="-",                linewidth=2.6, zorder=3),
    dict(linestyle=(0, (6, 3)),        linewidth=1.9, zorder=4),
    dict(linestyle=(0, (1.5, 1.5)),    linewidth=1.9, zorder=5),
    dict(linestyle=(0, (6, 2, 1.5, 2)), linewidth=1.5, zorder=6),
    dict(linestyle=(0, (3, 3)),        linewidth=1.2, zorder=7),
]
GHOST_ALPHA = 0.3        # nominal after the fault ("what would have happened"), drawn faint
LIMIT_KW = dict(linewidth=0.9, alpha=0.6, zorder=2)
FAULT_KW = dict(color="k", linestyle="-.", linewidth=1.2, alpha=0.8, zorder=1)


def actuator_box(fault, margin=0.0):
    # the actuator box the OCP used: fault bounds, shrunk by the margin alpha (same rule as OCP_tracking.solve)
    u_lb = np.array(fault['u_lb'], dtype=float)
    u_ub = np.array(fault['u_ub'], dtype=float) * (1 - margin)
    u_lb[u_lb < 0] *= (1 - margin)
    return {'u_lb': u_lb, 'u_ub': u_ub, 'u_dot_max': np.array(fault['u_dot_max'], dtype=float)}


def _track(vehicle, time, states, controls, fault, box):
    # one piece of flight (nominal, recovery or the faint nominal tail) with everything the plots need
    time = np.asarray(time, dtype=float).ravel()
    states = np.asarray(states, dtype=float)
    controls = np.asarray(controls, dtype=float)
    if states.ndim == 3 and states.shape[-1] == 1:
        states = states.squeeze(axis=-1)
    n_u = vehicle.n_u
    if states.shape != (len(time), vehicle.n_states):
        raise ValueError(f"Expected states with shape ({len(time)}, {vehicle.n_states}), got {states.shape}")

    if controls.ndim == 2:                          # OCP: one u_dot per step
        if controls.shape != (len(time) - 1, n_u):
            raise ValueError(f"Expected OCP controls with shape ({len(time) - 1}, {n_u}), got {controls.shape}")
        U_dot = controls
    else:                                           # simulation: constant u_dot
        if controls.shape != (n_u,):
            raise ValueError(f"Expected simulation controls with shape ({n_u},), got {controls.shape}")
        U_dot = np.tile(controls, (len(time) - 1, 1))

    lam = np.ones(n_u) if fault is None else fault['lam']
    b_f = np.zeros(6) if fault is None else fault['b_f']
    if box is None:
        box = {'u_lb': vehicle.u_lb, 'u_ub': vehicle.u_ub, 'u_dot_max': vehicle.u_dot_max}

    # forces and moments from the actuators: tau = B(m) (lam u) + b_f (body frame), from the model itself
    tau = np.array([np.array(vehicle.tau_fault(s, lam, b_f)).ravel() for s in states])

    u = states[:, 13:13 + n_u]
    u_eff = u.copy()                                # what the actuators really produce (u is only the command)
    if fault is not None:
        u_eff = u * fault['lam']                    # weak: scaled, out: 0
        if fault['kind'] == 'stuck':
            u_eff[:, fault['actuator']] = fault['value']

    return {
        't': time,
        'pos': states[:, 0:3],
        'vel': states[:, 3:6],
        'euler': np.rad2deg(q_to_euler(states[:, 6:10])),
        'omega': np.rad2deg(states[:, 10:13]),
        'u': u,
        'u_eff': u_eff,
        'F': tau[:, 0:3] / 1e3,                     # kN
        'M': tau[:, 3:6] / 1e3,                     # kNm
        'm': states[:, vehicle.i_m],
        'U_dot': U_dot,
        'box': box,
    }


def plot_results(time, states, controls, vehicle, s_goal=None, title=None, fault=None,
                 box=None, pre=None, ghost=None, t_fault=None):
    """
    Plot OCP or simulation results (state layout: p, v, q, w, u, m -> 19 states).

    time, states, controls : the main run
        OCP:        (N+1,), (N+1, 19), (N, 5)  u_dot at every OCP step
        simulation: (N,),   (N, 19) or (N, 19, 1), (5,)  constant u_dot
    fault : fault dict of the main run (None = nominal)
    box   : actuator box of the main run (actuator_box(fault, margin)); None = vehicle bounds

    Fault runs (the main run is then the recovery, with its time already shifted to start at t_fault):
    pre   : dict(time, states, controls, fault, box), the nominal flown before the fault
    ghost : dict(time, states, controls, fault, box), the nominal after the fault, drawn faint
    t_fault : fault time [s], drawn as a vertical line

    s_goal : optional goal state (19,) or (N+1, 19); its end value is drawn as an x at the final time.
    """

    if title is None:
        title = "OCP Solution" if np.asarray(controls).ndim == 2 else "Vehicle Simulation Results"

    flown = []                                      # the flight as it happened: [nominal before fault,] main run
    if pre is not None:
        flown.append(_track(vehicle, **pre))
    flown.append(_track(vehicle, time, states, controls, fault, box))
    gh = _track(vehicle, **ghost) if ghost is not None else None

    goal = None
    if s_goal is not None:
        s_goal = np.asarray(s_goal, dtype=float)
        s_goal = s_goal[-1] if s_goal.ndim == 2 else s_goal
        goal = {'pos': s_goal[0:3], 'vel': s_goal[3:6],
                'euler': np.rad2deg(q_to_euler(s_goal[6:10][None, :]))[0],
                'omega': np.rad2deg(s_goal[10:13])}
    t_end = flown[-1]['t'][-1]

    # ------------------------------------------------------------
    # drawing helpers
    # ------------------------------------------------------------

    def draw(ax, key, i, color, k, label):
        # series i of quantity key over the whole flight (+ faint ghost); k = line style index
        for j, tr in enumerate(flown):
            ax.plot(tr['t'], tr[key][:, i], color=color, label=label if j == 0 else None, **STYLES[k])
        if gh is not None:
            kw = dict(STYLES[k], linewidth=0.7 * STYLES[k]['linewidth'], zorder=1)
            ax.plot(gh['t'], gh[key][:, i], color=color, alpha=GHOST_ALPHA, **kw)

    def draw_goal(ax, key, i, color):
        if goal is not None:
            ax.plot([t_end], [goal[key][i]], marker="x", markersize=8, color=color, linestyle="none", zorder=8)

    def draw_limits(ax, idx, colors, lower='u_lb', upper='u_ub'):
        # actuator bounds per flown piece (they change at the fault); one black line if all are equal
        for tr in flown:
            t0, t1 = tr['t'][0], tr['t'][-1]
            for name in (lower, upper):
                if name == 'rate_lo':
                    vals = -tr['box']['u_dot_max'][idx]
                elif name == 'rate_hi':
                    vals = tr['box']['u_dot_max'][idx]
                else:
                    vals = tr['box'][name][idx]
                if np.allclose(vals, vals[0]):
                    ax.hlines(vals[0], t0, t1, color="k", **LIMIT_KW)
                else:
                    for v, c in zip(vals, colors):
                        ax.hlines(v, t0, t1, color=c, **LIMIT_KW)

    # legend entries for the extra lines, added to every subplot that shows them
    def explain(limits=False, goal_mark=False):
        e = []
        if t_fault is not None:
            e.append(Line2D([], [], **FAULT_KW, label=f"fault (t = {t_fault:.1f} s)"))
        if gh is not None:
            e.append(Line2D([], [], color="gray", alpha=GHOST_ALPHA * 2, linewidth=1.5,
                            label="faint: nominal without fault"))
        if limits:
            e.append(Line2D([], [], color="k", **LIMIT_KW, label="thin: limits (colored if they differ)"))
        if goal_mark and goal is not None:
            e.append(Line2D([], [], color="gray", marker="x", linestyle="none", label="goal"))
        return e

    def finish(ax, plot_title, ylabel, limits=False, goal_mark=False, twin=None):
        # title, grid, fault line and one legend (incl. the twin axis' lines and the explanations)
        ax.set_title(plot_title)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        if t_fault is not None:
            ax.axvline(t_fault, **FAULT_KW)
        handles, labels = ax.get_legend_handles_labels()
        if twin is not None:
            h_t, l_t = twin.get_legend_handles_labels()
            handles, labels = h_t + handles, l_t + labels
        extra = explain(limits, goal_mark)
        ax.legend(handles + extra, labels + [h.get_label() for h in extra], loc="best", fontsize=7)

    # ------------------------------------------------------------
    # figure: 3 x 4 grid, forces and moments in the last row twice as wide
    # ------------------------------------------------------------

    axis_names = ["x", "y", "z"]
    colors = ["tab:red", "tab:green", "tab:blue"]
    angle_names = ["roll (phi)", "pitch (theta)", "yaw (psi)"]

    fig = plt.figure(figsize=(22, 12))
    fig.suptitle(title, fontsize=15)
    gs = fig.add_gridspec(3, 4)
    ax0 = fig.add_subplot(gs[0, 0])
    sub = lambda spec: fig.add_subplot(spec, sharex=ax0)

    def split_x(ax, key, labels, plot_title, ylabel, unit):
        # y and z on the left axis, x (much larger downrange values) on its own right axis
        ax_x = ax.twinx()
        draw(ax_x, key, 0, colors[0], 0, f"{labels[0]} (right axis)")
        draw_goal(ax_x, key, 0, colors[0])
        for i in (1, 2):
            draw(ax, key, i, colors[i], i, labels[i])
            draw_goal(ax, key, i, colors[i])
        ax_x.set_ylabel(f"{labels[0]} [{unit}]", color=colors[0])
        ax_x.tick_params(axis="y", colors=colors[0])
        finish(ax, plot_title, ylabel, goal_mark=True, twin=ax_x)

    # --- position and velocity: x on the right axis ---
    split_x(ax0, 'pos', axis_names, "Position (world)", "y, z [m]", "m")
    split_x(sub(gs[0, 1]), 'vel', [f"v_{a}" for a in axis_names], "Velocity (world)", "v_y, v_z [m/s]", "m/s")

    # --- attitude, rates ---
    for spec, key, labels, ptitle, ylabel in [
            (gs[0, 2], 'euler', angle_names, "Euler angles", "Angle [deg]"),
            (gs[0, 3], 'omega', [f"w_{a}" for a in axis_names], "Rotation rates (body)", "Rate [deg/s]")]:
        ax = sub(spec)
        for i in range(3):
            draw(ax, key, i, colors[i], i, labels[i])
            draw_goal(ax, key, i, colors[i])
        finish(ax, ptitle, ylabel, goal_mark=True)

    # --- engine throttle: produced (styles 0/1), command only where it differs (styles 3/4) ---
    ax = sub(gs[1, 0])
    eng_colors = ["tab:orange", "tab:purple"]
    for i, name in enumerate(["delta_1 (engine 1)", "delta_2 (engine 2)"]):
        draw(ax, 'u_eff', i, eng_colors[i], i, name)
        if any(not np.allclose(tr['u_eff'][:, i], tr['u'][:, i]) for tr in flown):
            for j, tr in enumerate(flown):
                ax.plot(tr['t'], tr['u'][:, i], color=eng_colors[i], alpha=0.7,
                        label=f"delta_{i + 1} commanded (OCP input)" if j == 0 else None, **STYLES[3 + i])
    draw_limits(ax, np.array([0, 1]), eng_colors)
    finish(ax, "Engine throttle (produced)", "Throttle [-]", limits=True)

    # --- RCS ---
    ax = sub(gs[1, 1])
    for i in range(3):
        draw(ax, 'u_eff', 2 + i, colors[i], i, f"m_{axis_names[i]}")
        if any(not np.allclose(tr['u_eff'][:, 2 + i], tr['u'][:, 2 + i]) for tr in flown):
            for j, tr in enumerate(flown):
                ax.plot(tr['t'], tr['u'][:, 2 + i], color=colors[i], alpha=0.7,
                        label=f"m_{axis_names[i]} commanded (OCP input)" if j == 0 else None, **STYLES[3])
    draw_limits(ax, np.array([2, 3, 4]), colors)
    finish(ax, "RCS moments (produced)", "Fraction of max [-]", limits=True)

    # --- inputs u_dot (step plots) ---
    ax = sub(gs[1, 2])
    input_names = ["delta_1", "delta_2", "m_x", "m_y", "m_z"]
    input_colors = ["tab:orange", "tab:purple", "tab:red", "tab:green", "tab:blue"]
    for i in range(vehicle.n_u):
        for j, tr in enumerate(flown):
            vals = np.append(tr['U_dot'][:, i], tr['U_dot'][-1, i])
            ax.step(tr['t'], vals, where="post", color=input_colors[i],
                    label=f"d/dt {input_names[i]}" if j == 0 else None, **STYLES[i])
        if gh is not None:
            vals = np.append(gh['U_dot'][:, i], gh['U_dot'][-1, i])
            ax.step(gh['t'], vals, where="post", color=input_colors[i], alpha=GHOST_ALPHA,
                    linewidth=0.8, zorder=1)
    draw_limits(ax, np.array([0, 1]), eng_colors, lower='rate_lo', upper='rate_hi')
    finish(ax, "Inputs u_dot (thin: engine rate limits)", "Rate [1/s]", limits=True)

    # --- mass ---
    ax = sub(gs[1, 3])
    for j, tr in enumerate(flown):
        ax.plot(tr['t'], tr['m'], color="tab:brown", label="mass" if j == 0 else None, **STYLES[0])
    if gh is not None:
        ax.plot(gh['t'], gh['m'], color="tab:brown", alpha=GHOST_ALPHA, linewidth=1.5, zorder=1)
    used = flown[0]['m'][0] - flown[-1]['m'][-1]
    if vehicle.mass_model == 'table':
        ax.axhline(vehicle.m_dry, color="k", linestyle=(0, (6, 3)), linewidth=1.2,
                   label=f"m_dry = {vehicle.m_dry:.0f} kg")
        ptitle = f"Mass (main-engine fuel used {used:.0f} kg)"
    else:
        ptitle = "Mass (constant, mass_model: snapshot)"
    finish(ax, ptitle, "Mass [kg]")

    # --- forces and moments ---
    for spec, key, labels, ptitle, ylabel in [
            (gs[2, 0:2], 'F', [f"F_{a}" for a in axis_names], "Forces from actuators (body)", "Force [kN]"),
            (gs[2, 2:4], 'M', [f"M_{a}" for a in axis_names], "Moments from actuators (body)", "Moment [kNm]")]:
        ax = sub(spec)
        for i in range(3):
            draw(ax, key, i, colors[i], i, labels[i])
        finish(ax, ptitle, ylabel)
        ax.set_xlabel("Time [s]")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
