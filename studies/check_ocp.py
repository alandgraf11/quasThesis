import copy 
import numpy as np
import yaml
import matplotlib.pyplot as plt
from src.vehicle import Vehicle
from src.ocp import OCP_tracking
from utils.integrator import rk4_step_ca

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

n_failed = 0


def check(name, value, expected, tol):
    # compares value with expected (tolerance tol) and prints PASS or FAIL
    global n_failed
    ok = np.allclose(value, expected, atol=tol)
    if ok:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name}: got {value}, expected {expected}")
        n_failed += 1


def make_state(u, p=(0, 0, 0), v=(0, 0, 0), q=(1, 0, 0, 0), w=(0, 0, 0)):
    # builds the 19 states [p, v, q, w, u, m]; m = start mass of the current vehicle (veh, set in the loop)
    return np.concatenate([p, v, q, w, u, [veh.mass]]).astype(float)


# where each part sits in the state vector
P, V, Q, W, U = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 18)
results = {}


for snap in config['vehicle']['snapshots']:
    config['vehicle']['snapshot'] = snap
    veh = Vehicle(config)
    ocp = OCP_tracking(config, veh)
    print(f"\n=== snapshot: {snap}  (m = {veh.mass} kg) ===")

     # vertical landing: hover at 50 m at rest  ->  on the ground at rest, upright
    d_h = veh.hover_throttle()
    s0     = make_state(u=[d_h, d_h, 0, 0, 0], p=(0, 0, 50))
    s_goal = make_state(u=[d_h, d_h, 0, 0, 0], p=(0, 0, 0))

    sol = ocp.solve(s0, s_goal)
    S, Ud, info = ocp.extract_sol(sol)        # S: (N+1, 18) states, Ud: (N, 5) inputs u_dot
    print(f"      solver: {info['status']}, {info['iterations']} iterations, {info['solve_time']:.1f} s, T = {info['T']:.2f} s")

    print(f"      |q| check: max offset {info['q_norm_max_err']:.1e}, {info['q_norm_n_off']} of {ocp.N + 1} nodes above {config['ocp']['q_norm_tol']:.0e}")

    # ------- check 1: the solver found a solution -------
    check("solver succeeded", info['success'], True, tol=0)
    check("|q| = 1 on every node (no norm constraint, RK4 keeps it)", info['q_norm_n_off'], 0, tol=0)
    print(f"      fuel: main engines {info['fuel']:.1f} kg (m_N = {info['m_N']:.1f} kg), RCS {info['rcs_fuel']:.2f} kg")
    if veh.mass_model == 'table':
        check("m >= m_dry on every node", np.all(S[:, veh.i_m] >= veh.m_dry - 1e-4), True, tol=0)
        check("m never increases",        np.all(np.diff(S[:, veh.i_m]) <= 1e-9), True, tol=0)

    # -------- check 2: symmetric landing -------
    check("delta_1 = delta_2 everywhere",   S[:, 13], S[:, 14], tol=1e-6)
    check("thrusters not used (m = 0)",     S[:, 15:18], 0,     tol=1e-6)
    check("no sideways motion (x, y = 0)",  S[:, 0:2], 0,       tol=1e-6)
    check("no rotation (w = 0)",            S[:, W], 0,         tol=1e-6)

    # ------- check 3: all bounds hold -------
    eps = 1e-6
    check("u >= lower bound",   np.all(S[:, U] >= veh.u_lb - eps), True, tol=0)
    check("u <= upper bound",   np.all(S[:, U] <= veh.u_ub + eps), True, tol=0)
    check("|u_dot| <= rate limit", np.all(np.abs(Ud) <= veh.u_dot_max + eps), True, tol=0)
    check("z >= 0 (not below ground)", np.all(S[:, 2] >= -eps), True, tol=0)
    sink = config['ocp']['sink_rate']
    sink_margin = sink['v_td'] + S[:, 2] / sink['T_ti'] + S[:, 5]   # >= 0 where the limit holds, 0 where it is active
    print(f"sink-rate limit: smallest margin {sink_margin.min():.3f} m/s at t = {np.argmin(sink_margin) * ocp.dt:.1f} s, "
          f"active on {np.sum(sink_margin < 1e-4)} of {ocp.N + 1} nodes")
    check("sink-rate limit holds (also at node N, through the v_z bound)", np.all(sink_margin >= -eps), True, tol=0)

    
    # ------- check 4: it lands inside the tolerance set (stage 1d-0) -------
    land = config['ocp']['landing']
    sN = S[-1]                                                  # state at touchdown
    tilt_N = np.degrees(np.arccos(1 - 2 * (sN[7]**2 + sN[8]**2)))   # thrust axis from vertical [deg]
    dist_N = np.hypot(sN[0] - s_goal[0], sN[1] - s_goal[1])     # distance from the target [m]
    print(f"      touchdown: dist {dist_N:.3f} m, v = {np.round(sN[3:6], 3)} m/s, tilt {tilt_N:.2f} deg, "
          f"|w|max {np.degrees(np.abs(sN[10:13])).max():.2f} deg/s")
    check("on the ground (z_N = 0)",            sN[2], 0, tol=1e-6)
    check("inside the landing radius",          dist_N <= land['r'] + 1e-6, True, tol=0)
    check("sink rate within [0, v_z_max]",      -land['v_z_max'] - 1e-6 <= sN[5] <= 1e-6, True, tol=0)
    check("horizontal speed <= v_h_max",        np.all(np.abs(sN[3:5]) <= land['v_h_max'] + 1e-6), True, tol=0)
    check("tilt <= tilt_max",                   tilt_N <= land['tilt_max_deg'] + 1e-3, True, tol=0)
    check("angular rate <= w_max",              np.all(np.degrees(np.abs(sN[10:13])) <= land['w_max_deg'] + 1e-4), True, tol=0)

    # --- check 5: the OCP used the same model as the simulation ------------
    # re-simulate the optimal inputs with RK4 and compare with the OCP states
    f = lambda s, ud: np.array(veh.f(s, ud)).ravel()
    s = s0.copy()
    for k in range(ocp.N):
        s = rk4_step_ca(f, s, Ud[k], ocp.dt)
    check("re-simulated end state = OCP end state", s, S[-1], tol=1e-4)

    results[snap] = (veh, S)


    # ------- check 6: the propellant limits the landing (stage 3, m >= m_dry) -------
if config['vehicle']['mass_model'] == 'table':
    print("\n=== propellant limit: 50 m landing (touchdown snapshot) with little propellant above m_dry ===")
    m_dry = config['vehicle']['m_dry']
    for extra, lands in [(150, True), (100, False)]:            # a 50 m landing needs about 110 kg
        cfg = copy.deepcopy(config)
        cfg['vehicle']['snapshot'] = 'touchdown'
        cfg['vehicle']['snapshots']['touchdown']['m_start'] = m_dry + extra
        veh_f = Vehicle(cfg)
        ocp_f = OCP_tracking(cfg, veh_f)
        sol = ocp_f.solve(veh_f.make_state(cfg['simulation']['initial_state']),
                          veh_f.make_state(cfg['simulation']['target_state']))
        S, Ud, info = ocp_f.extract_sol(sol)
        print(f"      {extra} kg above m_dry: {info['status']}, {info['iterations']} iterations, "
              f"used {info['fuel']:.1f} kg, m_N - m_dry = {info['m_N'] - m_dry:+.2f} kg")
        check(f"{extra} kg propellant: " + ("lands" if lands else "not enough -> no success"), info['success'], lands, tol=0)
        if lands:   # (a failed run's last iterate is no solution; IPOPT relaxes bounds by ~1e-8 * |bound| ~ 7e-5 kg)
            check(f"{extra} kg propellant: m >= m_dry on every node", np.all(S[:, veh_f.i_m] >= m_dry - 1e-4), True, tol=0)



    # ------- summary -------
print()
if n_failed == 0:
    print("all checks passed")
else:
    print(f"{n_failed} check(s) FAILED")



# ------- plot: both snapshots -------
t = np.arange(ocp.N + 1) * ocp.dt
fig, ax = plt.subplots(4, 1, sharex=True, figsize=(8, 9))
for snap, (veh, S) in results.items():
    ax[0].plot(t, S[:, 2], label=snap)
    ax[1].plot(t, S[:, 5], label=snap)
    ax[2].plot(t, S[:, 13], label=f'{snap}: delta_1')
    ax[2].plot(t, S[:, 14], '--', label=f'{snap}: delta_2')
    ax[3].plot(t, S[:, 15:18])
ax[2].axhline(veh.u_lb[0], color='k', lw=0.8, ls=':')    # minimum throttle
ax[2].axhline(1.0, color='k', lw=0.8, ls=':')            # maximum throttle
ax[0].set_ylabel('z [m]')
ax[1].set_ylabel('v_z [m/s]')
ax[2].set_ylabel('throttle [-]')
ax[3].set_ylabel('m_x, m_y, m_z [-]')
ax[3].set_xlabel('t [s]')
ax[0].set_title('OCP: vertical landing from 50 m')
for a in ax:
    a.grid()
ax[0].legend()
ax[2].legend(fontsize=8)
plt.tight_layout()
plt.show()