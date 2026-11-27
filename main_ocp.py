import yaml
import numpy as np
from src.vehicle import Vehicle
from src.ocp import OCP_tracking
from src.faults import make_fault
from src.guess import apollo_gate_guess, fault_tail_guess
from utils.animation import visualize_3d
from utils.plotting import plot_results



if __name__ == '__main__':

    # Load configuration from YAML file
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # instantiate the vehicle dynamics
    vehicle = Vehicle(config=config)

    # start and goal: 12 rigid-body values from config + actuators at hover throttle
    sim = config['simulation']
    if sim['scenario'] == 'high_gate':
        hg = sim['high_gate']
        s0 = vehicle.make_state(hg['initial_state'], m=hg['m_start'])
    elif sim['scenario'] == 'land50':
        s0 = vehicle.make_state(sim['initial_state'])
    else:
        raise ValueError(f"unknown scenario '{sim['scenario']}' (land50 | high_gate)")
    s_goal = vehicle.make_state(sim['target_state'])

    # fault from config.yaml (kind: none -> nominal)
    fault_cfg = dict(config['fault'])
    t_frac = fault_cfg.pop('t_frac', 0.0)          # when the fault happens (not a make_fault argument)
    fault = make_fault(vehicle, **fault_cfg)
    print(f"fault: {fault['name']}")

    # instantiate the OCP solver
    ocp = OCP_tracking(config=config, vehicle=vehicle)

    # first solve OCP nominal; from high gate with a guess through the Apollo 11 gates (a constant
    # guess at s0 does not converge over 8 km, 27 Nov)
    x_init = apollo_gate_guess(vehicle, s0, hg['gates'], ocp.N) if sim['scenario'] == 'high_gate' else None
    alpha = config['ocp']['alpha']
    sol_nom = ocp.solve(s0, s_goal, x_init=x_init, margin=alpha)   # nominal with the margin alpha
    S_nom, U_nom, info_nom = ocp.extract_sol(sol_nom)
    print(f"nominal (alpha {alpha}): {info_nom['status']}, {info_nom['iterations']} iterations, "
          f"T = {info_nom['T']:.2f} s, fuel {info_nom['fuel']:.1f} kg, max throttle {S_nom[:, 13:15].max():.2f}")

    # solve the OCP with the fault
    k_f = int(round(t_frac * ocp.N))               # fault node on the nominal grid
    if k_f == 0:
        # fault at the start: warm start from the nominal (primal + multipliers)
        sol = ocp.solve(s0, s_goal, fault=fault, warm=sol_nom)
    else:
        # fault later: recovery OCP from the nominal state at node k_f, guess = nominal tail (cold solver)
        t_f = info_nom['T'] * k_f / ocp.N
        s0, x_init_f = fault_tail_guess(S_nom, U_nom, info_nom['T'], k_f)
        print(f"fault at t = {t_f:.1f} s (node {k_f}): z = {s0[2]:.0f} m, x = {s0[0]:.0f} m, "
              f"v = ({s0[3]:.1f}, {s0[5]:.1f}) m/s, m = {s0[vehicle.i_m]:.0f} kg")
        sol = ocp.solve(s0, s_goal, fault=fault, x_init=x_init_f)
    # extract the solution
    S_opt, U_opt, info = ocp.extract_sol(sol)
    print(f"solver: {info['status']}, {info['iterations']} iterations, "
          f"{info['solve_time']:.1f} s, cost {info['cost']:.4g}, T = {info['T']:.2f} s")

    # constraint violation: how far g lies outside [lbg, ubg] (0 when all constraints hold)
    g_val = sol['g'].full().ravel()
    viol = max(np.max(ocp.lbg - g_val), np.max(g_val - ocp.ubg), 0.0)

    if not info['success']:
        print(f"WARNING: no valid solution ({info['status']}), "
            f"max constraint violation {viol:.3g} "
            "The plots show IPOPT's last iterate, which does not satisfy the dynamics.")

    print(f"max constraint violation: {viol:.3g}")
    print(f"fuel: main engines {info['fuel']:.1f} kg (m_N = {info['m_N']:.1f} kg), RCS {info['rcs_fuel']:.2f} kg")
    print(f"|q| check: max offset {info['q_norm_max_err']:.1e}, "
          f"{info['q_norm_n_off']} of {ocp.N + 1} nodes above {config['ocp']['q_norm_tol']:.0e}")

    dt = ocp.dt
    N = ocp.N
    time = np.linspace(0, dt*N, N+1)

    if config['visualization']['plot']:
        plot_results(time, S_opt, U_opt, vehicle, s_goal=s_goal, fault=fault,
                     title=f"OCP Solution ({fault['name']})")

    if config['visualization']['animate']:
        visualize_3d(S_opt, dt)

    