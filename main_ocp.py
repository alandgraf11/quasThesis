import yaml
import numpy as np
from src.vehicle import Vehicle
from src.ocp import OCP_tracking
from src.faults import make_fault
from src.guess import apollo_gate_guess, fault_tail_guess
from utils.animation import visualize_3d
from utils.plotting import plot_results, actuator_box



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
    nominal = make_fault(vehicle)                  # kind 'none'
    sol_nom = ocp.solve(s0, s_goal, x_init=x_init, margin=alpha)   # nominal with the margin alpha
    S_nom, U_nom, info_nom = ocp.extract_sol(sol_nom)
    print(f"nominal (alpha {alpha}): {info_nom['status']}, {info_nom['iterations']} iterations, "
          f"T = {info_nom['T']:.2f} s, fuel {info_nom['fuel']:.1f} kg, max throttle {S_nom[:, 13:15].max():.2f}")
    if not info_nom['success']:
        # a recovery from a failed nominal means nothing, and a failed run needs no plots
        raise SystemExit(f"STOP: nominal failed ({info_nom['status']}), no fault solve and no plots")
    t_nom = np.linspace(0, info_nom['T'], ocp.N + 1)

    def report(sol, info):
        # constraint violation: how far g lies outside [lbg, ubg] (0 when all constraints hold)
        g_val = sol['g'].full().ravel()
        viol = max(np.max(ocp.lbg - g_val), np.max(g_val - ocp.ubg), 0.0)
        print(f"max constraint violation: {viol:.3g}")
        print(f"fuel: main engines {info['fuel']:.1f} kg (m_N = {info['m_N']:.1f} kg), RCS {info['rcs_fuel']:.2f} kg")
        print(f"|q| check: max offset {info['q_norm_max_err']:.1e}, "
              f"{info['q_norm_n_off']} of {ocp.N + 1} nodes above {config['ocp']['q_norm_tol']:.0e}")

    if fault['kind'] == 'none':
        # no fault: show the nominal itself (with its margin box), no second solve
        report(sol_nom, info_nom)
        if config['visualization']['plot']:
            plot_results(t_nom, S_nom, U_nom, vehicle, s_goal=s_goal, fault=nominal,
                         box=actuator_box(nominal, alpha),
                         title=f"Nominal (alpha {alpha}): T = {info_nom['T']:.1f} s, "
                               f"fuel {info_nom['fuel']:.0f} kg")
        if config['visualization']['animate']:
            visualize_3d(S_nom, time=t_nom)
        raise SystemExit(0)

    # solve the OCP with the fault
    k_f = int(round(t_frac * ocp.N))               # fault node on the nominal grid
    t_f = t_nom[k_f]
    if k_f == 0:
        # fault at the start: warm start from the nominal (primal + multipliers)
        sol = ocp.solve(s0, s_goal, fault=fault, warm=sol_nom)
    else:
        # fault later: recovery OCP from the nominal state at node k_f, guess = nominal tail (cold solver)
        s0, x_init_f = fault_tail_guess(S_nom, U_nom, info_nom['T'], k_f)
        print(f"fault at t = {t_f:.1f} s (node {k_f}): z = {s0[2]:.0f} m, x = {s0[0]:.0f} m, "
              f"v = ({s0[3]:.1f}, {s0[5]:.1f}) m/s, m = {s0[vehicle.i_m]:.0f} kg")
        sol = ocp.solve(s0, s_goal, fault=fault, x_init=x_init_f)
    # extract the solution
    S_opt, U_opt, info = ocp.extract_sol(sol)
    print(f"solver: {info['status']}, {info['iterations']} iterations, "
          f"{info['solve_time']:.1f} s, cost {info['cost']:.4g}, T = {info['T']:.2f} s")
    if not info['success']:
        raise SystemExit(f"NOT RECOVERED: {info['status']}, no plots")
    report(sol, info)

    # the whole flight: nominal until the fault, then the recovery (time shifted to start at t_f)
    t_rec = t_f + np.linspace(0, info['T'], ocp.N + 1)
    pre = None
    if k_f > 0:
        pre = dict(time=t_nom[:k_f + 1], states=S_nom[:k_f + 1], controls=U_nom[:k_f],
                   fault=nominal, box=actuator_box(nominal, alpha))
    ghost = dict(time=t_nom[k_f:], states=S_nom[k_f:], controls=U_nom[k_f:],   # nominal without the fault
                 fault=nominal, box=actuator_box(nominal, alpha))

    if config['visualization']['plot']:
        plot_results(t_rec, S_opt, U_opt, vehicle, s_goal=s_goal, fault=fault,
                     box=actuator_box(fault), pre=pre, ghost=ghost, t_fault=t_f,
                     title=f"{fault['name']} at t = {t_f:.1f} s (alpha {alpha}): recovered, "
                           f"landing at {t_rec[-1]:.1f} s (nominal {info_nom['T']:.1f} s), "
                           f"fuel {S_nom[0, vehicle.i_m] - S_opt[-1, vehicle.i_m]:.0f} kg "
                           f"(nominal {info_nom['fuel']:.0f} kg)")

    if config['visualization']['animate']:
        visualize_3d(np.vstack([S_nom[:k_f], S_opt]), time=np.concatenate([t_nom[:k_f], t_rec]),
                     t_fault=t_f, fault_name=fault['name'], ghost=S_nom[k_f:, 0:3])
