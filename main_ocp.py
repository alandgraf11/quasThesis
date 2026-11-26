import yaml
import numpy as np
from src.vehicle import Vehicle
from src.ocp import OCP_tracking
from src.faults import make_fault
from utils.animation import visualize_3d
from utils.plotting import plot_results



if __name__ == '__main__':

    # Load configuration from YAML file
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # instantiate the vehicle dynamics
    vehicle = Vehicle(config=config)

    # start and goal: 12 rigid-body values from config + actuators at hover throttle
    s0 = vehicle.make_state(config['simulation']['initial_state'])
    s_goal = vehicle.make_state(config['simulation']['target_state'])

    # fault from config.yaml (kind: none -> nominal)
    fault = make_fault(vehicle, **config['fault'])
    print(f"fault: {fault['name']}")

    # instantiate the OCP solver
    ocp = OCP_tracking(config=config, vehicle=vehicle)
    # first solve OCP nominal
    sol_nom = ocp.solve(s0, s_goal)
    # solve the OCP with the fault
    sol = ocp.solve(s0, s_goal, fault=fault, warm=sol_nom)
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

    