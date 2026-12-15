import time
from pathlib import Path
import numpy as np
import yaml


def save_run(runs_dir, stage, o, sol, S, U, info, fault, **meta):
    # run storage (3 Dec): one npz per OCP solve, failed solves included (then S, U, T are IPOPT's last iterate).
    # Besides the trajectory it keeps the whole IPOPT vector x, the constraint values g, the multipliers and
    # all bounds, so the violated rows of a failed solve can be found later without solving again.
    # Returns the run id (= file name without .npz); it goes into the post-check log.
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{stage}_N{o.N}"
    path = Path(runs_dir)
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path / f"{run_id}.npz",
        # trajectory
        S=S, U=U, T=info['T'], sink_slack=info['sink_slack'],
        # solver result
        stage=stage, N=o.N, success=info['success'], status=info['status'], iterations=info['iterations'],
        solve_time=info['solve_time'], cost=info['cost'], fuel=info['fuel'], rcs_fuel=info['rcs_fuel'],
        # whole IPOPT problem: x, g, bounds, parameters (s0, s_goal, lam, b_f, flow)
        x=sol['x'].full().ravel(), g=sol['g'].full().ravel(),
        lam_g=sol['lam_g'].full().ravel(), lam_x=sol['lam_x'].full().ravel(),   # multipliers: active constraints and their price
        lbx=o.last_lbx, ubx=o.last_ubx, lbg=o.lbg, ubg=o.ubg, p=o.last_p,
        # fault (B_f is not stored: rebuilt from m and lam, b_f)
        fault_name=fault['name'], fault_kind=fault['kind'], fault_actuator=fault['actuator'],
        fault_value=np.nan if fault['value'] is None else fault['value'],   # None (nominal) would need pickle to load
        fault_lam=fault['lam'], fault_b_f=fault['b_f'], fault_u_dot_max=fault['u_dot_max'],
        fault_u_lb=fault['u_lb'], fault_u_ub=fault['u_ub'],
        # t_frac, alpha, margin, ... from main_ocp; the whole config as text
        # recoveries also get nominal_run (run id of the stage-2 nominal), fault_node (node on its grid: the
        # recovery starts at its S[fault_node]) and t_fault [s]; nominals '' / -1 / nan (14 Dec)
        **meta, config=yaml.safe_dump(o.config))
    return run_id