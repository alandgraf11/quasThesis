import copy
from pathlib import Path
import yaml
import numpy as np
from src.vehicle import Vehicle
from src.ocp import OCP_tracking
from src.faults import make_fault
from src.guess import apollo_gate_guess, resample_guess
from src.post_check import PostCheck
from src.run_store import save_run
from utils.player3d import write_player     # 3D player (14 Dec): run npz -> html in the browser
from utils.plotting import plot_results, actuator_box, plot_post_check_log



if __name__ == '__main__':

    # Load configuration from YAML file
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # instantiate the vehicle dynamics
    vehicle = Vehicle(config=config)

    # start and goal: 12 rigid-body values from config + actuators (high gate: Apollo start thrust, else hover)
    sim = config['simulation']
    if sim['scenario'] == 'high_gate':
        hg = sim['high_gate']
        F_z_both = float(vehicle.B[2, 0] + vehicle.B[2, 1])   # body-z thrust at delta = 1 on both engines [N]
        d0 = hg['thrust0'] / F_z_both                          # equal throttle for the Apollo thrust at high gate
        s0 = vehicle.make_state(hg['initial_state'], u=[d0, d0, 0, 0, 0], m=hg['m_start'])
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

    # instantiate the OCP solvers: recoveries never get the Apollo gates, the nominal does if they are on (11 Dec)
    ocp = OCP_tracking(config=config, vehicle=vehicle)
    gated = config['ocp']['gates']['enabled'] and sim['scenario'] == 'high_gate'
    ocp_nom = OCP_tracking(config=config, vehicle=vehicle, gates=True) if gated else ocp
    alpha = config['ocp']['alpha']
    pc = config['post_check']
    post = PostCheck(config, vehicle)              # replay check + post-check log
    fine = {}                                      # OCP with horizon_retry steps (nominal stage 2 and replay retries), built once

    def fine_ocp(gates=False):
        if gates not in fine:
            cfg_fine = copy.deepcopy(config)
            cfg_fine['ocp']['horizon'] = pc['horizon_retry']
            fine[gates] = OCP_tracking(config=cfg_fine, vehicle=vehicle, gates=gates)
        return fine[gates]

    # link of a recovery to its nominal (14 Dec): run id of the stage-2 nominal the fault state comes from,
    # fault node on that nominal's grid and fault time [s] -> the whole flight can be rebuilt from the two npz
    NO_LINK = dict(nominal_run='', fault_node=-1, t_fault=np.nan)   # nominals (None would need pickle to load)

    def check_and_log(stage, flt, tf, o, sol, S, U, info, margin, link=None):
        # replay check of one solve (only if IPOPT solved it) and one row in the post-check log;
        # every solve (failed ones too) is saved as an npz first, its run_id goes into the log row
        # returns the replay check and the run_id
        run_id = save_run(pc['runs_dir'], stage, o, sol, S, U, info, flt, t_frac=tf, alpha=alpha, margin=margin,
                          **(link or NO_LINK))
        row = dict(scenario=sim['scenario'], alpha=alpha, stage=stage, fault=flt['name'], t_frac=tf, N=o.N,
                   status=info['status'], iterations=info['iterations'], solve_time_s=info['solve_time'], T_s=info['T'],
                   sink_slack_max=info['sink_slack_max'], sink_slack_int=info['sink_slack_int'], run_id=run_id)
        chk = None
        if info['success']:
            chk = post.check(S, U, info['T'], flt, s_goal)
            row.update(chk)
            print(f"replay check (N = {o.N}): {'PASS' if chk['replay_pass'] else 'FAIL'}, worst {chk['worst_key']} "
                  f"at {chk['worst_ratio']:.3f} of the limit; gap to the OCP nodes: {chk['err_pos_m']:.2g} m, "
                  f"{chk['err_vel_mps']:.2g} m/s, {chk['err_att_deg']:.2g} deg")
            print(f"post-check: lowest glide slope {chk['gamma_min_deg']:.1f} deg (counted below {pc['gamma_min_deg']}), "
                  f"largest |w| {chk['w_path_max_degps']:.1f} deg/s (counted above {pc['w_path_max_deg']})")
        post.log(**row)
        return chk, run_id

    def checked_solve(stage, s_start, flt, tf, margin=0.0, link=None, **solve_kw):
        # solve (N steps) -> replay check -> if IPOPT solved it but the replay fails: solve once more with
        # horizon_retry steps (guess = the coarse solution resampled) -> replay check again
        # link: nominal run id, fault node and time, saved with both solves
        o = ocp
        sol = o.solve(s_start, s_goal, fault=flt, margin=margin, **solve_kw)
        S, U, info = o.extract_sol(sol)
        print(f"{stage}: {info['status']}, {info['iterations']} iterations, {info['solve_time']:.1f} s, T = {info['T']:.2f} s")
        chk, run_id = check_and_log(stage, flt, tf, o, sol, S, U, info, margin, link)
        if info['success'] and not chk['replay_pass']:
            o = fine_ocp()
            print(f"replay failed -> solving again with N = {o.N}")
            sol = o.solve(s_start, s_goal, fault=flt, margin=margin, x_init=resample_guess(S, U, info['T'], o.N))
            S, U, info = o.extract_sol(sol)
            print(f"{stage} (N = {o.N}): {info['status']}, {info['iterations']} iterations, "
                  f"{info['solve_time']:.1f} s, T = {info['T']:.2f} s")
            chk, run_id = check_and_log(stage, flt, tf, o, sol, S, U, info, margin, link)
        return o, sol, S, U, info, chk, run_id      # run_id of the last solve (the player reads its npz)

    def finish(msg=None):
        # end of the run: running counts of the post-check log, the log plot if switched on, then exit
        c = post.counts()
        if c is None:                                # no replay logged yet (e.g. the nominal fails in a fresh folder, 14 Dec)
            raise SystemExit(msg if msg else 0)
        print(f"post-check log ({pc['log']}): {c['n']} replays so far, {c['n_fail']} failed the landing limits, "
              f"{c['n_gamma']} below the glide slope {pc['gamma_min_deg']} deg, {c['n_w']} above |w| {pc['w_path_max_deg']} deg/s")
        if config['visualization']['post_check_log']:
            plot_post_check_log(pc['log'], config)
        raise SystemExit(msg if msg else 0)

    # nominal in two stages (7 Dec):
    #   1) N steps from high gate with a guess through the Apollo 11 gates (a constant guess at s0 does not
    #      converge over 8 km, 27 Nov). Kept as the exact warm start of a recovery at t_frac 0 (same start s0)
    #   2) horizon_retry steps, guess = stage 1 resampled. This is THE nominal: replay check, fault state, plots.
    #      At N 200 |q| drifted up to 6.9e-6 (alpha 0.495), at N 1000 about 1e-9; the fault state comes from it
    x_init = apollo_gate_guess(vehicle, s0, hg['gates'], ocp.N) if sim['scenario'] == 'high_gate' else None
    nominal = make_fault(vehicle)                  # kind 'none'
    k_lg1 = None
    gts = config['ocp']['gates']
    apollo = ocp_nom.gates and ocp_nom.apollo       # APOLLO variant (19 Dec): replica nominal, see config ocp.gates.variant
    stage_nom = 'nominal_apollo' if apollo else 'nominal'   # stage name in the run npz and the post-check log: keeps the two apart
    k_vd1, T_fix = None, None
    if gated:
        # low-gate node: from config (picked by hand), else the guess node closest to the low-gate altitude
        S_guess = x_init[:vehicle.n_states * (ocp_nom.N + 1)].reshape(ocp_nom.N + 1, vehicle.n_states)
        k_lg1 = gts['lg_node']
        if k_lg1 is None:
            k_lg1 = int(np.argmin(np.abs(S_guess[:, 2] - gts['low_gate']['z'])))
    if apollo:
        # 150 ft node: the vertical descent (150 ft at 3 fps down to the CoG height at touchdown) must end at T_target,
        # (N - k) dt = descent time with dt = T_target / N  ->  T comes out at about T_target (old 50 s rule, user 19 Dec)
        apc, vdc = gts['apollo'], gts['vertical_descent']
        h_td = vehicle.mp.h_pad(S_guess[-1, vehicle.i_m]) if vehicle.gear else 0.0
        vd_node_for = lambda N, D: N - int(round(D * N / apc['T_target']))
        k_vd1 = apc['vd_node'] if apc['vd_node'] is not None else vd_node_for(ocp_nom.N, (vdc['z'] - h_td) / abs(vdc['vz']))
        T_fix = apc['T_fix']
        print(f"Apollo nominal: low gate node {k_lg1}, 150 ft node {k_vd1} (N {ocp_nom.N}), T_fix {T_fix}")
    def solve_nominal(o, x0, k, k_vd=None):
        # 14 Dec: with gear, the touchdown row is solved as the circle first (td_beta 0, smooth) and then re-solved
        # warm as the rounded square (td_beta 1). Cold, the square stalled IPOPT (alpha 0.2 N 1000: 687 it, circle
        # then square warm: 92 + 24 it). info gets the iterations / time of both solves
        # k_vd, T_fix: APOLLO variant only (None otherwise)
        if not vehicle.gear:
            sol = o.solve(s0, s_goal, fault=nominal, margin=alpha, x_init=x0, lg_node=k, vd_node=k_vd, T_fix=T_fix)
            return (sol,) + tuple(o.extract_sol(sol)) + ('',)
        sol_c = o.solve(s0, s_goal, fault=nominal, margin=alpha, x_init=x0, lg_node=k, td_beta=0.0, vd_node=k_vd, T_fix=T_fix)
        S_c, U_c, info_c = o.extract_sol(sol_c)
        if not info_c['success']:
            return sol_c, S_c, U_c, info_c, ' (circle failed, square not tried)'
        sol = o.solve(s0, s_goal, fault=nominal, margin=alpha, warm=sol_c, lg_node=k, td_beta=1.0, vd_node=k_vd, T_fix=T_fix)
        S, U, info = o.extract_sol(sol)
        note = (f" (circle {info_c['iterations']} it {info_c['solve_time']:.1f} s, "
                f"square warm {info['iterations']} it {info['solve_time']:.1f} s)")
        info['iterations'] += info_c['iterations']; info['solve_time'] += info_c['solve_time']
        return sol, S, U, info, note

    sol_nom1, S_nom1, U_nom1, info_nom1, note1 = solve_nominal(ocp_nom, x_init, k_lg1, k_vd1)
    save_run(pc['runs_dir'], stage_nom, ocp_nom, sol_nom1, S_nom1, U_nom1, info_nom1, nominal, t_frac='', alpha=alpha, margin=alpha,
             **NO_LINK)
    print(f"nominal stage 1 (N = {ocp_nom.N}): {info_nom1['status']}, {info_nom1['iterations']} iterations, "
          f"{info_nom1['solve_time']:.1f} s, T = {info_nom1['T']:.2f} s{note1}")
    if not info_nom1['success']:
        # a recovery from a failed nominal means nothing, and a failed run needs no plots
        finish(f"STOP: nominal failed at N = {ocp_nom.N} ({info_nom1['status']}), no fault solve and no plots")
    o_nom = fine_ocp(gates=gated)
    k_lg = None if k_lg1 is None else int(round(k_lg1 * o_nom.N / ocp_nom.N))   # same low-gate time on the fine grid
    k_vd = None
    if apollo:
        # 150 ft node on the fine grid from the descent time stage 1 actually flew (or the config node scaled)
        D1 = info_nom1['T'] * (ocp_nom.N - k_vd1) / ocp_nom.N
        k_vd = vd_node_for(o_nom.N, D1) if apc['vd_node'] is None else int(round(k_vd1 * o_nom.N / ocp_nom.N))
    sol_nom, S_nom, U_nom, info_nom, note2 = solve_nominal(o_nom, resample_guess(S_nom1, U_nom1, info_nom1['T'], o_nom.N), k_lg, k_vd)
    print(f"nominal stage 2 (N = {o_nom.N}): {info_nom['status']}, {info_nom['iterations']} iterations, "
          f"{info_nom['solve_time']:.1f} s, T = {info_nom['T']:.2f} s{note2}")
    chk_nom, nom_run = check_and_log(stage_nom, nominal, '', o_nom, sol_nom, S_nom, U_nom, info_nom, alpha)
    print(f"nominal (alpha {alpha}): fuel {info_nom['fuel']:.1f} kg, max throttle {S_nom[:, 13:15].max():.2f}")
    if gated:
        ft = 0.3048
        tilt_lg = np.rad2deg(np.arccos(np.clip(1 - 2 * (S_nom[k_lg, 7]**2 + S_nom[k_lg, 8]**2), -1, 1)))
        print(f"low gate (node {k_lg}, t {info_nom['T'] * k_lg / o_nom.N:.1f} s): z {S_nom[k_lg, 2] / ft:.0f} ft ({S_nom[k_lg, 2]:.1f} m), "
              f"range {(s_goal[0] - S_nom[k_lg, 0]) / ft:.0f} ft ({s_goal[0] - S_nom[k_lg, 0]:.0f} m), "
              f"v_x {S_nom[k_lg, 3] / ft:.1f} fps, v_z {S_nom[k_lg, 5] / ft:.1f} fps, tilt {tilt_lg:.1f} deg; "
              f"touchdown {np.hypot(S_nom[-1, 0] - s_goal[0], S_nom[-1, 1] - s_goal[1]):.3f} m from the site")
        if apollo:
            t_vd = info_nom['T'] * k_vd / o_nom.N
            print(f"150 ft (node {k_vd}, t {t_vd:.1f} s): z {S_nom[k_vd, 2] / ft:.0f} ft ({S_nom[k_vd, 2]:.1f} m), "
                  f"v_x {S_nom[k_vd, 3] / ft:.2f} fps, v_z {S_nom[k_vd, 5] / ft:.2f} fps; vertical descent {info_nom['T'] - t_vd:.1f} s")
    if not info_nom['success']:
        finish(f"STOP: nominal failed at N = {o_nom.N} ({info_nom['status']}), no fault solve and no plots")
    if not chk_nom['replay_pass']:
        finish(f"STOP: the nominal (N = {o_nom.N}) fails the replay check, no fault solve and no plots")
    N_nom = U_nom.shape[0]                         # horizon_retry
    t_nom = np.linspace(0, info_nom['T'], N_nom + 1)

    def report(o, sol, info):
        # constraint violation: how far g lies outside [lbg, ubg] (0 when all constraints hold)
        g_val = sol['g'].full().ravel()
        viol = max(np.max(o.lbg - g_val), np.max(g_val - o.ubg), 0.0)
        print(f"max constraint violation: {viol:.3g}")
        print(f"fuel: main engines {info['fuel']:.1f} kg (m_N = {info['m_N']:.1f} kg), RCS {info['rcs_fuel']:.2f} kg")
        print(f"|q| check: max offset {info['q_norm_max_err']:.1e}, "
              f"{info['q_norm_n_off']} of {o.N + 1} nodes above {config['ocp']['q_norm_tol']:.0e}")

    if fault['kind'] == 'none':
        # no fault: show the nominal itself (with its margin box), no second solve
        report(o_nom, sol_nom, info_nom)
        if config['visualization']['plot']:
            plot_results(t_nom, S_nom, U_nom, vehicle, s_goal=s_goal, fault=nominal,
                         box=actuator_box(nominal, alpha),
                         title=f"{'Apollo nominal' if apollo else 'Nominal'} (alpha {alpha}): T = {info_nom['T']:.1f} s, "
                               f"fuel {info_nom['fuel']:.0f} kg")
        if config['visualization']['animate']:
            print(f"3D player: {write_player(Path(pc['runs_dir']) / f'{nom_run}.npz')}")
        finish()

    # solve the OCP with the fault
    k_f = int(round(t_frac * N_nom))               # fault node on the nominal grid
    t_f = t_nom[k_f]
    link = dict(nominal_run=nom_run, fault_node=k_f, t_fault=t_f)   # recovery starts at S_nom[k_f] (k_f 0: s0 = S_nom[0])
    if k_f == 0:
        # fault at the start: warm start from the stage-1 nominal (primal + multipliers, same N and same s0);
        # with gates the nominal OCP is a different problem (11 Dec) -> cold start from its solution instead
        if gated:
            o_rec, sol, S_opt, U_opt, info, chk, rec_run = checked_solve('recovery', s0, fault, t_frac, link=link,
                                                                x_init=resample_guess(S_nom1, U_nom1, info_nom1['T'], ocp.N))
        else:
            o_rec, sol, S_opt, U_opt, info, chk, rec_run = checked_solve('recovery', s0, fault, t_frac, link=link, warm=sol_nom1)
    else:
        # fault later: recovery OCP from the nominal state at node k_f (N 1000 nominal),
        # guess = nominal tail resampled onto the recovery grid (cold solver)
        s0 = S_nom[k_f].copy()
        x_init_f = resample_guess(S_nom[k_f:], U_nom[k_f:], info_nom['T'] * (N_nom - k_f) / N_nom, ocp.N)
        print(f"fault at t = {t_f:.1f} s (node {k_f}): z = {s0[2]:.0f} m, x = {s0[0]:.0f} m, "
              f"v = ({s0[3]:.1f}, {s0[5]:.1f}) m/s, m = {s0[vehicle.i_m]:.0f} kg")
        o_rec, sol, S_opt, U_opt, info, chk, rec_run = checked_solve('recovery', s0, fault, t_frac, link=link, x_init=x_init_f)
    print(f"cost {info['cost']:.4g}")
    player_cmd = f"python -m utils.player3d {Path(pc['runs_dir']) / f'{rec_run}.npz'}"   # failed runs: no plots, player on request
    if not info['success']:
        finish(f"NOT RECOVERED: {info['status']}, no plots (3D player: {player_cmd})")
    if not chk['replay_pass']:
        finish(f"NOT RECOVERED: the replay at N = {o_rec.N} misses the landing limits "
               f"({chk['worst_key']} at {chk['worst_ratio']:.3f} of the limit), no plots (3D player: {player_cmd})")
    report(o_rec, sol, info)

    # the whole flight: nominal until the fault, then the recovery (time shifted to start at t_f)
    t_rec = t_f + np.linspace(0, info['T'], o_rec.N + 1)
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
        print(f"3D player: {write_player(Path(pc['runs_dir']) / f'{rec_run}.npz')}")   # nominal joined through the link
    finish()