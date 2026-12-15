import numpy as np
import yaml
from src.failures import n_gear_rows, n_land_rows

ACT = ['d1', 'd2', 'mx', 'my', 'mz']     # actuator names, in the order of u

# columns of results/margins.csv (one row per recovered run, written by analyze_runs.py)
MARGIN_FIELDS = (['run_id', 'stage', 'fault', 'alpha', 't_frac', 'N', 'T_s',
                  'replay_pass', 'worst_key', 'worst_ratio', 'gamma_min_deg']
                 + [f'{a}_{c}' for a in ACT for c in ('peak', 'at_ub', 'at_lb', 'rate_peak', 'at_rate')]
                 + ['sink_active', 'sink_violated', 'sink_slack_max', 'sink_at_cap',
                    'land_r', 'land_tilt', 'land_vh', 'land_vz', 'land_w'])


def margins(d, run_id, log_row, tol, act_tol):
    # margins of one RECOVERED run (IPOPT solved + replay passed) from its npz (step 2, 3 Dec). All shares are 0 ... 1 of the nodes / steps.
    #   per healthy actuator: peak use (largest |u| / its bound), share of nodes at the upper / lower bound,
    #   peak rate (largest |u_dot| / rate limit), share of steps at the rate limit. "At a bound" = within
    #   tol of the range. The bounds are the ones of this solve (a nominal with margin alpha: the shrunk box)
    #   sink line: share of nodes where it is active (multiplier > act_tol: the OCP rides the line),
    #   share where it is violated (slack > 0), largest slack, share at the slack cap
    #   landing set: 1 = that touchdown limit is active (multiplier > act_tol), 0 = not
    #   replay result and lowest glide angle: copied from the post-check log row with the same run_id
    N = int(d['N'])
    S, U = d['S'], d['U']
    ns, nu = S.shape[1], U.shape[1]
    i_u = slice(13, 13 + nu)                       # state order [p (3), v (3), q (4), w (3), u (5), m]
    n_S, n_U = ns * (N + 1), nu * N
    lbS = d['lbx'][:n_S].reshape(N + 1, ns)        # state bounds on every node
    ubS = d['ubx'][:n_S].reshape(N + 1, ns)
    lamS = d['lam_x'][:n_S].reshape(N + 1, ns)     # their multipliers
    rate_lim = d['ubx'][n_S:n_S + n_U].reshape(N, nu)   # rate limits |u_dot| <= rate_lim

    row = dict(run_id=run_id, stage=str(d['stage']), fault=str(d['fault_name']), alpha=float(d['alpha']),
               t_frac=str(d['t_frac']), N=N, T_s=float(d['T']))
    for k in ('replay_pass', 'worst_key', 'worst_ratio', 'gamma_min_deg'):
        row[k] = log_row.get(k, '')

    # actuators (a faulted actuator that is out or stuck has no use of its own -> left empty)
    u, lb, ub = S[:, i_u], lbS[:, i_u], ubS[:, i_u]
    rng = ub - lb
    for j, a in enumerate(ACT):
        if str(d['fault_kind']) in ('out', 'stuck') and int(d['fault_actuator']) == j:
            continue
        r = np.abs(U[:, j]) / rate_lim[:, j]
        row[f'{a}_peak'] = np.max(np.abs(u[:, j]) / np.maximum(np.abs(lb[:, j]), np.abs(ub[:, j])))
        row[f'{a}_at_ub'] = np.mean(u[:, j] >= ub[:, j] - tol * rng[:, j])
        row[f'{a}_at_lb'] = np.mean(u[:, j] <= lb[:, j] + tol * rng[:, j])
        row[f'{a}_rate_peak'] = np.max(r)
        row[f'{a}_at_rate'] = np.mean(r >= 1 - tol)

    # sink-rate line: g rows after the dynamics/initial rows and the 2 landing rows (order in ocp.py);
    # behind them glide slope (N - 1 rows) and, with landing gear, the gear rows (14 Dec)
    g, lam_g = d['g'], d['lam_g']
    cfg = yaml.safe_load(str(d['config']))
    n_land = n_land_rows(cfg)                      # 2, or 4 with v_h and w as magnitude rows (14 Dec)
    n_eq = len(g) - n_gear_rows(cfg, N) - n_land - 2 * (N - 1)
    sl, cap = d['sink_slack'], d['ubx'][-1]        # last x entries = sink slack, its upper bound = the cap
    row['sink_active'] = np.mean(np.abs(lam_g[n_eq + n_land:n_eq + n_land + N - 1]) > act_tol)
    row['sink_violated'] = np.mean(sl > 1e-6)      # 1e-6 m/s: IPOPT's zero (slack of a held line is ~ -1e-8)
    row['sink_slack_max'] = max(np.max(sl), 0.0)
    row['sink_at_cap'] = np.mean(sl >= cap * (1 - tol))

    # landing set: radius and tilt are g rows, v_h, v_z, w are bounds on the last node
    row['land_r'] = int(abs(lam_g[n_eq]) > act_tol)
    row['land_tilt'] = int(abs(lam_g[n_eq + 1]) > act_tol)
    if n_land == 4:                                # v_h, w: magnitude rows after radius and tilt
        row['land_vh'] = int(abs(lam_g[n_eq + 2]) > act_tol)
        row['land_w'] = int(abs(lam_g[n_eq + 3]) > act_tol)
    else:                                          # per-axis bounds on the last node
        row['land_vh'] = int(np.any(np.abs(lamS[N, 3:5]) > act_tol))
        row['land_w'] = int(np.any(np.abs(lamS[N, 10:13]) > act_tol))
    row['land_vz'] = int(abs(lamS[N, 5]) > act_tol)
    return row