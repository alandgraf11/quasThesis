import numpy as np
from src.acs import acs_corners

SN = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'qw', 'qx', 'qy', 'qz', 'wx', 'wy', 'wz', 'd1', 'd2', 'mx', 'my', 'mz', 'm']   # state names
GROUPS = ['initial', 'dynamics', 'landing_r', 'landing_tilt', 'landing_vh', 'landing_w', 'sink', 'glide', 'ground']   # constraint groups of a failed run
VIOL_TOL = 1e-6     # a row counts as violated above this (raw, in its own unit)

# columns of results/failures.csv (one row per not-recovered case, written by analyze_runs.py)
FAIL_FIELDS = (['run_id', 'fail', 'stage', 'fault', 'alpha', 't_frac', 'N', 'status', 'iterations', 'T_s', 'dt_s',
                'worst_group', 'worst_row', 'worst_node', 'worst_s']
               + [f'{g}_{c}' for g in GROUPS for c in ('s', 'row', 'node', 'raw')]
               + ['replay_worst_key', 'replay_worst_ratio'])


def n_gear_rows(config, N):
    # landing-gear rows at the end of g (ocp.py, 14 Dec): 4 pad rows on nodes 1 ... N-1 + the touchdown row; 0 without gear
    return 4 * (N - 1) + 1 if config['vehicle'].get('gear') is not None else 0


def n_land_rows(config):
    # landing rows after the dynamics (ocp.py): radius, tilt; with landing norm (14 Dec) also |v_h| and |w|
    return 4 if config['ocp']['landing'].get('norm', False) else 2


def rot(q):
    # rotation matrix body -> world from q = (qw, qx, qy, qz), as in vehicle.ca_model
    qw, qx, qy, qz = q
    return np.array([[1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
                     [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
                     [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]])


def inv(acc):
    # 1 / acceleration; no corner pushes that way (acc <= 0) -> inf
    return np.inf if acc <= 0 else 1.0 / acc


class Capability():
    # what the post-fault actuators can do at the state of one node (step 4a, 3 Dec):
    #   a: world acceleration of every ACS corner (K x 3), gravity included, at the node's attitude and mass
    #   alpha: body angular acceleration of every corner (K x 3) = moment / J(m)
    # box = the actuator box of the solve (its own bounds: a nominal with margin alpha has the shrunk box), lam, b_f of the fault
    def __init__(self, vehicle, box):
        self.veh, self.box, self.cache = vehicle, box, {}

    def at(self, s, k):
        if k not in self.cache:
            m = s[self.veh.i_m]
            _, tau = acs_corners(self.veh, self.box, m=m)
            J = np.array(self.veh.mp.J_diag(m)) if self.veh.mass_model == 'table' else np.diag(self.veh.J)
            a = (rot(s[6:10]) @ tau[:, :3].T).T / m + np.array([0, 0, -self.veh.g])
            self.cache[k] = (a, tau[:, 3:] / J)
        return self.cache[k]


def time_to_close(e, j, s, k, cap, u_dot_max, mdot_cap):
    # violation e (signed: the OCP needs the state this much ABOVE what the physics gives) of state j at node k,
    # as the time [s] the post-fault actuators need at full capability IN THAT DIRECTION to close it
    # (the best corner that way, e.g. engine out: +roll only from the RCS against engine 2 at its floor, 2.4 kNm,
    # not the largest |M_x| of the set, 7.5 kNm, which points the other way). Seconds, not OCP steps (3 Dec):
    # independent of N and T, so runs on different grids and flight times compare
    #   v, w:            |e| / acc
    #   p, attitude:     sqrt(2 |e| / acc)         (from rest; attitude: angle 2 |dq| about that axis)
    #   q_w:             sqrt(2 angle / largest alpha), angle = sqrt(8 |e|)   (q_w = cos(angle / 2), no axis)
    #   u:               |e| / rate limit,         m: |e| / largest mass flow
    # inf = no corner pushes that way
    a, al = cap.at(s, k)
    sg = np.sign(e)
    if j in (3, 4, 5):
        return abs(e) * inv(np.max(sg * a[:, j - 3]))
    if j in (10, 11, 12):
        return abs(e) * inv(np.max(sg * al[:, j - 10]))
    if j in (0, 1, 2):
        return np.sqrt(2 * abs(e) * inv(np.max(sg * a[:, j])))
    if j in (7, 8, 9):
        return np.sqrt(2 * 2 * abs(e) * inv(np.max(sg * al[:, j - 7])))
    if j == 6:
        return np.sqrt(2 * np.sqrt(8 * abs(e)) * inv(np.max(np.abs(al))))
    if 13 <= j <= 17:
        return abs(e) / u_dot_max[j - 13]
    return abs(e) / mdot_cap


def failure_row(d, run_id, vehicle, config):
    # cause of a failed IPOPT solve from its stored last iterate (step 4a, 3 Dec): per constraint group the
    # violated row with the longest time to close it at full capability (see time_to_close), its node and its raw value.
    # A POINTER, not proof: the last iterate is only locally least-infeasible, and which row ends up
    # violated depends on IPOPT's scaling (3 Dec: hard sink line -> IPOPT moved it into the initial v_z, q_y, d2).
    N = int(d['N'])
    S = d['S']
    ns, nu = S.shape[1], d['U'].shape[1]
    n_S, i_u = ns * (N + 1), slice(13, 13 + nu)
    T = float(d['T'])
    dt = T / N
    g, lbg, ubg = d['g'], d['lbg'], d['ubg']
    box = dict(lam=d['fault_lam'], b_f=d['fault_b_f'],                    # the box of this solve (node 1: after the fault)
               u_lb=d['lbx'][:n_S].reshape(N + 1, ns)[1, i_u], u_ub=d['ubx'][:n_S].reshape(N + 1, ns)[1, i_u])
    cap = Capability(vehicle, box)
    u_dot_max = d['fault_u_dot_max']
    mdot_cap = vehicle.mdot_max * 2                                       # both engines at full throttle
    r_land = config['ocp']['landing']['r'] * (1 - config['ocp']['backoff'])   # landing radius the OCP aims at

    best = {gr: (0.0, '', '', '') for gr in GROUPS}                       # seconds, row, node, raw
    def keep(gr, sec, row, node, raw):
        if sec > best[gr][0]:
            best[gr] = (sec, row, node, raw)

    n_eq = ns + N * (ns + 1) - 1                                          # initial + dynamics rows + T copies (order in ocp.py)
    i_gear = len(g) - n_gear_rows(config, N)                              # landing-gear rows: the last ones
    n_land = n_land_rows(config)                                          # landing rows: r, tilt (+ v_h, w as magnitudes)
    land_b = {k: v * (1 - config['ocp']['backoff']) for k, v in config['ocp']['landing'].items() if k != 'norm'}   # limits the OCP aims at
    land_b['v_z_max'] = config['ocp']['landing']['v_z_max'] * (1 - config['ocp'].get('backoff_vz', config['ocp']['backoff']))   # own v_z back-off (19 Dec)
    for i in np.where(np.maximum(lbg - g, g - ubg) > VIOL_TOL)[0]:
        if i >= i_gear:                                                   # pad k (nodes 1 ... N-1, 4 each) >= 0, last row: touchdown = 0
            k = (i - i_gear) // 4 + 1 if i < len(g) - 1 else N
            a, _ = cap.at(S[k], k)
            e = lbg[i] - g[i] if g[i] < lbg[i] else ubg[i] - g[i]         # > 0: pad below the ground; < 0: touchdown row above it
            acc = np.max(np.sign(e) * a[:, 2])
            keep('ground', np.sqrt(2 * abs(e) * inv(acc)), 'pad' if k < N else 'touchdown', k, e)
        elif i < ns:                                                      # initial state: g = S_0 - s0
            keep('initial', time_to_close(g[i], i, S[0], 0, cap, u_dot_max, mdot_cap), SN[i], 0, g[i])
        elif i < n_eq:                                                    # dynamics: g = S_k+1 - F(S_k), then T_k+1 - T_k
            k, r = divmod(i - ns, ns + 1)
            if r < ns:
                keep('dynamics', time_to_close(g[i], r, S[k], k, cap, u_dot_max, mdot_cap), SN[r], k, g[i])
            else:
                keep('dynamics', np.inf, 'T', k, g[i])                    # T copies differ: no capability for that
        elif i == n_eq:                                                   # landing radius: d^2 / r^2 <= 1
            a, _ = cap.at(S[N], N)
            excess = r_land * (np.sqrt(g[i]) - 1)
            keep('landing_r', np.sqrt(2 * excess * inv(np.max(np.linalg.norm(a[:, :2], axis=1)))), 'r', N, excess)
        elif i == n_eq + 1:                                               # landing tilt: q_x^2 + q_y^2 <= sin^2(tilt_max / 2)
            _, al = cap.at(S[N], N)
            excess = 2 * np.arcsin(np.sqrt(min(g[i], 1.0))) - 2 * np.arcsin(np.sqrt(ubg[i]))
            keep('landing_tilt', np.sqrt(2 * excess * inv(np.max(np.abs(al[:, :2])))), 'tilt', N, excess)
        elif i == n_eq + 2 and n_land == 4:                               # landing v_h (norm): |v_h|^2 / v_h_max^2 <= 1
            a, _ = cap.at(S[N], N)
            excess = land_b['v_h_max'] * (np.sqrt(g[i]) - 1)
            keep('landing_vh', excess * inv(np.max(np.linalg.norm(a[:, :2], axis=1))), 'v_h', N, excess)
        elif i == n_eq + 3 and n_land == 4:                               # landing w (norm): |w|^2 / w_max^2 <= 1
            _, al = cap.at(S[N], N)
            excess = np.deg2rad(land_b['w_max_deg']) * (np.sqrt(g[i]) - 1)
            keep('landing_w', excess * inv(np.max(np.linalg.norm(al, axis=1))), 'w', N, excess)
        elif i < n_eq + n_land + N - 1:                                   # sink line, node k: v_z + z / T_ti + slack >= -v_td
            k = i - n_eq - n_land + 1
            a, _ = cap.at(S[k], k)
            keep('sink', (lbg[i] - g[i]) * inv(np.max(a[:, 2])), 'v_z', k, lbg[i] - g[i])
        else:                                                             # glide slope, node k: z - tan(gamma) d >= 0
            k = i - n_eq - n_land - N + 2
            a, _ = cap.at(S[k], k)
            keep('glide', np.sqrt(2 * (lbg[i] - g[i]) * inv(np.max(a[:, 2]))), 'z', k, lbg[i] - g[i])

    row = dict(run_id=run_id, fail='ipopt', stage=str(d['stage']), fault=str(d['fault_name']), alpha=float(d['alpha']),
               t_frac=str(d['t_frac']), N=N, status=str(d['status']), iterations=int(d['iterations']), T_s=T, dt_s=dt)
    for gr in GROUPS:
        for c, v in zip(('s', 'row', 'node', 'raw'), best[gr]):
            row[f'{gr}_{c}'] = v
    worst = max(GROUPS, key=lambda gr: best[gr][0])
    if best[worst][0] > 0:
        row.update(worst_group=worst, worst_row=best[worst][1], worst_node=best[worst][2], worst_s=best[worst][0])
    return row
