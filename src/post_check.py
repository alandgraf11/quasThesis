import csv
import time
from pathlib import Path
import numpy as np
import casadi as ca
from utils.integrator import rk4_step_ca
from src.faults import make_fault


# columns of the post-check log (one row per OCP solve, appended over all runs)
LOG_FIELDS = ['time', 'scenario', 'alpha', 'stage', 'fault', 't_frac', 'N', 'status', 'iterations',
              'solve_time_s', 'T_s', 'replay_pass', 'worst_ratio', 'worst_key',
              'ratio_r', 'ratio_v_h', 'ratio_v_z', 'ratio_tilt', 'ratio_w', 'rising', 'touched', 'z_end_m', 'dt_touchdown_s',
              'err_pos_m', 'err_vel_mps', 'err_att_deg', 'gamma_min_deg', 'w_path_max_degps',
              'sink_slack_max', 'sink_slack_int', 'run_id']


class PostCheck():
    # Recovery check (flow of 30 Nov, in quas since 1 Dec): an OCP solution is only checked at its N + 1
    # nodes. The replay runs the same u_dot again with a fine RK4 (substeps per OCP step, q renormalised)
    # and judges the touchdown against the REAL landing limits (the OCP itself aims at the backed-off ones).
    # Besides pass / fail it measures, for the log:
    #   - the gap between the OCP nodes and the replay (how coarse the OCP grid is)
    #   - touchdown value / real limit for each landing condition (1 = on the limit)
    #   - check only: lowest glide slope (outside the landing radius) and largest |w| along the flight
    def __init__(self, config, vehicle):
        self.config = config
        self.vehicle = vehicle
        self.pc = config['post_check']
        self.M = self.pc['substeps']
        self.land = config['ocp']['landing']        # real limits (not backed off)
        self._sims = {}                             # one replay function per horizon N (built when first needed)

        self._build()

    def _build(self):
        # one replay step = one OCP step of M RK4 sub-steps, q renormalised after each sub-step.
        # Also the fly-on after T: single RK4 steps with u_dot = 0, chained n_fly times (replay sets the actuators to 0 first: cut-off)
        veh = self.vehicle
        s = ca.SX.sym('s', veh.n_states)
        u = ca.SX.sym('u', veh.n_u)
        h = ca.SX.sym('h')                      # OCP step size T / N
        lam = ca.SX.sym('lam', veh.n_u)
        b_f = ca.SX.sym('b_f', 6)
        flow = ca.SX.sym('flow', 3)
        f = lambda x, uu: veh.f_fault(x, uu, lam, b_f, flow)
        renorm = lambda x: ca.vertcat(x[0:6], x[6:10] / ca.norm_2(x[6:10]), x[10:])
        x = s
        subs = []
        for _ in range(self.M):
            x = renorm(rk4_step_ca(f, x, u, h / self.M))
            subs.append(x)
        self._step = ca.Function('step', [s, u, h, lam, b_f, flow], [x, ca.horzcat(*subs)])
        x1 = renorm(rk4_step_ca(f, s, ca.DM.zeros(veh.n_u), h))
        self.n_fly = max(1, int(round(self.pc['fly_on_max'] / 0.01)))   # fly-on steps of 0.01 s each (2000 at the 20 s cap)
        self._fly = ca.Function('fly1', [s, h, lam, b_f, flow], [x1, x1]).mapaccum('fly', self.n_fly)

    def _sim(self, N):
        # replay function for N steps: mapaccum chains the step over the N OCP steps
        # (fast: one casadi call for the whole flight)
        if N not in self._sims:
            self._sims[N] = self._step.mapaccum('replay', N)
        return self._sims[N]


    def replay(self, S, U, T, fault):
        # returns the replay at the OCP nodes 1 ... N and the fine trajectory (N * M + 1 samples) with its time.
        # 7 Dec: still above the ground at T -> engine cut-off at T (Apollo "pad mode"): every actuator off (both
        # main engines, a stuck one too, and the RCS), the lander falls until a footpad touches (no gear: z <= 0), at most fly_on_max seconds;
        # those samples are appended
        N = U.shape[0]
        X_nodes, X_fine = self._sim(N)(S[0], U.T, T / N, fault['lam'], fault['b_f'], fault['flow'])
        nodes = np.array(X_nodes).T
        fine = np.vstack([S[0], np.array(X_fine).T])
        t_fine = np.linspace(0, T, N * self.M + 1)
        low = self.vehicle.lowest_pad                  # ground contact: lowest footpad (14 Dec; without gear the CoG)
        if low(fine[-1:])[0] > 0:
            x_cut = fine[-1].copy()
            x_cut[self.vehicle.i_u] = 0.0              # all actuators off at T
            off = make_fault(self.vehicle)             # healthy parameters: with u = 0 no thrust, no moment, no fuel flow (a stuck engine's b_f is gone)
            h_fly = self.pc['fly_on_max'] / self.n_fly
            _, X_fly = self._fly(x_cut, h_fly, off['lam'], off['b_f'], off['flow'])
            X_fly = np.array(X_fly).T
            hit = np.where(low(X_fly) <= 0)[0]
            n = hit[0] + 1 if len(hit) else self.n_fly        # keep up to the first sample below the ground
            fine = np.vstack([fine, X_fly[:n]])
            t_fine = np.concatenate([t_fine, T + h_fly * np.arange(1, n + 1)])
        return t_fine, fine, nodes

    def check(self, S, U, T, fault, target):
        # target: goal state (its x, y = landing site). Returns a dict with all log values and 'replay_pass'
        land = self.land
        t_fine, fine, nodes = self.replay(S, U, T, fault)

        # gap OCP nodes <-> replay (nodes 1 ... N; node 0 is the same start)
        d_att = np.abs(np.sum(S[1:, 6:10] * nodes[:, 6:10], axis=1))     # |q1 . q2| (both |q| = 1)
        err = dict(err_pos_m=np.linalg.norm(S[1:, 0:3] - nodes[:, 0:3], axis=1).max(),
                   err_vel_mps=np.linalg.norm(S[1:, 3:6] - nodes[:, 3:6], axis=1).max(),
                   err_att_deg=np.rad2deg(2 * np.arccos(np.clip(d_att, -1, 1))).max())

        # touchdown = first crossing of the lowest footpad through the ground (14 Dec; without gear: CoG z <= 0),
        # linear interpolation; none (still flying after the fly-on) -> no touchdown, judged at the last sample and failed
        low = self.vehicle.lowest_pad(fine)            # height of the lowest pad above the ground, every sample
        z_end = low[U.shape[0] * self.M]               # replay pad height at T, before any fly-on
        below = np.where(low[1:] <= 0)[0]
        touched = len(below) > 0
        if touched:
            k = below[0] + 1
            dz = low[k - 1] - low[k]
            a = low[k - 1] / dz if dz != 0 else 1.0
            td = fine[k - 1] + a * (fine[k] - fine[k - 1])
            t_td = t_fine[k - 1] + a * (t_fine[k] - t_fine[k - 1])
            flight = fine[:k]                          # replay up to touchdown (for the path checks)
        else:
            td = fine[-1]
            t_td = np.nan
            flight = fine

        # touchdown value / real limit (1 = exactly on the limit)
        q = td[6:10]
        tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (q[1]**2 + q[2]**2), -1, 1)))   # thrust axis from vertical
        # v_h, w: magnitudes with landing norm (sheet limits, 14 Dec), else the largest axis
        nrm = land.get('norm', False)
        v_h = np.hypot(td[3], td[4]) if nrm else np.abs(td[3:5]).max()
        w = np.linalg.norm(td[10:13]) if nrm else np.abs(td[10:13]).max()
        ratios = dict(r=np.hypot(td[0] - target[0], td[1] - target[1]) / land['r'],
                      v_h=v_h / land['v_h_max'],
                      v_z=max(-td[5], 0.0) / land['v_z_max'],
                      tilt=tilt / land['tilt_max_deg'],
                      w=np.rad2deg(w) / land['w_max_deg'])
        worst_key = max(ratios, key=ratios.get)
        rising = bool(td[5] > 1e-6)                    # still going up at touchdown -> fails v_z <= 0

        # check only (no constraints): glide slope = elevation angle seen from the landing site, only outside
        # the landing radius (inside it the lander comes down, the angle means nothing there);
        # largest |w| (norm of the body rates) along the flight
        d_h = np.hypot(flight[:, 0] - target[0], flight[:, 1] - target[1])
        out = d_h > land['r']
        gamma_min = np.rad2deg(np.arctan2(flight[out, 2], d_h[out])).min() if out.any() else np.nan
        w_path_max = np.rad2deg(np.linalg.norm(flight[:, 10:13], axis=1)).max()

        passed = touched and ratios[worst_key] <= 1.0 and not rising
        res = dict(replay_pass=bool(passed), worst_ratio=ratios[worst_key], worst_key=worst_key,
                   rising=rising, touched=touched, z_end_m=z_end, dt_touchdown_s=t_td - T,
                   gamma_min_deg=gamma_min, w_path_max_degps=w_path_max,
                   **{f'ratio_{k}': v for k, v in ratios.items()}, **err)
        res['t_fine'], res['fine'] = t_fine, fine    # for plots, not logged
        return res

    def log(self, **row):
        # append one row to the post-check log (header when the file is new); missing values stay empty
        path = Path(self.pc['log'])
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        row = {k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in row.items() if k in LOG_FIELDS}
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow({'time': time.strftime('%Y-%m-%d %H:%M:%S'), **row})

    def counts(self):
        # how often the check-only limits were broken over all logged runs (rows with a replay)
        path = Path(self.pc['log'])
        if not path.exists():
            return None
        with open(path, newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['replay_pass'] != '']
        gam = [float(r['gamma_min_deg']) for r in rows if r['gamma_min_deg'] not in ('', 'nan')]
        w = [float(r['w_path_max_degps']) for r in rows]
        return dict(n=len(rows),
                    n_fail=sum(r['replay_pass'] == 'False' for r in rows),
                    n_gamma=sum(g < self.pc['gamma_min_deg'] for g in gam),
                    n_w=sum(x > self.pc['w_path_max_deg'] for x in w))