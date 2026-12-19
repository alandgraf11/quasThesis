import time
import numpy as np
import casadi as ca
from utils.integrator import rk4_step_ca
from src.faults import make_fault

class OCP_tracking(): # implements a finite horizon OCP with least squares cost (hence tracking)
    def __init__(self, config, vehicle, gates=False):
        self.config = config
        self.gates = gates          # Apollo gates (nominal OCPs only, 11 Dec); recovery OCPs are built without them
        self.vehicle = vehicle
        self.dynamics = vehicle.f   # rhs as a casadi function from vehicle.ca_model
        self.init_solver(config["ocp"].get("print_level", 0))   # 5 = full IPOPT iteration log (config ocp.print_level, 14 Dec)

    def init_solver(self, print_level=0):
        
        N = self.config['ocp']['horizon'] # number of time steps
        T_max = self.config['ocp']['T_factor'] * self.config['ocp']['T_apollo'] # max mission time based on apollo 
        T_min = self.config['ocp']['T_min'] # min mission time
        w_T = self.config['ocp']['w_T'] # cost weight on mission time
        w_m = self.config['ocp']['w_m'] # cost weight on the main-engine propellant used [1/kg]
        # cost weights (Bryson's rule): relative weight from config / scale^2, so each term is about 1
        # when its error is at its scale. Without it the 8 km position error from high gate dwarfed all
        # other terms and IPOPT never converged (27 Nov)
        sc = self.config['ocp']['scales']
        s_q = np.sin(np.deg2rad(sc['tilt_deg']) / 2)          # quaternion error at the tilt scale
        x_scale = np.concatenate([np.full(3, sc['p']), np.full(3, sc['v']), np.full(4, s_q),
                                  np.full(3, sc['w']), np.ones(self.vehicle.n_u + 1)])   # u and m: weight 0 -> scale 1
        Q = ca.DM(np.diag(np.array(self.config['ocp']['Q']) / x_scale**2))                # state cost weights
        R = ca.DM(np.diag(np.array(self.config['ocp']['R']) / self.vehicle.u_dot_max**2))  # control cost weights (rates scaled by their limits)        
        sink = self.config['ocp']['sink_rate']        # sink-rate limit (Apollo abort line)
        land = dict(self.config['ocp']['landing'])    # touchdown tolerances (the real limits)
        # back-off (1 Dec): the OCP aims a bit inside the limits, so the small error of the coarse
        # grid does not push the replayed touchdown over them (the replay check uses the real limits)
        backoff = self.config['ocp']['backoff']
        for key in ('r', 'v_z_max', 'v_h_max', 'tilt_max_deg', 'w_max_deg'):
            land[key] *= (1 - backoff) 
        # v_z gets its own, larger back-off (19 Dec): with gear, the LM can end up to ~5.7 cm above the ground at T
        # (touchdown row vs. real lowest pad) and falls that after the cut-off, which only adds v_z (see config backoff_vz)
        land['v_z_max'] = self.config['ocp']['landing']['v_z_max'] * (1 - self.config['ocp'].get('backoff_vz', backoff))
        Q_pN = self.config['ocp']['Q_pN']             # weight on the final distance from the target

        # casadi function of discrete dynamics
        n_states = self.dynamics.size1_in(0)
        n_controls = self.dynamics.size1_in(1)
        # n_outputs = self.dynamics.size1_out(0)

        s = ca.SX.sym('s', n_states, 1)
        ctrl = ca.SX.sym('u', n_controls, 1)
        s0 = ca.SX.sym('s0', n_states)
                # fault parameters: they enter the OCP as parameters -> no solver rebuild per fault
        lam = ca.SX.sym('lam', n_controls)
        b_f = ca.SX.sym('b_f', 6)
        T = ca.SX.sym('T', N)
        flow = ca.SX.sym('flow', 3)  # fuel flow of the engines (stage 3), also a parameter
        h = ca.SX.sym('h') # step size as an input of F
        f_fault = lambda x, u: self.vehicle.f_fault(x, u, lam, b_f, flow)
        F = ca.Function('F', [s, ctrl, lam, b_f, flow, h], [rk4_step_ca(f_fault, s, ctrl, h)])

        # defining the cost (least squares)
        S = ca.SX.sym('S', n_states, N+1)
        U = ca.SX.sym('U', n_controls, N)
        S_goal = ca.SX.sym('s_goal', n_states, N+1) # the state the OCP is supposed to get to

        cost = 0
        for ii in range(N):
            dt = T[ii] / N          # step size based on time and N steps
            e = S[:, ii] - S_goal[:, ii]
            cost += dt * (ca.mtimes([e.T, Q, e]) + ca.mtimes([U[:, ii].T, R, U[:, ii]]))
        e_N = S[:, N] - S_goal[:, N]
        cost += ca.mtimes([e_N.T, Q, e_N])
        cost += w_T * T[0]  
        i_m = self.vehicle.i_m
        cost += w_m * (S[i_m, 0] - S[i_m, N])    # propellant used (0 with mass_model 'snapshot')

        # enforce the dynamics through constrains -> lbg and ubg
        g = []
        g.append(S[:, 0] - s0)

        # no |q| = 1 constraint: RK4 already keeps |q| at 1 (to ~1e-11), so the norm rows were
        # redundant with the dynamics -> rank-deficient Jacobian, IPOPT stalled (found 26 Nov).
        # extract_sol checks |q| after every solve instead (q_norm_max_err, q_norm_n_off)
        for ii in range(N):
            dyn_constraint = S[:, ii+1] - F(S[:, ii], U[:, ii], lam, b_f, flow, T[ii] / N)
            g.append(dyn_constraint)

            if ii < N -1:
                g.append(T[ii+1] - T[ii])

        # all constraints so far are equalities 
        g_eq = ca.vertcat(*g)

        # landing tolerance set (stage 1d-0): two inequalities on the last node
        #   distance from the target: d2_N = d^2 / r^2 <= 1   (scaled by r^2, so the row is about 1 and not 2500 m^2)
        #   tilt: q_x^2 + q_y^2 <= sin^2(tilt_max / 2)   (cos(tilt) = 1 - 2 (q_x^2 + q_y^2); yaw stays free)
        d2_N = ((S[0, N] - S_goal[0, N])**2 + (S[1, N] - S_goal[1, N])**2) / land['r']**2   # squared distance / r^2: 1 at the landing radius
        cost += Q_pN * d2_N                             # incentive to land at the centre (Q_pN at the radius edge)                           # incentive to land at the centre
        tilt_max = np.deg2rad(land['tilt_max_deg'])
        g_land = ca.vertcat(d2_N, S[7, N]**2 + S[8, N]**2)
        # 14 Dec (sheet limits): v_h and w as magnitudes -> two more rows, scaled to 1 at the limit
        #   (v_x^2 + v_y^2) / v_h_max^2 <= 1,  |w|^2 / w_max^2 <= 1   (else per-axis bounds on the last node, below)
        self.land_norm = bool(land.get('norm', False))
        w_max = np.deg2rad(land['w_max_deg'])
        if self.land_norm:
            g_land = ca.vertcat(g_land, (S[3, N]**2 + S[4, N]**2) / land['v_h_max']**2,
                                ca.sumsqr(S[10:13, N]) / w_max**2)
        n_land = g_land.shape[0]

        # sink-rate limit (Apollo abort line) at nodes 1 ... N-1:
        #   -v_z <= v_td + z / T_ti   ->   v_z + z / T_ti >= -v_td   (linear in the state)
        #   node N is left out: with z_N = 0 it is v_z,N >= -v_td, the same as the touchdown bound
        #   (v_td = v_z_max) -> a duplicate row (redundant constraints made IPOPT stall, 26 Nov)
        # SOFT (1 Dec): a slack s_k >= 0 per node,  v_z + z / T_ti + s_k >= -v_td,  cost w_soft * sum dt s_k.
        #   L1 penalty -> exact as long as the line can be held; the slack only opens where it physically
        #   can't, e.g. right after a thrust fault while the nominal rides the line (made N 1000 infeasible)
        Sl = ca.SX.sym('sl', N - 1)
        g_sink = ca.vertcat(*[S[5, k] + S[2, k] / sink['T_ti'] + Sl[k - 1] for k in range(1, N)])
        cost += sink['w_soft'] * T[0] / N * ca.sum1(Sl)       # integral of the violation [m] times the weight

        # glide slope (1 Dec): the lander stays above a cone with its tip at the landing site,
        #   z_k >= tan(gamma) * d_k   at nodes 1 ... N-1,   d_k = sqrt(dx^2 + dy^2 + eps^2) - eps
        #   (d_k = horizontal distance, made smooth at the site by eps). Stops the OCP from touching the
        #   ground before the site and hopping on (alpha 0.4 nominal, found 1 Dec)
        gs = self.config['ocp']['glide_slope']
        tan_g, eps = np.tan(np.deg2rad(gs['gamma_deg'])), gs['eps']
        g_gs = ca.vertcat(*[S[2, k] - tan_g * (ca.sqrt((S[0, k] - S_goal[0, k])**2 + (S[1, k] - S_goal[1, k])**2 + eps**2) - eps)
                            for k in range(1, N)])

        g = ca.vertcat(g_eq, g_land, g_sink, g_gs)
        ub_land = [1.0, np.sin(tilt_max / 2)**2] + [1.0] * (n_land - 2)
        lbg = np.concatenate([np.zeros(g_eq.shape[0]), np.full(n_land, -np.inf), np.full(N - 1, -sink['v_td']), np.zeros(N - 1)])
        ubg = np.concatenate([np.zeros(g_eq.shape[0]), ub_land, np.full(N - 1, np.inf), np.full(N - 1, np.inf)])

        
        # ---- Apollo 11 gates, NOMINAL only (11 Dec; tested in wip_gates_10dec/, vault: Trajectory Design) ----
        #   low gate 500 ft: 2000 ft from the site, v_x 60 fps, v_z -16 fps, tilt 16 deg  -> quadratic rows
        #   glide path: straight line (range, z) from the low gate to 150 ft above the site -> L1 rows
        #   below 150 ft: vertical descent v_h 0, v_z -3 fps, switched on smoothly by the altitude -> L1 rows
        #   touchdown exactly on the site -> L1 rows;  14 deg sun-angle cone from the start to 150 ft -> hard
        # Each error is divided by its tolerance. L1: slack sg >= |e| (exact where that is cheap).
        # Quadratic: helper sq = e (one equality row each, keeps the Hessian sparse), cost w * sq^2.
        # The low-gate node is a parameter (one-hot c_lg, glide-path mask m_gp): the solver is built once.
        c_lg = ca.SX.sym('c_lg', N + 1)
        m_gp = ca.SX.sym('m_gp', N + 1)
        Sq = ca.SX.sym('sq', 0)                          # quadratic low-gate errors (none without gates)
        Sg = ca.SX.sym('sg', 0)                          # L1 slacks (none without gates)
        # APOLLO variant (19 Dec, tested in wip_apollo_19dec/): extra nominal, a replica of the Apollo 11 premission
        # trajectory. Config ocp.gates.variant: 'standard' (block below, unchanged) | 'apollo' (this block).
        # One-hot 150 ft node and masks are parameters too (solver built once)
        c_vd = ca.SX.sym('c_vd', N + 1)                  # one-hot: node where the vertical descent starts (150 ft)
        m_vd = ca.SX.sym('m_vd', N + 1)                  # mask: vertical-descent nodes (after the 150 ft node, before N)
        m_ap = ca.SX.sym('m_ap', N + 1)                  # mask: approach-line nodes (start ... low gate, both excluded)
        m_sun = ca.SX.sym('m_sun', N + 1)                # mask: sun-cone nodes (start ... 150 ft node)
        self.apollo = bool(self.gates and self.config['ocp']['gates'].get('variant', 'standard') == 'apollo')
        if self.apollo:
            # ---- APOLLO replica (user decisions 19 Dec) ----
            #   low gate HARD: equality rows z, range, v_x, v_z, tilt on the low-gate node (500 ft / 2000 ft / 60 fps / -16 fps / 16 deg)
            #   approach line: straight (range, z) from the start (high gate) to the low-gate point -> L1 rows
            #     (a hard line has no solution: start 16.0 deg, line 15.5 deg, low gate 14.9 deg flight-path angle; L1 holds
            #     it to <= 0.11 m after the first 10 s)
            #   glide path: straight (range, z) from the low gate to 150 ft above the site -> L1 rows (as in 'standard')
            #   vertical descent from a FIXED node (chosen in main_ocp so T is about 208 s): 150 ft gate (z, v_h 0, v_z -3 fps)
            #     on that node, then v_h 0, v_z -3 fps on every node after it -> L1 rows; no altitude switch
            #   touchdown exactly on the site -> L1;  14 deg sun cone from the start to the 150 ft node -> hard
            gt = self.config['ocp']['gates']
            lg, vd, gp, apc = gt['low_gate'], gt['vertical_descent'], gt['glide_path'], gt['apollo']
            pick = lambda row, c: ca.mtimes(row, c)      # value of a 1 x (N+1) row on a one-hot node
            cos_tilt = 1 - 2 * (S[7, :]**2 + S[8, :]**2)
            tilt = np.deg2rad(lg['tilt_deg'])
            # hard low gate: the errors of the 'standard' rows (divided by the tolerance only for scaling) = 0
            g_lgh = ca.vertcat((pick(S[2, :], c_lg) - lg['z']) / lg['tol']['z'],
                               (pick(S[0, :] - S_goal[0, :], c_lg) + lg['range']) / lg['tol']['range'],
                               (pick(S[3, :], c_lg) - lg['vx']) / lg['tol']['vx'],
                               (pick(S[5, :], c_lg) - lg['vz']) / lg['tol']['vz'],
                               (pick(cos_tilt, c_lg) - np.cos(tilt)) / (np.sin(tilt) * np.deg2rad(lg['tol']['tilt_deg'])))
            # point rows (weight w per tolerance): touchdown on the site, 150 ft gate
            e_td = ca.vertcat((S[0, N] - S_goal[0, N]) / gt['td_tol'], (S[1, N] - S_goal[1, N]) / gt['td_tol'])
            e_150 = ca.vertcat((pick(S[2, :], c_vd) - vd['z']) / apc['tol_150_z'],
                               pick(S[3, :], c_vd) / vd['tol']['vh'],
                               (pick(S[5, :], c_vd) - vd['vz']) / vd['tol']['vz'])
            e_pt = ca.vertcat(e_td, e_150)
            # path rows: vertical descent, glide path, approach line (each node weighs w * dt / T_ref)
            e_vd = ca.vertcat(*[ca.vertcat(m_vd[k] * S[3, k] / vd['tol']['vh'],
                                           m_vd[k] * (S[5, k] - vd['vz']) / vd['tol']['vz']) for k in range(1, N)])
            e_gp = ca.vertcat(*[m_gp[k] * (S[2, k] - vd['z'] - (lg['z'] - vd['z'])
                                * (S_goal[0, k] - S[0, k]) / lg['range']) / gp['tol'] for k in range(1, N)])
            rng0 = S_goal[0, 0] - s0[0]                  # start range (from the parameter s0: affine in S, sparse)
            ap = apc['approach']
            e_ap = ca.vertcat(*[m_ap[k] * (S[2, k] - lg['z'] - (s0[2] - lg['z'])
                                * (S_goal[0, k] - S[0, k] - lg['range']) / (rng0 - lg['range'])) / ap['tol'] for k in range(1, N)])
            e_l1 = ca.vertcat(e_pt, e_vd, e_gp, e_ap)
            Sg = ca.SX.sym('sg', e_l1.shape[0])
            g_l1 = ca.vertcat(Sg - e_l1, Sg + e_l1)      # both >= 0  ->  sg >= |e|
            n_pt = e_pt.shape[0]
            w_row = np.concatenate([np.full(e_vd.shape[0], vd['w'] / vd['T_ref']),
                                    np.full(e_gp.shape[0], gp['w'] / gp['T_ref']),
                                    np.full(e_ap.shape[0], ap['w'] / ap['T_ref'])])
            cost += gt['w'] * ca.sum1(Sg[:n_pt]) + T[0] / N * ca.dot(w_row, Sg[n_pt:])
            # sun cone (hard) on the masked nodes start ... 150 ft node
            tan_s = np.tan(np.deg2rad(gt['sun_deg']))
            g_sun = ca.vertcat(*[S[2, k] - m_sun[k] * tan_s * (ca.sqrt((S[0, k] - S_goal[0, k])**2
                                 + (S[1, k] - S_goal[1, k])**2 + eps**2) - eps) for k in range(1, N)])
            g = ca.vertcat(g, g_lgh, g_l1, g_sun)
            lbg = np.concatenate([lbg, np.zeros(g_lgh.shape[0]), np.zeros(g_l1.shape[0]), np.zeros(N - 1)])
            ubg = np.concatenate([ubg, np.zeros(g_lgh.shape[0]), np.full(g_l1.shape[0], np.inf), np.full(N - 1, np.inf)])
            # ---- end APOLLO ----
        elif self.gates:
            gt = self.config['ocp']['gates']
            lg, vd, gp = gt['low_gate'], gt['vertical_descent'], gt['glide_path']
            pick = lambda row: ca.mtimes(row, c_lg)      # value of a 1 x (N+1) row on the low-gate node
            cos_tilt = 1 - 2 * (S[7, :]**2 + S[8, :]**2)  # cos of the tilt on every node (yaw free)
            tilt = np.deg2rad(lg['tilt_deg'])
            e_lg = ca.vertcat((pick(S[2, :]) - lg['z']) / lg['tol']['z'],
                              (pick(S[0, :] - S_goal[0, :]) + lg['range']) / lg['tol']['range'],   # range = site x - x
                              (pick(S[3, :]) - lg['vx']) / lg['tol']['vx'],
                              (pick(S[5, :]) - lg['vz']) / lg['tol']['vz'],
                              (pick(cos_tilt) - np.cos(tilt)) / (np.sin(tilt) * np.deg2rad(lg['tol']['tilt_deg'])))
            Sq = ca.SX.sym('sq', e_lg.shape[0])
            g_q = Sq - e_lg
            cost += gt['w'] * ca.sumsqr(Sq)
            # smooth switch on the altitude: s_k = 0.01 at 150 ft, 0.99 at 150 ft - band (tanh: no exp overflow)
            z_on, h_sw = vd['z'] - vd['band'] / 2, vd['band'] / (2 * np.log(99))
            s_vd = [0.5 * (1 - ca.tanh((S[2, k] - z_on) / (2 * h_sw))) for k in range(N + 1)]
            # L1 rows: touchdown (2), vertical descent (2 per node 1 ... N-1; v_x only, y stays 0 in the nominal),
            # glide path (1 per node after the low gate, faded out by the switch)
            e_td = ca.vertcat((S[0, N] - S_goal[0, N]) / gt['td_tol'], (S[1, N] - S_goal[1, N]) / gt['td_tol'])
            e_vd = ca.vertcat(*[ca.vertcat(s_vd[k] * S[3, k] / vd['tol']['vh'],
                                           s_vd[k] * (S[5, k] - vd['vz']) / vd['tol']['vz']) for k in range(1, N)])
            e_gp = ca.vertcat(*[m_gp[k] * (1 - s_vd[k]) * (S[2, k] - vd['z'] - (lg['z'] - vd['z'])
                                * (S_goal[0, k] - S[0, k]) / lg['range']) / gp['tol'] for k in range(1, N)])
            e_l1 = ca.vertcat(e_td, e_vd, e_gp)
            Sg = ca.SX.sym('sg', e_l1.shape[0])
            g_l1 = ca.vertcat(Sg - e_l1, Sg + e_l1)      # both >= 0  ->  sg >= |e|
            # path rows: each node weighs w * dt / T_ref (whole section at the tolerance costs about w)
            w_row = np.concatenate([np.full(e_vd.shape[0], vd['w'] / vd['T_ref']), np.full(e_gp.shape[0], gp['w'] / gp['T_ref'])])
            cost += gt['w'] * ca.sum1(Sg[:2]) + T[0] / N * ca.dot(w_row, Sg[2:])
            # sun-angle cone (hard), faded out below 150 ft by the switch (near the ground it would pin the
            # touchdown to the cone tip); the 5 deg glide slope above stays on as for every OCP
            tan_s = np.tan(np.deg2rad(gt['sun_deg']))
            g_sun = ca.vertcat(*[S[2, k] - (1 - s_vd[k]) * tan_s * (ca.sqrt((S[0, k] - S_goal[0, k])**2
                                 + (S[1, k] - S_goal[1, k])**2 + eps**2) - eps) for k in range(1, N)])
            g = ca.vertcat(g, g_q, g_l1, g_sun)
            lbg = np.concatenate([lbg, np.zeros(g_q.shape[0]), np.zeros(g_l1.shape[0]), np.zeros(N - 1)])
            ubg = np.concatenate([ubg, np.zeros(g_q.shape[0]), np.full(g_l1.shape[0], np.inf), np.full(N - 1, np.inf)])
        # ---- end gates ----
        # elastic OCP (step 3, 3 Dec): the design limit of each actuator may grow by Delta_i >= 0 (share of that limit)
        #   upper, all 5:            u_i <= ub_i (1 + Delta_i)   ->  u_i - ub_i (1 + Delta_i) <= 0
        #   lower, RCS only (lb < 0): u_i >= lb_i (1 + Delta_i)  ->  u_i - lb_i (1 + Delta_i) >= 0   (the engine floor stays)
        #   one Delta per actuator: an RCS axis grows on both sides, the larger need decides
        #   ub, lb are parameters of the solve: a cap grows with the design (value (1 + Delta)), LOE acts on top through lam
        #   rows on nodes 1 ... N (node 0 is s0)
        #   cost (3 Dec): sum(Delta) + eps * normal cost -> the smallest upgrade; the normal cost only picks among equal upgrades.
        #   (w * sum(Delta) + normal cost made Delta depend on w: the OCP bought actuator size to lower tracking / sink cost)
        el = self.config['ocp'].get('elastic', {})
        self.elastic = bool(el.get('on', False))
        D = ca.SX.sym('D', n_controls)
        ub_el = ca.SX.sym('ub_el', n_controls)
        lb_el = ca.SX.sym('lb_el', n_controls)
        if self.elastic:
            i_lo = [j for j in range(n_controls) if self.vehicle.u_lb[j] < 0]     # RCS axes
            Us = S[self.vehicle.i_u, 1:]                                         # actuator states on nodes 1 ... N
            g_up = ca.vertcat(*[Us[:, k] - ub_el * (1 + D) for k in range(N)])
            g_lo = ca.vertcat(*[Us[i_lo, k] - lb_el[i_lo] * (1 + D[i_lo]) for k in range(N)])
            g = ca.vertcat(g, g_up, g_lo)
            lbg = np.concatenate([lbg, np.full(g_up.shape[0], -np.inf), np.zeros(g_lo.shape[0])])
            ubg = np.concatenate([ubg, np.zeros(g_up.shape[0]), np.full(g_lo.shape[0], np.inf)])
            cost = ca.sum1(D) + el['eps'] * cost
            self.d_max = el['d_max']

        # landing gear (14 Dec): the ground is touched by the 4 footpads, not by the CoG (vehicle.pad_z, td_z)
        #   nodes 1 ... N-1: every pad above the ground, pad_z >= pad_clear (4 rows per node; 2 cm since 14 Dec: with >= 0
        #   the OCP touched a pad down before T and rolled on it, which the replay rightly counts as the touchdown)
        #   node N: touchdown, lowest point of the pad circle on the ground, td_z = 0 (replaces z_N = 0; it already
        #   keeps all 4 pads >= 0, so no pad rows on node N: duplicate rows made IPOPT stall, 26 Nov)
        #   rows LAST in g (failures.py finds them there). Without gear: the old z >= 0, z_N = 0 below
        self.n_gear = 0
        if self.vehicle.gear:
            g_pad = ca.vertcat(*[self.vehicle.pad_z(S[:, k]) for k in range(1, N)])
            td_beta = ca.SX.sym('td_beta')               # 0 circle, 1 rounded square (parameter, last in p; 14 Dec)
            g_td = self.vehicle.td_blend(S[:, N], td_beta)
            g = ca.vertcat(g, g_pad, g_td)
            clear = self.config['vehicle']['gear'].get('pad_clear', 0.0)
            lbg = np.concatenate([lbg, np.full(g_pad.shape[0], clear), [0.0]])
            ubg = np.concatenate([ubg, np.full(g_pad.shape[0], np.inf), [0.0]])
            self.n_gear = g_pad.shape[0] + 1

        # constraints on decision variables (states and controls) -> lbx and ubx
        s_lb = np.full(n_states, -np.inf)
        s_ub = np.full(n_states, np.inf)
        s_lb[2] = 0.0                      # ground: z >= 0 (CoG; with gear implied by the pad rows, kept as a cheap bound)
        s_lb[self.vehicle.i_u] = self.vehicle.u_lb      # actuators stay inside U
        s_ub[self.vehicle.i_u] = self.vehicle.u_ub
        if self.vehicle.mass_model == 'table':
            s_lb[self.vehicle.i_m] = self.vehicle.m_dry   # can't burn more descent propellant than the tanks hold
        u_lb = -self.vehicle.u_dot_max     # rate limits on the input u_dot
        u_ub = self.vehicle.u_dot_max       
        lbx = np.concatenate([np.tile(s_lb, N+1), np.tile(u_lb, N), np.full(N, T_min), np.zeros(N - 1)])        # last: sink slack >= 0
        ubx = np.concatenate([np.tile(s_ub, N+1), np.tile(u_ub, N), np.full(N, T_max), np.full(N - 1, sink['slack_max'])])   # hard cap on the sink violation

        # touchdown bounds on the last node (stage 1d-0); state order [p, v, q, w, u]
        i_N = n_states * N                  # index where the last state starts in x
        if not self.vehicle.gear:
            lbx[i_N + 2] = 0.0              # z_N = 0: on the ground (with gear: touchdown row td_z = 0 above)
            ubx[i_N + 2] = 0.0
        lbx[i_N + 5] = -land['v_z_max']     # -v_z_max <= v_z <= 0: sinking slowly
        ubx[i_N + 5] = 0.0
        if not self.land_norm:              # per axis (runs before 14 Dec); with norm: rows in g_land
            lbx[i_N + 3:i_N + 5] = -land['v_h_max']    # |v_x|, |v_y| <= v_h_max
            ubx[i_N + 3:i_N + 5] = land['v_h_max']
            lbx[i_N + 10:i_N + 13] = -w_max     # |w_x|, |w_y|, |w_z| <= w_max
            ubx[i_N + 10:i_N + 13] = w_max


        # collecting all decision variables in one vector
        # the vector is called x, because this is the way casadi specifies the 
        # vector of decision variables; don't confuse it with the position x, which is a scalar
        x = ca.vertcat(ca.vec(S), ca.vec(U), T, Sl, Sq, Sg)    # gates: low-gate errors (free sign), L1 slacks (>= 0)
        lbx = np.concatenate([lbx, np.full(Sq.shape[0], -np.inf), np.zeros(Sg.shape[0])])
        ubx = np.concatenate([ubx, np.full(Sq.shape[0] + Sg.shape[0], np.inf)])
        if self.gates:
            ubx[n_states * np.arange(1, N) + 5] = 0.0             # no climbing on the nominal: v_z <= 0 on nodes 1 ... N-1
        if self.elastic:
            x = ca.vertcat(x, D)                                   # Delta last: the indices of everything else stay
            lbx = np.concatenate([lbx, np.zeros(n_controls)])
            ubx = np.concatenate([ubx, np.full(n_controls, self.d_max)])

        # vector of parameters
        # benefit of specifying them as parameters: solver does not need to be
        # instantiated every time that new parameters are specified
        p = ca.vertcat(s0, ca.vec(S_goal), lam, b_f, flow)
        if self.gates:
            p = ca.vertcat(p, c_lg, m_gp)                          # gates: low-gate node and glide-path mask
            if self.apollo:
                p = ca.vertcat(p, c_vd, m_vd, m_ap, m_sun)         # APOLLO: 150 ft node, vertical-descent / approach / sun masks
        if self.elastic:
            p = ca.vertcat(p, ub_el, lb_el)                        # the actuator box of this solve
        if self.vehicle.gear:
            p = ca.vertcat(p, td_beta)                             # touchdown row blend circle -> square (14 Dec)

        # setting up the nlp
        nlp = {'x': x,          # decision variables
                'f': cost,      # cost
                'g': g,         # constraints
                'p': p}         # parameters

        opts = {                # solver options
            'ipopt.print_level': print_level, # print_level=0 -> minimal; print_level=5 -> maximal
            'print_time': False,
            'ipopt.max_iter': self.config['ocp']['max_iter'],   # cap: unrecoverable runs stop here (reproducible, unlike a CPU-time cap)
            # 'error_on_fail': False,
        }

        # creating the solver
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        
        # second solver for warm starts from an earlier solution (states AND multipliers).
            # Without the multipliers IPOPT starts with a badly wrong Hessian and can need
            # 1000s of iterations, or not converge at all (found 25 Nov with the landing set)
        opts_warm = dict(opts)
        opts_warm.update({
            'ipopt.warm_start_init_point': 'yes',       # use the given multipliers
            'ipopt.warm_start_bound_push': 1e-6,        # don't push the start away from the bounds
            'ipopt.warm_start_mult_bound_push': 1e-6,
            'ipopt.mu_init': 1e-4,                      # small barrier: we start close to a solution
        })
        self.solver_warm = ca.nlpsol('solver_warm', 'ipopt', nlp, opts_warm)

        self.N = N
        self.n_x = x.shape[0]
        self.T_min = T_min
        self.T_max = T_max
        self.n_states = n_states
        self.n_controls = n_controls
        self.lbx = lbx
        self.ubx = ubx
        self.lbg = lbg
        self.ubg = ubg

    def gate_params(self, k_lg, k_vd=None):
        # gates: one-hot vector of the low-gate node + glide-path mask (nodes after the low gate)
        c_lg, m_gp = np.zeros(self.N + 1), np.zeros(self.N + 1)
        c_lg[k_lg] = 1.0
        if not self.apollo:
            m_gp[k_lg + 1:self.N] = 1.0
            return np.concatenate([c_lg, m_gp])
        # APOLLO: glide path up to the 150 ft node, vertical descent after it, approach line before the low gate
        if k_vd is None or not k_lg < k_vd < self.N:
            raise ValueError(f"APOLLO needs the 150 ft node between the low gate {k_lg} and N {self.N}, got {k_vd}")
        c_vd, m_vd, m_ap, m_sun = (np.zeros(self.N + 1) for _ in range(4))
        m_gp[k_lg + 1:k_vd] = 1.0
        c_vd[k_vd] = 1.0
        m_vd[k_vd + 1:self.N] = 1.0
        m_ap[1:k_lg] = 1.0
        m_sun[1:k_vd + 1] = 1.0
        return np.concatenate([c_lg, m_gp, c_vd, m_vd, m_ap, m_sun])

    def solve(self, s0, s_goal, fault=None, x_init=None, T_init=20, warm=None, margin=0.0, lg_node=None,
              td_beta=1.0, vd_node=None, T_fix=None): # solving the OCP; td_beta: touchdown row 0 circle ... 1 rounded square (gear only)
        # vd_node: APOLLO variant only, node where the vertical descent starts; T_fix: flight time fixed [s] (None = free)
        # faul: dict from src.faults.make_fault; None -> nominal
        # this function is vibe coded; don't worry too much about it, it's mostly ensuring that arrays have the right dimension
        # warm: solution of an earlier solve (e.g. the nominal case) -> warm start with its
        s0 = np.asarray(s0, dtype=float).ravel()
        s_goal = np.asarray(s_goal, dtype=float)    # s_goal can be defined for every time individually or identical for all time steps
        if s_goal.ndim == 1:                          
            s_goal = np.tile(s_goal, (self.N + 1, 1))
        assert s0.shape == (self.n_states,)
        assert s_goal.shape == (self.N + 1, self.n_states)
        # 7 Dec: start quaternion back to |q| = 1. A recovery starts from a nominal node, and RK4 lets |q| drift
        # (alpha 0.495 nominal at N 200: |q| - 1 = 6.9e-6). The OCP keeps that |q|, the replay renormalises
        # -> different dynamics, 0.1 m / 3.5 cm gap at touchdown (9 mild delta_1 faults failed the replay on it)
        s0 = s0.copy()
        s0[6:10] /= np.linalg.norm(s0[6:10])

        if fault is None:
            fault = make_fault(self.vehicle)            # nominal

                # rate limits of this fault (a slow actuator only changes these bounds)
        n_S = self.n_states * (self.N + 1)
        lbx = self.lbx.copy()
        ubx = self.ubx.copy()
        n_U = self.n_controls * self.N
        lbx[n_S:n_S + n_U] = np.tile(-fault['u_dot_max'], self.N)
        ubx[n_S:n_S + n_U] = np.tile(fault['u_dot_max'], self.N)

        # margin alpha (step 7): the solution may only use the share 1 - margin of each actuator's range
        # (throttle upper bound and both RCS bounds shrink towards 0; the throttle floor delta_min stays),
        # so a recovery keeps the rest. Used for the nominal; 0 = full box (recovery OCPs)
        u_lb = fault['u_lb'].copy()
        u_ub = fault['u_ub'] * (1 - margin)
        u_lb[u_lb < 0] *= (1 - margin)
        if np.any(u_ub < u_lb):
            raise ValueError(f"margin {margin} leaves no actuator range: u_ub {u_ub} < u_lb {u_lb}")

        # actuator bounds of this fault (a cap or a raised throttle floor) and margin on every node
        lbx[:n_S].reshape(self.N + 1, self.n_states)[:, self.vehicle.i_u] = u_lb
        ubx[:n_S].reshape(self.N + 1, self.n_states)[:, self.vehicle.i_u] = u_ub
        if self.elastic:
            el = self.config['ocp']['elastic']
            # nodes 1 ... N: the box opens to the largest design (the g rows hold the real limit); node 0 keeps the box
            x_lb, x_ub = u_lb.copy(), u_ub * (1 + self.d_max)
            x_lb[u_lb < 0] *= (1 + self.d_max)                    # RCS lower side opens too, the engine floor stays
            lbx[:n_S].reshape(self.N + 1, self.n_states)[1:, self.vehicle.i_u] = x_lb
            ubx[:n_S].reshape(self.N + 1, self.n_states)[1:, self.vehicle.i_u] = x_ub
            if fault['kind'] in ('out', 'stuck'):
                ubx[self.n_x - self.n_controls + fault['actuator']] = 0.0   # a bigger dead / stuck actuator buys nothing
            if el['T_fix'] is not None:
                # fixed T (option): with a free T the elastic OCP traded T against Delta -> Delta depended on eps
                lbx[n_S + n_U:n_S + n_U + self.N] = el['T_fix']
                ubx[n_S + n_U:n_S + n_U + self.N] = el['T_fix']
            if el['sink_hard']:
                # sink line held: with the soft line the elastic OCP sank up to the 5 m/s cap instead of buying
                # actuator size (an exploit, not a recovery) -> Delta = what is missing for a recovery within the abort line.
                # Except a window right after the fault: there the line can't be held whatever the size (the nominal rides
                # it, the throttle rate limit stays) -> soft (cap as usual) on the nodes inside sink_window seconds
                if el['T_fix'] is not None:
                    T_win = el['T_fix']                            # fixed T: the window is exact in seconds
                else:
                    x_T = warm['x'] if warm is not None else x_init
                    T_win = float(np.ravel(x_T)[n_S + n_U])        # free T: counted from the start guess, grows with the solved T
                n_win = int(np.ceil(el['sink_window'] / (T_win / self.N)))
                i_sl = n_S + n_U + self.N                          # slack of node k sits at i_sl + k - 1
                ubx[i_sl + n_win:i_sl + self.N - 1] = 0.0
                self.n_win = n_win                                 # nodes in the window (for checks)

        # the fault acts at once: actuators outside the new bounds jump onto them
        s0 = s0.copy()
        s0[self.vehicle.i_u] = np.clip(s0[self.vehicle.i_u], u_lb, u_ub)

        p = np.concatenate([s0, s_goal.ravel(), fault['lam'], fault['b_f'], fault['flow']])
        if self.gates:
            if fault['kind'] != 'none':                 # the gates shape the nominal only; a recovery must never be pulled onto them
                raise ValueError(f"Apollo gates are for the nominal only, got fault '{fault['name']}'")
            p = np.concatenate([p, self.gate_params(lg_node, vd_node)])
        if T_fix is not None:                           # APOLLO option (19 Dec): flight time fixed (user rule: if the node alone misses 208 s)
            lbx[n_S + n_U:n_S + n_U + self.N] = T_fix
            ubx[n_S + n_U:n_S + n_U + self.N] = T_fix
        if self.elastic:
            p = np.concatenate([p, u_ub, u_lb])
        if self.vehicle.gear:
            p = np.concatenate([p, [td_beta]])

        if warm is not None:
            # warm start: everything from the earlier solution, solved by the warm-start solver
            solver = self.solver_warm
            start = {'x0': warm['x'], 'lam_g0': warm['lam_g'], 'lam_x0': warm['lam_x']}
        else:
            solver = self.solver
            if x_init is None:
                # initial guess: the lander stays at s0 for the whole horizon, u_dot = 0
                x_init = np.concatenate([np.tile(s0, self.N + 1),
                                        np.zeros(self.n_controls * self.N),
                                        np.full(self.N, T_init)])
            if len(x_init) < self.n_x:
                x_init = np.concatenate([x_init, np.zeros(self.n_x - len(x_init))])   # guesses come without the slacks: start them at 0
            start = {'x0': x_init}

        t0 = time.perf_counter()
        sol = solver(p=p, lbx=lbx, ubx=ubx,             # solving the OCP with the provided start and parameters
                     lbg=self.lbg, ubg=self.ubg, **start)
        self.last_solver = solver                        # extract_sol reads the stats of this one
        self.last_fault = fault                          # extract_sol needs it for the RCS fuel of a faulted axis
        self.last_lbx, self.last_ubx, self.last_p = lbx, ubx, p   # bounds and parameters of this solve (run storage, 3 Dec)

        self.t_solve = time.perf_counter() - t0
        return sol

    def extract_sol(self, sol):         # extraing the state vector, control vector and stats from the solver
        x_opt = sol['x'].full().ravel()
        n_S = self.n_states * (self.N + 1)

        S_opt = x_opt[:n_S].reshape(self.N + 1, self.n_states)   # (N+1, N_states)
        n_U = self.n_controls * self.N
        U_opt = x_opt[n_S:n_S + n_U].reshape(self.N, self.n_controls)     # (N,   N_controls)
        T_opt = x_opt[n_S + n_U]
        i_sl = n_S + n_U + self.N
        slack = x_opt[i_sl:i_sl + self.N - 1]                # sink-rate slack per node 1 ... N-1 [m/s]
        self.dt = T_opt / self.N

        stats = self.last_solver.stats()
        info = {
            'success': stats['success'],
            'status': stats['return_status'],
            'iterations': stats.get('iter_count'),
            'solve_time': self.t_solve,
            'cost': float(sol['f']),
            'T': T_opt,
            'sink_slack_max': slack.max(),                   # largest violation of the sink-rate line [m/s]
            'sink_slack_int': slack.sum() * T_opt / self.N,  # its time integral [m]
            'sink_slack': slack,                             # the whole slack vector (run storage, 3 Dec)
        }
        if self.elastic:
            info['Delta'] = x_opt[-self.n_controls:]         # design growth per actuator (share of its limit)

        # fuel: main engines from the mass state; RCS not in the dynamics -> computed from the solution
        m = S_opt[:, self.vehicle.i_m]
        info['fuel'] = m[0] - m[-1]                          # main-engine propellant used [kg]
        info['m_N'] = m[-1]                                  # mass at touchdown [kg]
        rcs = np.abs(S_opt[:, self.vehicle.i_u][:, 2:])      # |m_x|, |m_y|, |m_z| on the nodes
        # faulted RCS axis (2 Dec): its state is only a command without effect (lam = 0), so it says nothing
        # about what the thrusters burn. Stuck: they keep firing at the stuck value; out: they burn nothing
        f = self.last_fault
        if f['actuator'] >= 2 and f['kind'] in ('stuck', 'out'):
            rcs[:, f['actuator'] - 2] = abs(f['value']) if f['kind'] == 'stuck' else 0.0
        info['rcs_fuel'] = self.vehicle.rcs_mdot_max * self.dt * (rcs.sum() - 0.5 * (rcs[0].sum() + rcs[-1].sum()))   # trapezoid rule [kg]

        # check only (no constraint): how far |q| is from 1 on the nodes
        q_err = np.abs(np.linalg.norm(S_opt[:, 6:10], axis=1) - 1)
        info['q_norm_max_err'] = q_err.max()                                        # largest offset
        info['q_norm_n_off'] = int(np.sum(q_err > self.config['ocp']['q_norm_tol']))  # nodes outside the tolerance

        return S_opt, U_opt, info