import numpy as np
import casadi as ca
from src.actuators import build_B
from src.mass_props import MassProps
from utils.quaternion import euler_to_q

G0 = 9.80665        # standard gravity, only for the specific impulse Isp [m/s^2]


class Vehicle():
    def __init__(self, config, g=1.62):
        # snapshot from config: start mass (stage 1: also the constant J and l_v)
        name = config['vehicle']['snapshot']
        snap = config['vehicle']['snapshots'][name]

        self.mass = snap['mass']          # kg, start mass (stays constant with mass_model 'snapshot')
        self.J = np.diag([snap['Ix'], snap['Iy'], snap['Iz']])   # inertia matrix at the snapshot, body frame, kg m^2
        self.l_v = snap['l_v']                # m, distance from CoG to engine plane at the snapshot
        self.g = g                        # m/s^2, gravity acceleration

        # mass model: 'snapshot' = stage 1 (m, J, l_v constant)
        #             'table'    = stage 3 (m burns down, J(m) and l_v(m) from the mass table)
        self.mass_model = config['vehicle']['mass_model']
        if self.mass_model not in ('snapshot', 'table'):
            raise ValueError(f"unknown mass_model '{self.mass_model}' (snapshot | table)")
        if self.mass_model == 'table':
            self.mass = snap.get('m_start', snap['mass'])   # start mass of the run (may lie above the snapshot's table mass)
        self.mp = MassProps(config)               # fits l_v(m), J(m) (used with 'table'), footpad depth h(m) (gear)
        self.gear = self.mp.gear                  # landing gear (14 Dec): ground contact on the 4 footpads, else on the CoG
        self.td_eps = config['vehicle']['gear']['td_eps'] if self.gear else 0.0
        self.td_p = config['vehicle']['gear'].get('td_p', 2) if self.gear else 2   # 2 = the circle (runs before the change, 14 Dec)
        if self.td_p % 2:
            raise ValueError(f"vehicle gear td_p must be even (got {self.td_p})")
        self.m_dry = config['vehicle']['m_dry']   # kg, no descent propellant left

        # B from stage 1a at the snapshot: tau = B @ u (with 'table' the model rebuilds B from l_v(m))
        self.B = build_B(config['propulsion'], self.l_v)  # 6 x 5 matrix, body frame
        self.n_u = self.B.shape[1]  # number of control inputs (5)
        self.n_states = 13 + self.n_u + 1   # p, v, q, w (13) + u (5) + m (1) = 19
        self.i_u = slice(13, 13 + self.n_u)  # where u sits in the state
        self.i_m = 13 + self.n_u             # where m sits in the state (last entry)

        # allowed actuator range U and rate limits (stage 1: boxes)
        prop = config['propulsion']
        d_min = prop['delta_min']
        rate = prop['rate_max']
        self.u_lb = np.array([d_min, d_min, -1, -1, -1])   # lower bounds of u
        self.u_ub = np.array([1, 1, 1, 1, 1])               # upper bounds of u
        self.u_dot_max = np.array([rate['engine'], rate['engine'], rate['rcs'], rate['rcs'], rate['rcs']])

        # fuel: one engine at full throttle burns T_max / (Isp g0) (Isp constant over the throttle range)
        self.mdot_max = prop['T_max'] / (prop['Isp'] * G0)   # kg/s per engine
        rcs = prop['rcs']
        self.rcs_mdot_max = rcs['n_per_axis'] * rcs['F'] / (rcs['Isp'] * G0)   # kg/s per RCS axis at |m_j| = 1 (only logged)

        self.ca_model(prop)

    def hover_throttle(self, m=None):
        # equal throttle for both engines to hover at mass m (default: the start mass; no RCS)
        if m is None:
            m = self.mass
        F_z_both = float(self.B[2,0] + self.B[2,1]) # total thrust in body z direction
        return m * self.g / F_z_both  # throttle to hover (0..1)
    
    def make_state(self, rigid, u=None, m=None):
        # builds the full 19-state vector from the 12 rigid-body values in config.yaml:
        # rigid = [x, y, z, vx, vy, vz, phi, theta, psi (deg), wx, wy, wz]
        # u = actuators; default: both engines at hover throttle, thrusters off
        # m = mass; default: start mass of the snapshot
        rigid = np.asarray(rigid, dtype=float)
        q = euler_to_q(np.deg2rad(rigid[6:9]))      # euler angles -> quaternion
        if m is None:
            m = self.mass
        if u is None:
            d_h = self.hover_throttle(m)     # hover at the state's own mass
            u = [d_h, d_h, 0, 0, 0]
        return np.concatenate([rigid[0:6], q, rigid[9:12], u, [m]])

    def ca_model(self, prop):
        # ------------ states --------------
        p = ca.SX.sym('p', 3) # pos of CoG in world frame 
        v = ca.SX.sym('v', 3) # vel of CoG in world frame
        q = ca.SX.sym('q', 4) # quaternion of body frame in world frame
        w = ca.SX.sym('w', 3) # angular vel of body frame
        m = ca.SX.sym('m')    # vehicle mass (stage 3)

        # ------------ controls --------------
        u = ca.SX.sym('u', self.n_u) # control inputs (2 engine throttles + 3 RCS moments)
        u_dot = ca.SX.sym('u_dot', self.n_u) # rate of change of the actuators

        # ----------- fault parameters (stage 1d) -----------
        lam = ca.SX.sym('lam', self.n_u)   # effectiveness of each actuator: 1 = healthy, 0 = out
        b_f = ca.SX.sym('b_f', 6)          # constant extra force/moment (stuck actuator)
        flow = ca.SX.sym('flow', 3)        # fuel flow of the engines [f_1, f_2, f_c]: m_dot = -mdot_max (f_1 delta_1 + f_2 delta_2 + f_c)
                                           # healthy [1, 1, 0]; engine out f_i = 0; stuck at delta* f_i = 0, f_c = delta*

        # ----------- mass properties -----------
        if self.mass_model == 'table':
            l_v = self.mp.l_v(m)
            B = build_B(prop, l_v)                     # engine lever follows the CoG
            # stuck actuator (2 Dec): b_f is built once at the snapshot lever arm self.l_v. Its force acts in the
            # engine plane, which moves against the CoG with l_v(m) -> moment correction (l_v - l_v,snap) (F_y, -F_x, 0)
            # (from M = r x F with r_z = -l_v). A stuck RCS axis has no force -> no correction
            b_m = b_f + (l_v - self.l_v) * ca.vertcat(0, 0, 0, b_f[1], -b_f[0], 0)
            J_diag = ca.vertcat(*self.mp.J_diag(m))
            m_dot = -self.mdot_max * (flow[0] * u[0] + flow[1] * u[1] + flow[2])
            # RCS propellant is not counted (separate tank, computed afterwards from the solution)
        else:
            B = ca.DM(self.B)                          # stage 1: everything at the snapshot
            J_diag = ca.DM(np.diag(self.J))
            m_dot = ca.SX(0)
            b_m = b_f                                  # snapshot: b_f is already at the right lever arm

        # ----------- forces and moments -----------
        tau = B @ (lam * u) + b_m       # tau = B Lambda_f u + b_f (b_f moved to the current CoG), in body frame
        F_body = tau[0:3]               # force in body frame
        M_body = tau[3:6]               # moment in body frame

        # rotation matrix body -> world frame
        qw, qx, qy, qz = q[0], q[1], q[2], q[3]
        R = ca.vertcat(
            ca.horzcat(1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw),
            ca.horzcat(2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw),
            ca.horzcat(2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2)
        )

        # ----------- ODEs -----------
        g_W = ca.vertcat(0, 0, -self.g)

        p_dot = v
        v_dot = g_W + R @ F_body / m

        wx, wy, wz = w[0], w[1], w[2]
        q_dot = 0.5 * ca.vertcat(
            -qx*wx - qy*wy - qz*wz,
            qw*wx + qy*wz - qz*wy,
            qw*wy + qz*wx - qx*wz,
            qw*wz + qx*wy - qy*wx
        )

        # J w_dot = M - w x (J w); J is diagonal -> divide per axis
        # J_dot w is neglected (standard rigid-body rocket model, see Vehicle Model.md stage 3)
        J = ca.diag(J_diag)
        w_dot = (M_body - ca.cross(w, J @ w)) / J_diag

        # ----------- collect -----------
        s = ca.vertcat(p, v, q, w, u, m)  # state vector (19)
        rhs = ca.vertcat(p_dot, v_dot, q_dot, w_dot, u_dot, m_dot) # u is integrated from u_dot, m from the fuel flow

        # dynamics and forces/moments WITH a fault (lam, b_f, flow are extra inputs)
        self.f_fault = ca.Function('f_fault', [s, u_dot, lam, b_f, flow], [rhs])
        self.tau_fault = ca.Function('tau_fault', [s, lam, b_f], [tau])

        # nominal versions (no fault: lam = 1, b_f = 0, flow = [1, 1, 0])
        ones = ca.DM.ones(self.n_u)
        zeros = ca.DM.zeros(6)
        flow_nom = ca.DM([1, 1, 0])
        self.f = ca.Function('f', [s, u_dot], [self.f_fault(s, u_dot, ones, zeros, flow_nom)])
        self.tau_func = ca.Function('tau', [s], [self.tau_fault(s, ones, zeros)])

        # ----------- ground contact (landing gear, 14 Dec) -----------
        # footpad i at body r_i = (+-r, 0, -h(m)) or (0, +-r, -h(m)) -> world height z + (R r_i)_z,
        # (R r_i)_z = +-r R[2,0] (or R[2,1]) - h R[2,2]. The pads stay fixed to the structure, the CoG moves with m.
        # pad_z: the 4 pad heights (exact, for the path rows and the replay)
        # td_z: smooth stand-in for the lowest pad (the touchdown row; the exact min of 4 pads has kinks where
        #       the lowest pad changes, IPOPT needs smooth rows). Exact: z_c - r max(|a|, |b|), a = R[2,0], b = R[2,1].
        #       Rounded square (14 Dec, replaced the circle sqrt(a^2 + b^2)): max(|a|, |b|) ~ (a^p + b^p + eps^p)^(1/p),
        #       p = td_p (even). Always >= the true max -> td_z is never above the lowest pad (no pad below the
        #       ground at touchdown); at most r ((2^(1/p) - 1) max + eps) below it: exact toward a leg,
        #       worst toward the gap between two legs: p 4 -> 5.7 cm at 5.7 deg tilt (circle: 12.4 cm); 2 cm level (eps).
        #       p 6 / 8 would be closer but stall IPOPT on the N 1000 nominal (14 Dec)
        # without gear: both are the CoG height z (old model)
        if self.gear:
            h, r = self.mp.h_pad(m), self.mp.r_pad
            z_c = p[2] - h * R[2, 2]                    # height of the pad plane's centre
            pads = ca.vertcat(z_c + r * R[2, 0], z_c - r * R[2, 0], z_c + r * R[2, 1], z_c - r * R[2, 1])
            # written as eps (|a/eps|^p + |b/eps|^p + 1)^(1/p): same value, but the inner sum is >= 1, so no powers of
            # ~1e-19 near level (eps^p directly made the N 1000 KKT system ill-conditioned: IPOPT stalled, 9 GB, 14 Dec)
            P, e = self.td_p, self.td_eps
            ring = z_c - r * e * (((R[2, 0] / e)**2)**(P // 2) + ((R[2, 1] / e)**2)**(P // 2) + 1)**(1.0 / P)
            circ = z_c - r * e * ((R[2, 0] / e)**2 + (R[2, 1] / e)**2 + 1)**0.5
        else:
            pads, ring, circ = p[2], p[2], p[2]
        self.pad_z = ca.Function('pad_z', [s], [pads])
        self.td_z = ca.Function('td_z', [s], [ring])
        # td_blend (14 Dec): (1 - beta) circle + beta rounded square. The OCP solves with beta 0 (the circle: smooth,
        # converges like no gear) and re-solves warm with beta 1 (the square). Cold, the square stalled IPOPT when an
        # iterate passed through near-level tilt (curvature 0 at level, peak within ~eps of tilt): alpha 0.2 687 it vs 92
        beta = ca.SX.sym('beta')
        self.td_blend = ca.Function('td_blend', [s, beta], [(1 - beta) * circ + beta * ring])

    def lowest_pad(self, X):
        # lowest ground-contact point (lowest pad, or the CoG without gear) of every row of X (n x 19) [m], numpy
        return np.array(self.pad_z.map(X.shape[0])(np.asarray(X).T)).min(axis=0)