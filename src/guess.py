import numpy as np
from scipy.interpolate import CubicHermiteSpline


def apollo_gate_guess(vehicle, s0, gates, N):
    # initial guess for the high-gate OCP (27 Nov): x(t), z(t) as cubic Hermite splines from s0 through
    # the later Apollo 11 gates (low gate, touchdown); every node gets its own guess instead of s0 everywhere.
    # Only an interpolation for IPOPT's start point -> it does not have to be dynamically exact.
    # gates: config simulation: high_gate: gates (lists t, x, vx, z, vz; t from high gate)
    # returns x_init = [S (N+1 nodes), u_dot (N steps), T (N copies)] as OCP_tracking.solve expects it
    t_g = np.concatenate([[0.0], gates['t']])
    X = CubicHermiteSpline(t_g, np.concatenate([[s0[0]], gates['x']]), np.concatenate([[s0[3]], gates['vx']]))
    z_g = np.array(gates['z'], dtype=float)
    if vehicle.gear:
        z_g[-1] += vehicle.mp.h_pad(s0[vehicle.i_m])   # landing gear (14 Dec): touchdown with the pads on the ground, CoG this high
                                                       # (h at the start mass: the guess need not be exact; the CoG rises a little as fuel burns)
    Z = CubicHermiteSpline(t_g, np.concatenate([[s0[2]], z_g]), np.concatenate([[s0[5]], gates['vz']]))
    T = t_g[-1]                                    # guess for the flight time = time of the last gate
    t = np.linspace(0, T, N + 1)
    dt = t[1] - t[0]
    ax, az = X(t, 2), Z(t, 2)                      # acceleration the path needs

    # attitude: thrust axis (body z, both engines equal) along the needed acceleration + gravity,
    # pure pitch about y: body z = (sin th, 0, cos th)
    g = vehicle.g
    th = np.arctan2(ax, az + g)
    th_dot = np.gradient(th, t)
    th_ddot = np.gradient(th_dot, t)

    # throttle for the needed thrust; mass by integrating the fuel flow of that throttle (both engines)
    F_both = float(vehicle.B[2, 0] + vehicle.B[2, 1])     # total thrust at delta = 1 on both engines [N]
    m = np.empty(N + 1)
    m[0] = s0[vehicle.i_m]
    delta = np.empty(N + 1)
    for k in range(N + 1):
        delta[k] = np.clip(m[k] * np.hypot(ax[k], az[k] + g) / F_both, vehicle.u_lb[0], 1.0)
        if k < N:
            m[k + 1] = m[k] - 2 * vehicle.mdot_max * delta[k] * dt

    # pitch RCS for the pitch acceleration: J_y th_ddot = M_y = B[4, 3] * m_y
    J_y = np.array([vehicle.mp.J_diag(mk)[1] for mk in m])
    m_y = np.clip(J_y * th_ddot / float(vehicle.B[4, 3]), -1, 1)

    S = np.zeros((N + 1, vehicle.n_states))
    S[:, 0], S[:, 2] = X(t), Z(t)
    S[:, 3], S[:, 5] = X(t, 1), Z(t, 1)
    S[:, 6], S[:, 8] = np.cos(th / 2), np.sin(th / 2)      # quaternion of a pure pitch
    S[:, 11] = th_dot                                       # w_y (body y = world y for pure pitch)
    S[:, 13], S[:, 14] = delta, delta
    S[:, 16] = m_y
    S[:, vehicle.i_m] = m

    # u_dot from the actuator path, inside the rate limits
    U = np.clip(np.diff(S[:, vehicle.i_u], axis=0) / dt, -vehicle.u_dot_max, vehicle.u_dot_max)

    S[0] = s0                                               # first node = the real start state
    return np.concatenate([S.ravel(), U.ravel(), np.full(N, T)])



def resample_guess(S, U, T, N_new):
    # initial guess for the retry with a finer grid (1 Dec): a solved trajectory (N steps) resampled onto
    # N_new steps over the same flight time T. Used when the replay check fails at N and the OCP is solved
    # again with N_new steps; the coarse solution is already close, so IPOPT only has to refine it
    tau_s, tau_s_new = np.linspace(0, 1, S.shape[0]), np.linspace(0, 1, N_new + 1)
    tau_u, tau_u_new = np.linspace(0, 1, U.shape[0]), np.linspace(0, 1, N_new)
    S_new = np.column_stack([np.interp(tau_s_new, tau_s, S[:, j]) for j in range(S.shape[1])])
    S_new[:, 6:10] /= np.linalg.norm(S_new[:, 6:10], axis=1, keepdims=True)   # back to |q| = 1
    U_new = np.column_stack([np.interp(tau_u_new, tau_u, U[:, j]) for j in range(U.shape[1])])
    return np.concatenate([S_new.ravel(), U_new.ravel(), np.full(N_new, T)])