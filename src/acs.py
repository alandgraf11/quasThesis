import itertools
import numpy as np
from scipy.spatial import ConvexHull, QhullError

def acs_corners(vehicle, fault, which=(0,1,2,3,4), m=None):
    # corners of the ACS at vehicle mass m: every corner of the box U, mapped through the model's own
    #   tau = B(m) (lam * u) + b_f(m)   (vehicle.tau_fault)
    #   2 Dec: with mass_model 'table' the engine lever arm l_v(m) and a stuck engine's moment follow the CoG,
    #   exactly as in the dynamics (was: snapshot B); with 'snapshot' B is constant and m changes nothing
    #   which: indices of the actuators that move between their bounds,
    #          all others are set to 0 (= they add nothing), e.g. which=(0, 1) -> engines only
    #   m: vehicle mass [kg]; default = start mass of the vehicle
    # returns u (K x 5) and tau (K x 6), K = 2^len(which)
    if m is None:
        m = vehicle.mass
    u_list = []
    for combo in itertools.product([0, 1], repeat=len(which)): # all lower/upper combinations
        u = np.zeros(vehicle.n_u)
        for k, i in enumerate(which):
            u[i] = fault['u_ub'][i] if combo[k] == 1 else fault['u_lb'][i]   # bounds of this fault
        u_list.append(u)
    u = np.array(u_list)
    tau = np.array([np.array(vehicle.tau_fault(vehicle.make_state(np.zeros(12), u=uk, m=m),
                                               fault['lam'], fault['b_f'])).ravel() for uk in u])   # one row per corner
    return u, tau

def hull_2d(points):
    # outline of 2D points for plotting: hull corners in counterclockwise order, closed
    points = np.asarray(points)
    try:
        corners = points[ConvexHull(points).vertices]       # vertices = indices of the corners, in order
    except QhullError:
        # flat set (all points on one line, e.g. one engine out): no area -> the points sorted along the line
        corners = np.unique(points.round(9), axis=0)
    return np.vstack([corners, corners[:1]])                # repeat first point to close the polygon