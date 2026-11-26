import numpy as np
import yaml
import matplotlib.pyplot as plt
from src.vehicle import Vehicle, G0
from src.faults import make_fault
from utils.integrator import rk4_step_ca

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

n_failed = 0


def check(name, value, expected, tol):
    # compares value with expected (tolerance tol) and prints PASS or FAIL
    global n_failed
    ok = np.allclose(value, expected, atol=tol)
    if ok:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name}: got {value}, expected {expected}")
        n_failed += 1


def simulate(f, s0, u_dot, t_end, dt=0.01):
    # open loop: u_dot kept constant, RK4 steps of dt
    s = s0.copy()
    states = [s]
    for _ in range(int(round(t_end / dt))):
        s = rk4_step_ca(f, s, u_dot, dt)
        states.append(s)
    return np.arange(len(states)) * dt, np.array(states)


P, V, Q, W, U, M = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 18), 18
no_input = np.zeros(5)

# stage 3: mass burns down, J(m) and l_v(m) from the table; start at burn start (15455 kg)
config['vehicle']['mass_model'] = 'table'
config['vehicle']['snapshot'] = 'burn_start'
veh = Vehicle(config)
f_nom = lambda s, ud: np.array(veh.f(s, ud)).ravel()
mdot_max = config['propulsion']['T_max'] / (config['propulsion']['Isp'] * G0)
print(f"\n=== stage 3b: mass as a state (start {veh.mass} kg, one engine at full throttle burns {mdot_max:.3f} kg/s) ===")

# --- check 1: fuel flow ----------------------------------------------------
s_full = veh.make_state(np.zeros(12), u=[1, 1, 0, 0, 0])
check("both engines at full throttle: m_dot = -2 T_max / (Isp g0) = -14.76 kg/s",
      f_nom(s_full, no_input)[M], -2 * mdot_max, tol=1e-9)
s_hov = veh.make_state(np.zeros(12))                       # hover throttle at the start mass
check("hover: m_dot = -m g / (Isp g0 sin(beta)) ... = -2 delta_h mdot_max",
      f_nom(s_hov, no_input)[M], -2 * veh.hover_throttle() * mdot_max, tol=1e-9)
s_rcs = veh.make_state(np.zeros(12), u=[0.5, 0.5, 1, -1, 1])
check("RCS use burns no main-engine propellant",           f_nom(s_rcs, no_input)[M], -mdot_max, tol=1e-9)

# --- check 2: fuel flow with faults (delta_1 = delta_2 = 0.5) ----------------
s_half = veh.make_state(np.zeros(12), u=[0.5, 0.5, 0, 0, 0])
for kind, args, expected in [('out',   (0,),      -0.5 * mdot_max),           # only engine 2 burns
                             ('weak',  (0, 0.8),  -1.0 * mdot_max),           # burns like healthy (interim, MC_7)
                             ('stuck', (0, 0.3),  -(0.5 + 0.3) * mdot_max),   # engine 1 burns at 0.3, whatever the command
                             ('cap',   (0, 0.8),  -1.0 * mdot_max),
                             ('slow',  (0, 0.3),  -1.0 * mdot_max)]:
    fl = make_fault(veh, kind, *args)
    mdot = float(veh.f_fault(s_half, no_input, fl['lam'], fl['b_f'], fl['flow'])[M])
    check(f"{fl['name']}: m_dot = {expected:.3f} kg/s", mdot, expected, tol=1e-9)

# --- check 3: at the snapshot masses the table model = the stage-1 model ------
for name in config['vehicle']['snapshots']:
    cfg_s = dict(config, vehicle=dict(config['vehicle'], snapshot=name, mass_model='snapshot'))
    veh_s = Vehicle(cfg_s)
    s = veh_s.make_state(np.zeros(12), u=[0.6, 0.3, 0.5, -0.5, 0.5])     # uneven throttle + RCS on all axes
    tau_t = np.array(veh.tau_func(s)).ravel()                            # table model, evaluated at the snapshot mass
    tau_s = np.array(veh_s.tau_func(s)).ravel()
    wd_t = f_nom(s, no_input)[W]
    wd_s = np.array(veh_s.f(s, no_input)).ravel()[W]
    print(f"      {name}: M_x table {tau_t[3]:.1f} Nm vs snapshot {tau_s[3]:.1f} Nm; w_dot rel. diff {np.abs(wd_t / wd_s - 1).max():.2e}")
    check(f"{name}: forces/moments = stage 1 (within 1 %)", np.abs(tau_t - tau_s) <= 0.01 * np.abs(tau_s).max(), True, tol=0)
    check(f"{name}: w_dot = stage 1 (within 1 %, fit error of J)", np.all(np.abs(wd_t / wd_s - 1) <= 0.01), True, tol=0)

# --- check 4: constant throttle, vertical -> rocket equation ----------------
# start at hover throttle; the mass drops, so the same thrust lifts the lander more and more
d_h = veh.hover_throttle()
s0 = veh.make_state([0, 0, 1000, 0, 0, 0, 0, 0, 0, 0, 0, 0])
t, S = simulate(f_nom, s0, no_input, t_end=20.0)
k = 2 * d_h * mdot_max                                   # constant fuel flow [kg/s]
F = 2 * d_h * float(veh.B[2, 0])                         # constant vertical thrust [N]
m_ana = veh.mass - k * t
vz_ana = F / k * np.log(veh.mass / m_ana) - veh.g * t    # rocket equation with gravity
print(f"      hover throttle {100 * d_h:.1f} %: after 20 s m = {S[-1, M]:.1f} kg, v_z = {S[-1, 5]:.3f} m/s")
check("m(t) = m0 - m_dot t",                 S[:, M], m_ana, tol=1e-6)
check("v_z(t) = rocket equation",            S[:, 5], vz_ana, tol=1e-6)
check("upright, no rotation, no sideways drift", np.abs(S[:, [0, 1, 3, 4, 10, 11, 12]]).max(), 0, tol=1e-9)

# --- check 5: size of the neglected J_dot w term ----------------------------
# J_dot = dJ/dm * m_dot; compare J^-1 J_dot w with what the RCS can do (M_rcs / J)
m_c, dm = 11000.0, 1.0
dJdm = (np.array(veh.mp.J_diag(m_c + dm)) - np.array(veh.mp.J_diag(m_c - dm))) / (2 * dm)
J_c = np.array(veh.mp.J_diag(m_c))
w_c = np.full(3, 0.05)                                   # 0.05 rad/s (~3 deg/s) on every axis
term = np.abs(dJdm * (-2 * mdot_max) * w_c / J_c)        # full fuel flow
rcs = np.abs(np.array(veh.B)[3:6, 2:5].diagonal()) / J_c
print(f"      J_dot w / J at 11 t, full flow, w = 0.05 rad/s: {term.max():.1e} rad/s^2 vs RCS {rcs.min():.3f} rad/s^2 "
      f"(ratio {term.max() / rcs.min():.1e})")
check("neglected J_dot w < 0.1 % of the RCS authority", term.max() / rcs.min() < 1e-3, True, tol=0)

# ------- summary -------
print()
if n_failed == 0:
    print("all checks passed")
else:
    print(f"{n_failed} check(s) FAILED")

# ------- plot: constant hover throttle from burn start ------------------------
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
ax[0].plot(t, S[:, M], label='simulated')
ax[0].plot(t, m_ana, '--', label='m0 - m_dot t')
ax[0].set_ylabel('m [kg]')
ax[1].plot(t, S[:, 5], label='simulated')
ax[1].plot(t, vz_ana, '--', label='rocket equation')
ax[1].set_ylabel('v_z [m/s]')
ax[1].set_xlabel('t [s]')
ax[0].set_title('constant hover throttle (burn start): the lighter lander climbs')
for a in ax:
    a.grid()
    a.legend()
plt.tight_layout()
plt.show()