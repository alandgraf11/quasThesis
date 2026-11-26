import numpy as np
import yaml
import casadi as ca
import matplotlib.pyplot as plt
from src.mass_props import MassProps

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


mp = MassProps(config)
m_tab = mp.m_tab
m_dry = config['vehicle']['m_dry']

print("\n=== stage 3a: mass properties from the table ===")

# --- check 1: the fits stay close to the table points -----------------------
lv_fit = mp.l_v(m_tab)
J_fit = np.column_stack(mp.J_diag(m_tab))
err_lv = np.abs(lv_fit - mp.lv_tab).max()
err_J = 100 * np.abs(J_fit / mp.J_tab - 1).max(axis=0)          # [%] per axis
print(f"      max fit error: l_v {1e3 * err_lv:.2f} mm, Ix {err_J[0]:.2f} %, Iy {err_J[1]:.2f} %, Iz {err_J[2]:.2f} %")
check("l_v fit within 2 mm of the table",       err_lv <= 2e-3, True, tol=0)
check("Ix, Iy fits within 0.2 % of the table",  np.all(err_J[:2] <= 0.2), True, tol=0)
check("Iz fit within 2 % of the table (sheet Ixx at 11190 kg is off the trend)", err_J[2] <= 2.0, True, tol=0)

# --- check 2: at the snapshot masses the fits give the stage-1 values --------
for name, snap in config['vehicle']['snapshots'].items():
    m = snap['mass']
    J = np.array(mp.J_diag(m))
    J_snap = np.array([snap['Ix'], snap['Iy'], snap['Iz']])
    print(f"      {name} ({m} kg): l_v {mp.l_v(m):.3f} m (snapshot {snap['l_v']}), "
          f"J {np.round(J).astype(int)} (snapshot {J_snap})")
    check(f"{name}: l_v = snapshot l_v (within 1 cm)",  mp.l_v(m), snap['l_v'], tol=0.01)
    check(f"{name}: J = snapshot J (within 2 %)",       np.all(np.abs(J / J_snap - 1) <= 0.02), True, tol=0)

# --- check 3: smooth and monotone over the whole descent, down to m_dry ------
m_grid = np.linspace(m_dry, m_tab[0], 500)
lv_g = mp.l_v(m_grid)
J_g = np.column_stack(mp.J_diag(m_grid))
check("l_v grows as the mass drops (CoG moves up)",   np.all(np.diff(lv_g) < 0), True, tol=0)
check("J shrinks as the mass drops (all axes)",      np.all(np.diff(J_g, axis=0) > 0), True, tol=0)
check("J > 0 down to m_dry",                         np.all(J_g > 0), True, tol=0)
where = f"extrapolated below {m_tab[-1]:.0f} kg" if m_dry < m_tab[-1] else "inside the table"
print(f"      at m_dry = {m_dry} kg ({where}): "
      f"l_v {mp.l_v(m_dry):.3f} m, J {np.round(mp.J_diag(m_dry)).astype(int)}")

# --- check 4: the same functions work with casadi symbols (for the OCP) ------
m_sym = ca.SX.sym('m')
f = ca.Function('f', [m_sym], [ca.vertcat(mp.l_v(m_sym), *mp.J_diag(m_sym))])
num = np.array([np.concatenate([[mp.l_v(m)], mp.J_diag(m)]) for m in m_tab])
cas = np.array([np.array(f(m)).ravel() for m in m_tab])
check("casadi version = numpy version", cas, num, tol=1e-9)

# ------- summary -------
print()
if n_failed == 0:
    print("all checks passed")
else:
    print(f"{n_failed} check(s) FAILED")

# ------- plot: table points and fits ------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(m_grid, lv_g, label='cubic fit')
ax[0].plot(m_tab, mp.lv_tab, 'o', label='table')
ax[0].set_ylabel('l_v [m]')
for i, name in enumerate(['Ix', 'Iy', 'Iz']):
    ax[1].plot(m_grid, J_g[:, i], label=f'{name} fit')
    ax[1].plot(m_tab, mp.J_tab[:, i], 'o', color=ax[1].lines[-1].get_color())
ax[1].set_ylabel('J [kg m^2]')
for a in ax:
    a.axvline(m_dry, color='k', lw=0.8, ls=':')     # m_dry: below the table the fits extrapolate
    a.set_xlabel('m [kg]')
    a.invert_xaxis()                                # mass drops during the descent
    a.grid()
    a.legend()
ax[0].set_title('engine lever below the CoG')
ax[1].set_title('inertia (quas axes)')
plt.tight_layout()
plt.show()