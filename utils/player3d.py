"""3D player (14 Dec): one run npz -> one self-contained HTML page (three.js, opened in the browser).

Shows the OCP plan and, as an option, the post-check replay of the same run as a ghost lander
(plan / replay / both). A recovery run is joined to its nominal through the link stored since 14 Dec
(nominal_run, fault_node, t_fault): nominal until the fault, then the recovery.

    python -m utils.player3d <run.npz> [--no-replay] [--out <html>] [--no-open]      (from the quas folder)

The page loads three.js from the web (jsdelivr), so it needs an internet connection.
"""
import sys
import json
import argparse
import webbrowser
from pathlib import Path

import numpy as np
import yaml

QUAS = Path(__file__).resolve().parents[1]
if str(QUAS) not in sys.path:
    sys.path.insert(0, str(QUAS))

from src.vehicle import Vehicle                      # noqa: E402
from src.faults import make_fault, ACTUATOR_NAMES    # noqa: E402
from src.acs import acs_corners, hull_2d             # noqa: E402
from src.post_check import PostCheck                 # noqa: E402

TEMPLATE = Path(__file__).with_name('player3d.html')
REPLAY_HZ = 20          # replay samples per second in the page (the fine replay has N * substeps samples)
ACS_IJ = (2, 3)         # ACS slice: tau rows F_z (body) and M_x
N_MASS = 25             # ACS outlines on this many masses over the flight (the page takes the nearest)


def load_fault(veh, d):
    # fault of a stored run: make_fault for the fuel flow, then the stored box of the solve on top
    kind = str(d['fault_kind'])
    if kind == 'none':
        return make_fault(veh)
    val = float(d['fault_value'])
    f = make_fault(veh, kind=kind, actuator=int(d['fault_actuator']), value=None if np.isnan(val) else val)
    f.update(lam=np.array(d['fault_lam']), b_f=np.array(d['fault_b_f']),
             u_lb=np.array(d['fault_u_lb']), u_ub=np.array(d['fault_u_ub']))
    return f


def effective(u, fault):
    # what each actuator really delivers, as a share of its full range: lam * command; a stuck actuator gives
    # its stuck value whatever the command is
    eff = np.asarray(u, dtype=float) * fault['lam']
    if fault['kind'] == 'stuck':
        eff[:, fault['actuator']] = fault['value']
    return eff


def taus(veh, S, fault):
    # (F_z, M_x) the actuators produce at each state (its own u and m)
    return np.array([np.array(veh.tau_fault(s, fault['lam'], fault['b_f'])).ravel()[list(ACS_IJ)] for s in S])


def outlines(veh, box, masses):
    out = []
    for m in masses:
        _, tau = acs_corners(veh, box, which=(0, 1, 2), m=m)
        out.append(hull_2d(tau[:, ACS_IJ]).round(1).tolist())
    return out


H_DRAW = 3.21           # pad bottoms below the CoG in the page's LM drawing [m]; runs without gear are drawn like this


def track(t, S, eff, veh, tau=None):
    r = lambda a, n: np.round(np.asarray(a, dtype=float), n).tolist()
    hp = veh.mp.h_pad(S[:, 18]) if veh.gear else np.full(len(S), H_DRAW)   # pad depth below the CoG (gear: moves with m)
    tr = dict(t=r(t, 4), p=r(S[:, 0:3], 3), v=r(S[:, 3:6], 3), q=r(S[:, 6:10], 6), w=r(S[:, 10:13], 5),
              u=r(S[:, 13:18], 4), eff=r(eff, 4), m=r(S[:, 18], 1), hp=r(hp, 3))
    if tau is not None:
        tr['tau'] = r(tau, 1)
    return tr


def build_data(run_path, with_replay=True):
    run = Path(run_path)
    d = np.load(run, allow_pickle=False)
    cfg = yaml.safe_load(str(d['config']))
    veh = Vehicle(cfg)
    fault, healthy = load_fault(veh, d), make_fault(veh)
    S, T, N = np.array(d['S']), float(d['T']), int(d['N'])
    t_run = np.linspace(0, T, N + 1)
    is_fault = fault['kind'] != 'none'

    # ---- join a recovery to its nominal (link since 14 Dec; nominal_run relative to the run's folder)
    link = str(d['nominal_run']) if 'nominal_run' in d.files else ''
    nom_path = run.parent / (link + '.npz') if link else None
    note = ''
    t_f, ghost, T_nom = None, None, None
    if is_fault and nom_path is not None and nom_path.exists():
        nom = np.load(nom_path, allow_pickle=False)
        k_f, t_f = int(d['fault_node']), float(d['t_fault'])
        Sn, T_nom = np.array(nom['S']), float(nom['T'])
        tn = np.linspace(0, T_nom, len(Sn))
        t_plan = np.concatenate([tn[:k_f], t_f + t_run])
        S_plan = np.vstack([Sn[:k_f], S])
        n_pre = k_f
        ghost = Sn[k_f:, 0:3]
    else:
        if is_fault:
            t_f = 0.0
            note = 'no nominal link: recovery shown from its own start'
        t_plan, S_plan, n_pre = t_run, S, 0
    t0 = t_f if t_f is not None else 0.0        # the replay starts here (the run's own start)

    eff = np.vstack([effective(S_plan[:n_pre, 13:18], healthy), effective(S_plan[n_pre:, 13:18], fault)])
    tau = np.vstack([taus(veh, S_plan[:n_pre], healthy).reshape(-1, 2), taus(veh, S_plan[n_pre:], fault)])

    # ---- replay (post-check): same u_dot, fine RK4, engine cut-off at T and free fall; cut at the touchdown
    replay, verdict = None, None
    if with_replay:
        post = PostCheck(cfg, veh)
        target = veh.make_state(cfg['simulation']['target_state'])
        chk = post.check(S, np.array(d['U']), T, fault, target)
        tf_, fine = chk['t_fine'], chk['fine']
        low = veh.lowest_pad(fine)                  # lowest footpad above the ground (no gear: CoG z)
        below = np.where(low[1:] <= 0)[0]
        if len(below):
            k = below[0] + 1
            a = low[k - 1] / (low[k - 1] - low[k])
            fine = np.vstack([fine[:k], fine[k - 1] + a * (fine[k] - fine[k - 1])])
            tf_ = np.append(tf_[:k], tf_[k - 1] + a * (tf_[k] - tf_[k - 1]))
        ts = np.unique(np.append(np.arange(0, tf_[-1], 1.0 / REPLAY_HZ), tf_[-1]))
        R = np.column_stack([np.interp(ts, tf_, fine[:, j]) for j in range(fine.shape[1])])
        R[:, 6:10] /= np.linalg.norm(R[:, 6:10], axis=1, keepdims=True)
        eff_r = effective(R[:, 13:18], fault)
        eff_r[ts > T + 1e-9] = 0.0                   # cut-off: every actuator off, a stuck one too
        replay = track(t0 + ts, R, eff_r, veh)
        verdict = dict(pass_=bool(chk['replay_pass']), worst_key=chk['worst_key'], worst_ratio=float(chk['worst_ratio']),
                       touched=bool(chk['touched']), rising=bool(chk['rising']), w_path_max=float(chk['w_path_max_degps']),
                       err_pos=float(chk['err_pos_m']), err_att=float(chk['err_att_deg']), dt_td=float(chk['dt_touchdown_s']))

    # ---- ACS slice outlines over the mass range
    masses = np.linspace(S_plan[:, 18].max(), S_plan[:, 18].min(), N_MASS)
    acs = dict(m=masses.round(1).tolist(), healthy=outlines(veh, healthy, masses),
               faulty=outlines(veh, fault, masses) if is_fault else None)

    prop, land, ocp = cfg['propulsion'], cfg['ocp']['landing'], cfg['ocp']
    gates = ocp.get('gates', {})
    site = cfg['simulation']['target_state'][0:2]
    meta = dict(run_id=run.stem, folder=run.parent.parent.name if run.parent.name == 'runs' else run.parent.name,
                stage=str(d['stage']), N=N, status=str(d['status']), success=bool(d['success']),
                iterations=int(d['iterations']), T=T, alpha=float(d['alpha']) if 'alpha' in d.files else None,
                fault_name=fault['name'], fault_kind=fault['kind'], fault_act=int(fault['actuator']),
                fault_value=fault['value'], lam=np.asarray(fault['lam']).tolist(), actuators=ACTUATOR_NAMES,
                nominal_run=link, T_nom=T_nom, note=note)
    return dict(meta=meta, plan=track(t_plan, S_plan, eff, veh, tau), n_pre=n_pre, t_fault=t_f,
                ghost=None if ghost is None else np.round(ghost[::2], 1).tolist(),
                replay=replay, verdict=verdict, acs=acs,
                params=dict(site=site, r_land=land['r'], l_l=prop['l_l'], beta_deg=prop['beta_deg'], g=veh.g,
                            gear=bool(veh.gear), r_pad=veh.mp.r_pad if veh.gear else 4.2, h_draw=H_DRAW,
                            delta_min=prop['delta_min'],
                            sink=dict(T_ti=ocp['sink_rate']['T_ti'], v_td=ocp['sink_rate']['v_td'],
                                      cap=ocp['sink_rate']['slack_max']),
                            z_low_gate=gates.get('low_gate', {}).get('z', 152.4),
                            z_vd=gates.get('vertical_descent', {}).get('z', 45.72)))


def default_out(run_path):
    run = Path(run_path)
    pre = f"{run.parent.parent.name}_" if run.parent.name == 'runs' and run.parent.parent.name != 'results' else ''
    return QUAS / 'results' / 'players' / f"{pre}{run.stem}.html"


def write_player(run_path, out=None, with_replay=True, open_browser=True):
    # builds the page for one run; returns its path
    data = build_data(run_path, with_replay)
    out = Path(out) if out else default_out(run_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.read_text(encoding='utf-8')
    html = html.replace('/*TITLE*/', f"Lander 3D · {data['meta']['run_id']}")
    html = html.replace('/*DATA*/', 'const D = ' + json.dumps(data) + ';')
    out.write_text(html, encoding='utf-8')
    if open_browser:
        webbrowser.open(out.resolve().as_uri())
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='3D player for one run npz')
    ap.add_argument('run', help='run npz (results/runs/... or a batch runs/ folder)')
    ap.add_argument('--no-replay', action='store_true', help='plan only, no post-check replay')
    ap.add_argument('--out', help='html path (default results/players/<run>.html)')
    ap.add_argument('--no-open', action='store_true', help='do not open the browser')
    a = ap.parse_args()
    p = write_player(a.run, a.out, with_replay=not a.no_replay, open_browser=not a.no_open)
    print(p)
