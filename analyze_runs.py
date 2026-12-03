# step 2 (3 Dec): margins of every recovered run in results/runs -> results/margins.csv (rewritten each time).
# step 4a (3 Dec): cause of every not-recovered case -> results/failures.csv (rewritten each time).
# Reads only the stored npz files and the post-check log, solves nothing -> rerun it after changing a definition
import csv
from pathlib import Path
import yaml
import numpy as np
from src.margins import margins, MARGIN_FIELDS
from src.failures import failure_row, FAIL_FIELDS
from src.vehicle import Vehicle


if __name__ == '__main__':

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    pc = config['post_check']

    # post-check log row of each run (replay result, lowest glide angle), found by its run_id
    with open(pc['log'], newline='') as f:
        log = {r['run_id']: r for r in csv.DictReader(f) if r.get('run_id')}

    # not recovered: IPOPT failed (cause from the last iterate), or the replay failed on the last attempt (N = horizon_retry)
    rows, fails, n_failed, n_replay = [], [], 0, 0
    for path in sorted(Path(pc['runs_dir']).glob('*.npz')):
        d = np.load(path)
        log_row = log.get(path.stem, {})
        if not d['success']:
            n_failed += 1                          # IPOPT failed: violated rows of the last iterate, as time at full capability
            cfg = yaml.safe_load(str(d['config']))
            fails.append(failure_row(d, path.stem, Vehicle(config=cfg), cfg))
            continue
        if log_row.get('replay_pass') != 'True':
            n_replay += 1                          # IPOPT solved it, but the replay missed the landing limits -> no recovery
            if int(d['N']) == pc['horizon_retry']: # last attempt -> a failure; an N 200 run like this was solved again at N 1000
                fails.append(dict(run_id=path.stem, fail='replay', stage=str(d['stage']), fault=str(d['fault_name']),
                                  alpha=float(d['alpha']), t_frac=str(d['t_frac']), N=int(d['N']), status=str(d['status']),
                                  iterations=int(d['iterations']), T_s=float(d['T']), dt_s=float(d['T']) / int(d['N']),
                                  replay_worst_key=log_row.get('worst_key', ''), replay_worst_ratio=log_row.get('worst_ratio', '')))
            continue
        rows.append(margins(d, path.stem, log_row, pc['bound_tol'], pc['active_tol']))
    with open(pc['margins'], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=MARGIN_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in r.items()})
        print(f"{len(rows)} recovered runs -> {pc['margins']} (skipped: {n_failed} IPOPT failed, {n_replay} failed the replay)")
    with open(pc['failures'], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FAIL_FIELDS)
        w.writeheader()
        for r in fails:
            w.writerow({k: (f'{v:.4g}' if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    print(f"{len(fails)} not recovered -> {pc['failures']}")
    for r in fails:
        if r['fail'] == 'ipopt' and 'worst_group' in r:
            print(f"{r['run_id']}  {r['fault']}: {r['status']}, worst {r['worst_group']} {r['worst_row']} node {r['worst_node']}: "
                  f"{r['worst_s']:.3g} s of full capability (raw {r[r['worst_group'] + '_raw']:.4g})")
        elif r['fail'] == 'ipopt':
            print(f"{r['run_id']}  {r['fault']}: {r['status']}, no row violated (stopped for another reason)")
        else:
            print(f"{r['run_id']}  {r['fault']}: replay failed, worst {r['replay_worst_key']} at {r['replay_worst_ratio']} of the limit")

    # short overview on screen: peak use per actuator, share of nodes at a bound, sink line, active landing limits
    for r in rows:
        peak = '  '.join(f"{a} {r[f'{a}_peak']:.2f}" if f'{a}_peak' in r else f"{a}  -  " for a in ['d1', 'd2', 'mx', 'my', 'mz'])
        land = [k[5:] for k in ('land_r', 'land_tilt', 'land_vh', 'land_vz', 'land_w') if r[k]]
        print(f"{r['run_id']}  {r['fault']}\n    peak use: {peak}\n    sink line ridden {r['sink_active']:.0%}, "
              f"violated {r['sink_violated']:.0%}; active landing limits: {', '.join(land) if land else 'none'}")