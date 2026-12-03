# step 2 (3 Dec): margins of every recovered run in results/runs -> results/margins.csv (rewritten each time).
# Reads only the stored npz files and the post-check log, solves nothing -> rerun it after changing a definition
import csv
from pathlib import Path
import yaml
import numpy as np
from src.margins import margins, MARGIN_FIELDS


if __name__ == '__main__':

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    pc = config['post_check']

    # post-check log row of each run (replay result, lowest glide angle), found by its run_id
    with open(pc['log'], newline='') as f:
        log = {r['run_id']: r for r in csv.DictReader(f) if r.get('run_id')}

    # only recovered runs count: IPOPT solved it AND the replay passed the landing limits
    rows, n_failed, n_replay = [], 0, 0
    for path in sorted(Path(pc['runs_dir']).glob('*.npz')):
        d = np.load(path)
        log_row = log.get(path.stem, {})
        if not d['success']:
            n_failed += 1                          # IPOPT failed: later step (violation / elastic OCP)
            continue
        if log_row.get('replay_pass') != 'True':
            n_replay += 1                          # IPOPT solved it, but the replay missed the landing limits -> no recovery
            continue                               # (an N 200 run like this was solved again at N 1000: that run counts)
        rows.append(margins(d, path.stem, log_row, pc['bound_tol'], pc['active_tol']))

    with open(pc['margins'], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=MARGIN_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in r.items()})
        print(f"{len(rows)} recovered runs -> {pc['margins']} (skipped: {n_failed} IPOPT failed, {n_replay} failed the replay)")

    # short overview on screen: peak use per actuator, share of nodes at a bound, sink line, active landing limits
    for r in rows:
        peak = '  '.join(f"{a} {r[f'{a}_peak']:.2f}" if f'{a}_peak' in r else f"{a}  -  " for a in ['d1', 'd2', 'mx', 'my', 'mz'])
        land = [k[5:] for k in ('land_r', 'land_tilt', 'land_vh', 'land_vz', 'land_w') if r[k]]
        print(f"{r['run_id']}  {r['fault']}\n    peak use: {peak}\n    sink line ridden {r['sink_active']:.0%}, "
              f"violated {r['sink_violated']:.0%}; active landing limits: {', '.join(land) if land else 'none'}")