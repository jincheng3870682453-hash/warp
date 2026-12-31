# -*- coding: utf-8 -*-
"""Merge ws_part_*.json incrementally into results/first_principles/ws_results.json (dedup)."""
import glob
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / 'results/first_principles/ws_results.json'


def main():
    existing = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    keys = {(r['config_name'], r['beta'], r['world_seed'], r['seed'], r['T']) for r in existing}
    add = []
    for p in sorted(glob.glob('G:/JPEA/results/first_principles/ws_part_*.json')):
        with open(p, encoding='utf-8') as f:
            for r in json.load(f):
                if r['config_name'] == 'c4l8_mh_lr_cos':
                    continue  # wave-1 float lr inside graph was a no-op duplicate; fixed from wave 2
                k = (r['config_name'], r['beta'], r['world_seed'], r['seed'], r['T'])
                if k not in keys:
                    r.setdefault('obs_mode', 'uniform')
                    r.setdefault('pools', None)
                    r.setdefault('bs', 128)
                    keys.add(k)
                    add.append(r)
    existing.extend(add)
    tmp = OUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(OUT)
    print(f'merged total={len(existing)} added={len(add)}')


if __name__ == '__main__':
    main()
