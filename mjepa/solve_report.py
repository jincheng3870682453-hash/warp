"""汇总 solve 的判据：全部跨度是否不输三帧线性，背景下是否不输照抄。python -m mjepa.solve_report 目录名"""
import json
import sys
from pathlib import Path

from mjepa.forks import ROOT

TASKS = ('velocity', 'acceleration', 'velocity_one', 'acceleration_one')
HORIZONS = ('1', '2', '4', '8')


def mean(values):
    return sum(values) / len(values)


def main(dest):
    data = json.loads((ROOT / dest / 'scores.json').read_text(encoding='utf-8'))
    combos = sorted({(r.get('head_kind', 'shared'), r['suppress']) for r in data['runs']})
    for head, on in combos:
        runs = [r for r in data['runs'] if r.get('head_kind', 'shared') == head and r['suppress'] == on]
        print(f'===== 头={head}  纹理抑制={on}   种子数 {len(runs)} =====')
        wins = total = 0
        for task in TASKS:
            line = []
            for h in HORIZONS:
                px = {k: mean([r['tests'][task][h][k]['px'] for r in runs]) for k in ('model', 'three_frame', 'copy', 'real')}
                line.append(f"h{h} model={px['model']:.3f} lin3={px['three_frame']:.3f} real={px['real']:.3f}")
                wins += px['model'] <= px['three_frame']
                total += 1
            print(f'  {task:16s} ' + ' | '.join(line))
        print(f'  判据1 模型不输三帧线性：{wins}/{total}')
        for env in runs[0]['transfer']:
            px = {k: mean([r['transfer'][env][k]['matched_px'] for r in runs]) for k in ('model', 'three_frame', 'copy', 'real')}
            flag = '模型≤照抄' if px['model'] <= px['copy'] else '模型输'
            print(f"  {env:16s} model={px['model']:.3f} lin3={px['three_frame']:.3f} "
                  f"copy={px['copy']:.3f} real={px['real']:.3f}  {flag}")


if __name__ == '__main__':
    main(sys.argv[1])
