#!/usr/bin/env python3
"""Compare runs of any variant or pipeline; the first one is the baseline.

  python3 -m core.compare <set> <run folder> [run folder ...] [--split validation]
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

from core.data import load_cases
from core.scoring import correct, score


def paired_p(base, other):
    """Exact two-sided McNemar test on solved/unsolved pairs: (gained, lost, p)."""
    gained = sum(o and not b for b, o in zip(base, other))
    lost = sum(b and not o for b, o in zip(base, other))
    n = gained + lost
    return gained, lost, min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n) if n else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('set')
    parser.add_argument('runs', nargs='+', type=Path, metavar='run folder')
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    cases, version = load_cases(args.set, args.split)
    groups = list(dict.fromkeys(c['group'] for c in cases))
    base = context = None
    for run in args.runs:
        folder = run / args.split / args.set
        if not (folder / 'metrics.json').exists():
            sys.exit(f'{run} has no {args.split} result on {args.set}.')
        saved = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        context = saved.get('context') if base is None else context
        if saved['data'] != version or saved.get('context', context) != context:
            sys.exit(f'{run} used another version of {args.set}; run it again.')
        outputs = json.loads((folder / 'outputs.json').read_text(encoding='utf-8'))
        metrics = {k: v for k, v in score(cases, outputs).items() if isinstance(v, (int, float))}
        solved = [bool(correct(c, outputs[c['id']])) for c in cases]
        if base is None:
            print('| run | ' + ' | '.join(metrics) + ' | solved | ' + ' | '.join(groups) + ' | vs baseline |')
            print('| --- ' * (3 + len(metrics) + len(groups)) + '|')
        versus = 'baseline' if base is None else '+{} / -{}, p={:.3f}'.format(*paired_p(base, solved))
        base = solved if base is None else base
        by = [[h for h, c in zip(solved, cases) if c['group'] == g] for g in groups]
        print(f'| {run} | ' + ' | '.join(f'{v:.3f}' for v in metrics.values()) + f' | {sum(solved)}/{len(cases)} | '
              + ' | '.join(f'{sum(b)}/{len(b)}' for b in by) + f' | {versus} |')


if __name__ == '__main__':
    main()
