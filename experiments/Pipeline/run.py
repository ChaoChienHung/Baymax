#!/usr/bin/env python3
"""Run one pipeline on a dataset.

  python3 -m Pipeline.run <Feature> <candidate> <set> [--run main] [--output node] [--split validation]

The candidate name "app" is the pipeline the app uses now, run with only the app's nodes and models.
Others are Pipeline/<Feature>/<candidate>/pipeline.json.
"""
import argparse

from core import ROOT
from core.data import load_cases, load_context
from core.runs import Run
from core.scoring import keep, score
from app.core.pipeline import PipelineError, Runner, feature, plan


def open_candidate(name, candidate, cache=None):
    """Return the pipeline and its runner. "app" sees only the app; candidates see variants here first."""
    path = None if candidate == 'app' else ROOT / 'Pipeline' / name / candidate / 'pipeline.json'
    dag, nodes, weights = feature(name, path)
    if path:
        nodes, weights = [ROOT, *nodes], [str(ROOT / '{use}/runs/{run}/checkpoints'), *weights]
    return dag, Runner(nodes, weights, cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature')
    parser.add_argument('candidate')
    parser.add_argument('set')
    parser.add_argument('--run', help='run name; default: main, or the --output node')
    parser.add_argument('--output', metavar='node', help='stop at this node and judge its result')
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    folder = ROOT / 'Pipeline' / args.feature / args.candidate
    try:
        dag, runner = open_candidate(args.feature, args.candidate, ROOT / 'cache')
        cases, version = load_cases(args.set, args.split)
        context, fingerprint = load_context(args.set)
        nodes = plan(dag, args.output)
        code = {n: runner.digest(runner.find(dag['nodes'][n]['use']).glob('*.py')) for n in nodes}
        settings = {'pipeline': dag, 'output': args.output or dag['output'], 'code': {**code, 'app/core': runner.shared}}
        run = Run(folder / 'runs' / (args.run or args.output or 'main'), settings)
        run.check_unused(args.split, args.set)
        outputs = {c['id']: keep(runner.run(dag, c['request'], context, args.output, fingerprint)) for c in cases}
    except PipelineError as error:
        raise SystemExit(str(error))
    metrics = score(cases, outputs)
    run.save(args.split, args.set, {**metrics, 'data': version, 'context': fingerprint}, outputs)
    print(f'{run.folder.relative_to(ROOT)}: {metrics}')


if __name__ == '__main__':
    main()
