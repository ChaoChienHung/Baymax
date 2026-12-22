#!/usr/bin/env python3
"""Run one feature on a JSON request: python3 cli.py <Feature> <request.json or ->"""
import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Importable as `app` whatever this folder is called, for example when installed as a skill.
app = sys.modules['app'] = types.ModuleType('app')
app.__path__ = [str(ROOT)]
from app.core.pipeline import PipelineError, Runner, feature, load  # noqa: E402


def main():
    features = sorted(p.parent.parent.name for p in ROOT.glob('*/pipeline/pipeline.json'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('feature', choices=features)
    parser.add_argument('request', help='JSON file, or - for stdin')
    args = parser.parse_args()
    try:
        request = json.load(sys.stdin) if args.request == '-' else load(args.request)
        dag, nodes, weights = feature(args.feature)
        result = Runner(nodes, weights).run(dag, request, {})
    except (PipelineError, json.JSONDecodeError) as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
