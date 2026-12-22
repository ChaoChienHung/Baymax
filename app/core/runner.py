"""Load a DAG, run its nodes in order, and reuse saved results. Standard library only.

A DAG is one JSON file:
  {"nodes": {"name": {"use": "node folder", "inputs": ["upstream"], ...settings}}, "output": "name"}

A node is a folder with a node.py: <name>/ in the app, <Module>/<Family>/<variant>/ in experiments. It has:
  def run(request, inputs, params, context) -> a JSON-serializable result
It may import files beside it with `from .model import ...`. If its settings name a "run",
params["weights"] is the folder holding that run's weights.
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent


class PipelineError(Exception):
    pass


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise PipelineError(f'File not found: {path}')
    except json.JSONDecodeError as error:
        raise PipelineError(f'{path} is not valid JSON: {error}')


def plan(dag, output=None):
    """Return node names in running order, limited to what `output` needs."""
    nodes, output = dag.get('nodes') or {}, output or dag.get('output')
    if output not in nodes:
        raise PipelineError(f'Output "{output}" is not a node; choose from {", ".join(nodes)}')
    order, visiting = [], []

    def visit(name, parent=None):
        if name not in nodes:
            raise PipelineError(f'Node "{parent}" needs "{name}", which does not exist')
        if name in visiting:
            raise PipelineError(f'The DAG has a cycle: {" -> ".join([*visiting[visiting.index(name):], name])}')
        if name in order:
            return
        if not nodes[name].get('use'):
            raise PipelineError(f'Node "{name}" has no "use"')
        visiting.append(name)
        for upstream in nodes[name].get('inputs', []):
            visit(upstream, name)
        visiting.pop()
        order.append(name)

    visit(output)
    return order


def feature(name, path=None):
    """A feature's pipeline, and where its nodes and weights are. `path` replaces the pipeline with a candidate."""
    folder = APP / name
    return load(path or folder / 'pipeline.json'), [folder / 'nodes', HERE / 'nodes'], [str(APP / 'models/{run}')]


class Runner:
    """Look for nodes and weights in the given places, in order. The app passes only its own."""

    def __init__(self, folders, weights=(), cache=None):
        self.folders, self.weights, self.cache = [Path(f) for f in folders], weights, cache and Path(cache)
        self.modules = {}
        # Code shared by nodes affects their results; this file only schedules them.
        self.shared = self.digest(p for p in HERE.glob('*.py') if p != Path(__file__).resolve())

    @staticmethod
    def digest(paths):
        return hashlib.sha256(b''.join(p.name.encode() + p.read_bytes() for p in sorted(paths))).hexdigest()

    def find(self, use):
        path = next((f / use for f in self.folders if (f / use / 'node.py').is_file()), None)
        if path is None:
            raise PipelineError(f'Node "{use}" not found')
        return path

    def find_weights(self, use, run):
        path = next((Path(w.format(use=use, run=run)) for w in self.weights if Path(w.format(use=use, run=run)).is_dir()), None)
        if path is None:
            raise PipelineError(f'No weights for run "{run}" of "{use}"; train or download it first')
        return path

    def module(self, use):
        # Imported only when it must run, so cached results do not need the node's packages.
        if use not in self.modules:
            folder = self.find(use)
            # Loaded as a package, so a node can import the files beside it.
            name = 'node_' + re.sub(r'\W', '_', use) + '_' + hashlib.sha256(str(folder).encode()).hexdigest()[:8]
            spec = importlib.util.spec_from_file_location(name, folder / 'node.py', submodule_search_locations=[str(folder)])
            module = sys.modules[name] = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except ModuleNotFoundError as error:
                raise PipelineError(f'Node "{use}" needs the package {error.name}')
            self.modules[use] = module
        return self.modules[use]

    def run(self, dag, request, context, output=None, fingerprint=''):
        """`fingerprint` identifies the data in `context`; change it whenever that data changes."""
        results, keys = {}, {}
        for name in plan(dag, output):
            config = dag['nodes'][name]
            source = self.digest(self.find(config['use']).glob('*.py'))
            params = {k: v for k, v in config.items() if k not in ('use', 'inputs')}
            upstream = config.get('inputs', [])
            keys[name] = hashlib.sha256(json.dumps(
                [self.shared, source, params, [keys[u] for u in upstream], request, fingerprint],
                sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            saved = self.cache and self.cache / keys[name][:2] / f'{keys[name]}.json'
            if saved and saved.exists():
                results[name] = json.loads(saved.read_text(encoding='utf-8'))
                continue
            if 'run' in config:
                params['weights'] = self.find_weights(config['use'], config['run'])
            results[name] = self.module(config['use']).run(request, [results[u] for u in upstream], params, context)
            if saved:
                saved.parent.mkdir(parents=True, exist_ok=True)
                temp = saved.with_suffix('.tmp')
                temp.write_text(json.dumps(results[name], ensure_ascii=False), encoding='utf-8')
                temp.replace(saved)
        return results[name]
