import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent))
from app.core.pipeline import PipelineError, Runner, feature, plan  # noqa: E402

ADD = 'def run(request, inputs, params, context):\n    context["calls"].append(params["n"])\n    return sum(inputs) + params["n"] + request["x"]\n'


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'nodes/Math/Add/basic').mkdir(parents=True)
        (self.root / 'nodes/Math/Add/basic/node.py').write_text(ADD)
        self.dag = {'nodes': {'a': {'use': 'Math/Add/basic', 'n': 1}, 'b': {'use': 'Math/Add/basic', 'n': 2},
                              'c': {'use': 'Math/Add/basic', 'n': 3, 'inputs': ['a', 'b']}}, 'output': 'c'}

    def run_dag(self, dag=None, output=None, cache=True, fingerprint='v1', x=0):
        context = {'calls': []}
        runner = Runner([self.root / 'nodes'], cache=self.root / 'cache' if cache else None)
        return runner.run(dag or self.dag, {'x': x}, context, output, fingerprint), context['calls']

    def test_runs_upstream_first_and_only_what_output_needs(self):
        self.assertEqual(self.run_dag(cache=False), (6, [1, 2, 3]))
        self.assertEqual(self.run_dag(output='b', cache=False), (2, [2]))

    def test_changing_one_node_reuses_the_others(self):
        self.run_dag()
        self.assertEqual(self.run_dag(), (6, []))
        self.dag['nodes']['b']['n'] = 5
        self.assertEqual(self.run_dag(), (9, [5, 3]))

    def test_cache_depends_on_request_data_and_code(self):
        self.run_dag()
        self.assertEqual(self.run_dag(x=1)[1], [1, 2, 3])
        self.assertEqual(self.run_dag(fingerprint='v2')[1], [1, 2, 3])
        (self.root / 'nodes/Math/Add/basic/node.py').write_text(ADD.replace('sum(inputs)', '10 * sum(inputs)'))
        self.assertEqual(self.run_dag(), (33, [1, 2, 3]))

    def test_node_imports_its_neighbours_and_receives_its_weights(self):
        folder = self.root / 'nodes/Math/Load/basic'
        folder.mkdir(parents=True)
        (folder / 'model.py').write_text('def read(path):\n    return int((path / "best.txt").read_text())\n')
        (folder / 'node.py').write_text('from .model import read\n\n\ndef run(request, inputs, params, context):\n    return read(params["weights"])\n')
        dag = {'nodes': {'a': {'use': 'Math/Load/basic', 'run': 'r1'}}, 'output': 'a'}
        runner = Runner([self.root / 'nodes'], [str(self.root / 'weights/{use}/{run}')])
        with self.assertRaisesRegex(PipelineError, 'No weights'):
            runner.run(dag, {}, {})
        (self.root / 'weights/Math/Load/basic/r1').mkdir(parents=True)
        (self.root / 'weights/Math/Load/basic/r1/best.txt').write_text('7')
        self.assertEqual(runner.run(dag, {}, {}), 7)

    def test_bad_dags_are_explained(self):
        for nodes, output, reason in (
                ({'a': {'use': 'x', 'inputs': ['b']}, 'b': {'use': 'x', 'inputs': ['a']}}, 'a', 'cycle'),
                ({'a': {'use': 'x', 'inputs': ['nope']}}, 'a', 'does not exist'), ({'a': {}}, 'a', 'no "use"'),
                ({'a': {'use': 'x'}}, 'z', 'not a node')):
            with self.assertRaisesRegex(PipelineError, reason):
                plan({'nodes': nodes, 'output': output})
        with self.assertRaisesRegex(PipelineError, 'not found'):
            self.run_dag({'nodes': {'a': {'use': 'nope/nope'}}, 'output': 'a'})


class AppTest(unittest.TestCase):
    def test_every_feature_uses_only_app_nodes(self):
        for path in APP.glob('*/pipeline/pipeline.json'):
            dag, nodes, weights = feature(path.parent.parent.name)
            for name in plan(dag):
                Runner(nodes, weights).find(dag['nodes'][name]['use'])

    def test_cli_explains_a_bad_feature(self):
        result = subprocess.run([sys.executable, str(APP / 'cli.py'), 'nope', '-'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)


if __name__ == '__main__':
    unittest.main()
