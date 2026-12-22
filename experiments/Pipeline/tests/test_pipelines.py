import unittest

from core import ROOT
from Pipeline.run import open_candidate
from app.core.pipeline import plan


class PipelinesTest(unittest.TestCase):
    def test_every_candidate_uses_existing_variants(self):
        paths = list((ROOT / 'Pipeline').glob('*/*/pipeline.json'))
        for path in paths:
            dag, runner = open_candidate(path.parent.parent.name, path.parent.name)
            for name in plan(dag):
                runner.find(dag['nodes'][name]['use'])


if __name__ == '__main__':
    unittest.main()
