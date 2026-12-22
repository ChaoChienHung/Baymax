"""One layout for every run, whether it is a trained variant or a whole pipeline.

  runs/<run>/
  ├── settings.json              what this run is: data, model, training, code version
  ├── events.log                 what happened, one JSON object per line
  ├── train/  checkpoints/       training only; not in git
  ├── validation/<set>/          metrics.json and outputs.json; may be rewritten
  └── test/<set>/                same files; written once
"""
import json
import subprocess
from datetime import datetime, timezone

from core import ROOT


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    temp.replace(path)


def git_revision():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class Run:
    def __init__(self, folder, settings):
        """Start a run, or reopen it when the settings are the same."""
        self.folder, path = folder, folder / 'settings.json'
        settings = json.loads(json.dumps(settings))
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))['settings']
            changed = sorted(k for k in saved.keys() | settings.keys() if saved.get(k) != settings.get(k))
            if changed:
                raise SystemExit(f'{folder.name} already exists with different {", ".join(changed)}; use another run name.')
        else:
            write_json(path, {'settings': settings, 'git_revision': git_revision(), 'created': self.now()})
        self.event('started')

    @staticmethod
    def now():
        return datetime.now(timezone.utc).isoformat(timespec='seconds')

    def event(self, name, **details):
        with open(self.folder / 'events.log', 'a', encoding='utf-8') as f:
            f.write(json.dumps({'time': self.now(), 'event': name, **details}, ensure_ascii=False) + '\n')

    def check_unused(self, split, name):
        if split == 'test' and (self.folder / 'test' / name).exists():
            raise SystemExit(f'{self.folder.name} was already tested on {name}; a run is tested once.')

    def save(self, split, name, metrics, outputs):
        self.check_unused(split, name)
        write_json(self.folder / split / name / 'outputs.json', outputs)
        write_json(self.folder / split / name / 'metrics.json', metrics)
        self.event(split, set=name, **metrics)
