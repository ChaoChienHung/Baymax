"""Datasets: data/<set>/<split>.json holds a list of {"id", "group", "request", "expected"}."""
import hashlib
import json

from core import ROOT


def load_cases(name, split):
    """Return the cases and a fingerprint of the file."""
    raw = (ROOT / 'data' / name / f'{split}.json').read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_context(name):
    """Load data shared by all cases, such as a corpus. Return it with a fingerprint of its version."""
    return {}, ''
