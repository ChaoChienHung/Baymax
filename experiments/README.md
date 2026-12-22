# Experiments

Compare methods on the same cases with the same scoring. Everything is organized by what is being studied: module → family → variant. `Pipeline/` follows the same pattern, with a feature as the family and a candidate pipeline as the variant. Capitalized folders are what you study; lowercase ones are shared tools.

Every level has a `README.md` and an `INSIGHT.md`; families and features also have an `Experiment-log.md`.

## Variants

`<Module>/<Family>/<variant>/` holds everything about one implementation: code, `tests/`, and `runs/`.

- The family folder holds only its three documents, so variants are compared in one place.
- Variants do not import from each other. Shared code goes in `core/` or `<Module>/core/`.
- Use a new run for new settings. Copy the variant to change its behavior: once a logged result depends on it, it is frozen.
- `node.py` makes a variant callable from a pipeline. Methods without training may consist of `node.py` alone.
- Packages a variant needs go in its own `requirements.txt`.
- Each folder that contains tests needs an `__init__.py`, or test discovery skips it without warning.

## Pipelines

`Pipeline/<Feature>/<candidate>/` connects variants from several modules, to see whether the final result improves. It holds no model code and trains nothing, only `pipeline.json`, a README, and `runs/`:

```json
{
  "nodes": {
    "policy": { "use": "Policy/<Family>/<variant>", "run": "<run>" }
  },
  "output": "policy"
}
```

- `use` is a variant, looked up here first and then in the app. `run` picks one of its trained runs. `inputs` are upstream nodes. Everything else is a setting.
- The candidate name `app` means the pipeline in use. It runs with only the app's nodes and models, so it measures what ships.
- Agree on one output format per module, so its variants are interchangeable.
- A node's result is reused while its code, settings, run name, upstream, request, data, and the shared code in `app/core/` stay the same. Never change the weights of an existing run; train a new one. Random nodes need a fixed `seed`.

## Runs

Variants and pipelines share one layout, so `core.compare` accepts both:

```text
runs/<run>/
├── settings.json            what this run is
├── events.log               what happened
├── train/  checkpoints/     training only; not in git
├── validation/<set>/        metrics.json, outputs.json
└── test/<set>/              same files, written once
```

Reopening a run with different settings is refused. For long training, extend `core/runs.py` with resumable checkpoints that also save the random state.

## Commands

Run these in `experiments/`.

```sh
python3 -m <Module>.<Family>.<variant>.train --run <run>
python3 -m Pipeline.run <Feature> <candidate> <set>
python3 -m Pipeline.run <Feature> <candidate> <set> --output <node>    # judge one node
python3 -m core.compare <set> <baseline run folder> <other run folder>
python3 -m unittest discover -s . -t .
```

## Datasets and scoring

`data/<set>/<split>.json` is a list of `{"id", "group", "request", "expected"}`. If a corpus or catalog is too large for every request, load it in `load_context()` in `core/data.py`.

- **train** and **validation** are for building and choosing. **test** is run once per final candidate; after you change something because of its results, treat it as validation.
- A case is one simulator episode, `{"suite", "task", "episode"}`, and is solved when the simulator reports success. The metric is the **success rate**; offline action error does not replace it. Change it in `core/scoring.py`; nothing else knows how results are judged.
- The comparison counts cases gained and lost against the baseline, with an exact McNemar test. With few cases, "not significant" does not mean "equally good". For trained models, repeat with several seeds before claiming a gain.
