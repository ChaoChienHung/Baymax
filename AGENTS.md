# Baymax working agreements

Read README.md and HANDOFF.md before non-trivial work. Keep TODO.md and HANDOFF.md current when scope or evidence changes. Record experiment settings and results in experiments/<Stage>/<Family>/Experiment-log.md; keep observations distinct from hypotheses. Preserve raw data, checkpoints, environments, credentials and third-party checkouts outside Git. Do not represent an upstream reconstruction as the original authors' implementation or an unrun workflow as validated. Before running Slurm, inspect live resources and local policy; submit or cancel jobs only when authorized. Do not overwrite existing runs or alter a recorded experimental variant without recording the change.

## Experiments and app

Layout and commands: [experiments/README.md](experiments/README.md) and [app/README.md](app/README.md).

- `app/` never imports from `experiments/`. Experiments use `app/core/`, and the `app` baseline uses only the app's own nodes, so what is measured is what ships.
- `app/<Feature>/pipeline/` holds exactly one pipeline. Candidates stay in `experiments/Pipeline/<Feature>/<candidate>/`.
- Everything about a variant stays in its folder. Variants never import from each other, and a variant with a logged result is frozen: copy it to change it.
- Change one node per comparison, and record the expectation before running.
- A method enters `app/` only with a clear gain on a test set that was not used for tuning. The owner decides; copy it, and leave the variant in place.
- Weights, private data, and caches never go into git. Ask before downloading models or datasets; state the source and size.

```sh
python3 -m unittest discover -s app/tests
python3 -m unittest discover -s experiments -t experiments
```
