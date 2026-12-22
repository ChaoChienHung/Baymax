# Policy

Turns camera images, robot state, and an instruction into actions.

- **Input**: one simulator episode, `{"suite", "task", "episode"}`.
- **Output**: `{"success": true}` or `{"success": false}`. The control loop runs inside the node.
- **Judged by**: success rate in LIBERO.

| Family | Description |
| --- | --- |
| [`INTACT/`](INTACT/README.md) | Aligning language and action in a JEPA; upstream reconstruction as baseline |
