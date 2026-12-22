# SoC: upstream baseline

This is an initial procedure, not yet validated on SoC. Use an exact upstream commit and record it; this reference is an independent reconstruction, not the original paper/code. Do not run compute-heavy work on the login node. Check partition access, time limits, quota, dataset storage and current GPU availability before submitting.

## 1. Prepare environment and upstream

The baseline source is included at `experiments/Policy/INTACT/baseline` from [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa), commit `83d3af6bd679f65f5573591074dbd1e550533523`; see its retained MIT license. On SoC, clone [SADL](https://github.com/zju3dv/SADL) into `experiments/Policy/INTACT/baseline/third_party/SADL`, record its commit, and install LIBERO and the dependencies from `experiments/Policy/INTACT/baseline/requirements.txt` in a compatible Python environment. The dependency versions are not fully pinned; record versions in each run. Install into `.venv` at the Baymax root or set `PYTHON_BIN` to the environment's absolute Python path. SADL, data and environments are ignored by Git.

LIBERO provides [human teleoperation demonstrations](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets), including a Hugging Face download. Download and unpack the HDF5 demonstrations into the baseline directory as `data/libero/<suite>/*.hdf5`, with 10 task files per `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`. Verify the release format and task set before training; other data formats require conversion. The trainer loads demonstrations into system RAM and downloads pretrained SigLIP weights, so allow storage and memory. No dataset or weights are distributed in Baymax.

```bash
python scripts/check_libero.py experiments/Policy/INTACT/baseline/data/libero
```

This checks counts and required HDF5 fields for each task; it does not establish data quality or GPU compatibility. Install `h5py` first. A run uses the baseline directory as its working directory because its trainer looks for `./data/libero` and `./third_party/SADL`.

## 2. Short training run

Confirm GPU GRES syntax and resource limits with the SoC documentation and `sinfo`. The following is a starting example, not a claim that 128 GB host RAM or the chosen walltime has been measured as sufficient. A unique RUN_NAME is required; runs cannot be overwritten. Logs live at the repository root by default so Slurm can open them before execution.

```bash
RUN_NAME=smoke-001 STEPS=2 BATCH_SIZE=4 \
  sbatch --partition=gpu --gres=gpu:a100-80:1 --mem=128G --time=01:00:00 \
  --export=ALL scripts/run.sbatch
```

`PYTHON_BIN`, `MODES`, `STEPS`, `BATCH_SIZE`, and `SEED` may be overridden via environment. The script records the Baymax commit, upstream reference commit, command parameters and package versions under `experiments/Policy/INTACT/baseline/runs/<RUN_NAME>/`. The Baymax commit identifies changes to the copied baseline. It calls the upstream training script directly; see upstream help for exact behavior. Even a two-step smoke run loads the whole requested dataset.

## 3. Evaluation

The training output contains offline validation metrics. These are **not** task success rates. To measure control, install and configure LIBERO/MuJoCo, then use the upstream `src/eval_mujoco.py` against a completed checkpoint, following its CLI and recording environment, task initialization, seed and episode count. The evaluation integration and a reproducible closed-loop Baymax entry point are pending; no simulator result has been verified here.
