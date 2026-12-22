# Handoff

- Goal: explore language-conditioned JEPA robot manipulation in LIBERO, starting with the independently reconstructed open_solved_jepa baseline.
- Status: upstream source copied at commit 83d3af6bd679f65f5573591074dbd1e550533523 with its MIT license. No data, training, simulator evaluation or results verified yet.
- SoC snapshot supplied by user: gpu partition included A100 80 GB, H100 and H200 nodes; availability changes and account permissions are unverified.
- Access: user can log into xlogin1; local assistant SSH to xlogin.comp.nus.edu.sg timed out.
- Next: push to GitHub, prepare SADL and datasets on SoC, validate environment, run a small job and then evaluate in simulator. See docs/soc-baseline.md.
- Layout (2026-12-22): the baseline moved from `models/INTACT/` to `experiments/Policy/INTACT/`, and `scripts/run.sbatch` now writes runs beside it. The script was only syntax-checked after the move. On SoC, move any downloaded `data/` and `third_party/` along with the baseline.
