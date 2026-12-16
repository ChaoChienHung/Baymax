"""Generate the 3-Panel Platonic INTACT (Zero-Template) Reproduction Benchmark Figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_three_panel_scorecard(
    offline_data: dict,
    mujoco_data: dict,
    bidir_data: dict,
    out_png: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.6,
    })

    fig = plt.figure(figsize=(16, 9.8), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.20)

    fig.suptitle(
        "Platonic INTACT Independent Reproduction: Zero-Template Centered Tangent Alignment in $T_z\\mathcal{M}_z$\n"
        "Official SADL + SIGReg + 4-Slot INTACT + Centered SigLIP CKA/Cosine on Δz across 40 LIBERO Tasks & 3D Bidirectional Suite",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )

    c_blue = "#2b7bba"    # Visual-Goal INTACT (Oracle Visual Goal)
    c_red = "#c84335"     # Static Endpoint / Frame Alignment
    c_green = "#1f9d73"   # Platonic INTACT (Zero-Template Centered Δz)
    c_orange = "#e6862a"  # Pure Linear Δz / Positive-Only Control

    # --- PANEL A: Unified 6-Metric Scorecard ---
    ax_a = fig.add_subplot(gs[0, :])
    metrics_a = [
        "LIBERO-40 3D\nClosed-Loop SR (%)",
        "3D Bidir Emergent\nReversal (4-Pair %)",
        "Zero-Shortcut Goal\nRetrieval R@1 (%)",
        "Held-Out Val\nTangent Cos (x100)",
        "Held-Out Val\nTangent CKA (x100)",
        "Unseen Adverb\nBatch Acc (160-tr %)",
    ]

    vis_sr = mujoco_data["visual_intact"]["overall_macro_sr"] * 100.0
    frm_sr = mujoco_data["frame_align"]["overall_macro_sr"] * 100.0
    plt_sr = mujoco_data["platonic_intact"]["overall_macro_sr"] * 100.0

    frm_rev = bidir_data["models"]["bidir_static_frame"]["macro_4_aligned_both_right_3d"] * 100.0
    plt_rev = bidir_data["models"]["bidir_centered_bilinear"]["macro_4_aligned_both_right_3d"] * 100.0

    frm_r1 = offline_data["frame_align"]["alignment"]["retrieval_r1_libero_goal"] * 100.0
    plt_r1 = offline_data["platonic_intact"]["alignment"]["retrieval_r1_libero_goal"] * 100.0

    vis_cos = max(0.0, offline_data["visual_intact"]["alignment"]["val_tangent_cos"] * 100.0)
    frm_cos = max(0.0, offline_data["frame_align"]["alignment"]["val_tangent_cos"] * 100.0)
    plt_cos = max(0.0, offline_data["platonic_intact"]["alignment"]["val_tangent_cos"] * 100.0)

    vis_cka = max(0.0, offline_data["visual_intact"]["alignment"]["val_tangent_cka"] * 100.0)
    frm_cka = max(0.0, offline_data["frame_align"]["alignment"]["val_tangent_cka"] * 100.0)
    plt_cka = max(0.0, offline_data["platonic_intact"]["alignment"]["val_tangent_cka"] * 100.0)

    frm_adv = offline_data["frame_align"]["unseen_adverb_scaling"]["unseen_adverb_scaling_accuracy"] * 100.0
    plt_adv = offline_data["platonic_intact"]["unseen_adverb_scaling"]["unseen_adverb_scaling_accuracy"] * 100.0

    vals_vis = [vis_sr, np.nan, np.nan, vis_cos, vis_cka, np.nan]
    vals_frm = [frm_sr, frm_rev, frm_r1, frm_cos, frm_cka, frm_adv]
    vals_plt = [plt_sr, plt_rev, plt_r1, plt_cos, plt_cka, plt_adv]

    x_a = np.arange(len(metrics_a))
    w = 0.25
    for offset, vals, col, lbl in [
        (-w, vals_vis, c_blue, "Visual-Goal INTACT + SADL (25-Step Image Oracle)"),
        (0.0, vals_frm, c_red, "Static Endpoint / Frame SigLIP Alignment"),
        (+w, vals_plt, c_green, "Platonic INTACT (Zero-Template Centered CKA + Δz)"),
    ]:
        arr = np.array(vals, dtype=float)
        mask = ~np.isnan(arr)
        ax_a.bar(x_a[mask] + offset, arr[mask], width=w, color=col, label=lbl, edgecolor="white", linewidth=0.8)
        for bx, by in zip(x_a[mask] + offset, arr[mask]):
            ax_a.text(bx, by + 1.4, f"{by:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(metrics_a)
    ax_a.set_ylim(0, 122)
    ax_a.set_ylabel("Score / Percentage")
    ax_a.set_title("A. Unified Embodied Control, Semantic Retrieval, Zero-Template Reversal & Adverb Scaling")
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.legend(loc="upper left", ncol=3, frameon=True)

    # --- PANEL B: 4-Suite Live 3D MuJoCo Closed-Loop Control ---
    ax_b = fig.add_subplot(gs[1, 0])
    suite_keys = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    suite_labels = ["LIBERO-Spatial\n(10 Tasks)", "LIBERO-Object\n(10 Tasks)", "LIBERO-Goal\n(Zero-Shortcut)", "LIBERO-10\n(Long-Horizon)", "Overall Macro\n(40 Tasks)"]

    b_vis = [mujoco_data["visual_intact"]["suites"][s]["sr"] * 100.0 for s in suite_keys] + [vis_sr]
    b_frm = [mujoco_data["frame_align"]["suites"][s]["sr"] * 100.0 for s in suite_keys] + [frm_sr]
    b_plt = [mujoco_data["platonic_intact"]["suites"][s]["sr"] * 100.0 for s in suite_keys] + [plt_sr]

    x_b = np.arange(len(suite_labels))
    for offset, vals, col, lbl in [
        (-w, b_vis, c_blue, f"Visual-Goal INTACT ({vis_sr:.1f}%)"),
        (0.0, b_frm, c_red, f"Static Frame Align ({frm_sr:.1f}%)"),
        (+w, b_plt, c_green, f"Centered Δz Align ({plt_sr:.1f}%)"),
    ]:
        ax_b.bar(x_b + offset, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.8)
        for bx, by in zip(x_b + offset, vals):
            ax_b.text(bx, by + 1.3, f"{by:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(suite_labels, fontsize=9.0)
    ax_b.set_ylim(0, 118)
    ax_b.set_ylabel("Closed-Loop 3D MuJoCo SR (%)")
    ax_b.set_title("B. Live 3D LIBERO Closed-Loop Control Across All 4 Suites (20-Shot)")
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper right", frameon=True)

    # --- PANEL C: Real 3D MuJoCo RGB Bidirectional Emergent Zero-Shot Reversal (ZERO Templates!) ---
    ax_c = fig.add_subplot(gs[1, 1])
    p_keys = [
        "compositional_open_close_box",
        "unseen_verb_push_pull",
        "cross_obj_pick_put",
        "unseen_verb_slide_lr",
        "orthogonal_boundary_raise_lower",
    ]
    p_labels = [
        "Open/Close\nWhite Box\n(Unseen Comp.)",
        "Push/Pull\nRed Block\n(Unseen Verb)",
        "Pick/Put\nRed Block\n(Cross-Obj)",
        "Slide L/R\nRed Block\n(Unseen Verb)",
        "Raise/Lower\nRed Block\n(Orth. Bound.)",
    ]
    c_po = [bidir_data["models"]["pos_only_centered_linear"]["pairs"][k]["closed_loop_both_right_3d"] * 100.0 for k in p_keys]
    c_st = [bidir_data["models"]["bidir_static_frame"]["pairs"][k]["closed_loop_both_right_3d"] * 100.0 for k in p_keys]
    c_bi = [bidir_data["models"]["bidir_centered_bilinear"]["pairs"][k]["closed_loop_both_right_3d"] * 100.0 for k in p_keys]

    x_c = np.arange(len(p_keys))
    for offset, vals, col, lbl in [
        (-w, c_po, c_orange, "One-Way Data Control (0.0%)"),
        (0.0, c_st, c_red, f"Bidir Static Frame ({frm_rev:.1f}%)"),
        (+w, c_bi, c_green, f"Bidir Centered Δz ({plt_rev:.1f}%)"),
    ]:
        ax_c.bar(x_c + offset, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.8)
        for bx, by in zip(x_c + offset, vals):
            ax_c.text(bx, by + 1.5, f"{by:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(p_labels, fontsize=8.3)
    ax_c.set_ylim(0, 124)
    ax_c.set_ylabel("3D Closed-Loop Both-Directions Correct (%)")
    ax_c.set_title("C. Live 3D MuJoCo Emergent Antonym Reversal (Zero Hand-Written Templates)")
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(loc="upper right", frameon=True)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--out-png", type=str, default="./assets/02_three_panel_benchmark.png")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    offline_data = json.loads((res_dir / "offline_eval.json").read_text())
    mujoco_data = json.loads((res_dir / "mujoco_closedloop.json").read_text())
    bidir_data = json.loads((res_dir / "bidirectional_zero_wlex_3d.json").read_text())

    plot_three_panel_scorecard(
        offline_data=offline_data,
        mujoco_data=mujoco_data,
        bidir_data=bidir_data,
        out_png=Path(args.out_png),
    )
    print(f"Generated {args.out_png}!", flush=True)


if __name__ == "__main__":
    main()
