#!/usr/bin/env python3
"""Render a clean, minimal academic-paper style architecture & alignment diagram."""

import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle


def rbox(ax, x, y, w, h, fc="#ffffff", ec="#cbd5e1", lw=1.6, r=0.8, ls="-", alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.9, style="-|>", mut=14, rad=0.0, ls="-", zorder=5):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=mut,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(a)
    return a


def load_robot_crops(assets_dir):
    sb_path = os.path.join(assets_dir, "09_demo1_storyboard.png")
    img = Image.open(sb_path).convert("RGB")
    W, H = img.size
    cw, ch = W // 3, H // 4
    f0 = img.crop((8, int(ch * 0.19), cw - 8, ch - 8)).resize((220, 175), Image.LANCZOS)
    f1 = img.crop((8, ch + int(ch * 0.19), cw - 8, 2 * ch - 8)).resize((220, 175), Image.LANCZOS)
    return np.asarray(f0), np.asarray(f1)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assets_dir = os.path.join(root, "assets")
    out_png = os.path.join(assets_dir, "00_architecture_alignment.png")

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig, ax = plt.subplots(figsize=(15.2, 6.5), dpi=220)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 43)
    ax.axis("off")

    # =========================================================================
    # PANEL (a): GEOMETRIC INTUITION (Left 28%)
    # =========================================================================
    rbox(ax, 1.0, 1.2, 27.2, 40.6, fc="#f8fafc", ec="#e2e8f0", lw=1.5, r=1.1, zorder=1)
    ax.text(14.6, 39.9, "(a) Alignment Geometry", ha="center", va="center",
            color="#0f172a", fontsize=11.5, fontweight="bold", zorder=6)

    # --- Top mini box: Static Alignment Collapse ---
    rbox(ax, 2.3, 26.6, 24.6, 11.4, fc="#fff1f2", ec="#fda4af", lw=1.4, r=0.8, zorder=2)
    ax.text(3.5, 36.2, r"✗ Static Align  ($z_t \leftrightarrow \mathrm{text}$)", ha="left", va="center",
            color="#be123c", fontsize=9.2, fontweight="bold", zorder=6)

    blob = Circle((19.8, 31.2), 2.3, facecolor="#fecdd3", edgecolor="#f43f5e", lw=1.3, linestyle="--", zorder=3)
    ax.add_patch(blob)
    for dx, dy in [(-0.45, 0.35), (0.55, -0.25), (0.1, 0.65), (-0.3, -0.55), (0.35, 0.2)]:
        ax.plot(19.8 + dx, 31.2 + dy, "o", color="#e11d48", markersize=4.5, zorder=5)

    rbox(ax, 3.3, 32.0, 10.6, 2.2, fc="#ffffff", ec="#fda4af", lw=1.0, r=0.45, zorder=3)
    ax.text(8.6, 33.1, '"open drawer"', ha="center", va="center", color="#334155", fontsize=7.9, zorder=6)
    rbox(ax, 3.3, 28.9, 10.6, 2.2, fc="#ffffff", ec="#fda4af", lw=1.0, r=0.45, zorder=3)
    ax.text(8.6, 30.0, '"close drawer"', ha="center", va="center", color="#334155", fontsize=7.9, zorder=6)

    arrow(ax, 14.1, 33.0, 17.5, 31.6, color="#e11d48", lw=1.5, mut=11)
    arrow(ax, 14.1, 30.0, 17.5, 30.9, color="#e11d48", lw=1.5, mut=11)
    ax.text(14.6, 27.6, "95% noun overlap → Collapse & 0% flip", ha="center", va="center",
            color="#9f1239", fontsize=7.7, fontweight="bold", zorder=6)

    # --- Bottom box: Tangent Space Alignment ---
    rbox(ax, 2.3, 2.4, 24.6, 22.8, fc="#f0fdf4", ec="#86efac", lw=1.5, r=0.8, zorder=2)
    ax.text(3.5, 23.4, r"✓ Tangent Align  ($\Delta z_t \leftrightarrow \hat{m}_t$)", ha="left", va="center",
            color="#15803d", fontsize=9.2, fontweight="bold", zorder=6)

    # Tangent plane parallelogram centered at peak of manifold arc (zx=14.5, zy=13.5)
    plane = Polygon(
        [[6.2, 10.5], [19.0, 11.7], [23.8, 17.7], [11.0, 16.5]],
        closed=True, facecolor="#dcfce7", edgecolor="#22c55e", lw=1.2, alpha=0.88, zorder=3
    )
    ax.add_patch(plane)
    ax.text(11.3, 17.6, r"Tangent Space $T_{z_t}\mathcal{M}_z$", ha="left", va="center",
            color="#15803d", fontsize=8.4, fontweight="bold", zorder=6)

    # Curved manifold arc M_z touching z_t=(14.5, 13.5) at its peak!
    xs = np.linspace(4.0, 25.0, 120)
    ys = 13.5 - 0.052 * (xs - 14.5) ** 2
    ax.plot(xs, ys, color="#2563eb", lw=2.5, zorder=5)
    ax.text(24.6, 6.7, r"Manifold $\mathcal{M}_z$", ha="right", va="center",
            color="#1d4ed8", fontsize=8.3, fontweight="bold", zorder=6)

    # Base point z_t on both M_z and T_{z_t}M_z
    zx, zy = 14.5, 13.5
    ax.plot(zx, zy, "o", color="#0f172a", markersize=6.5, zorder=8)
    ax.text(zx + 0.3, zy - 1.45, r"$z_t$", ha="center", va="center",
            color="#0f172a", fontsize=9.2, fontweight="bold", zorder=8)

    # Vector +Delta z_t / +m_hat_t along tangent plane
    arrow(ax, zx, zy, 21.5, 16.1, color="#0284c7", lw=2.5, mut=14, zorder=8)
    ax.text(20.6, 19.3, r"$\Delta z_t \approx +\hat{m}_t$", ha="center", va="center",
            color="#0369a1", fontsize=8.8, fontweight="bold", zorder=8)

    # Opposite vector -m_hat_t (verb flip)
    arrow(ax, zx, zy, 8.2, 11.2, color="#ea580c", lw=2.2, ls="--", mut=13, zorder=8)
    ax.text(8.1, 9.6, r"$-\hat{m}_t$ (flip)", ha="center", va="center",
            color="#c2410c", fontsize=8.3, fontweight="bold", zorder=8)

    ax.text(14.6, 3.6, "Angle = Task  ·  Length = Speed  ·  ± = Flip",
            ha="center", va="center", color="#166534", fontsize=7.9, fontweight="bold", zorder=6)

    # =========================================================================
    # PANEL (b): CLEAN PAPER ARCHITECTURE PIPELINE (Right 70%)
    # =========================================================================
    rbox(ax, 29.6, 1.2, 69.4, 40.6, fc="#ffffff", ec="#e2e8f0", lw=1.5, r=1.1, zorder=1)
    ax.text(64.3, 39.9, "(b) Platonic INTACT Pipeline  (Zero-Template Centered CKA + Δz)",
            ha="center", va="center", color="#0f172a", fontsize=11.3, fontweight="bold", zorder=6)

    # ---------------- TOP STREAM: PHYSICAL VISUAL STREAM ----------------
    rbox(ax, 31.0, 22.4, 47.8, 13.4, fc="#eff6ff", ec="#93c5fd", lw=1.4, r=0.9, zorder=2)
    ax.text(32.4, 34.3, "Physical Stream  (Text-Free)", ha="left", va="center",
            color="#1d4ed8", fontsize=8.8, fontweight="bold", zorder=6)

    # Real robot frame thumbnails drawn directly in ax data coordinates!
    f0, f1 = load_robot_crops(assets_dir)
    ax.imshow(f0, extent=[32.2, 39.0, 27.7, 32.9], aspect="auto", zorder=4)
    ax.add_patch(Rectangle((32.2, 27.7), 6.8, 5.2, fill=False, edgecolor="#2563eb", lw=1.5, zorder=5))

    ax.imshow(f1, extent=[34.1, 40.9, 24.8, 30.0], aspect="auto", zorder=6)
    ax.add_patch(Rectangle((34.1, 24.8), 6.8, 5.2, fill=False, edgecolor="#0284c7", lw=1.5, zorder=7))

    ax.text(36.6, 23.45, r"$o_t,\; o_{t+\tau}$", ha="center", va="center",
            color="#1e3a8a", fontsize=8.9, fontweight="bold", zorder=8)

    # Encoder trapezoid
    enc_poly = Polygon(
        [[43.6, 32.8], [55.0, 31.3], [55.0, 25.5], [43.6, 24.0]],
        closed=True, facecolor="#dbeafe", edgecolor="#2563eb", lw=1.7, zorder=4
    )
    ax.add_patch(enc_poly)
    ax.text(49.3, 29.3, "Visual Encoder", ha="center", va="center",
            color="#1e3a8a", fontsize=9.1, fontweight="bold", zorder=6)
    ax.text(49.3, 27.3, "ResNet + SADL", ha="center", va="center",
            color="#2563eb", fontsize=8.0, fontweight="bold", zorder=6)

    arrow(ax, 41.2, 28.4, 43.4, 28.4, color="#2563eb", lw=2.0)

    # Subtraction node (-) -> Delta z_t
    sub_c = Circle((59.4, 28.4), 1.4, facecolor="#ffffff", edgecolor="#2563eb", lw=1.7, zorder=5)
    ax.add_patch(sub_c)
    ax.text(59.4, 28.4, "−", ha="center", va="center", color="#1d4ed8", fontsize=14, fontweight="bold", zorder=6)
    arrow(ax, 55.1, 28.4, 57.8, 28.4, color="#2563eb", lw=1.9)

    # Delta z_t pill
    rbox(ax, 62.8, 25.0, 14.6, 6.8, fc="#dbeafe", ec="#0284c7", lw=2.0, r=0.8, zorder=4)
    ax.text(70.1, 29.4, r"$\Delta z_t = z_{t+\tau} - z_t$", ha="center", va="center",
            color="#0c4a6e", fontsize=10.5, fontweight="bold", zorder=6)
    ax.text(70.1, 26.8, "Physical Displacement", ha="center", va="center",
            color="#0369a1", fontsize=8.0, zorder=6)
    arrow(ax, 61.0, 28.4, 62.6, 28.4, color="#0284c7", lw=2.0)

    # ---------------- BOTTOM STREAM: LANGUAGE STREAM ----------------
    rbox(ax, 31.0, 2.4, 47.8, 16.8, fc="#faf5ff", ec="#c4b5fd", lw=1.4, r=0.9, zorder=2)
    ax.text(32.4, 17.8, "Language Stream  (Zero-Template Corpus Centering)", ha="left", va="center",
            color="#6d28d9", fontsize=8.7, fontweight="bold", zorder=6)

    # Prompt + Frozen SigLIP
    rbox(ax, 32.3, 5.4, 12.6, 10.6, fc="#ffffff", ec="#a78bfa", lw=1.5, r=0.75, zorder=4)
    ax.text(38.6, 13.8, '"quickly put\nbowl on stove"', ha="center", va="center",
            color="#334155", fontsize=7.9, style="italic", zorder=6)
    rbox(ax, 33.3, 6.4, 10.6, 4.4, fc="#f3e8ff", ec="#8b5cf6", lw=1.3, r=0.55, zorder=5)
    ax.text(38.6, 9.2, "Frozen SigLIP", ha="center", va="center",
            color="#5b21b6", fontsize=8.3, fontweight="bold", zorder=6)
    ax.text(38.6, 7.4, r"$e(u)$  ❄", ha="center", va="center",
            color="#6d28d9", fontsize=8.3, zorder=6)

    # Centered SigLIP Token: e_c = e(u) - e_mean (NO hand-written templates!)
    rbox(ax, 47.4, 6.6, 12.4, 8.2, fc="#fffbeb", ec="#f59e0b", lw=1.6, r=0.75, zorder=4)
    ax.text(53.6, 12.6, "Corpus Centering", ha="center", va="center",
            color="#b45309", fontsize=8.4, fontweight="bold", zorder=6)
    ax.text(53.6, 10.0, r"$e_c = e(u) - \bar{e}$", ha="center", va="center",
            color="#92400e", fontsize=9.8, fontweight="bold", zorder=6)
    ax.text(53.6, 7.8, "Strips static noun mean", ha="center", va="center",
            color="#d97706", fontsize=7.4, zorder=6)

    arrow(ax, 45.0, 10.7, 47.2, 10.7, color="#f59e0b", lw=2.0)

    # Stop-grad sg(z_t) arrow from Visual Encoder down to State-Conditioned Frame J_psi
    arrow(ax, 53.0, 24.6, 65.2, 15.8, color="#ef4444", lw=1.7, ls="--", rad=0.14, zorder=7)
    rbox(ax, 53.8, 19.8, 8.6, 2.1, fc="#fef2f2", ec="#f87171", lw=1.2, r=0.5, zorder=8)
    ax.text(58.1, 20.85, r"$\mathrm{sg}(z_t)$", ha="center", va="center",
            color="#dc2626", fontsize=8.6, fontweight="bold", zorder=9)

    # Centered Bilinear Tangent Head box
    rbox(ax, 62.4, 4.8, 15.0, 10.8, fc="#f3e8ff", ec="#7c3aed", lw=2.0, r=0.8, zorder=4)
    ax.text(69.9, 13.4, "Centered Tangent Head", ha="center", va="center",
            color="#5b21b6", fontsize=8.5, fontweight="bold", zorder=6)
    ax.text(69.9, 10.1, r"$\hat{m}_t = W e_c + J_\psi P e_c$", ha="center", va="center",
            color="#2e1065", fontsize=9.8, fontweight="bold", zorder=6)
    ax.text(69.9, 6.8, r"Linear in $e_c$ · Zero templates", ha="center", va="center",
            color="#6d28d9", fontsize=7.5, fontweight="bold", zorder=6)

    arrow(ax, 59.9, 10.7, 62.2, 10.7, color="#7c3aed", lw=2.0)

    # ---------------- ALIGNMENT LOSS BADGE (BETWEEN Delta z_t AND m_hat_t) ----------------
    arrow(ax, 70.1, 24.9, 70.1, 15.8, color="#10b981", lw=2.4, style="<|-|>", mut=14, zorder=7)
    rbox(ax, 64.1, 18.9, 12.2, 3.6, fc="#ecfdf5", ec="#10b981", lw=1.7, r=0.65, zorder=8)
    ax.text(70.2, 21.2, "Align Loss", ha="center", va="center",
            color="#047857", fontsize=8.5, fontweight="bold", zorder=9)
    ax.text(70.2, 19.7, "CKA + Cos + Norm", ha="center", va="center",
            color="#065f46", fontsize=7.8, fontweight="bold", zorder=9)

    # ---------------- RIGHT: 2ms ZERO-SEARCH MOTOR ACTOR ----------------
    rbox(ax, 81.4, 2.4, 16.2, 33.4, fc="#f0fdfa", ec="#2dd4bf", lw=1.7, r=0.95, zorder=2)
    ax.text(89.5, 34.2, "Zero-Search Control", ha="center", va="center",
            color="#0f766e", fontsize=9.0, fontweight="bold", zorder=6)

    # Actor block
    rbox(ax, 82.8, 20.0, 13.4, 12.2, fc="#ccfbf1", ec="#0d9488", lw=1.8, r=0.8, zorder=4)
    ax.text(89.5, 29.5, "4-Slot Actor", ha="center", va="center",
            color="#134e4a", fontsize=9.7, fontweight="bold", zorder=6)
    ax.text(89.5, 26.6, r"$G_\phi(z_t,\; \hat{m}_t,\; a_{t-1})$", ha="center", va="center",
            color="#0f766e", fontsize=9.1, fontweight="bold", zorder=6)
    rbox(ax, 84.1, 21.5, 10.8, 2.6, fc="#ffffff", ec="#14b8a6", lw=1.1, r=0.5, zorder=5)
    ax.text(89.5, 22.8, "1.62 ms  ·  No CEM", ha="center", va="center",
            color="#0f766e", fontsize=8.1, fontweight="bold", zorder=6)

    # Action Chunk output block
    arrow(ax, 89.5, 19.8, 89.5, 15.4, color="#0d9488", lw=2.3)

    rbox(ax, 82.8, 4.2, 13.4, 10.8, fc="#ffffff", ec="#10b981", lw=1.8, r=0.8, zorder=4)
    ax.text(89.5, 12.8, "7-DoF Action Chunk", ha="center", va="center",
            color="#065f46", fontsize=8.7, fontweight="bold", zorder=6)
    ax.text(89.5, 10.2, r"$\hat{a}_{t : t+k}$", ha="center", va="center",
            color="#047857", fontsize=11.4, fontweight="bold", zorder=6)
    tx = np.linspace(84.6, 94.4, 5)
    ty = np.array([5.8, 6.4, 7.4, 7.9, 7.7])
    ax.plot(tx, ty, "-o", color="#10b981", lw=2.0, markersize=4.5, zorder=6)

    # Clean routing: State z_t runs in dedicated lane y=37.2 (well below title y=39.9 & above boxes y=35.8)
    ax.plot([56.2, 56.2, 80.0, 80.0], [28.4, 37.2, 37.2, 27.6],
            color="#2563eb", lw=1.7, zorder=4)
    arrow(ax, 79.85, 27.6, 82.65, 27.6, color="#2563eb", lw=1.8, zorder=7)
    rbox(ax, 64.6, 36.3, 7.2, 1.8, fc="#eff6ff", ec="#60a5fa", lw=1.0, r=0.4, zorder=6)
    ax.text(68.2, 37.2, r"State $z_t$", ha="center", va="center",
            color="#1d4ed8", fontsize=8.0, fontweight="bold", zorder=7)

    # Test-time inference arrow from m_hat_t to Actor
    arrow(ax, 77.5, 10.2, 82.65, 24.4, color="#7c3aed", lw=2.0, rad=-0.12, zorder=6)
    rbox(ax, 77.4, 16.4, 6.2, 1.9, fc="#f3e8ff", ec="#a78bfa", lw=1.0, r=0.4, zorder=8)
    ax.text(80.5, 17.35, r"Test $\hat{m}_t$", ha="center", va="center",
            color="#6d28d9", fontsize=7.8, fontweight="bold", zorder=9)

    fig.savefig(out_png, dpi=220, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print("Saved polished paper figure:", out_png)


if __name__ == "__main__":
    main()
