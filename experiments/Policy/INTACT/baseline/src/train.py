"""End-to-end trainer for Visual-Goal INTACT+SADL, Static Frame-Align, and Platonic INTACT."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cka_losses import (
    OfficialSADLRegularizer,
    effective_rank,
    linear_cka,
    tangent_hybrid_loss,
)
from dataset import LiberoMultiStrideDataset, SigLIPEmbedder, load_four_suite_corpus
from models import UnifiedPlatonicJEPA


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 60) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate_validation(
    model: UnifiedPlatonicJEPA,
    val_loader: DataLoader,
    mode: str,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    h_samples = []
    z_samples = []
    m_preds = []
    dz_targets = []
    mae_list = []

    for batch in val_loader:
        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        gav = batch["goal_agentview"].to(device, non_blocking=True)
        gwr = batch["goal_wrist"].to(device, non_blocking=True)
        gpr = batch["goal_proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        txt = batch["text_emb"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_seq, z_seq = model.encode_sequence(av, wr, pr)
            _, z_goal = model.encode_single(gav, gwr, gpr)

        z0 = z_seq[:, 0].float()
        dz0 = (z_seq[:, 1] - z_seq[:, 0]).float()

        if mode == "visual_intact":
            m0 = (z_goal.float() - z0) / 5.0
        elif mode == "frame_align":
            m0, _ = model.frame_head.endpoint_intent(z0, txt)
            m0 = m0 / 5.0
        elif mode == "platonic_intact":
            m0, _ = model.tangent_head(z0, txt, detach_state=True)
        else:
            raise ValueError(mode)

        prev_emb = model.action_encoder(prev_act[:, 0:1].float())[:, 0]
        pred_act = model.intent_actor.action_mean(z0, m0, prev_emb)
        mae = (pred_act - act[:, 0].float()).abs().mean().item()
        mae_list.append(mae)

        h_samples.append(h_seq[:, 0].float().cpu())
        z_samples.append(z0.cpu())
        m_preds.append(m0.float().cpu())
        dz_targets.append(dz0.cpu())

    H = torch.cat(h_samples, dim=0)
    Z = torch.cat(z_samples, dim=0)
    M = torch.cat(m_preds, dim=0)
    DZ = torch.cat(dz_targets, dim=0)

    valid = DZ.norm(dim=-1) > 1e-4
    val_cos = float(F.cosine_similarity(M[valid], DZ[valid], dim=-1).mean().item())
    val_cka = float(linear_cka(M, DZ).item())
    h_rank = effective_rank(H)
    z_rank = effective_rank(Z)

    # Intra-episode temporal rank check: variance of (z_1 - z_0) relative to z_0
    dz_energy_ratio = float((DZ.pow(2).mean() / Z.pow(2).mean().clamp_min(1e-6)).item())

    return {
        "val_action_mae": float(np.mean(mae_list)),
        "val_tangent_cos": val_cos,
        "val_tangent_cka": val_cka,
        "encoder_eff_rank": h_rank,
        "projector_eff_rank": z_rank,
        "temporal_delta_energy_ratio": dz_energy_ratio,
    }


def train_single_mode(
    mode: str,
    corpus: dict[str, Any],
    out_dir: Path,
    steps: int = 2000,
    batch_size: int = 128,
    base_lr: float = 6e-4,
    seed: int = 3072,
    device_str: str = "cuda",
) -> dict[str, Any]:
    seed_everything(seed)
    device = torch.device(device_str)

    train_ds = LiberoMultiStrideDataset(
        episodes=corpus["train_episodes"],
        text_emb_map=corpus["text_emb_map"],
        window_frames=6,
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=True,
        samples_per_epoch=steps * batch_size,
        is_val=False,
    )
    val_ds = LiberoMultiStrideDataset(
        episodes=corpus["val_episodes"],
        text_emb_map=corpus["text_emb_map"],
        window_frames=6,
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=False,
        is_val=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = UnifiedPlatonicJEPA(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        history_size=3,
        siglip_dim=768,
        fiber_rank=16,
        text_mean=corpus["text_mean"],
        pretrained_backbone=True,
    ).to(device)

    # Official zju3dv/SADL regularizer (strong multi-task weight prevents 40-task encoder collapse)
    # In frame_align baseline, static frame-text co-embedding replaces SADL tangent separation
    sadl_reg = OfficialSADLRegularizer(
        sigreg_weight=0.08 if mode != "frame_align" else 0.015,
        sadl_weight=0.08 if mode != "frame_align" else 0.0,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-3)
    history: list[dict[str, Any]] = []
    t_start = time.time()

    model.train()
    train_iter = iter(train_loader)

    for step in range(steps):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = cosine_lr(step, steps, base_lr, warmup_steps=max(40, int(0.03 * steps)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        gav = batch["goal_agentview"].to(device, non_blocking=True)
        gwr = batch["goal_wrist"].to(device, non_blocking=True)
        gpr = batch["goal_proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)           # [B, T, 35]
        prev_act = batch["prev_action"].to(device, non_blocking=True) # [B, T, 35]
        rev_act = batch["rev_action"].to(device, non_blocking=True)   # [B, T, 35]
        txt = batch["text_emb"].to(device, non_blocking=True)         # [B, 768]
        base_txt = batch["base_text_emb"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_seq, z_seq = model.encode_sequence(av, wr, pr)      # [B, T, D]
            _, z_goal = model.encode_single(gav, gwr, gpr)        # [B, D]
            z_pred = model.forward_predict(z_seq, act)            # [B, T-1, D]

            # 1. Forward JEPA latent dynamics prediction loss
            loss_fwd = (z_pred.float() - z_seq[:, 1:].float()).square().mean()

            # 2. Official SADL + SIGReg anti-collapse loss
            reg_dict = sadl_reg(h_seq, z_seq)
            loss_reg = reg_dict["loss"]

            b_sz, t_len, d_dim = z_seq.shape
            tm1 = t_len - 1
            z_curr = z_seq[:, :-1].reshape(b_sz * tm1, d_dim)
            z_next = z_seq[:, 1:].reshape(b_sz * tm1, d_dim)
            a_curr = act[:, :-1].reshape(b_sz * tm1, -1)
            a_prev = prev_act[:, :-1].reshape(b_sz * tm1, -1)
            a_rev = rev_act[:, :-1].reshape(b_sz * tm1, -1)

            # Physical local tangent (attached gradients!) and waypoint goal tangent (stop-grad endpoint!)
            m_local = z_next - z_curr
            m_goal = (z_goal.detach()[:, None, :].expand(b_sz, tm1, d_dim).reshape(b_sz * tm1, d_dim) - z_curr) / 5.0
            # Physical time-reversed tangent at z_next -> z_curr (bidirectional physics, zero text labels!)
            m_rev = z_curr.detach() - z_next.detach()

            if mode == "visual_intact":
                nll_local, mae_local = model.action_nll(z_curr, m_local, a_prev, a_curr)
                nll_goal, mae_goal = model.action_nll(z_curr, m_goal, a_prev, a_curr)
                nll_rev, _ = model.action_nll(z_next.detach(), m_rev, a_curr, a_rev)
                loss = loss_fwd + loss_reg + 1.0 * nll_local + 1.0 * nll_goal + 0.35 * nll_rev
                extra_cos = 0.0
                extra_cka = 0.0

            elif mode == "frame_align":
                # Naive static Endpoint/Frame Alignment: pull all frames z_t toward static task SigLIP e(u)
                txt_rep = base_txt[:, None, :].expand(b_sz, tm1, -1).reshape(b_sz * tm1, -1)
                z_to_txt = model.frame_head.project_state(z_curr)
                loss_frame_cos = (1.0 - F.cosine_similarity(z_to_txt, F.normalize(txt_rep.float(), dim=-1), dim=-1)).mean()
                loss_frame_cka = 1.0 - linear_cka(z_seq[:, 0], base_txt)

                m_frame, z_end_txt = model.frame_head.endpoint_intent(
                    z_curr, txt[:, None, :].expand(b_sz, tm1, -1).reshape(b_sz * tm1, -1)
                )
                m_frame_scaled = m_frame / 5.0
                loss_end_mse = F.mse_loss(model.frame_head.text_to_endpoint(F.normalize(base_txt.float(), dim=-1)), z_goal.detach().float())
                nll_lang, mae_goal = model.action_nll(z_curr, m_frame_scaled, a_prev, a_curr)
                nll_local, mae_local = model.action_nll(z_curr, m_local, a_prev, a_curr)

                loss = (
                    loss_fwd
                    + loss_reg
                    + 1.5 * loss_frame_cos
                    + 0.5 * loss_frame_cka
                    + 0.5 * loss_end_mse
                    + 1.0 * nll_lang
                    + 0.25 * nll_local
                )
                extra_cos = float(1.0 - loss_frame_cos.detach().item())
                extra_cka = float(1.0 - loss_frame_cka.detach().item())

            elif mode == "platonic_intact":
                # 1. Clean physical manifold M_z shaped by INTACT + SADL (no static text pulling z_t!)
                nll_local, mae_local = model.action_nll(z_curr, m_local, a_prev, a_curr)
                nll_goal, _ = model.action_nll(z_curr, m_goal, a_prev, a_curr)
                nll_rev, _ = model.action_nll(z_next.detach(), m_rev, a_curr, a_rev)

                # 2. Tangent-Bundle Morphism grounding in T_{z_t} M_z (`siglip_cka_delta_hybrid`)
                txt_rep = txt[:, None, :].expand(b_sz, tm1, -1).reshape(b_sz * tm1, -1)
                m_hat, v_sem = model.tangent_head(z_curr, txt_rep, detach_state=True)
                t_dict = tangent_hybrid_loss(
                    pred_m=m_hat,
                    target_dz=m_local.detach(),
                    sem_fiber=v_sem,
                    w_cos=1.0,
                    w_l1=2.0,
                    w_norm=1.0,
                    w_cka=0.6,
                    w_pair=0.5,
                )
                # 3. Direct INTACT Conditional Action Quotient coupling on m_hat (with z_curr detached!)
                nll_tan, mae_goal = model.action_nll(z_curr.detach(), m_hat, a_prev, a_curr)

                loss = (
                    loss_fwd
                    + loss_reg
                    + 1.0 * nll_local
                    + 0.6 * nll_goal
                    + 0.4 * nll_rev
                    + 1.0 * t_dict["loss"]
                    + 1.0 * nll_tan
                )
                extra_cos = float(t_dict["cos"].item())
                extra_cka = float(t_dict["cka"].item())
            else:
                raise ValueError(mode)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 0 or (step + 1) % 100 == 0 or step == steps - 1:
            elapsed = time.time() - t_start
            rec = {
                "step": step + 1,
                "loss": float(loss.detach().item()),
                "loss_fwd": float(loss_fwd.detach().item()),
                "loss_reg": float(loss_reg.detach().item()),
                "mae_local": float(mae_local.item()),
                "mae_lang_or_goal": float(mae_goal.item()),
                "train_cos": extra_cos,
                "train_cka": extra_cka,
                "lr": lr,
                "elapsed_sec": round(elapsed, 1),
            }
            history.append(rec)
            print(
                f"[{mode}] step {step+1:4d}/{steps} | loss={rec['loss']:.4f} "
                f"fwd={rec['loss_fwd']:.4f} mae={rec['mae_lang_or_goal']:.4f} "
                f"cos={rec['train_cos']:.3f} cka={rec['train_cka']:.3f} ({elapsed:.1f}s)",
                flush=True,
            )

    val_metrics = evaluate_validation(model, val_loader, mode=mode, device=device)
    print(f"[{mode}] VALIDATION: {json.dumps(val_metrics)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{mode}.pt"
    torch.save(
        {
            "mode": mode,
            "embed_dim": model.embed_dim,
            "model_state": model.state_dict(),
            "proprio_mean": corpus["proprio_mean"],
            "proprio_std": corpus["proprio_std"],
            "text_mean": corpus["text_mean"],
            "val_metrics": val_metrics,
            "history": history,
        },
        ckpt_path,
    )
    return {
        "mode": mode,
        "checkpoint": str(ckpt_path),
        "val_metrics": val_metrics,
        "history": history,
        "train_time_sec": round(time.time() - t_start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", type=str, default="visual_intact,frame_align,platonic_intact")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--train-demos", type=int, default=20)
    parser.add_argument("--val-demos", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--out-dir", type=str, default="./runs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading frozen SigLIP & 4-suite LIBERO corpus (40 tasks)...", flush=True)
    t0 = time.time()
    siglip = SigLIPEmbedder(device="cuda")
    corpus = load_four_suite_corpus(
        siglip=siglip,
        train_demos_per_task=args.train_demos,
        val_demos_per_task=args.val_demos,
    )
    # Free SigLIP GPU weights during JEPA training
    del siglip
    torch.cuda.empty_cache()
    print(
        f"Loaded {len(corpus['train_episodes'])} train + {len(corpus['val_episodes'])} val episodes "
        f"across 40 tasks in {time.time() - t0:.1f}s",
        flush=True,
    )

    summary = {}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        res = train_single_mode(
            mode=mode,
            corpus=corpus,
            out_dir=out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            base_lr=args.lr,
            seed=args.seed,
        )
        summary[mode] = res
        with open(out_dir / f"train_summary_{mode}.json", "w") as f:
            json.dump({mode: res}, f, indent=2)
    if len(summary) > 1:
        with open(out_dir / "train_summary.json", "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
