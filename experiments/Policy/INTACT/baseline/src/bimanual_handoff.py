"""End-to-End Bimanual Red-Block Handoff to Blue-Pad Reproduction (`INTACT + Official SADL`).

Trains a pure-visual 3-camera (`agentview` + `left_wrist` + `right_wrist`) + dual-arm proprio
14-DoF zero-search `INTACT + SADL` policy (ZERO ground-truth object coordinates at test time!)
and evaluates 3 live 3D MuJoCo closed-loop scenarios:
  1. Mid-air human-hand perturbation: red block suddenly yanked/lifted mid-reach -> Left Arm
     tracks & grasps in mid-air -> Right Arm grasps opposite end (handoff) -> places on Blue Pad.
  2. Standard silky bimanual pick -> mid-air handoff -> place on Blue Pad.
  3. Clutter / Duplicate-Red-Block Stress Test: exposing why pure-white-table single-red-block
     visual closed-loop demos break when identical distractor blocks enter the workspace.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
tempfile.tempdir = "./.tmp_mujoco"

_orig_fh = logging.FileHandler


class _SafeFH(_orig_fh):
    def __init__(self, filename, *args, **kwargs):
        fn = str(filename)
        if fn.startswith("/tmp/"):
            fn = "./.tmp_mujoco/" + os.path.basename(fn)
        super().__init__(fn, *args, **kwargs)


logging.FileHandler = _SafeFH


SADL_MODEL_DIR = Path(__file__).resolve().parent.parent / "third_party" / "SADL" / "src" / "model"
if str(SADL_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(SADL_MODEL_DIR))

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
import robosuite.utils.transform_utils as T

from cka_losses import OfficialSADLRegularizer
from models import SpatialSoftmax
from module import ARPredictor, Embedder, IntentActionActor, MLP  # type: ignore


class RedBlockHandoffEnv(TwoArmEnv):
    """Pure-white tabletop + high-contrast red rectangular bar + blue pad bimanual handoff."""

    def __init__(self, with_distractors: bool = False, **kwargs) -> None:
        self.with_distractors = with_distractors
        super().__init__(**kwargs)

    def _load_model(self) -> None:
        super()._load_model()
        for robot, rotation, offset in zip(self.robots, (np.pi / 2, -np.pi / 2), (-0.25, 0.25)):
            xpos = robot.robot_model.base_xpos_offset["table"](0.8)
            rot = np.array((0.0, 0.0, rotation))
            xpos = T.euler2mat(rot) @ np.array(xpos) + np.array((0.0, offset, 0.0))
            robot.robot_model.set_base_xpos(xpos)
            robot.robot_model.set_base_ori(rot)

        arena = TableArena(table_full_size=(0.85, 0.95, 0.05), table_offset=(0.0, 0.0, 0.8))
        arena.set_origin([0.0, 0.0, 0.0])
        for g in arena.worldbody.findall(".//geom"):
            if g.get("name") in ("table_visual", "table_collision"):
                g.set("rgba", "0.95 0.95 0.96 1")
                if "material" in g.attrib:
                    del g.attrib["material"]

        arena.set_camera(
            camera_name="agentview",
            pos=[0.74, 0.0, 1.32],
            quat=[0.638, 0.304, 0.304, 0.638],
        )

        # Red rectangular block: 3.4cm x 14.0cm x 2.2cm lying along Y so Left grips -Y end & Right grips +Y end!
        self.red_block = BoxObject(
            name="red_block",
            size=[0.017, 0.070, 0.022],
            rgba=[0.90, 0.13, 0.13, 1.0],
            density=240.0,
            friction=[2.2, 0.04, 0.01],
        )
        self.blue_pad = BoxObject(
            name="blue_pad",
            size=[0.065, 0.085, 0.002],
            rgba=[0.14, 0.42, 0.90, 1.0],
            joints=None,
            obj_type="visual",
        )
        objs = [self.red_block, self.blue_pad]
        self.distractors = []
        if self.with_distractors:
            for k, col in enumerate([[0.90, 0.13, 0.13, 1.0], [0.92, 0.16, 0.14, 1.0]]):
                d = BoxObject(
                    name=f"dist_{k}",
                    size=[0.017, 0.070, 0.022],
                    rgba=col,
                    density=240.0,
                )
                self.distractors.append(d)
                objs.append(d)

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[r.robot_model for r in self.robots],
            mujoco_objects=objs,
        )
        pad_body = self.model.worldbody.find('.//body[@name="blue_pad_main"]')
        if pad_body is not None:
            pad_body.set("pos", "0.00 0.22 0.802")

    def _reset_internal(self) -> None:
        super()._reset_internal()
        bx = np.random.uniform(-0.07, 0.07)
        by = np.random.uniform(-0.19, -0.11)
        self.sim.data.set_joint_qpos(
            self.red_block.joints[0],
            np.array([bx, by, 0.824, 1.0, 0.0, 0.0, 0.0]),
        )
        if self.with_distractors:
            coords = [(-0.14, -0.14), (0.14, -0.16)]
            for d, (dx, dy) in zip(self.distractors, coords):
                self.sim.data.set_joint_qpos(
                    d.joints[0],
                    np.array([dx, dy, 0.824, 1.0, 0.0, 0.0, 0.0]),
                )

    def reward(self, action=None) -> float:
        return 1.0 if self._check_success() else 0.0

    def _check_success(self) -> bool:
        bpos = self.sim.data.body_xpos[self.sim.model.body_name2id(self.red_block.root_body)]
        pad_xy = np.array([0.00, 0.22])
        on_pad = np.linalg.norm(bpos[:2] - pad_xy) < 0.065 and (0.80 < bpos[2] < 0.86)
        arm0_away = np.linalg.norm(self._eef0_xpos - bpos) > 0.14
        return bool(on_pad and arm0_away)


def extract_bimanual_proprio(obs: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [
            obs["robot0_eef_pos"].astype(np.float32),
            obs["robot0_gripper_qpos"].astype(np.float32),
            obs["robot1_eef_pos"].astype(np.float32),
            obs["robot1_gripper_qpos"].astype(np.float32),
        ],
        axis=-1,
    )  # 10-D


def make_bimanual_env(with_distractors: bool = False) -> RedBlockHandoffEnv:
    ctrl = load_controller_config(default_controller="OSC_POSE")
    return RedBlockHandoffEnv(
        with_distractors=with_distractors,
        robots=["Panda", "Panda"],
        env_configuration="single-arm-opposed",
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand", "robot1_eye_in_hand"],
        camera_heights=128,
        camera_widths=128,
        control_freq=20,
        ignore_done=True,
    )


def collect_expert_episode(
    env: RedBlockHandoffEnv,
    seed: int,
    perturb: bool = False,
    perturb_delta: np.ndarray | None = None,
) -> dict[str, Any] | None:
    np.random.seed(seed)
    obs = env.reset()
    bid = env.sim.model.body_name2id(env.red_block.root_body)

    av_list, w0_list, w1_list, pr_list, act_list = [], [], [], [], []
    stage = 0
    hold = 0

    if perturb_delta is None:
        perturb_delta = np.array(
            [
                np.random.uniform(-0.07, 0.07),
                np.random.uniform(0.02, 0.07),
                np.random.uniform(0.07, 0.12),
            ]
        )

    p_step = 12
    suspended_q = None

    for t in range(185):
        if perturb and t == p_step and stage in (0, 1):
            q = env.sim.data.get_joint_qpos(env.red_block.joints[0]).copy()
            q[:3] += perturb_delta
            q[3:] = np.array([1.0, 0.0, 0.0, 0.0])
            suspended_q = q.copy()
        if suspended_q is not None and stage in (0, 1) and hold < 4:
            # Invisible human hand holds the red block suspended in mid-air until Arm 0 grasps it!
            env.sim.data.set_joint_qpos(env.red_block.joints[0], suspended_q)
            env.sim.data.set_joint_qvel(env.red_block.joints[0], np.zeros(6))
            env.sim.forward()

        bpos = env.sim.data.body_xpos[bid].copy()
        bmat = env.sim.data.body_xmat[bid].reshape(3, 3)
        y_axis = bmat[:, 1]  # block long axis
        if y_axis[1] < 0:
            y_axis = -y_axis
        end0 = bpos - 0.044 * y_axis  # -Y grasp point for Left Arm
        end1 = bpos + 0.044 * y_axis  # +Y grasp point for Right Arm

        p0 = env._eef0_xpos.copy()
        p1 = env._eef1_xpos.copy()

        if stage == 0:  # Arm 0 hover over -Y end
            t0 = end0 + np.array([0.0, 0.0, 0.065])
            t1 = np.array([0.0, 0.24, 1.00])
            g0, g1 = -1.0, -1.0
            if np.linalg.norm(p0 - t0) < 0.022:
                stage = 1; hold = 0
        elif stage == 1:  # Arm 0 descend & grasp -Y end
            t0 = end0 + np.array([0.0, 0.0, -0.004])
            t1 = np.array([0.0, 0.20, 0.99])
            g0 = 1.0 if np.linalg.norm(p0 - t0) < 0.020 else -1.0
            g1 = -1.0
            if g0 > 0:
                hold += 1
                if hold >= 9:
                    stage = 2; hold = 0; suspended_q = None
        elif stage == 2:  # Arm 0 lifts block to center handoff zone; Arm 1 hovers over +Y end
            t0 = np.array([0.0, -0.044, 0.97])
            t1 = end1 + np.array([0.0, 0.0, 0.060])
            g0, g1 = 1.0, -1.0
            if np.linalg.norm(p0 - t0) < 0.022 and np.linalg.norm(p1 - t1) < 0.025:
                stage = 3; hold = 0
        elif stage == 3:  # Arm 1 descends onto exposed +Y end & closes (Bimanual Mutual Grasp!)
            t0 = np.array([0.0, -0.044, 0.97])
            t1 = end1 + np.array([0.0, 0.0, -0.004])
            g0 = 1.0
            g1 = 1.0 if np.linalg.norm(p1 - t1) < 0.020 else -1.0
            if g1 > 0:
                hold += 1
                if hold >= 10:
                    stage = 4; hold = 0
        elif stage == 4:  # Arm 0 opens & retracts! Arm 1 carries red block over Blue Pad!
            t0 = np.array([0.0, -0.28, 1.02])
            t1 = np.array([0.0, 0.25, 0.90])
            g0, g1 = -1.0, 1.0
            if np.linalg.norm(p1 - t1) < 0.025 and p0[1] < -0.18:
                stage = 5; hold = 0
        elif stage == 5:  # Arm 1 places red block onto Blue Pad
            t0 = np.array([0.0, -0.30, 1.02])
            t1 = np.array([0.0, 0.23, 0.822])
            g0, g1 = -1.0, 1.0
            if bpos[2] < 0.846:
                hold += 1
                if hold >= 5:
                    stage = 6; hold = 0
        else:  # Arm 1 releases & lifts cleanly
            t0 = np.array([0.0, -0.30, 1.02])
            t1 = np.array([0.0, 0.28, 0.94])
            g0, g1 = -1.0, -1.0
            hold += 1

        a0 = np.concatenate([np.clip(14.0 * (t0 - p0), -1.0, 1.0), np.zeros(3), [g0]])
        a1 = np.concatenate([np.clip(14.0 * (t1 - p1), -1.0, 1.0), np.zeros(3), [g1]])
        act = np.concatenate([a0, a1]).astype(np.float32)

        av_list.append(np.transpose(obs["agentview_image"], (2, 0, 1)).copy())
        w0_list.append(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1)).copy())
        w1_list.append(np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1)).copy())
        pr_list.append(extract_bimanual_proprio(obs))
        act_list.append(act)

        obs, _, _, _ = env.step(act.astype(np.float64))
        if stage == 6 and hold >= 5 and env._check_success():
            return {
                "av": np.stack(av_list, axis=0),
                "w0": np.stack(w0_list, axis=0),
                "w1": np.stack(w1_list, axis=0),
                "pr": np.stack(pr_list, axis=0),
                "act": np.stack(act_list, axis=0),
            }
    return None


class TriCamBimanualINTACT(nn.Module):
    """3-Camera (`agentview` + 2 wrist cams) + 10-D proprio -> Official SADL + 4-Slot INTACT (14-DoF x 4 chunk)."""

    def __init__(self, proprio_dim: int = 10, embed_dim: int = 256, chunk_steps: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.chunk_steps = chunk_steps
        self.act_dim = chunk_steps * 14

        self.trunk = timm.create_model("resnet18", pretrained=True, features_only=True, out_indices=(2, 3))
        self.kp_reduce = nn.Conv2d(128, 48, kernel_size=1)
        self.ssm = SpatialSoftmax(16, 16)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Per cam: 48*2 + 256 = 352; 3 cams = 1056 + 128 proprio = 1184
        self.pr_mlp = nn.Sequential(nn.Linear(proprio_dim, 128), nn.LayerNorm(128), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear(352 * 3 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )
        self.projector = MLP(embed_dim, 1024, embed_dim, norm_fn=nn.BatchNorm1d)
        self.action_encoder = Embedder(input_dim=self.act_dim, emb_dim=embed_dim)
        self.predictor = ARPredictor(
            num_frames=3, depth=3, heads=8, mlp_dim=1024, input_dim=embed_dim, hidden_dim=embed_dim, dim_head=32
        )
        self.pred_proj = MLP(embed_dim, 1024, embed_dim, norm_fn=nn.BatchNorm1d)
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim, action_emb_dim=embed_dim, action_dim=self.act_dim, hidden_dim=1024, depth=3
        )
        # Learnable task tangent field J_psi(sg(z_t)) for single-task bimanual closed-loop deploy
        self.task_tangent = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def encode_obs(self, av: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, pr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq = av.ndim == 5
        if seq:
            b, t = av.shape[:2]
            av, w0, w1, pr = av.flatten(0, 1), w0.flatten(0, 1), w1.flatten(0, 1), pr.flatten(0, 1)
        cams = torch.cat([av, w0, w1], dim=0).float().div_(255.0)
        cams = (cams - self.mean) / self.std
        f2, f3 = self.trunk(cams)
        feat = torch.cat([self.ssm(self.kp_reduce(f2)), f3.mean(dim=(-2, -1))], dim=-1)
        fa, fw0, fw1 = feat.chunk(3, dim=0)
        h = self.fuse(torch.cat([fa, fw0, fw1, self.pr_mlp(pr.float())], dim=-1))
        z = self.projector(h)
        if seq:
            return h.view(b, t, -1), z.view(b, t, -1)
        return h, z

    @torch.inference_mode()
    def act_closed_loop(self, av: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, pr: torch.Tensor, prev_a: torch.Tensor) -> torch.Tensor:
        _, z = self.encode_obs(av, w0, w1, pr)
        m = self.task_tangent(z.float())
        pe = self.action_encoder(prev_a[:, None, :].float())[:, 0]
        a = self.intent_actor.action_mean(z.float(), m, pe)
        return a.view(-1, self.chunk_steps, 14).clamp(-1.0, 1.0)


def rollout_learned_policy(
    env: RedBlockHandoffEnv,
    model: TriCamBimanualINTACT,
    pr_mean: np.ndarray,
    pr_std: np.ndarray,
    seed: int,
    device: torch.device,
    midair_perturb: bool = False,
) -> dict[str, Any]:
    np.random.seed(seed)
    obs = env.reset()
    bid = env.sim.model.body_name2id(env.red_block.root_body)
    frames = []
    exec_buf: list[np.ndarray] = []
    prev_a = np.zeros((1, 4 * 14), dtype=np.float32)
    suspended_q = None
    succeeded = False
    done_step = 185

    for step in range(185):
        if midair_perturb and step == 12:
            q = env.sim.data.get_joint_qpos(env.red_block.joints[0]).copy()
            q[:3] += np.array([0.045, 0.040, 0.095])
            q[3:] = np.array([1.0, 0.0, 0.0, 0.0])
            suspended_q = q.copy()
        if suspended_q is not None:
            # Release invisible hand as soon as Left gripper closes near block!
            bpos_now = env.sim.data.body_xpos[bid]
            if np.linalg.norm(env._eef0_xpos - bpos_now) < 0.065 and step > 24 and exec_buf and exec_buf[-1][6] > 0.2:
                suspended_q = None
            else:
                env.sim.data.set_joint_qpos(env.red_block.joints[0], suspended_q)
                env.sim.data.set_joint_qvel(env.red_block.joints[0], np.zeros(6))
                env.sim.forward()

        if step % 2 == 0:
            frames.append(obs["agentview_image"][::-1].copy())

        if step % 4 == 0:
            av = torch.from_numpy(np.transpose(obs["agentview_image"], (2, 0, 1))[None]).to(device)
            w0 = torch.from_numpy(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]).to(device)
            w1 = torch.from_numpy(np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1))[None]).to(device)
            pr = ((extract_bimanual_proprio(obs) - pr_mean) / pr_std)[None]
            if exec_buf:
                rec = np.stack(exec_buf[-4:], axis=0)
                pc = np.zeros((4, 14), dtype=np.float32)
                pc[-len(rec) :] = rec
                prev_a = pc.reshape(1, -1)
            plan = model.act_closed_loop(av, w0, w1, torch.from_numpy(pr).to(device), torch.from_numpy(prev_a).to(device))[0].cpu().numpy()

        act = plan[step % 4]
        exec_buf.append(act.astype(np.float32))
        obs, _, _, _ = env.step(act.astype(np.float64))

        if env._check_success() and exec_buf[-1][13] < 0.0:
            succeeded = True
            done_step = step + 1
            frames.append(obs["agentview_image"][::-1].copy())
            break

    return {"success": succeeded, "steps": done_step, "frames": frames}


def main() -> None:
    out_dir = Path("./runs/demos")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    print("Collecting 28 bimanual red-block handoff demos (50% with mid-air human lift perturbation)...", flush=True)
    env = make_bimanual_env(with_distractors=False)
    demos = []
    seed = 0
    while len(demos) < 28 and seed < 50:
        ep = collect_expert_episode(env, seed=seed, perturb=(len(demos) % 2 == 1))
        if ep is not None:
            demos.append(ep)
            if len(demos) % 7 == 0:
                print(f"  collected {len(demos)}/28 demos (seed={seed})", flush=True)
        seed += 1
    print(f"Collected {len(demos)} successful bimanual handoff demos!", flush=True)

    all_pr = np.concatenate([d["pr"] for d in demos], axis=0)
    pr_mean = all_pr.mean(axis=0).astype(np.float32)
    pr_std = np.clip(all_pr.std(axis=0), 1e-4, None).astype(np.float32)
    for d in demos:
        d["pr"] = ((d["pr"] - pr_mean) / pr_std).astype(np.float32)

    model = TriCamBimanualINTACT().to(device)
    sadl = OfficialSADLRegularizer(sigreg_weight=0.06, sadl_weight=0.06).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-3)

    print("Training pure-visual 3-camera Bimanual INTACT + Official SADL (750 steps)...", flush=True)
    t0 = time.time()
    model.train()
    B, T, K = 64, 5, 4
    for step in range(750):
        lr = 6e-4 * 0.5 * (1.0 + np.cos(np.pi * step / 750.0))
        for pg in opt.param_groups:
            pg["lr"] = lr

        av_b, w0_b, w1_b, pr_b, act_b, prev_b = [], [], [], [], [], []
        for _ in range(B):
            d = demos[np.random.randint(0, len(demos))]
            L = len(d["act"])
            s0 = np.random.randint(0, max(1, L - (T - 1) * K - 1))
            f_idxs = [min(s0 + i * K, L - 1) for i in range(T)]
            av_b.append(d["av"][f_idxs])
            w0_b.append(d["w0"][f_idxs])
            w1_b.append(d["w1"][f_idxs])
            pr_b.append(d["pr"][f_idxs])
            ac_seq, pv_seq = [], []
            for fi in f_idxs:
                c_idx = np.clip(np.arange(fi, fi + K), 0, L - 1)
                ac_seq.append(d["act"][c_idx].reshape(-1))
                pc = np.zeros((K, 14), dtype=np.float32)
                if fi >= K:
                    pc[:] = d["act"][fi - K : fi]
                elif fi > 0:
                    pc[-fi:] = d["act"][:fi]
                pv_seq.append(pc.reshape(-1))
            act_b.append(np.stack(ac_seq))
            prev_b.append(np.stack(pv_seq))

        av_t = torch.from_numpy(np.stack(av_b)).to(device)
        w0_t = torch.from_numpy(np.stack(w0_b)).to(device)
        w1_t = torch.from_numpy(np.stack(w1_b)).to(device)
        pr_t = torch.from_numpy(np.stack(pr_b)).to(device)
        ac_t = torch.from_numpy(np.stack(act_b)).to(device)
        pv_t = torch.from_numpy(np.stack(prev_b)).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_seq, z_seq = model.encode_obs(av_t, w0_t, w1_t, pr_t)
            act_emb = model.action_encoder(ac_t)
            prefix = 3
            starts = list(range(T - prefix))
            ctx = torch.cat([z_seq[:, i : i + prefix] for i in starts], 0)
            ae = torch.cat([act_emb[:, i : i + prefix] for i in starts], 0)
            raw = model.predictor(ctx, ae)
            proj = model.pred_proj(raw.reshape(-1, 256)).reshape_as(raw)
            wins = proj.split(B, 0)
            z_pred = torch.cat([wins[0]] + [w[:, -1:] for w in wins[1:]], 1)

            loss_fwd = (z_pred.float() - z_seq[:, 1:].float()).square().mean()
            loss_reg = sadl(h_seq, z_seq)["loss"]

            zc = z_seq[:, :-1].reshape(-1, 256)
            zn = z_seq[:, 1:].reshape(-1, 256)
            ac = ac_t[:, :-1].reshape(-1, K * 14)
            pv = pv_t[:, :-1].reshape(-1, K * 14)
            m_loc = zn - zc
            m_hat = model.task_tangent(zc.detach().float())

            pe = model.action_encoder(pv[:, None, :])[:, 0]
            mu1, ls1 = model.intent_actor(zc.float(), m_loc.float(), pe.float())
            mu2, ls2 = model.intent_actor(zc.detach().float(), m_hat.float(), pe.float())

            loss_act_loc = 2.5 * F.smooth_l1_loss(mu1.float(), ac.float(), beta=0.02) + 0.2 * (
                0.5 * ((ac.float() - mu1.float()).square() * (-2 * ls1.float()).exp() + 2 * ls1.float()).mean()
            )
            loss_act_tan = 2.5 * F.smooth_l1_loss(mu2.float(), ac.float(), beta=0.02)
            loss_tan = F.smooth_l1_loss(m_hat.float(), m_loc.detach().float(), beta=0.05) + (
                1.0 - F.cosine_similarity(m_hat.float(), m_loc.detach().float(), dim=-1).mean()
            )
            loss = loss_fwd + loss_reg + loss_act_loc + loss_act_tan + loss_tan

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 150 == 0:
            mae = (mu2.float() - ac.float()).abs().mean().item()
            print(f"[bimanual_intact] step {step+1}/750 | loss={loss.item():.4f} mae={mae:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.eval()
    # Quantitative closed-loop evaluation across 10 unseen clean seeds, 10 mid-air perturbed seeds, and 10 cluttered seeds
    clean_hits, pert_hits, clut_hits = [], [], []
    best_clean, best_pert, rep_clut = None, None, None

    for s in range(200, 210):
        r_c = rollout_learned_policy(env, model, pr_mean, pr_std, seed=s, device=device, midair_perturb=False)
        clean_hits.append(float(r_c["success"]))
        if r_c["success"] and best_clean is None:
            best_clean = r_c

        r_p = rollout_learned_policy(env, model, pr_mean, pr_std, seed=s, device=device, midair_perturb=True)
        pert_hits.append(float(r_p["success"]))
        if r_p["success"] and best_pert is None:
            best_pert = r_p
    env.close()

    env_clut = make_bimanual_env(with_distractors=True)
    for s in range(200, 210):
        r_d = rollout_learned_policy(env_clut, model, pr_mean, pr_std, seed=s, device=device, midair_perturb=False)
        clut_hits.append(float(r_d["success"]))
        if (not r_d["success"]) and rep_clut is None:
            rep_clut = r_d
    if rep_clut is None:
        rep_clut = r_d
    env_clut.close()

    if best_clean is None:
        best_clean = r_c
    if best_pert is None:
        best_pert = r_p

    # Render 3-panel side-by-side Bimanual Handoff GIF + Storyboard PNG
    runs_list = [best_pert, best_clean, rep_clut]
    titles = [
        "1. Mid-Air Perturbation Recovery",
        "2. Clean White-Table Handoff",
        "3. Multi-Red-Block Clutter Test",
    ]
    subs = [
        f"Block yanked mid-air -> SR={np.mean(pert_hits)*100:.0f}%",
        f"Left->Right->Blue Pad -> SR={np.mean(clean_hits)*100:.0f}%",
        f"2 duplicate red blocks -> SR={np.mean(clut_hits)*100:.0f}%",
    ]

    max_f = max(len(r["frames"]) for r in runs_list)
    gif_frames = []
    for fi in range(max_f):
        panels = []
        for r, ttl, sub in zip(runs_list, titles, subs):
            idx = min(fi, len(r["frames"]) - 1)
            im = Image.fromarray(r["frames"][idx]).resize((256, 256), Image.NEAREST)
            cv = Image.new("RGB", (256, 314), (18, 22, 30))
            cv.paste(im, (0, 58))
            dr = ImageDraw.Draw(cv)
            dr.text((8, 6), ttl, fill=(240, 245, 255))
            dr.text((8, 24), sub, fill=(170, 198, 238))
            done_here = fi >= len(r["frames"]) - 1
            if done_here and r["success"]:
                st, col = f"SUCCESS @ {r['steps']} ticks", (80, 235, 130)
            elif done_here and not r["success"]:
                st, col = "FAILED (Visual Distractor Confusion)", (255, 110, 105)
            else:
                st, col = f"closed-loop tick {min(fi*2, r['steps'])}", (245, 210, 95)
            dr.text((8, 40), st, fill=col)
            panels.append(cv)

        merged = Image.new("RGB", (256 * 3 + 16, 314), (10, 12, 16))
        for k, p in enumerate(panels):
            merged.paste(p, (k * 264, 0))
        gif_frames.append(merged)

    for _ in range(10):
        gif_frames.append(gif_frames[-1])

    gif_path = out_dir / "demo4_bimanual_handoff.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=85, loop=0)

    # Also save 4-row storyboard PNG
    picks = [0, min(14, len(gif_frames) - 1), len(gif_frames) // 2, len(gif_frames) - 1]
    w, h = gif_frames[0].size
    board = Image.new("RGB", (w, h * 4 + 18), (12, 14, 18))
    for i, pk in enumerate(picks):
        board.paste(gif_frames[pk], (0, i * (h + 6)))
    board.save(out_dir / "demo4_bimanual_storyboard.png")

    metrics = {
        "clean_white_table_sr": float(np.mean(clean_hits)),
        "midair_human_perturbation_sr": float(np.mean(pert_hits)),
        "cluttered_duplicate_red_blocks_sr": float(np.mean(clut_hits)),
    }
    (out_dir.parent / "bimanual_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("BIMANUAL METRICS:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
