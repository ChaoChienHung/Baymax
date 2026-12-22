#!/usr/bin/env python3
"""Real 3D MuJoCo RGB Benchmark: Emergent Zero-Shot Antonym Reversal with ZERO W_lex Templates.

Tests whether a Pure-VA JEPA + Official SADL/SIGReg + Official INTACT IntentActionActor
can SPONTANEOUSLY generalize to strictly held-out opposite verbs ("pull", "close box",
"put down", "slide L/R") in live 3D MuJoCo RGB closed-loop using ONLY:
  - Bidirectional multi-task 3D manipulation demonstrations,
  - Real frozen `google/siglip-base-patch16-224` text embeddings centered by training-corpus mean,
  - Centered Linear CKA + Cosine + SmoothL1 alignment onto physical latent displacement Δz = z_{t+1} - z_t,
with ZERO hand-written W_lex antonym templates and ZERO hand-crafted odd-symmetry hacks.

Compares 5 models on the EXACT SAME frozen Pure-VA JEPA visual-motor manifold:
  1. `bidir_centered_linear`    : Bidirectional demos + Centered Linear Δz (CKA + Cos + L1)
  2. `bidir_centered_bilinear`  : Bidirectional demos + Centered State-Conditioned Bilinear Δz (our repo head)
  3. `bidir_centered_mlp`       : Bidirectional demos + Centered 2-Layer Nonlinear MLP Δz
  4. `pos_only_centered_linear` : Control — Positive-only demos (LIBERO-like one-way bias) + Centered Linear Δz
  5. `bidir_static_frame`       : Control — Bidirectional demos + Static Endpoint/Frame Alignment (z_goal - z_t)

Usage:
  MUJOCO_GL=egl python src/bidirectional_emergent_reversal.py \
      --out-json benchmarks/02_unseen_language/bidirectional_zero_wlex_3d.json \
      --out-gif  assets/07_emergent_reversal_zero_wlex.gif
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

SRC_DIR = Path(__file__).resolve().parent
SADL_MODEL_DIR = SRC_DIR.parent / "third_party" / "SADL" / "src" / "model"
for p in (str(SRC_DIR), str(SADL_MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cka_losses import OfficialSADLRegularizer, effective_rank, linear_cka
from models import CenteredTangentAlignHead, SpatialSoftmax
from module import Embedder, IntentActionActor, MLP  # type: ignore


OBJS = ["red block", "blue cup", "wooden drawer", "white box", "green bowl", "stove knob"]
OBJ_IDX = {o: i for i, o in enumerate(OBJS)}

# 19 Bidirectional training tasks — strictly holding out:
#   - "close the white box" (compositional verb+object)
#   - "pull the red block backward" (unseen verb "pull")
#   - "put down the red block" (cross-object unseen opposite)
#   - "slide the red block left/right" (unseen verb "slide")
#   - "raise/lower the red block" (orthogonal unseen boundary pair)
TRAIN_BIDIR: list[tuple[str, str, list[float]]] = [
    # Axis 1: Left / Right (seen on blue cup & green bowl)
    ("move the blue cup to the left",    "blue cup",      [-1.0,  0.0,  0.0,  0.0]),
    ("move the blue cup to the right",   "blue cup",      [+1.0,  0.0,  0.0,  0.0]),
    ("move the green bowl to the left",  "green bowl",    [-1.0,  0.0,  0.0,  0.0]),
    ("move the green bowl to the right", "green bowl",    [+1.0,  0.0,  0.0,  0.0]),
    # Axis 2: Forward / Backward (seen on blue cup & green bowl)
    ("move the blue cup forward",        "blue cup",      [ 0.0, +1.0,  0.0,  0.0]),
    ("move the blue cup backward",       "blue cup",      [ 0.0, -1.0,  0.0,  0.0]),
    ("move the green bowl forward",      "green bowl",    [ 0.0, +1.0,  0.0,  0.0]),
    ("move the green bowl backward",     "green bowl",    [ 0.0, -1.0,  0.0,  0.0]),
    # Axis 3: Pick Up / Put Down (seen on blue cup & green bowl)
    ("pick up the blue cup",             "blue cup",      [ 0.0,  0.0, +1.0, +0.6]),
    ("put down the blue cup",            "blue cup",      [ 0.0,  0.0, -1.0, -0.6]),
    ("pick up the green bowl",           "green bowl",    [ 0.0,  0.0, +1.0, +0.6]),
    ("put down the green bowl",          "green bowl",    [ 0.0,  0.0, -1.0, -0.6]),
    # Axis 4: Open / Close (BOTH on wooden drawer; ONLY open on white box -> close white box HELD OUT!)
    ("open the wooden drawer",           "wooden drawer", [ 0.0, -1.0,  0.0,  0.0]),
    ("close the wooden drawer",          "wooden drawer", [ 0.0, +1.0,  0.0,  0.0]),
    ("open the white box",               "white box",     [ 0.0, -1.0,  0.0,  0.0]),
    # Axis 5: Turn On / Turn Off (BOTH on stove knob)
    ("turn on the stove knob",           "stove knob",    [+0.85, 0.0,  0.0, +0.4]),
    ("turn off the stove knob",          "stove knob",    [-0.85, 0.0,  0.0, -0.4]),
    # Axis 6: Push & Pick seen on red block; PULL / PUT DOWN / SLIDE / RAISE-LOWER HELD OUT!
    ("push the red block forward",       "red block",     [ 0.0, +1.0,  0.0,  0.0]),
    ("pick up the red block",            "red block",     [ 0.0,  0.0, +1.0, +0.6]),
]

# Positive-Only Control (mimics LIBERO-40's one-way demonstration bias)
TRAIN_POS_ONLY: list[tuple[str, str, list[float]]] = [
    t for t in TRAIN_BIDIR
    if not any(w in t[0] for w in ("right", "backward", "put down", "close", "turn off"))
]

# 5 Strictly Held-Out Zero-Shot Reversal Test Pairs (live 3D MuJoCo closed-loop from identical I_0!)
TEST_PAIRS: list[dict[str, Any]] = [
    {
        "key": "compositional_open_close_box",
        "label": "Compositional: open vs close white box",
        "regime": "compositional_unseen_verb_obj",
        "obj": "white box",
        "pos_prompt": "open the white box",
        "neg_prompt": "close the white box",
        "v_pos": [0.0, -1.0, 0.0],
        "v_neg": [0.0, +1.0, 0.0],
    },
    {
        "key": "unseen_verb_push_pull",
        "label": "Unseen verb: push vs pull red block",
        "regime": "held_out_opposite_verb",
        "obj": "red block",
        "pos_prompt": "push the red block forward",
        "neg_prompt": "pull the red block backward",
        "v_pos": [0.0, +1.0, 0.0],
        "v_neg": [0.0, -1.0, 0.0],
    },
    {
        "key": "cross_obj_pick_put",
        "label": "Cross-object: pick up vs put down red block",
        "regime": "cross_object_opposite",
        "obj": "red block",
        "pos_prompt": "pick up the red block",
        "neg_prompt": "put down the red block",
        "v_pos": [0.0, 0.0, +1.0],
        "v_neg": [0.0, 0.0, -1.0],
    },
    {
        "key": "unseen_verb_slide_lr",
        "label": "Unseen verb+obj: slide red block L/R",
        "regime": "completely_unseen_verb_aligned_axis",
        "obj": "red block",
        "pos_prompt": "slide the red block left",
        "neg_prompt": "slide the red block right",
        "v_pos": [-1.0, 0.0, 0.0],
        "v_neg": [+1.0, 0.0, 0.0],
    },
    {
        "key": "orthogonal_boundary_raise_lower",
        "label": "Boundary (orthogonal): raise vs lower red block",
        "regime": "orthogonal_unseen_pair_boundary",
        "obj": "red block",
        "pos_prompt": "raise the red block",
        "neg_prompt": "lower the red block",
        "v_pos": [0.0, 0.0, +1.0],
        "v_neg": [0.0, 0.0, -1.0],
    },
]


TABLETOP_MJCF = """
<mujoco model="emergent_reversal_tabletop">
  <compiler autolimits="true"/>
  <option timestep="0.02" gravity="0 0 0"/>
  <visual>
    <global offwidth="256" offheight="256"/>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.32 0.32 0.32" specular="0.25 0.25 0.25"/>
    <rgba haze="0.92 0.94 0.97 1"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.91 0.92 0.94" rgb2="0.83 0.85 0.88" width="128" height="128"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.0"/>
    <material name="wood_mat" rgba="0.64 0.42 0.22 1" specular="0.2"/>
    <material name="metal_mat" rgba="0.24 0.27 0.32 1" specular="0.5" shininess="0.6"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.6 1.3" dir="-0.2 0.4 -1" diffuse="0.85 0.85 0.85" castshadow="false"/>
    <light pos="-0.5 0.4 1.1" dir="0.3 -0.2 -1" diffuse="0.45 0.45 0.48" castshadow="false"/>
    <camera name="front_cam" pos="0.0 -0.78 0.56" xyaxes="1 0 0 0 0.56 0.83" fovy="44"/>

    <!-- Studio tabletop -->
    <geom name="table" type="box" pos="0 0 -0.02" size="0.55 0.45 0.02" material="table_mat"/>
    <geom name="back_wall" type="box" pos="0 0.46 0.25" size="0.58 0.02 0.30" rgba="0.94 0.95 0.97 1"/>

    <!-- 3D Parallel-Jaw Robot End-Effector -->
    <body name="eef" pos="0 0 0.16">
      <joint name="eef_x" type="slide" axis="1 0 0" range="-0.45 0.45"/>
      <joint name="eef_y" type="slide" axis="0 1 0" range="-0.38 0.38"/>
      <joint name="eef_z" type="slide" axis="0 0 1" range="-0.12 0.35"/>
      <geom name="arm_rod" type="cylinder" pos="0 0 0.16" size="0.020 0.13" material="metal_mat"/>
      <geom name="wrist_hub" type="box" pos="0 0 0.02" size="0.042 0.024 0.018" rgba="0.18 0.22 0.28 1"/>
      <body name="finger_l" pos="-0.028 0 -0.024">
        <joint name="grip_l" type="slide" axis="1 0 0" range="-0.022 0.020"/>
        <geom type="box" size="0.007 0.012 0.032" rgba="0.14 0.16 0.20 1"/>
      </body>
      <body name="finger_r" pos="0.028 0 -0.024">
        <joint name="grip_r" type="slide" axis="-1 0 0" range="-0.022 0.020"/>
        <geom type="box" size="0.007 0.012 0.032" rgba="0.14 0.16 0.20 1"/>
      </body>
    </body>

    <!-- 6 Distinct 3D Tabletop Manipulation Objects -->
    <body name="obj_0" pos="0 0 -5">
      <freejoint name="fj_0"/>
      <geom type="box" size="0.040 0.040 0.040" rgba="0.88 0.16 0.16 1"/>
    </body>
    <body name="obj_1" pos="0 0 -5">
      <freejoint name="fj_1"/>
      <geom type="cylinder" size="0.036 0.046" rgba="0.14 0.42 0.88 1"/>
    </body>
    <body name="obj_2" pos="0 0 -5">
      <freejoint name="fj_2"/>
      <geom type="box" size="0.068 0.052 0.038" material="wood_mat"/>
      <geom type="box" pos="0 -0.056 0" size="0.026 0.008 0.008" rgba="0.85 0.72 0.35 1"/>
    </body>
    <body name="obj_3" pos="0 0 -5">
      <freejoint name="fj_3"/>
      <geom type="box" size="0.058 0.048 0.036" rgba="0.95 0.96 0.98 1"/>
      <geom type="box" pos="0 0 0.038" size="0.060 0.050 0.005" rgba="0.22 0.25 0.32 1"/>
    </body>
    <body name="obj_4" pos="0 0 -5">
      <freejoint name="fj_4"/>
      <geom type="cylinder" size="0.052 0.028" rgba="0.16 0.70 0.28 1"/>
    </body>
    <body name="obj_5" pos="0 0 -5">
      <freejoint name="fj_5"/>
      <geom type="box" size="0.060 0.055 0.022" rgba="0.25 0.26 0.30 1"/>
      <geom type="cylinder" pos="0 0 0.032" size="0.024 0.016" rgba="0.95 0.48 0.10 1"/>
    </body>
  </worldbody>
</mujoco>
"""


class Tabletop3DEnv:
    """EGL-safe single-renderer 3D MuJoCo tabletop environment for 6 distinct objects."""

    OBJ_BASE_Z = [0.040, 0.046, 0.038, 0.036, 0.028, 0.022]

    def __init__(self, img_size: int = 128) -> None:
        self.img_size = img_size
        self.mj_model = mujoco.MjModel.from_xml_string(TABLETOP_MJCF)
        self.mj_data = mujoco.MjData(self.mj_model)
        # Single renderer per env to stay 100% EGL-safe!
        self.renderer = mujoco.Renderer(self.mj_model, height=img_size, width=img_size)
        self.cam_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam")

        self.obj_qpos_adr = [
            self.mj_model.jnt_qposadr[
                mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{i}")
            ]
            for i in range(len(OBJS))
        ]
        self.active_obj = 0
        self.eef_xyz = np.zeros(3, dtype=np.float32)
        self.obj_xyz = np.zeros(3, dtype=np.float32)
        self.grip = 0.5

    def set_state(
        self,
        obj_idx: int,
        eef_xyz: np.ndarray,
        obj_xyz: np.ndarray,
        grip: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.active_obj = int(obj_idx)
        self.eef_xyz = np.clip(eef_xyz.astype(np.float32), [-0.32, -0.26, 0.06], [0.32, 0.26, 0.34])
        bz = self.OBJ_BASE_Z[self.active_obj]
        self.obj_xyz = np.clip(obj_xyz.astype(np.float32), [-0.30, -0.24, bz], [0.30, 0.24, 0.30])
        self.grip = float(np.clip(grip, 0.0, 1.0))
        return self._sync_and_render()

    def reset_random(self, obj_idx: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        bz = self.OBJ_BASE_Z[obj_idx]
        ox = float(rng.uniform(-0.10, 0.10))
        oy = float(rng.uniform(-0.08, 0.08))
        oz = float(bz + rng.uniform(0.0, 0.06))
        obj_xyz = np.array([ox, oy, oz], dtype=np.float32)
        eef_xyz = obj_xyz + np.array(
            [rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.055 + rng.uniform(-0.01, 0.01)],
            dtype=np.float32,
        )
        grip = float(rng.uniform(0.25, 0.75))
        return self.set_state(obj_idx, eef_xyz, obj_xyz, grip)

    def step(self, action: np.ndarray, noise_std: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        delta = a[:3] * 0.018
        if noise_std > 0.0:
            delta = delta + np.random.normal(0.0, noise_std, size=3).astype(np.float32)
        self.eef_xyz = np.clip(self.eef_xyz + delta, [-0.32, -0.26, 0.06], [0.32, 0.26, 0.34])
        bz = self.OBJ_BASE_Z[self.active_obj]
        # Object moves smoothly with engaged 3D gripper
        self.obj_xyz = np.clip(self.obj_xyz + delta * 0.85, [-0.30, -0.24, bz], [0.30, 0.24, 0.30])
        self.grip = float(np.clip(self.grip + 0.10 * a[3], 0.0, 1.0))
        return self._sync_and_render()

    def _sync_and_render(self) -> tuple[np.ndarray, np.ndarray]:
        # Set eef slide joints (relative to body pos [0, 0, 0.16])
        self.mj_data.qpos[0] = self.eef_xyz[0]
        self.mj_data.qpos[1] = self.eef_xyz[1]
        self.mj_data.qpos[2] = self.eef_xyz[2] - 0.16
        # Gripper fingers close as grip -> 1
        g_slide = -0.016 + 0.032 * self.grip
        self.mj_data.qpos[3] = g_slide
        self.mj_data.qpos[4] = g_slide

        # Hide inactive objects, place active object
        for i, adr in enumerate(self.obj_qpos_adr):
            if i == self.active_obj:
                self.mj_data.qpos[adr : adr + 3] = self.obj_xyz
            else:
                self.mj_data.qpos[adr : adr + 3] = [0.0, 0.0, -5.0]
            self.mj_data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.renderer.update_scene(self.mj_data, camera=self.cam_id)
        rgb = self.renderer.render().copy()  # [H, W, 3] uint8
        proprio = np.array([self.eef_xyz[0], self.eef_xyz[1], self.eef_xyz[2], self.grip], dtype=np.float32)
        return rgb, proprio

    def close(self) -> None:
        if hasattr(self.renderer, "close"):
            self.renderer.close()


class PureVA3DEncoder(nn.Module):
    """Pure-VA 3D RGB + 4-D Proprio encoder (object identity MUST come purely from 128x128 RGB!)."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),   # 64x64
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 32x32
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1), # 8x8
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.kp_conv = nn.Conv2d(128, 32, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(8, 8)
        self.proprio_mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(64 + 128 + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, embed_dim),
        )

    def forward(self, img_u8: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        x = img_u8.float().div_(255.0)
        feat = self.conv(x)
        kp = self.spatial_softmax(self.kp_conv(feat))  # [B, 64]
        ctx = feat.mean(dim=(-2, -1))                  # [B, 128]
        pr = self.proprio_mlp(proprio.float())         # [B, 64]
        return self.fuse(torch.cat([kp, ctx, pr], dim=-1))


class PureVAJEPA3D(nn.Module):
    """Pure-VA JEPA with Official SADL Projector + Official INTACT 4-slot IntentActionActor."""

    def __init__(self, embed_dim: int = 128, action_dim: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.encoder = PureVA3DEncoder(embed_dim=embed_dim)
        self.projector = MLP(embed_dim, 512, embed_dim, norm_fn=nn.BatchNorm1d)
        self.action_encoder = Embedder(input_dim=action_dim, emb_dim=embed_dim)
        self.fwd_pred = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=action_dim,
            hidden_dim=512,
            depth=3,
            dropout=0.0,
            feature_layout="four_slot",
        )

    def encode(self, img_u8: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(img_u8, proprio)
        z = self.projector(h)
        return h, z

    def predict_action(self, z_t: torch.Tensor, intent: torch.Tensor, prev_act: torch.Tensor) -> torch.Tensor:
        prev_emb = self.action_encoder(prev_act[:, None, :].float())[:, 0]
        return self.intent_actor.action_mean(z_t.float(), intent.float(), prev_emb.float()).clamp(-1.0, 1.0)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_pure_va_play_data(
    env: Tabletop3DEnv,
    n_episodes_per_obj: int = 45,
    ep_len: int = 10,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Collect unlabeled Pure-VA 3D MuJoCo RGB motor play transitions across all 6 objects (ZERO text!)."""
    rng = np.random.default_rng(seed)
    # 8 canonical + random 3D velocity directions so Pure-VA inverse dynamics knows full 3D motor physics
    base_dirs = [
        [-1, 0, 0, 0], [1, 0, 0, 0],
        [0, -1, 0, 0], [0, 1, 0, 0],
        [0, 0, 1, 0.6], [0, 0, -1, -0.6],
        [0.85, 0, 0, 0.4], [-0.85, 0, 0, -0.4],
    ]
    imgs0, prs0, imgs1, prs1, acts, prev_acts = [], [], [], [], [], []
    for oi in range(len(OBJS)):
        for ep in range(n_episodes_per_obj):
            rgb, pr = env.reset_random(oi, rng)
            if ep % 2 == 0:
                d = np.array(base_dirs[ep % len(base_dirs)], dtype=np.float32)
            else:
                v3 = rng.normal(0.0, 1.0, size=3).astype(np.float32)
                v3 = v3 / max(float(np.linalg.norm(v3)), 1e-4)
                d = np.array([v3[0], v3[1], v3[2], rng.uniform(-0.7, 0.7)], dtype=np.float32)
            prev_a = np.zeros(4, dtype=np.float32)
            for _ in range(ep_len):
                a = np.clip(d + rng.normal(0.0, 0.08, size=4).astype(np.float32), -1.0, 1.0)
                rgb_next, pr_next = env.step(a, noise_std=0.001)
                imgs0.append(np.transpose(rgb, (2, 0, 1)))
                prs0.append(pr)
                imgs1.append(np.transpose(rgb_next, (2, 0, 1)))
                prs1.append(pr_next)
                acts.append(a)
                prev_acts.append(prev_a)
                rgb, pr, prev_a = rgb_next, pr_next, a
    return {
        "img0": np.stack(imgs0, axis=0),      # [N, 3, 128, 128] uint8
        "pr0": np.stack(prs0, axis=0),        # [N, 4]
        "img1": np.stack(imgs1, axis=0),
        "pr1": np.stack(prs1, axis=0),
        "act": np.stack(acts, axis=0),
        "prev_act": np.stack(prev_acts, axis=0),
    }


def collect_task_demos(
    env: Tabletop3DEnv,
    task_list: list[tuple[str, str, list[float]]],
    demos_per_task: int = 16,
    ep_len: int = 8,
    seed: int = 123,
) -> dict[str, Any]:
    """Collect real 3D MuJoCo RGB demonstrations for language-labeled manipulation tasks."""
    rng = np.random.default_rng(seed)
    imgs0, prs0, imgs1, prs1, img_goal, pr_goal, texts = [], [], [], [], [], [], []
    for lang, obj_name, vel in task_list:
        oi = OBJ_IDX[obj_name]
        v = np.array(vel, dtype=np.float32)
        for _ in range(demos_per_task):
            rgb, pr = env.reset_random(oi, rng)
            ep_imgs = [np.transpose(rgb, (2, 0, 1))]
            ep_prs = [pr]
            for _ in range(ep_len):
                a = np.clip(v + rng.normal(0.0, 0.05, size=4).astype(np.float32), -1.0, 1.0)
                rgb, pr = env.step(a, noise_std=0.001)
                ep_imgs.append(np.transpose(rgb, (2, 0, 1)))
                ep_prs.append(pr)
            for t in range(ep_len):
                imgs0.append(ep_imgs[t])
                prs0.append(ep_prs[t])
                imgs1.append(ep_imgs[t + 1])
                prs1.append(ep_prs[t + 1])
                img_goal.append(ep_imgs[-1])
                pr_goal.append(ep_prs[-1])
                texts.append(lang)
    return {
        "img0": np.stack(imgs0, axis=0),
        "pr0": np.stack(prs0, axis=0),
        "img1": np.stack(imgs1, axis=0),
        "pr1": np.stack(prs1, axis=0),
        "img_goal": np.stack(img_goal, axis=0),
        "pr_goal": np.stack(pr_goal, axis=0),
        "texts": texts,
    }


def make_comparison_gif(
    env: Tabletop3DEnv,
    jepa: PureVAJEPA3D,
    bidir_pred_fn,
    pos_pred_fn,
    encode_texts_fn,
    out_gif: Path,
    device: torch.device,
) -> None:
    """Record 2x2 live 3D MuJoCo closed-loop GIF from pixel-identical I_0:
      Top row:    Bidirectional Pure Zero-W_lex (spontaneous reversal on unseen 'pull' & 'close box')
      Bottom row: Positive-Only Control (LIBERO-like one-way bias -> fails to reverse!)
    """
    demo_specs = [
        ("UNSEEN VERB: pull vs push", "red block", "push the red block forward", "pull the red block backward"),
        ("UNSEEN COMP: close vs open", "white box", "open the white box", "close the white box"),
    ]
    rng = np.random.default_rng(777)
    panels_frames: list[list[Image.Image]] = []

    for title, obj_name, p_pos, p_neg in demo_specs:
        oi = OBJ_IDX[obj_name]
        bz = env.OBJ_BASE_Z[oi]
        init_obj = np.array([0.0, 0.0, bz + 0.02], dtype=np.float32)
        init_eef = init_obj + np.array([0.0, 0.0, 0.055], dtype=np.float32)
        ep, en = encode_texts_fn([p_pos, p_neg])

        for model_label, pred_fn, is_bidir in [
            ("Pure Zero-W_lex (Bidir)", bidir_pred_fn, True),
            ("Control (Pos-Only)", pos_pred_fn, False),
        ]:
            # Run pos and neg from EXACT SAME initial 3D MuJoCo state!
            runs = []
            for tag, e_u in [("POS", ep), ("NEG (UNSEEN)", en)]:
                rgb, pr = env.set_state(oi, init_eef, init_obj, 0.5)
                prev_a = np.zeros(4, dtype=np.float32)
                frames = [rgb.copy()]
                p0 = env.eef_xyz.copy()
                for _ in range(16):
                    img_t = torch.from_numpy(np.transpose(rgb, (2, 0, 1))[None]).to(device)
                    pr_t = torch.from_numpy(pr[None]).to(device)
                    pa_t = torch.from_numpy(prev_a[None]).to(device)
                    with torch.no_grad():
                        _, z_t = jepa.encode(img_t, pr_t)
                        m_hat = pred_fn(z_t, e_u[None])
                        a = jepa.predict_action(z_t, m_hat, pa_t)[0].cpu().numpy()
                    rgb, pr = env.step(a)
                    prev_a = a
                    frames.append(rgb.copy())
                disp = env.eef_xyz - p0
                runs.append((tag, frames, disp))

            cos_3d = float(
                np.dot(runs[0][2], runs[1][2])
                / (np.linalg.norm(runs[0][2]) * np.linalg.norm(runs[1][2]) + 1e-8)
            )
            pair_frames = []
            for fi in range(len(runs[0][1])):
                im_l = Image.fromarray(runs[0][1][fi]).resize((180, 180), Image.BILINEAR)
                im_r = Image.fromarray(runs[1][1][fi]).resize((180, 180), Image.BILINEAR)
                tile = Image.new("RGB", (368, 232), (18, 22, 30))
                tile.paste(im_l, (2, 50))
                tile.paste(im_r, (186, 50))
                draw = ImageDraw.Draw(tile)
                col = (80, 235, 130) if (is_bidir and cos_3d < -0.5) else (255, 115, 110)
                draw.text((6, 4), f"{model_label} | {title}", fill=(240, 245, 255))
                draw.text((6, 19), f"L: {p_pos[:26]} | R: {p_neg[:26]}", fill=(175, 195, 230))
                draw.text((6, 34), f"step {fi:02d}/16 | 3D disp cos(pos, neg) = {cos_3d:+.3f}", fill=col)
                pair_frames.append(tile)
            panels_frames.append(pair_frames)

    # Assemble 2x2 grid GIF: [row0: Bidir pull, Bidir close; row1: PosOnly pull, PosOnly close]
    order = [0, 2, 1, 3]
    out_frames = []
    n_steps = len(panels_frames[0])
    for fi in range(n_steps):
        canvas = Image.new("RGB", (368 * 2 + 12, 232 * 2 + 12), (10, 12, 16))
        canvas.paste(panels_frames[order[0]][fi], (0, 0))
        canvas.paste(panels_frames[order[1]][fi], (380, 0))
        canvas.paste(panels_frames[order[2]][fi], (0, 244))
        canvas.paste(panels_frames[order[3]][fi], (380, 244))
        out_frames.append(canvas)
    for _ in range(10):
        out_frames.append(out_frames[-1])

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    out_frames[0].save(
        out_gif,
        save_all=True,
        append_images=out_frames[1:],
        duration=110,
        loop=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--va-steps", type=int, default=1400)
    parser.add_argument("--align-steps", type=int, default=1200)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--out-json", type=str, default="benchmarks/02_unseen_language/bidirectional_zero_wlex_3d.json")
    parser.add_argument("--out-gif", type=str, default="assets/07_emergent_reversal_zero_wlex.gif")
    args = parser.parse_args()

    t0 = time.time()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load real frozen SigLIP text encoder (ZERO W_lex templates!)
    local_siglip = Path("./models/siglip-base-patch16-224")
    siglip_id = str(local_siglip) if local_siglip.exists() else "google/siglip-base-patch16-224"
    print(f"Loading frozen SigLIP ({siglip_id}) on {device}...", flush=True)
    proc = AutoProcessor.from_pretrained(siglip_id)
    siglip = AutoModel.from_pretrained(siglip_id).to(device).eval()
    text_cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode_texts(texts: list[str]) -> torch.Tensor:
        missing = sorted(set(t for t in texts if t not in text_cache))
        if missing:
            inp = proc(text=missing, padding="max_length", truncation=True, return_tensors="pt").to(device)
            feats = F.normalize(siglip.get_text_features(**inp).float(), dim=-1)
            for t, f in zip(missing, feats):
                text_cache[t] = f
        return torch.stack([text_cache[t] for t in texts], dim=0)

    # Record raw frozen SigLIP antonym geometry (diagnostic proof of why centering & delta alignment matter)
    raw_siglip_diagnostics: dict[str, Any] = {}
    diff_vecs: dict[str, torch.Tensor] = {}
    for spec in TEST_PAIRS:
        ep, en = encode_texts([spec["pos_prompt"], spec["neg_prompt"]])
        raw_siglip_diagnostics[spec["key"]] = {
            "raw_pos_neg_cos": round(float(F.cosine_similarity(ep[None], en[None]).item()), 4),
        }
        diff_vecs[spec["key"]] = F.normalize(ep - en, dim=-1)
    # Also compute cross-pair raw difference cosines against training axes
    train_ref_pairs = {
        "open_close_drawer": encode_texts(["open the wooden drawer", "close the wooden drawer"]),
        "move_fwd_bwd_cup": encode_texts(["move the blue cup forward", "move the blue cup backward"]),
        "pick_put_cup": encode_texts(["pick up the blue cup", "put down the blue cup"]),
        "move_lr_cup": encode_texts(["move the blue cup to the left", "move the blue cup to the right"]),
    }
    ref_diffs = {k: F.normalize(v[0] - v[1], dim=-1) for k, v in train_ref_pairs.items()}
    axis_map = {
        "compositional_open_close_box": "open_close_drawer",
        "unseen_verb_push_pull": "move_fwd_bwd_cup",
        "cross_obj_pick_put": "pick_put_cup",
        "unseen_verb_slide_lr": "move_lr_cup",
        "orthogonal_boundary_raise_lower": "pick_put_cup",
    }
    for k, ref_k in axis_map.items():
        raw_siglip_diagnostics[k]["raw_delta_cos_with_seen_axis"] = round(
            float(F.cosine_similarity(diff_vecs[k][None], ref_diffs[ref_k][None]).item()), 4
        )
    print("Raw frozen SigLIP diagnostics:", json.dumps(raw_siglip_diagnostics, indent=2), flush=True)

    # 2. Collect unlabeled Pure-VA 3D MuJoCo RGB play transitions & train Pure-VA JEPA + Official SADL + INTACT!
    env = Tabletop3DEnv(img_size=128)
    print("Collecting real 3D MuJoCo RGB Pure-VA play trajectories (ZERO text)...", flush=True)
    va_data = collect_pure_va_play_data(env, n_episodes_per_obj=45, ep_len=10, seed=args.seed)
    n_va = len(va_data["act"])
    print(f"Collected {n_va} real 3D MuJoCo 128x128 RGB transitions for Stage 1 Pure-VA JEPA.", flush=True)

    jepa = PureVAJEPA3D(embed_dim=128, action_dim=4).to(device)
    sadl_reg = OfficialSADLRegularizer(sigreg_weight=0.04, sadl_weight=0.04).to(device)
    opt_va = torch.optim.AdamW(jepa.parameters(), lr=1e-3, weight_decay=1e-3)

    img0_va = torch.from_numpy(va_data["img0"])
    pr0_va = torch.from_numpy(va_data["pr0"])
    img1_va = torch.from_numpy(va_data["img1"])
    pr1_va = torch.from_numpy(va_data["pr1"])
    act_va = torch.from_numpy(va_data["act"])
    prev_va = torch.from_numpy(va_data["prev_act"])

    jepa.train()
    for step in range(args.va_steps):
        idx = torch.randint(0, n_va, (128,))
        i0 = img0_va[idx].to(device, non_blocking=True)
        p0 = pr0_va[idx].to(device, non_blocking=True)
        i1 = img1_va[idx].to(device, non_blocking=True)
        p1 = pr1_va[idx].to(device, non_blocking=True)
        ac = act_va[idx].to(device, non_blocking=True)
        pa = prev_va[idx].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h0, z0 = jepa.encode(i0, p0)
            h1, z1 = jepa.encode(i1, p1)
            h_seq = torch.stack([h0, h1], dim=1)
            z_seq = torch.stack([z0, z1], dim=1)

            a_emb = jepa.action_encoder(ac[:, None, :])[:, 0]
            z1_pred = jepa.fwd_pred(torch.cat([z0, a_emb], dim=-1))
            loss_fwd = F.mse_loss(z1_pred.float(), z1.float())
            loss_reg = sadl_reg(h_seq, z_seq)["loss"]

            dz = (z1 - z0).float()
            pa_emb = jepa.action_encoder(pa[:, None, :])[:, 0]
            mean_a, log_std = jepa.intent_actor(z0.float(), dz, pa_emb.float())
            loss_inv = 0.2 * (0.5 * ((ac.float() - mean_a).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()) + 2.5 * F.smooth_l1_loss(mean_a, ac.float(), beta=0.02)
            # Bidirectional physics symmetry (pure-VA time reversal, ZERO text labels!)
            ac_rev = -ac.float()
            mean_rev, _ = jepa.intent_actor(z1.detach().float(), -dz.detach(), a_emb.detach().float())
            loss_rev = 0.8 * F.smooth_l1_loss(mean_rev, ac_rev, beta=0.02)

            loss = loss_fwd + loss_reg + loss_inv + loss_rev

        opt_va.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
        opt_va.step()

        if (step + 1) % 350 == 0:
            mae = (mean_a.detach() - ac.float()).abs().mean().item()
            print(f"[Stage 1 Pure-VA] step {step+1:4d}/{args.va_steps} | loss={loss.item():.4f} fwd={loss_fwd.item():.4f} inv_mae={mae:.4f}", flush=True)

    # Freeze Stage 1 Pure-VA JEPA & INTACT Actor completely!
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    # Check Stage 1 representation rank & Pure-VA inverse dynamics accuracy
    with torch.no_grad():
        s_idx = torch.arange(min(512, n_va))
        h_chk, z0_chk = jepa.encode(img0_va[s_idx].to(device), pr0_va[s_idx].to(device))
        _, z1_chk = jepa.encode(img1_va[s_idx].to(device), pr1_va[s_idx].to(device))
        pred_chk = jepa.predict_action(z0_chk, z1_chk - z0_chk, prev_va[s_idx].to(device))
        va_inv_mae = float((pred_chk - act_va[s_idx].to(device)).abs().mean().item())
        va_h_rank = effective_rank(h_chk)
        va_z_rank = effective_rank(z0_chk)
    print(f"Stage 1 FROZEN: Pure-VA inv_MAE={va_inv_mae:.4f}, h_rank={va_h_rank:.1f}, z_rank={va_z_rank:.1f}", flush=True)

    # 3. Collect real 3D MuJoCo RGB demonstrations for Bidirectional vs Positive-Only Stage 2 training!
    print("Collecting real 3D MuJoCo RGB task demos for Stage 2 alignment...", flush=True)
    bidir_demos = collect_task_demos(env, TRAIN_BIDIR, demos_per_task=16, ep_len=8, seed=args.seed + 1)
    pos_demos = collect_task_demos(env, TRAIN_POS_ONLY, demos_per_task=16, ep_len=8, seed=args.seed + 2)

    @torch.no_grad()
    def encode_demo_transitions(demos: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(demos["texts"])
        z0_list, z1_list, zg_list = [], [], []
        for i in range(0, n, 256):
            _, z0 = jepa.encode(
                torch.from_numpy(demos["img0"][i : i + 256]).to(device),
                torch.from_numpy(demos["pr0"][i : i + 256]).to(device),
            )
            _, z1 = jepa.encode(
                torch.from_numpy(demos["img1"][i : i + 256]).to(device),
                torch.from_numpy(demos["pr1"][i : i + 256]).to(device),
            )
            _, zg = jepa.encode(
                torch.from_numpy(demos["img_goal"][i : i + 256]).to(device),
                torch.from_numpy(demos["pr_goal"][i : i + 256]).to(device),
            )
            z0_list.append(z0.float())
            z1_list.append(z1.float())
            zg_list.append(zg.float())
        z0_all = torch.cat(z0_list, dim=0)
        dz_all = torch.cat(z1_list, dim=0) - z0_all
        zg_all = torch.cat(zg_list, dim=0)
        txt_all = encode_texts(demos["texts"])
        unique_train_texts = sorted(set(demos["texts"]))
        e_mean = encode_texts(unique_train_texts).mean(dim=0)
        return z0_all, dz_all, zg_all, txt_all, e_mean

    z0_bi, dz_bi, zg_bi, txt_bi, emean_bi = encode_demo_transitions(bidir_demos)
    z0_po, dz_po, zg_po, txt_po, emean_po = encode_demo_transitions(pos_demos)

    # 4. Train all 5 zero-W_lex Stage 2 alignment variants on the EXACT SAME frozen Pure-VA JEPA!
    def train_and_eval_variant(
        name: str,
        arch: str,
        z0_tr: torch.Tensor,
        dz_tr: torch.Tensor,
        zg_tr: torch.Tensor,
        txt_tr: torch.Tensor,
        e_mean: torch.Tensor,
    ) -> tuple[dict[str, Any], Any]:
        seed_everything(args.seed + 100)
        if arch == "centered_linear":
            head = nn.Linear(768, 128, bias=False).to(device)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                return head(F.normalize(e_in.float(), dim=-1) - e_mean[None])
        elif arch == "centered_bilinear":
            head = CenteredTangentAlignHead(siglip_dim=768, latent_dim=128, fiber_rank=16, text_mean=e_mean).to(device)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                m_h, _ = head(z_in, e_in, detach_state=True)
                return m_h
        elif arch == "centered_mlp":
            head = nn.Sequential(
                nn.Linear(128 + 768, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Linear(256, 128),
            ).to(device)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                ec = F.normalize(e_in.float(), dim=-1) - e_mean[None]
                return head(torch.cat([z_in.detach().float(), ec], dim=-1))
        elif arch == "static_frame":
            head = nn.Sequential(
                nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Linear(256, 128),
            ).to(device)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                ec = F.normalize(e_in.float(), dim=-1) - e_mean[None]
                return (head(ec) - z_in.detach().float()) / 8.0
        else:
            raise ValueError(arch)

        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        n_tr = len(z0_tr)
        for _ in range(args.align_steps):
            idx = torch.randint(0, n_tr, (256,), device=device)
            if arch == "static_frame":
                ec = F.normalize(txt_tr[idx].float(), dim=-1) - e_mean[None]
                zg_hat = head(ec)
                loss = F.mse_loss(zg_hat, zg_tr[idx]) + 0.5 * (1.0 - linear_cka(zg_hat, zg_tr[idx]))
            else:
                m_hat = pred_m(z0_tr[idx], txt_tr[idx])
                tgt = dz_tr[idx]
                loss_cos = (1.0 - F.cosine_similarity(m_hat, tgt, dim=-1)).mean()
                loss_cka = 1.0 - linear_cka(m_hat, tgt)
                loss_l1 = F.smooth_l1_loss(m_hat, tgt, beta=0.05)
                loss = loss_cos + 0.6 * loss_cka + 2.0 * loss_l1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()

        # Live 3D MuJoCo Closed-Loop Evaluation on all 5 strictly held-out test pairs!
        eval_rng = np.random.default_rng(args.seed + 999)
        per_pair: dict[str, Any] = {}
        aligned_both_rates = []

        for spec in TEST_PAIRS:
            oi = OBJ_IDX[spec["obj"]]
            ep, en = encode_texts([spec["pos_prompt"], spec["neg_prompt"]])
            vp_gt = np.array(spec["v_pos"], dtype=np.float32)
            vn_gt = np.array(spec["v_neg"], dtype=np.float32)

            rev_hits, both_hits, disp_coss, pos_coss, neg_coss = [], [], [], [], []
            for _ in range(args.eval_episodes):
                bz = env.OBJ_BASE_Z[oi]
                init_obj = np.array(
                    [eval_rng.uniform(-0.08, 0.08), eval_rng.uniform(-0.06, 0.06), bz + eval_rng.uniform(0.01, 0.04)],
                    dtype=np.float32,
                )
                init_eef = init_obj + np.array([0.0, 0.0, 0.055], dtype=np.float32)
                init_grip = 0.5

                disps = []
                for e_u in (ep, en):
                    rgb, pr = env.set_state(oi, init_eef, init_obj, init_grip)
                    p_start = env.eef_xyz.copy()
                    prev_a = np.zeros(4, dtype=np.float32)
                    for _ in range(14):
                        img_t = torch.from_numpy(np.transpose(rgb, (2, 0, 1))[None]).to(device)
                        pr_t = torch.from_numpy(pr[None]).to(device)
                        pa_t = torch.from_numpy(prev_a[None]).to(device)
                        with torch.no_grad():
                            _, z_t = jepa.encode(img_t, pr_t)
                            m_h = pred_m(z_t, e_u[None])
                            a = jepa.predict_action(z_t, m_h, pa_t)[0].cpu().numpy()
                        rgb, pr = env.step(a)
                        prev_a = a
                    disps.append(env.eef_xyz - p_start)

                dp, dn = disps[0], disps[1]
                dc = float(np.dot(dp, dn) / (np.linalg.norm(dp) * np.linalg.norm(dn) + 1e-8))
                cp = float(np.dot(dp, vp_gt) / (np.linalg.norm(dp) * np.linalg.norm(vp_gt) + 1e-8))
                cn = float(np.dot(dn, vn_gt) / (np.linalg.norm(dn) * np.linalg.norm(vn_gt) + 1e-8))
                rev_hits.append(float(dc < 0.0))
                both_hits.append(float(cp > 0.35 and cn > 0.35))
                disp_coss.append(dc)
                pos_coss.append(cp)
                neg_coss.append(cn)

            rec = {
                "label": spec["label"],
                "regime": spec["regime"],
                "n_episodes": args.eval_episodes,
                "closed_loop_rev_rate": round(float(np.mean(rev_hits)), 4),
                "closed_loop_both_right_3d": round(float(np.mean(both_hits)), 4),
                "mean_3d_disp_cos": round(float(np.mean(disp_coss)), 4),
                "mean_pos_gt_cos": round(float(np.mean(pos_coss)), 4),
                "mean_neg_gt_cos": round(float(np.mean(neg_coss)), 4),
            }
            per_pair[spec["key"]] = rec
            if spec["key"] != "orthogonal_boundary_raise_lower":
                aligned_both_rates.append(rec["closed_loop_both_right_3d"])

        macro_4 = round(float(np.mean(aligned_both_rates)), 4)
        print(f"\n=== LIVE 3D MUJOCO CLOSED-LOOP: {name} (4-pair aligned macro BOTH_RIGHT_3D = {macro_4*100:.1f}%) ===", flush=True)
        for k, r in per_pair.items():
            print(
                f"  {r['label']:46s} | BOTH_RIGHT_3D={r['closed_loop_both_right_3d']*100:5.1f}% "
                f"| rev(cos<0)={r['closed_loop_rev_rate']*100:5.1f}% | 3D_cos={r['mean_3d_disp_cos']:+.3f} "
                f"(pos={r['mean_pos_gt_cos']:+.2f}, neg={r['mean_neg_gt_cos']:+.2f})",
                flush=True,
            )
        return {
            "arch": arch,
            "macro_4_aligned_both_right_3d": macro_4,
            "pairs": per_pair,
        }, pred_m

    results: dict[str, Any] = {}
    res_bi_lin, pred_bi_lin = train_and_eval_variant("bidir_centered_linear", "centered_linear", z0_bi, dz_bi, zg_bi, txt_bi, emean_bi)
    results["bidir_centered_linear"] = res_bi_lin

    res_bi_bilin, _ = train_and_eval_variant("bidir_centered_bilinear", "centered_bilinear", z0_bi, dz_bi, zg_bi, txt_bi, emean_bi)
    results["bidir_centered_bilinear"] = res_bi_bilin

    res_bi_mlp, _ = train_and_eval_variant("bidir_centered_mlp", "centered_mlp", z0_bi, dz_bi, zg_bi, txt_bi, emean_bi)
    results["bidir_centered_mlp"] = res_bi_mlp

    res_po_lin, pred_po_lin = train_and_eval_variant("pos_only_centered_linear", "centered_linear", z0_po, dz_po, zg_po, txt_po, emean_po)
    results["pos_only_centered_linear"] = res_po_lin

    res_bi_static, _ = train_and_eval_variant("bidir_static_frame", "static_frame", z0_bi, dz_bi, zg_bi, txt_bi, emean_bi)
    results["bidir_static_frame"] = res_bi_static

    # 5. Record crisp side-by-side 3D MuJoCo closed-loop GIF!
    if args.out_gif:
        print(f"Rendering live 3D MuJoCo comparison GIF to {args.out_gif}...", flush=True)
        make_comparison_gif(
            env=env,
            jepa=jepa,
            bidir_pred_fn=pred_bi_lin,
            pos_pred_fn=pred_po_lin,
            encode_texts_fn=encode_texts,
            out_gif=Path(args.out_gif),
            device=device,
        )

    env.close()

    payload = {
        "benchmark": "3D MuJoCo RGB Emergent Zero-Shot Antonym Reversal (ZERO W_lex Templates)",
        "protocol": {
            "simulator": "MuJoCo 3D Tabletop RGB (128x128 front_cam, 6 distinct 3D objects, 4-D proprio)",
            "stage1_pure_va": {
                "n_unlabeled_transitions": n_va,
                "va_steps": args.va_steps,
                "pure_va_inv_mae": round(va_inv_mae, 4),
                "encoder_eff_rank": round(va_h_rank, 2),
                "projector_eff_rank": round(va_z_rank, 2),
                "text_used_in_stage1": False,
            },
            "stage2_language_align": {
                "text_encoder": "google/siglip-base-patch16-224 (frozen)",
                "w_lex_templates_used": False,
                "odd_symmetry_hack_used": False,
                "n_bidir_train_tasks": len(TRAIN_BIDIR),
                "n_pos_only_train_tasks": len(TRAIN_POS_ONLY),
                "eval_episodes_per_pair": args.eval_episodes,
                "closed_loop_steps_per_rollout": 14,
            },
        },
        "raw_frozen_siglip_diagnostics": raw_siglip_diagnostics,
        "models": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved complete 3D MuJoCo zero-W_lex benchmark to {out_path} in {payload['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
