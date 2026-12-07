"""Seedlings that sprout in the trays set out on the nursery bench (visual time-lapse, like the mist).

One sprout per cell: a stem and two seed leaves, each a mocap body. They wait under the floor; when the nursery
loader has set the trays out and the boom has misted them, they start inside the growing mix of each tray, push up
through the vermiculite and open their leaves. Tray positions are the commanded bench slots (no privileged state).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import campus_layout as L
import handoff as H
import seedline as S

STEM_H, LEAF_L = 0.028, 0.020
SURFACE = H.BENCH_Z + S.CAP_TOP + 0.0015          # top of the vermiculite cover of a tray on the bench
RISE_T, DELAY_T = 3.4, 2.8                         # seconds a sprout takes; latest start
TOTAL_T = RISE_T + DELAY_T


def _cells() -> list[tuple[float, float, float]]:
  """World (x, y, yaw) of every cell of the three bench slots."""
  yaw = L.zone_yaw("propagate")
  out = []
  for v in H.SLOT_V:
    for i in range(S.NX):
      for j in range(S.NY):
        cx, cy = S.cell_xy(i, j)
        x, y = L.zone_point("propagate", H.LANE_U + cx, v + cy)
        out.append((x, y, yaw))
  return out


def add_sprouts(spec: mujoco.MjSpec, world, stem_mesh: str | None, leaf_mesh: str | None, stem_mat: str, leaf_mat: str) -> int:
  kw = dict(mass=0.0, contype=0, conaffinity=0, group=1)
  for n in range(len(_cells())):
    for part in ("stem", "la", "lb"):
      b = world.add_body(name=f"sprout{n}_{part}", pos=[0, 0, -1.0], mocap=True)
      if part == "stem":
        if stem_mesh:
          b.add_geom(name=f"sprout{n}_stem_g", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=stem_mesh, material=stem_mat, **kw)
        else:
          b.add_geom(name=f"sprout{n}_stem_g", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, STEM_H], size=[0.0012], material=stem_mat, **kw)
      elif leaf_mesh:
        b.add_geom(name=f"sprout{n}_{part}_g", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=leaf_mesh, material=leaf_mat, **kw)
      else:
        b.add_geom(name=f"sprout{n}_{part}_g", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=[LEAF_L * 0.55, 0, 0], size=[LEAF_L / 2, 0.0042, 0.0008], material=leaf_mat, **kw)
  return len(_cells())


class Sprouts:
  def __init__(self, model: mujoco.MjModel) -> None:
    cells = _cells()
    ids = []
    for n in range(len(cells)):
      row = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"sprout{n}_{p}") for p in ("stem", "la", "lb")]
      if min(row) < 0:
        break
      ids.append([int(model.body_mocapid[b]) for b in row])
    self.ok = len(ids) == len(cells) and bool(ids)
    if not self.ok:
      return
    self.ids = np.array(ids)
    n = len(ids)
    rng = np.random.default_rng(41)
    c = np.array(cells)
    self.x = c[:, 0] + rng.uniform(-0.004, 0.004, n)
    self.y = c[:, 1] + rng.uniform(-0.004, 0.004, n)
    self.yaw = c[:, 2] + rng.uniform(0, 2 * math.pi, n)
    self.delay = rng.uniform(0.0, DELAY_T, n)
    self.height = rng.uniform(0.78, 1.0, n)            # how far each one gets out of the mix
    self.open = np.radians(rng.uniform(12.0, 30.0, n))  # final leaf angle above horizontal

  def park(self, data: mujoco.MjData) -> None:
    """Out of sight under the floor (the trays they grew in have moved on down the bench)."""
    if self.ok:
      data.mocap_pos[self.ids.reshape(-1), 2] = -1.0

  def update(self, data: mujoco.MjData, tau: float) -> None:
    """tau: seconds since sprouting started."""
    if not self.ok:
      return
    g = np.clip((tau - self.delay) / RISE_T, 0.0, 1.0)
    up = np.clip(g / 0.7, 0.0, 1.0); up = up * up * (3 - 2 * up)
    op = np.clip((g - 0.45) / 0.55, 0.0, 1.0); op = op * op * (3 - 2 * op)
    hidden = SURFACE - (STEM_H + LEAF_L + 0.002)
    base = hidden + (SURFACE - 0.003 - hidden + (self.height - 1.0) * STEM_H * 0.5) * up
    th = -(math.radians(86.0) * (1 - op) + self.open * op)          # leaf pitch: straight up when folded
    pos, quat = data.mocap_pos, data.mocap_quat
    for k in range(3):
      pos[self.ids[:, k], 0] = self.x
      pos[self.ids[:, k], 1] = self.y
    pos[self.ids[:, 0], 2] = base
    pos[self.ids[:, 1], 2] = base + STEM_H
    pos[self.ids[:, 2], 2] = base + STEM_H
    for k, yaw in ((0, self.yaw), (1, self.yaw), (2, self.yaw + math.pi)):
      cz, sz = np.cos(yaw / 2), np.sin(yaw / 2)
      cy, sy = (np.cos(th / 2), np.sin(th / 2)) if k else (np.ones_like(th), np.zeros_like(th))
      # qz(yaw) * qy(th)
      quat[self.ids[:, k], 0] = cz * cy
      quat[self.ids[:, k], 1] = -sz * sy
      quat[self.ids[:, k], 2] = cz * sy
      quat[self.ids[:, k], 3] = sz * cy
