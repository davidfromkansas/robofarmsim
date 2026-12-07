"""Plants that bend and grow in the simulation (visual-only bodies, real joint dynamics).

Two things live here:

* Sway: leafy side shoots on the Care-zone vine rows hang on passive, spring-damped hinge joints with a
  tiny mass and no collisions. `LivingPlants.pre_step` applies a small travelling "HVAC breeze" torque to
  those joints (qfrc_applied), so the foliage breathes with real second-order dynamics.
* Growth: five lettuce heads on the Growth Lab bench in the Grow zone replay five weeks of growth. MuJoCo
  cannot rescale a mesh at run time, so each head is a crown that telescopes up out of its net pot on a
  slide joint, carrying leaves that unfold from a closed bud on hinge joints. Position actuators follow a
  growth curve; neighbouring heads are a week apart, so the bench always shows every stage.

Meshes come from `blender/build_plants_pack.py` (assets/packs/plants). Without the pack nothing is added.
Environment: ROBOFARM_GROWTH_PERIOD = seconds for a full seedling-to-harvest cycle (default 40; "demo"
filming can use 20), ROBOFARM_BREEZE = breeze strength multiplier (default 1, 0 = still air).
"""
from __future__ import annotations

import math
import os
from typing import Any

import mujoco
import numpy as np

import campus as _campus
import campus_layout as L

HINGE, SLIDE, MESH = mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtGeom.mjGEOM_MESH

BED_U, BED_V = 2.7, -4.72            # Growth Lab bench in zone-local Grow coordinates (long axis along u)
BED_TOP = 0.80
POD_X = (-0.68, -0.34, 0.0, 0.34, 0.68)
LEAVES_PER_HEAD = 7
CROWN_DROP = 0.17                     # how far the crown sits inside the channel before it emerges
E_CLOSED = 1.50                       # leaf elevation in the bud (rad)
SWAY_PER_ROW = 4
SWAY_STIFF, SWAY_DAMP, SWAY_INERTIA = 0.09, 0.012, 2.2e-3   # ~1 Hz, lightly damped


def _quat_z(a: float) -> list[float]:
  return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def _quat_mul(a, b):
  w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
  return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
          w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def add_living_plants(spec: mujoco.MjSpec, world, rng: np.random.Generator | None = None) -> dict[str, Any]:
  """Adds the swaying shoots and the time-lapse heads. Uses its own generator so it never shifts station layouts."""
  man = _campus.register_pack(spec, "plants")
  if not man:
    return {}
  rng = np.random.default_rng(20261205)
  groups: dict[str, list] = {}
  for me in man["meshes"]:
    groups.setdefault(me["group"], []).append(me)

  def attach(body, group: str, name: str, scale: float | None = None, pos=(0, 0, 0), quat=(1, 0, 0, 0)) -> None:
    for me in groups.get(group, []):
      mesh = f"{me['name']}_mesh"
      if scale is not None:               # scaled copies of the leaf meshes (each leaf of a head has its own size)
        key = f"{me['name']}_s{int(round(scale * 1000))}_mesh"
        if not any(m.name == key for m in spec.meshes):
          src = next(m for m in spec.meshes if m.name == mesh)
          cp = spec.add_mesh(name=key, file=src.file, scale=[scale, scale, scale])
          cp.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
          cp.maxhullvert = 12
        mesh = key
      body.add_geom(name=f"{name}_{me['material'].replace('cp_', '')}", type=MESH, meshname=mesh, material=me["material"],
                    pos=[float(v) for v in pos], quat=[float(v) for v in quat], mass=0.0, contype=0, conaffinity=0, group=2)

  def light_body(body, mass: float, inertia: float, ipos=(0.1, 0.0, 0.0)) -> None:
    body.mass = mass
    body.ipos = [float(v) for v in ipos]
    body.inertia = [inertia, inertia, inertia]
    body.explicitinertial = True
    body.gravcomp = 1.0

  info: dict[str, Any] = {"sway": 0, "heads": 0}
  # ---- swaying side shoots on the outer faces of the two outer vine rows (clear of the rail-cart aisle) ----
  n_spray = sum(1 for g in groups if g.startswith("lp_spray"))
  if n_spray:
    k = 0
    for u, out in ((L.VINE_ROWS_U[0], -1.0), (L.VINE_ROWS_U[-1], 1.0)):
      for v in np.linspace(L.VINE_V0 + 0.5, L.VINE_V1 - 0.5, SWAY_PER_ROW):
        for z in (rng.uniform(1.5, 1.9), rng.uniform(2.4, 2.9)):
          x, y = L.zone_point("care", u + out * 0.04, float(v) + rng.uniform(-0.25, 0.25))
          yaw = L.zone_yaw("care", (0.0 if out > 0 else math.pi) + rng.uniform(-0.5, 0.5))
          b = world.add_body(name=f"lp_sway{k}", pos=[x, y, z], quat=_quat_z(yaw))
          light_body(b, 0.03, SWAY_INERTIA)
          b.add_joint(name=f"lp_sway{k}_nod", type=HINGE, axis=[0, 1, 0], stiffness=SWAY_STIFF, damping=SWAY_DAMP, range=[-0.6, 0.6])
          b.add_joint(name=f"lp_sway{k}_swing", type=HINGE, axis=[0, 0, 1], stiffness=SWAY_STIFF * 1.4, damping=SWAY_DAMP, range=[-0.6, 0.6])
          attach(b, f"lp_spray{k % n_spray}", f"lp_sway{k}")
          k += 1
    info["sway"] = k
  # ---- Growth Lab: bench + five time-lapse heads ------------------------------------------------------------
  if "lp_bed" in groups and "lp_leaf0" in groups:
    bx, by = L.zone_point("grow", BED_U, BED_V)
    byaw = L.zone_yaw("grow", 0.0)
    bed = world.add_body(name="lp_bed", pos=[bx, by, 0.0], quat=_quat_z(byaw))
    for me in groups["lp_bed"]:
      bed.add_geom(name=f"cp_lp_bed_{me['material'].replace('cp_', '')}", type=MESH, meshname=f"{me['name']}_mesh", material=me["material"],
                   mass=0.0, contype=0, conaffinity=0, group=2)
    for h, px in enumerate(POD_X):
      red = h == 3
      crown = bed.add_body(name=f"lp_head{h}", pos=[px, 0.0, BED_TOP + 0.012])
      light_body(crown, 0.05, 4e-4, (0, 0, 0.03))
      crown.add_joint(name=f"lp_head{h}_rise", type=SLIDE, axis=[0, 0, 1], range=[-CROWN_DROP, 0.0], damping=4.0)
      a = spec.add_actuator(name=f"lp_head{h}_rise", target=f"lp_head{h}_rise", trntype=mujoco.mjtTrn.mjTRN_JOINT)
      a.set_to_position(kp=60.0, dampratio=1.0)
      a.ctrllimited = True
      a.ctrlrange = [-CROWN_DROP, 0.0]
      attach(crown, "lp_heart1" if red else "lp_heart0", f"lp_head{h}_heart", scale=0.035)
      a0 = rng.uniform(0, 6.28)
      for i in range(LEAVES_PER_HEAD):
        f = i / (LEAVES_PER_HEAD - 1)                     # 0 = youngest inner leaf .. 1 = oldest outer leaf
        az = a0 + i * 2.39996 + rng.uniform(-0.15, 0.15)
        size = round((0.085 + 0.085 * f) * rng.uniform(0.92, 1.08), 3)
        lf = crown.add_body(name=f"lp_head{h}_leaf{i}", pos=[0.006 * math.cos(az), 0.006 * math.sin(az), 0.004 * (1 - f)], quat=_quat_z(az))
        light_body(lf, 0.004, 3e-5, (0.5 * size, 0, 0))
        # +angle lifts the blade: rotation about -y of the leaf frame
        lf.add_joint(name=f"lp_head{h}_leaf{i}_fold", type=HINGE, axis=[0, -1, 0], range=[-0.1, 1.6], damping=0.004, stiffness=0.0)
        act = spec.add_actuator(name=f"lp_head{h}_leaf{i}_fold", target=f"lp_head{h}_leaf{i}_fold", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=0.08, dampratio=1.0)
        act.ctrllimited = True
        act.ctrlrange = [-0.1, 1.6]
        attach(lf, f"lp_leaf{(4 + i % 2) if red else (i + h) % 4}", f"lp_head{h}_leaf{i}", scale=size)
    info["heads"] = len(POD_X)
  return info


def _smooth(x: float) -> float:
  x = min(1.0, max(0.0, x))
  return x * x * (3.0 - 2.0 * x)


class LivingPlants:
  """Drives the breeze and the growth curve. Call pre_step every step (FleetController does)."""

  def __init__(self, model: mujoco.MjModel) -> None:
    self.model = model
    try:
      period = float(os.environ.get("ROBOFARM_GROWTH_PERIOD", "40"))
    except ValueError:
      period = 40.0
    self.period = max(4.0, period)
    try:
      self.breeze = float(os.environ.get("ROBOFARM_BREEZE", "1"))
    except ValueError:
      self.breeze = 1.0
    self.sway: list[tuple[int, float, float]] = []       # (dof address, phase from position, gain)
    self.heads: list[dict[str, Any]] = []
    k = 0
    while True:
      j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"lp_sway{k}_nod")
      if j < 0:
        break
      b = model.jnt_bodyid[j]
      x, y, _ = model.body_pos[b]
      ph = 0.55 * x + 0.35 * y                          # the gust front sweeps across the zone
      self.sway.append((int(model.jnt_dofadr[j]), ph, 1.0))
      j2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"lp_sway{k}_swing")
      self.sway.append((int(model.jnt_dofadr[j2]), ph + 1.3, 0.8))
      k += 1
    h = 0
    while True:
      a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"lp_head{h}_rise")
      if a < 0:
        break
      leaves = []
      i = 0
      while True:
        al = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"lp_head{h}_leaf{i}_fold")
        if al < 0:
          break
        leaves.append(al)
        i += 1
      self.heads.append({"rise": a, "leaves": leaves})
      h += 1
    self.enabled = bool(self.sway or self.heads)
    self.rate = None                     # callable -> growth speed from the grow lights (growlights.py); None = 1
    self.age_t = 0.0                     # growth clock: sim seconds scaled by the light-driven growth speed
    self._last_t = None

  # -- growth curve ----------------------------------------------------------------------------------------------
  def stage(self, h: int, t: float) -> float:
    """Age of head h in [0, 1): heads are a fifth of a cycle apart, the first one the youngest."""
    n = max(len(self.heads), 1)
    return (t / self.period + h / n) % 1.0

  def targets(self, h: int, t: float) -> tuple[float, list[float]]:
    """(crown height, leaf elevations) for head h. Age 0.92..1 is the harvest: the head folds and is pulled down."""
    g = self.stage(h, t)
    n = len(self.heads[h]["leaves"])
    if g > 0.92:
      w = _smooth((g - 0.92) / 0.08)
      grow = 1.0 - w
    else:
      grow = g / 0.92
    rise = -CROWN_DROP * (1.0 - _smooth(grow / 0.35))                 # the crown emerges during the first third
    out = []
    for i in range(n):
      f = i / max(n - 1, 1)                                           # oldest (outer) leaves open first and widest
      start = 0.12 + 0.55 * (1.0 - f)
      opened = _smooth((grow - start) / 0.4)
      e_open = 0.22 + 0.95 * (1.0 - f) ** 1.3                         # outer leaf lies low, heart leaves stay cupped
      out.append(E_CLOSED + (e_open - E_CLOSED) * opened)
    return rise, out

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.enabled:
      return
    t = float(data.time)
    if self.breeze > 0.0:
      # slow swell + faster flutter + an occasional stronger gust, travelling across the rows
      gust = 0.6 + 0.4 * math.sin(0.23 * t) + 0.5 * max(0.0, math.sin(0.11 * t + 1.0)) ** 4
      for adr, ph, gain in self.sway:
        tau = SWAY_STIFF * gain * self.breeze * gust * (0.16 * math.sin(2.1 * t - ph) + 0.07 * math.sin(5.3 * t - 1.7 * ph))
        data.qfrc_applied[adr] = tau
    if self._last_t is None or t < self._last_t:
      self.age_t = t
    else:
      self.age_t += (t - self._last_t) * (self.rate() if self.rate else 1.0)
    self._last_t = t
    for h, hd in enumerate(self.heads):
      rise, elev = self.targets(h, self.age_t)
      data.ctrl[hd["rise"]] = rise
      for al, e in zip(hd["leaves"], elev):
        data.ctrl[al] = e

  def initialize_pose(self, data: mujoco.MjData) -> None:
    """Start every head at its own age (set before the first step, like the rest of the fleet)."""
    m = self.model
    for h, hd in enumerate(self.heads):
      rise, elev = self.targets(h, 0.0)
      data.qpos[m.jnt_qposadr[m.actuator_trnid[hd["rise"], 0]]] = rise
      data.ctrl[hd["rise"]] = rise
      for al, e in zip(hd["leaves"], elev):
        data.qpos[m.jnt_qposadr[m.actuator_trnid[al, 0]]] = e
        data.ctrl[al] = e
