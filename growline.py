"""Propagate -> Grow hand-off: a tray of grown seedlings rides the cart to the grow racks and is shelved.

  a real tray of grown seedlings waits at the far end of the first nursery bench (same shell as the seed trays)
  -> the nursery loader (handoff.py, rail extended along the whole bench) fetches it and sets it on the cart
  -> the AMR carries the cart past the front of the nursery to a pick-up station in front of rack A,
     turns on the spot so the tray faces the shuttle aisle and sets the cart down
  -> rack shuttle 0 reaches over with its telescopic tray gripper (two stages, hook fingers like the other
     tray handlers), lifts the tray off the cart, travels and lifts to the shelf slot, reaches into the rack
     and sets the tray down on the flood tray.

Physical and actuator driven like handoff.py: the tray is only ever moved by contact (hook ledges under its
rim lips, cart deck, shelf). The controller uses commanded positions and time only.
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

import campus_layout as L
import handoff as H
import seedline as S

BOX = mujoco.mjtGeom.mjGEOM_BOX
MESH = mujoco.mjtGeom.mjGEOM_MESH
SLIDE = mujoco.mjtJoint.mjJNT_SLIDE

TL, TW, TH, FLANGE = S.TL, S.TW, S.TH, S.FLANGE

# nursery side
MAT_V = H.MAT_V                               # the waiting tray of grown seedlings (Propagate v, lane H.LANE_U)
# grow side (Grow zone-local u, v)
RACK_U = L.GROW_RACKS[0][0]                   # rack A
AISLE_U = L.GROW_SHUTTLE_AISLES[0]
HOME_V = L.GROW_RACKS[0][1]                   # shuttle run = 0 here
STATION_V = -1.90                             # cart stop in front of rack A (tray centre at RACK_U)
TIER = 2
SLOT_DV = -1.63                               # shelf slot along the rack, relative to HOME_V (lettuce rows 1, 2 are left out there)


def shelf_z(tier: int) -> float:
  """Top of the flood-tray ribs a tray sits on."""
  return L.RACK_BASE_Z + tier * L.RACK_PITCH + 0.021


SHELF_Z = shelf_z(TIER)
# shuttle 1 (the other aisle) keeps moving a real tray between these two shelf slots: (rack u, tier, v relative to HOME_V)
S1_SLOTS = ((L.GROW_RACKS[2][0], 1, -1.63), (L.GROW_RACKS[3][0], 3, -0.27))
REACH = RACK_U - AISLE_U                      # total telescopic reach to the rack / station centre line
CAR_Z0 = 0.45                                 # shuttle car origin height with lift = 0 (fleet.py)
FORK_Z = 0.26                                 # gripper head origin above the car origin
HOOK_DROP = -0.13                             # hook ledge tops below the head origin
RUN_MIN = STATION_V - HOME_V - 0.10
DRIVE_T = 20.0
SPIN_T = 3.5
# growth time-lapse on the shelf (visual): leaves per plant, blade lengths of the two leaf meshes, timing
N_LEAF = 5
LEAF_LEN = (0.088, 0.060)
RISE_T, DELAY_T = 4.2, 2.6
GROW_T = RISE_T + DELAY_T + 0.4
LEAVE_V = -3.55                                # where the cart heads once the grown tray is back on it


def _path_table(n: int = 400) -> np.ndarray:
  """(n, 3) table of x, y, yaw along the cart run from the nursery park to the grow pick-up station."""
  from scipy.interpolate import CubicSpline
  x0, y0, h0 = H.nursery_park()
  gy = L.zone_yaw("grow")
  pts = [(x0, y0), L.zone_point("propagate", -1.0, -3.62), L.zone_point("propagate", 1.6, -3.70), L.zone_point("propagate", 3.15, -4.05),
         L.zone_point("grow", RACK_U, -3.45), L.zone_point("grow", RACK_U, STATION_V)]
  p = np.array(pts, float)
  s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
  h1 = gy + math.pi / 2
  cs = CubicSpline(s, p, bc_type=((1, (math.cos(h0), math.sin(h0))), (1, (math.cos(h1), math.sin(h1)))))
  # resample by true arc length
  ss = np.linspace(0.0, s[-1], 4 * n)
  q = cs(ss)
  arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
  su = np.interp(np.linspace(0.0, arc[-1], n), arc, ss)
  q, d = cs(su), cs(su, 1)
  yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
  yaw += h0 - yaw[0]
  return np.column_stack([q, yaw])


def station() -> tuple[float, float, float]:
  x, y = L.zone_point("grow", RACK_U, STATION_V)
  return x, y, L.zone_yaw("grow")


def _qz(yaw: float) -> list[float]:
  return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _add_tray(world, name: str, pos, yaw: float, P) -> None:
  """Free-body tray of grown seedlings: the seed-tray shell (rim lips for the hooks) with a visual fill."""
  tb = world.add_body(name=name, pos=list(pos), quat=_qz(yaw))
  tb.add_freejoint(name=f"{name}_free")
  th = 0.004
  shell = dict(material="sl_tray", contype=1, conaffinity=3, friction=[1.1, 0.01, 0.002], condim=4)
  mesh_t = P(tb, "sl_tray", f"{name}_v")
  P(tb, "gt_fill", f"{name}_fill")
  grp = 3 if mesh_t else 0
  tb.add_geom(name=f"{name}_bot", type=BOX, pos=[0, 0, th / 2], size=[TL / 2, TW / 2, th / 2], mass=0.45, solref=[0.015, 1.0], group=grp, **shell)
  for nm, p, sz in (("n", [0, TW / 2 - th / 2, TH / 2], [TL / 2, th / 2, TH / 2]), ("s", [0, -TW / 2 + th / 2, TH / 2], [TL / 2, th / 2, TH / 2]),
                    ("e", [TL / 2 - th / 2, 0, TH / 2], [th / 2, TW / 2, TH / 2]), ("w", [-TL / 2 + th / 2, 0, TH / 2], [th / 2, TW / 2, TH / 2])):
    tb.add_geom(name=f"{name}_{nm}", type=BOX, pos=p, size=sz, mass=0.03, group=grp, **shell)
  for sg in (-1, 1):
    tb.add_geom(name=f"{name}_lip{sg}", type=BOX, pos=[0, sg * (TW / 2 + 0.0075), TH - 0.002], size=[TL / 2, 0.0075, 0.002], mass=0.01, group=grp, **shell)
  tb.add_geom(name=f"{name}_flange", type=BOX, pos=[-TL / 2 - FLANGE / 2, 0, TH - 0.002], size=[FLANGE / 2, TW / 2, 0.002], mass=0.01, group=grp, **shell)


def _add_gripper(spec, car, s: int, P) -> None:
  """Two-stage telescopic tray gripper with hook fingers on the lift car of shuttle `s` (frame: car, x = reach)."""
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  n = f"shuttle{s}"
  if not P(car, "gs_bridge", f"{n}_bridge"):
    for sg in (-1, 1):
      car.add_geom(name=f"{n}_cheek{sg}", type=BOX, pos=[0, sg * 0.235, 0.16], size=[0.18, 0.006, 0.15], material="sl_white", **vis)
    car.add_geom(name=f"{n}_top", type=BOX, pos=[0, 0, 0.31], size=[0.25, 0.241, 0.012], material="sl_white", **vis)
  mid = car.add_body(name=f"{n}_mid", pos=[0, 0, FORK_Z])
  mid.add_joint(name=f"{n}_reach", type=SLIDE, axis=[1, 0, 0], range=[-0.62, 0.62], damping=60.0)
  S._inertial(mid, 2.0, (0.7, 0.3, 0.03)); mid.gravcomp = 1.0
  S._pos(spec, f"{n}_reach", f"{n}_reach", 1500.0, -0.62, 0.62)
  if not P(mid, "gs_mid", f"{n}_mid_v"):
    mid.add_geom(name=f"{n}_mid_g", type=BOX, pos=[0, 0, 0.026], size=[0.35, 0.13, 0.008], material="sl_steel", **vis)
  hd = mid.add_body(name=f"{n}_fork", pos=[0, 0, 0])
  hd.add_joint(name=f"{n}_reach2", type=SLIDE, axis=[1, 0, 0], range=[-0.62, 0.62], damping=60.0)
  S._inertial(hd, 2.0, (0.4, 0.4, 0.05)); hd.gravcomp = 1.0
  S._pos(spec, f"{n}_reach2", f"{n}_reach2", 1500.0, -0.62, 0.62)
  if not P(hd, "gs_head", f"{n}_head_v"):
    hd.add_geom(name=f"{n}_head_g", type=BOX, pos=[0, 0, 0.0], size=[0.21, 0.20, 0.010], material="sl_white", **vis)
  for sg, nm in ((1, "l"), (-1, "r")):
    fb = hd.add_body(name=f"{n}_hook_{nm}", pos=[0, sg * (TW / 2 + 0.035 + 0.004), 0])
    fb.add_joint(name=f"{n}_hook_{nm}", type=SLIDE, axis=[0, -sg, 0], range=[0.0, 0.020], damping=20.0)
    S._inertial(fb, 0.2, (0.2, 0.02, 0.1)); fb.gravcomp = 1.0
    fb.add_geom(name=f"{n}_hook_{nm}_plate", type=BOX, pos=[0, 0, HOOK_DROP + 0.012], size=[0.11, 0.004, 0.022], material="sl_steel",
                friction=[0.6, 0.005, 0.001], **col)
    for ex in (-1, 1):
      fb.add_geom(name=f"{n}_hook_{nm}_arm{ex}", type=BOX, pos=[ex * 0.085, 0, HOOK_DROP / 2 + 0.012], size=[0.012, 0.004, -HOOK_DROP / 2 - 0.012], material="sl_steel", **vis)
    fb.add_geom(name=f"{n}_hook_{nm}_ledge", type=BOX, pos=[0, -sg * 0.010, HOOK_DROP - 0.003], size=[0.11, 0.006, 0.003], material="sl_rubber",
                friction=[1.5, 0.01, 0.001], **col)
    S._pos(spec, f"{n}_hook_{nm}", f"{n}_hook_{nm}", 1500.0, 0.0, 0.020, force=25.0)


def add_growline(spec: mujoco.MjSpec, world, car, pack=None, leaf_meshes=(), car1=None) -> dict[str, Any]:
  """Adds the tray of grown seedlings, the landing pads and the tray gripper on shuttle 0's lift car (`car`)."""
  S._materials(spec)
  P = pack or (lambda *a, **k: False)
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  hid = dict(group=3, rgba=[0, 0, 0, 0])
  pyaw, gyaw = L.zone_yaw("propagate"), L.zone_yaw("grow")

  # ---- tray of grown seedlings on the nursery bench (free body, same shell as the seed trays) -------------
  x, y = L.zone_point("propagate", H.LANE_U, MAT_V)
  _add_tray(world, "gt_tray", [x, y, H.BENCH_Z + 0.001], pyaw, P)
  # a second tray of the same batch stays on the bench (visual only)
  x2, y2 = L.zone_point("propagate", H.LANE_U, MAT_V + 0.37)
  if P(world, "sl_tray", "cp_gt_tray_b", pos=(x2, y2, H.BENCH_Z), quat=_qz(pyaw)):
    P(world, "gt_fill", "cp_gt_tray_b_fill", pos=(x2, y2, H.BENCH_Z), quat=_qz(pyaw))

  # ---- landing pads (the bench and the rack are visual meshes) ----------------------------------------------
  world.add_geom(name="gl_benchpad", type=BOX, pos=[x, y, H.BENCH_Z - 0.01], quat=_qz(pyaw), size=[TL / 2 + 0.06, TW / 2 + 0.06, 0.01],
                 friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)
  sx, sy = L.zone_point("grow", RACK_U, HOME_V + SLOT_DV)
  world.add_geom(name="gl_shelfpad", type=BOX, pos=[sx, sy, SHELF_Z - 0.008], quat=_qz(gyaw), size=[TL / 2 + 0.07, TW / 2 + 0.07, 0.008],
                 friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)

  # ---- telescopic tray grippers on both shuttles; shuttle 1 keeps moving a real tray between two shelves ----
  _add_gripper(spec, car, 0, P)
  if car1 is not None:
    _add_gripper(spec, car1, 1, P)
    for k, (ru, tier, dv) in enumerate(S1_SLOTS):
      px, py = L.zone_point("grow", ru, HOME_V + dv)
      z = shelf_z(tier)
      world.add_geom(name=f"gl_shelfpad_b{k}", type=BOX, pos=[px, py, z - 0.008], quat=_qz(gyaw), size=[TL / 2 + 0.07, TW / 2 + 0.07, 0.008],
                     friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)
      if k == 0:
        _add_tray(world, "gt_tray_s1", [px, py, z + 0.001], gyaw, P)
  # ---- leaves that grow out of the shelved tray (visual only: mocap bodies in group 1, see GrowthFX) --------
  kw = dict(mass=0.0, contype=0, conaffinity=0, group=1)
  for n in range(S.NX * S.NY * N_LEAF):
    q = 0 if n % N_LEAF < 3 else 1
    b = world.add_body(name=f"gh_leaf{n}", pos=[0, 0, -1.0], mocap=True)
    if len(leaf_meshes) == 2 and leaf_meshes[q][0]:
      b.add_geom(name=f"gh_leaf{n}_g", type=MESH, meshname=leaf_meshes[q][0], material=leaf_meshes[q][1], **kw)
    else:
      b.add_geom(name=f"gh_leaf{n}_g", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=[LEAF_LEN[q] / 2, 0, 0], size=[LEAF_LEN[q] / 2, LEAF_LEN[q] * 0.38, 0.002], rgba=[0.3, 0.7, 0.22, 1], **kw)
  return {"station": station()}


class GrowthFX:
  """Time-lapse growth of the shelved seedlings into lettuce heads: every leaf is a mocap body that slides out of
  the growing mix along its own blade and leans outward as it comes. The leaves ride with the tray body afterwards
  (purely visual: they have no mass and touch nothing)."""

  def __init__(self, model: mujoco.MjModel) -> None:
    n = S.NX * S.NY * N_LEAF
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"gh_leaf{k}") for k in range(n)]
    self.tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gt_tray")
    self.ok = min(ids) >= 0 and self.tray >= 0
    if not self.ok:
      return
    self.ids = np.array([int(model.body_mocapid[b]) for b in ids])
    rng = np.random.default_rng(57)
    cell = np.array([S.cell_xy(i, j) for i in range(S.NX) for j in range(S.NY)])
    self.base = np.zeros((n, 3))
    self.base[:, :2] = np.repeat(cell, N_LEAF, axis=0) + rng.uniform(-0.005, 0.005, (n, 2))
    self.base[:, 2] = S.CAP_TOP + 0.004
    k = np.tile(np.arange(N_LEAF), S.NX * S.NY)
    plant = np.repeat(np.arange(S.NX * S.NY), N_LEAF)
    outer = k < 3
    a0 = rng.uniform(0, 2 * math.pi, S.NX * S.NY)[plant]
    self.yaw = a0 + np.where(outer, k * 2.094, (k - 3) * math.pi + 1.0) + rng.uniform(-0.3, 0.3, n)
    self.len = np.where(outer, LEAF_LEN[0], LEAF_LEN[1])
    self.elev = np.radians(np.where(outer, rng.uniform(16, 34, n), rng.uniform(48, 66, n)))
    pd = rng.uniform(0.0, DELAY_T * 0.7, S.NX * S.NY)[plant]
    self.delay = pd + np.where(outer, 0.0, DELAY_T * 0.3) + rng.uniform(0, 0.25, n)

  def update(self, data: mujoco.MjData, tau: float) -> None:
    """tau: seconds since growth started."""
    if not self.ok:
      return
    g = np.clip((tau - self.delay) / RISE_T, 0.0, 1.0)
    out = g * g * (3 - 2 * g)
    e = math.radians(78.0) + (self.elev - math.radians(78.0)) * np.clip((g - 0.25) / 0.75, 0.0, 1.0) ** 1.5
    ca, sa, ce, se = np.cos(self.yaw), np.sin(self.yaw), np.cos(e), np.sin(e)
    d = np.column_stack([ca * ce, sa * ce, se])
    loc = self.base + ((out - 1.0) * self.len)[:, None] * d
    R = data.xmat[self.tray].reshape(3, 3)
    data.mocap_pos[self.ids] = data.xpos[self.tray] + loc @ R.T
    # q = q_tray * qz(yaw) * qy(-e)
    cz, sz, cy, sy = np.cos(self.yaw / 2), np.sin(self.yaw / 2), np.cos(-e / 2), np.sin(-e / 2)
    w1, x1, y1, z1 = cz * cy, -sz * sy, cz * sy, sz * cy
    w0, x0, y0, z0 = data.xquat[self.tray]
    data.mocap_quat[self.ids] = np.column_stack([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                                                 w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])


class GrowController:
  """Timed, actuator-only script that follows the Seed -> Propagate hand-off. Shares the hand-off's command
  table for the AMR and the nursery loader (the hand-off controller keeps writing those), and takes shuttle 0
  over from the fleet's idle loop once the cart is on its way."""

  SH = ("shuttle0_run", "shuttle0_lift", "shuttle0_reach", "shuttle0_reach2", "shuttle0_hook_l", "shuttle0_hook_r")

  def __init__(self, model: mujoco.MjModel, handoff) -> None:
    self.m = model
    self.h = handoff
    self.ok = bool(handoff.ok) and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "shuttle0_reach2") >= 0
    self.stage = "wait"
    self.owns_shuttle = False
    if not self.ok:
      return
    self.a = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.SH}
    self.cmd = handoff.cmd
    self.dt = model.opt.timestep
    self.path = _path_table()
    self.fx = GrowthFX(model)
    self._tau = None                       # seconds since the shelved tray started growing
    self._data = None
    self._gen = self._script()

  def _wait(self, sec: float):
    for _ in range(max(1, int(sec / self.dt))):
      yield

  def _move(self, sec: float, **targets: float):
    if "reach" in targets:                       # both telescopic stages share the travel
      r = targets.pop("reach")
      pre = "shuttle1" if "shuttle1_run" in self.cmd and "amr_x" not in self.cmd else "shuttle0"
      targets[f"{pre}_reach"] = targets[f"{pre}_reach2"] = r / 2
    start = {k: self.cmd.get(k, 0.0) for k in targets}
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      u = i / n
      sm = u * u * u * (10 - 15 * u + 6 * u * u)
      for k, v in targets.items():
        self.cmd[k] = start[k] + (v - start[k]) * sm
      yield

  @staticmethod
  def _lift(z_world: float) -> float:
    """Shuttle lift that puts the hook ledge tops at world height z."""
    return z_world - HOOK_DROP - FORK_Z - CAR_Z0

  def _script(self):
    h = self.h
    while h.stage != "done":
      yield
    yield from self._wait(1.0)
    # ---- nursery loader: fetch the tray of grown seedlings and set it on the cart ----
    self.stage = "fetch"
    lip_b = H.BENCH_Z + TH - 0.004
    lip_c = H.DECK_Z + TH - 0.004
    yield from self._move(2.2, nu_v=MAT_V, nu_z=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.5, nu_z=h._z(lip_b - 0.004))
    yield from self._move(0.5, nu_hook_l=0.019, nu_hook_r=0.019)
    yield from self._wait(0.2)
    yield from self._move(1.5, nu_z=0.0)
    self.stage = "to_cart"
    yield from self._move(7.0, nu_v=H.PARK_V)
    yield from self._wait(0.4)
    yield from self._move(1.5, nu_z=h._z(lip_c - 0.003))
    yield from self._move(0.5, nu_hook_l=0.0, nu_hook_r=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.0, nu_z=0.0)
    yield from self._move(2.0, nu_v=H.SLOT_V[0] + 0.25)
    # ---- AMR: carry the cart to the grow racks; shuttle 0 comes to meet it ----
    self.stage = "lift"
    yield from self._move(2.0, amr_lift=H.LIFT_UP)
    yield from self._wait(0.5)
    self.stage = "drive"
    for k in self.SH:
      self.cmd[k] = float(self._data.ctrl[self.a[k]])
    self.owns_shuttle = True
    z_over = self._lift(lip_c + 0.20)                      # hooks well above the cart posts
    sh = self._move(6.0, shuttle0_run=STATION_V - HOME_V, shuttle0_lift=z_over, reach=0.0, shuttle0_hook_l=0.0, shuttle0_hook_r=0.0)
    n = max(1, int(DRIVE_T / self.dt))
    for i in range(1, n + 1):
      u = i / n
      f = u * u * u * (10 - 15 * u + 6 * u * u) * (len(self.path) - 1)
      j = min(int(f), len(self.path) - 2)
      x, y, yaw = self.path[j] + (self.path[j + 1] - self.path[j]) * (f - j)
      self.cmd.update(amr_x=float(x), amr_y=float(y), amr_yaw=float(yaw))
      next(sh, None)
      yield
    yield from self._wait(0.5)
    self.stage = "turn"
    yield from self._move(SPIN_T, amr_yaw=self.cmd["amr_yaw"] - math.pi / 2)
    yield from self._wait(0.8)
    self.stage = "set_down"
    yield from self._move(2.0, amr_lift=0.0)
    yield from self._wait(0.8)
    # ---- shuttle 0: take the tray off the cart and shelve it ----
    self.stage = "pick"
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.6, shuttle0_lift=self._lift(lip_c - 0.004))
    yield from self._move(0.5, shuttle0_hook_l=0.019, shuttle0_hook_r=0.019)
    yield from self._wait(0.2)
    yield from self._move(1.8, shuttle0_lift=z_over)
    yield from self._move(3.0, reach=0.0)
    self.stage = "to_shelf"
    lip_s = SHELF_Z + TH - 0.004
    yield from self._move(4.0, shuttle0_run=SLOT_DV, shuttle0_lift=self._lift(lip_s + 0.05))
    yield from self._wait(0.4)
    self.stage = "shelve"
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.2, shuttle0_lift=self._lift(lip_s - 0.003))
    yield from self._move(0.5, shuttle0_hook_l=0.0, shuttle0_hook_r=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.0, shuttle0_lift=self._lift(lip_s + 0.07))
    yield from self._move(3.0, reach=0.0)
    # ---- the seedlings grow into heads under the lights (time-lapse) ----
    self.stage = "grow"
    t0 = float(self._data.time)
    while float(self._data.time) - t0 < GROW_T:
      self._tau = float(self._data.time) - t0
      yield
    self._tau = 1e3
    # ---- shuttle 0: take the grown tray off the shelf and set it back on the cart ----
    self.stage = "unshelve"
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.2, shuttle0_lift=self._lift(lip_s - 0.004))
    yield from self._move(0.5, shuttle0_hook_l=0.019, shuttle0_hook_r=0.019)
    yield from self._wait(0.2)
    yield from self._move(1.0, shuttle0_lift=self._lift(lip_s + 0.05))
    yield from self._move(3.0, reach=0.0)
    self.stage = "to_station"
    yield from self._move(4.0, shuttle0_run=STATION_V - HOME_V, shuttle0_lift=z_over)
    yield from self._wait(0.4)
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.8, shuttle0_lift=self._lift(lip_c - 0.003))
    yield from self._move(0.5, shuttle0_hook_l=0.0, shuttle0_hook_r=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.6, shuttle0_lift=z_over)
    yield from self._move(3.0, reach=0.0)
    # ---- AMR: carry the grown tray off towards the next stage ----
    self.stage = "depart"
    yield from self._move(2.0, amr_lift=H.LIFT_UP)
    yield from self._wait(0.4)
    yield from self._move(SPIN_T, amr_yaw=self.cmd["amr_yaw"] - math.pi / 2)
    x, y = L.zone_point("grow", RACK_U, LEAVE_V)
    yield from self._move(5.0, amr_x=x, amr_y=y)
    self.stage = "done"
    while True:
      yield

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    self._data = data
    next(self._gen)
    if self.owns_shuttle:
      for n, i in self.a.items():
        data.ctrl[i] = self.cmd[n]
    if self._tau is not None:
      self.fx.update(data, self._tau)


class ShuttleLoop:
  """Shuttle 1: moves a real tray back and forth between two shelf slots, forever (timed, actuator only)."""

  def __init__(self, model: mujoco.MjModel) -> None:
    names = ("shuttle1_run", "shuttle1_lift", "shuttle1_reach", "shuttle1_reach2", "shuttle1_hook_l", "shuttle1_hook_r")
    self.a = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names}
    self.ok = min(self.a.values()) >= 0
    self.m = model
    self.dt = model.opt.timestep
    aisle = L.GROW_SHUTTLE_AISLES[1]
    self.slots = [(ru - aisle, shelf_z(tier) + TH - 0.004, dv) for ru, tier, dv in S1_SLOTS]      # reach, lip height, run
    r, lip, dv = self.slots[0]
    self.cmd = {n: 0.0 for n in names}
    self.cmd.update(shuttle1_run=dv, shuttle1_lift=GrowController._lift(lip + 0.07))
    self._gen = self._script()

  _wait = GrowController._wait
  _move = GrowController._move

  def _script(self):
    L_ = GrowController._lift
    k = 0
    yield from self._wait(3.0)
    while True:
      (r0, lip0, dv0), (r1, lip1, dv1) = self.slots[k], self.slots[1 - k]
      yield from self._move(3.0, reach=r0)
      yield from self._move(1.2, shuttle1_lift=L_(lip0 - 0.004))
      yield from self._move(0.5, shuttle1_hook_l=0.019, shuttle1_hook_r=0.019)
      yield from self._wait(0.2)
      yield from self._move(1.0, shuttle1_lift=L_(lip0 + 0.05))
      yield from self._move(3.0, reach=0.0)
      yield from self._move(5.0, shuttle1_run=dv1, shuttle1_lift=L_(lip1 + 0.05))
      yield from self._wait(0.4)
      yield from self._move(3.0, reach=r1)
      yield from self._move(1.2, shuttle1_lift=L_(lip1 - 0.003))
      yield from self._move(0.5, shuttle1_hook_l=0.0, shuttle1_hook_r=0.0)
      yield from self._wait(0.3)
      yield from self._move(1.0, shuttle1_lift=L_(lip1 + 0.07))
      yield from self._move(3.0, reach=0.0)
      yield from self._wait(5.0)
      k = 1 - k

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    next(self._gen)
    for n, i in self.a.items():
      data.ctrl[i] = self.cmd[n]

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    for n in ("shuttle1_run", "shuttle1_lift"):
      data.qpos[self.m.joint(n).qposadr[0]] = self.cmd[n]
      data.ctrl[self.a[n]] = self.cmd[n]
