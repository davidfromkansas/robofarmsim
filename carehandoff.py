"""Propagate -> Care hand-off: young vine plants ride a cart to the vine house and an arm plants them in Row 1.

  a fourth germination cart (`gc_cart4`, with its own AMR `amr4_*`) waits behind the grow convoy at the nursery,
  loaded with two vine starts (rockwool blocks with a young tomato plant, free bodies)
  -> once the convoy has left, the AMR lifts the cart and drives it along the Loop end of the Grow zone into
     the Care zone, parking it beside the head of Row 1
  -> the transplanter (a column robot on the outer side of Row 1: yaw, lift, reach and a vacuum pad) lifts the
     blocks off the cart deck one by one and sets them on the substrate slab at the head of the row, where two
     plant spots were left free for them.

Everything is physical and actuator driven, like the grow hand-off (handoff.py, growline.py): the cart rides on
the lift plate, the blocks ride by friction and are carried by the pad's adhesion. The controller uses only its
own commanded positions and time (no ground-truth body poses). It runs once (first round); the new plants stay in
the row.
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
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
CAP = mujoco.mjtGeom.mjGEOM_CAPSULE
ELL = mujoco.mjtGeom.mjGEOM_ELLIPSOID

Q4 = (-5.4, -5.45)                    # cart 4 queue spot at the nursery (Propagate u, v), behind cart 3
PARK = (-3.95, -3.35)                 # cart centre at the head of Row 1 (Care u, v); heading +u
ROW_U = L.VINE_ROWS_U[0]              # Row 1 (tomato)
SLOTS_V = (L.VINE_V0 + 0.25, L.VINE_V0 + 0.71)   # the two plant spots left free at the head of Row 1 (bl_zones.vine_row)
SLAB_TOP = L.VINE_GUTTER_Z + 0.079    # top of the substrate slab in the gutter
BASE = (-4.0, -2.5)                   # transplanter column (Care u, v), outside Row 1
BLOCK = 0.095                         # rockwool block edge
DECK_X = (0.12, -0.12)                # block centres along the cart deck (cart-local x)
PAD_OFF = (0.0, 0.0)                  # pad grips the block centre (the stem sits 25 mm off-centre)
DRIVE_T = 40.0
GO_DELAY = 16.0
LIFT_LO, LIFT_HI = 0.70, 1.60
R_LO, R_HI = 0.30, 1.05


def _qz(yaw: float) -> list[float]:
  return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def park_pose() -> tuple[float, float, float]:
  x, y = L.zone_point("care", *PARK)
  return x, y, L.zone_yaw("care", 0.0)


def queue_pose() -> tuple[float, float, float]:
  x, y = L.zone_point("propagate", *Q4)
  return x, y, L.zone_yaw("propagate")


def path_table(n: int = 500) -> np.ndarray:
  """Queue spot -> along the Loop end of the nursery and the Grow zone -> the head of Row 1, arriving heading +u."""
  from growline import _front, _spline
  pts = [L.zone_point("propagate", *Q4)] + _front()
  x, y, h = park_pose()
  # round the Loop side of Grow on a ring (clear of the porter ring at r 8.0), then swing out to the head of Row 1
  pts += [L.zone_point("grow", -2.5, -5.55), L.polar(9.25, 76.0), L.polar(9.35, 66.0),
          (x - 2.2 * math.cos(h), y - 2.2 * math.sin(h)), (x, y)]
  return _spline(pts, L.zone_yaw("propagate"), h, n)


def block_world(k: int) -> tuple[float, float]:
  """Planned world (x, y) of block k's centre on the parked cart (cart frame origin = tray centre, x = heading)."""
  x, y, h = park_pose()
  c, s = math.cos(h), math.sin(h)
  return x + c * DECK_X[k], y + s * DECK_X[k]


def slot_world(k: int) -> tuple[float, float]:
  return L.zone_point("care", ROW_U, SLOTS_V[k])


def add_care_handoff(spec: mujoco.MjSpec, world, pack=None) -> dict[str, Any]:
  S._materials(spec)
  P = pack or (lambda *a, **k: False)
  have = {m.name for m in spec.materials}
  for n, c in (("cv_wrap", [0.90, 0.91, 0.90, 1]), ("cv_wool", [0.42, 0.44, 0.40, 1]), ("cv_leaf", [0.20, 0.55, 0.20, 1]),
               ("cv_stem", [0.30, 0.52, 0.22, 1]), ("ct_teal", [0.10, 0.62, 0.64, 1])):
    if n not in have:
      spec.add_material(name=n, rgba=c, specular=0.25, shininess=0.3)
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  hid = dict(group=3, rgba=[0, 0, 0, 0])

  qx, qy, qh = queue_pose()
  H.add_cart_unit(spec, world, P, (qx, qy, qh), k="4")
  for gn in ("gc4_handle", "gc_cart4_v_yellow", "amr4_body_v_yellow", "amr4_lift_v_yellow"):
    g = spec.geom(gn)
    if g is not None:
      g.material = "ct_teal"         # nothing yellow parks in Care (drone cameras key on yellow)
  cb = spec.body("gc_cart4")
  cw = 0.012                       # carrier tray on the deck: a pocket per block keeps it put on the drive
  for k, dx in enumerate(DECK_X):
    for sg in (-1, 1):
      cb.add_geom(name=f"cv_pocket{k}_x{sg}", type=BOX, pos=[dx + sg * (BLOCK / 2 + 0.004 + cw / 2), 0, H.DECK_Z + 0.022],
                  size=[cw / 2, BLOCK / 2 + 0.004 + cw, 0.022], material="ct_teal", **col)
      cb.add_geom(name=f"cv_pocket{k}_y{sg}", type=BOX, pos=[dx, sg * (BLOCK / 2 + 0.004 + cw / 2), H.DECK_Z + 0.022],
                  size=[BLOCK / 2 + 0.004, cw / 2, 0.022], material="ct_teal", **col)
  c, s = math.cos(qh), math.sin(qh)
  rng = np.random.default_rng(7)
  for k, dx in enumerate(DECK_X):
    b = world.add_body(name=f"cv_start{k}", pos=[qx + c * dx, qy + s * dx, H.DECK_Z + BLOCK / 2 + 0.002], quat=_qz(qh))
    b.add_freejoint(name=f"cv_start{k}_free")
    b.add_geom(name=f"cv_start{k}_g", type=BOX, size=[BLOCK / 2] * 3, mass=0.18, material="cv_wrap", friction=[1.2, 0.02, 0.002],
               condim=4, solref=[0.01, 1.0], **col)
    b.add_geom(name=f"cv_start{k}_top", type=BOX, pos=[0, 0, BLOCK / 2 - 0.002], size=[BLOCK / 2 - 0.006, BLOCK / 2 - 0.006, 0.003], material="cv_wool", **vis)
    # young tomato plant: stem from the block corner, a few leaves (visual)
    sx, sy, z0 = -0.018, -0.018, BLOCK / 2
    b.add_geom(name=f"cv_start{k}_stem", type=CAP, fromto=[sx, sy, z0, sx + 0.01, sy - 0.005, z0 + 0.26], size=[0.005], material="cv_stem", **vis)
    for j in range(7):
      h = 0.05 + 0.032 * j
      a = j * 2.4 + rng.uniform(-0.3, 0.3)
      ln = 0.075 - 0.006 * j
      cx, cy = sx + 0.5 * ln * math.cos(a), sy + 0.5 * ln * math.sin(a)
      b.add_geom(name=f"cv_start{k}_leaf{j}", type=ELL, pos=[cx, cy, z0 + h], quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)],
                 size=[ln / 2, ln * 0.22, 0.003], material="cv_leaf", **vis)

  # landing patch: the substrate slab at the head of Row 1 (the slab itself is a campus mesh)
  vm = 0.5 * (SLOTS_V[0] + SLOTS_V[1])
  x, y = L.zone_point("care", ROW_U, vm)
  world.add_geom(name="cv_slabpad", type=BOX, pos=[x, y, SLAB_TOP - 0.01], quat=_qz(L.zone_yaw("care", 0.0)),
                 size=[0.08, 0.36, 0.01], friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)

  # transplanter: column robot (yaw, lift, reach) with a vacuum pad, teal/white (nothing yellow in Care)
  bx, by = L.zone_point("care", *BASE)
  base = world.add_body(name="ct_base", pos=[bx, by, 0.0])
  base.add_geom(name="ct_plinth", type=CYL, pos=[0, 0, 0.03], size=[0.16, 0.03], material="sl_dark", **vis)
  tur = base.add_body(name="ct_turret", pos=[0, 0, 0])
  tur.add_joint(name="ct_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[-7.0, 7.0], damping=30.0)
  S._inertial(tur, 20.0, (0.2, 0.2, 1.8)); tur.gravcomp = 1.0
  tur.ipos = [0.0, 0.0, 0.9]
  S._pos(spec, "ct_yaw", "ct_yaw", 3000.0, -7.0, 7.0)
  tur.add_geom(name="ct_col", type=BOX, pos=[0, 0, 0.92], size=[0.055, 0.055, 0.88], material="sl_white", **vis)
  tur.add_geom(name="ct_col_stripe", type=BOX, pos=[0.056, 0, 0.92], size=[0.002, 0.02, 0.80], material="ct_teal", **vis)
  tur.add_geom(name="ct_cap", type=BOX, pos=[0, 0, 1.82], size=[0.07, 0.07, 0.03], material="sl_dark", **vis)
  lf = tur.add_body(name="ct_lift", pos=[0, 0, 0])
  lf.add_joint(name="ct_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[LIFT_LO, LIFT_HI], damping=80.0)
  S._inertial(lf, 3.0, (0.2, 0.2, 0.2)); lf.gravcomp = 1.0
  S._pos(spec, "ct_z", "ct_z", 4000.0, LIFT_LO, LIFT_HI)
  lf.add_geom(name="ct_car", type=BOX, pos=[0.0, 0, 0.26], size=[0.085, 0.085, 0.065], material="ct_teal", **vis)
  am = lf.add_body(name="ct_arm", pos=[0, 0, 0])
  am.add_joint(name="ct_r", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[R_LO, R_HI], damping=40.0)
  S._inertial(am, 1.0, (0.6, 0.06, 0.06)); am.gravcomp = 1.0
  S._pos(spec, "ct_r", "ct_r", 2000.0, R_LO, R_HI)
  am.add_geom(name="ct_boom", type=BOX, pos=[-0.38, 0, 0.26], size=[0.43, 0.024, 0.02], material="sl_white", **vis)
  am.add_geom(name="ct_stem", type=BOX, pos=[0, 0, 0.13], size=[0.012, 0.012, 0.12], material="sl_steel", **vis)
  am.add_geom(name="ct_cup", type=CYL, pos=[0, 0, 0.02], size=[0.022, 0.008], material="ct_teal", **vis)
  am.add_geom(name="ct_pad", type=CYL, pos=[0, 0, 0.006], size=[0.019, 0.006], material="sl_rubber",
              friction=[1.5, 0.05, 0.02], condim=6, margin=0.0015, gap=0.0015, mass=0.0, **col)
  ad = spec.add_actuator(name="ct_vacuum", target="ct_arm", trntype=mujoco.mjtTrn.mjTRN_BODY)
  ad.set_to_adhesion(gain=8.0)
  ad.ctrllimited = True
  ad.ctrlrange = [0.0, 1.0]
  return {"queue": queue_pose(), "park": park_pose()}


class CareHandoffController:
  """Timed, actuator-only script (runs once): wait for the grow convoy to leave, drive cart 4 to Care, plant."""

  def __init__(self, model: mujoco.MjModel, go=None) -> None:
    self.m = model
    self.ok = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "amr4_x") >= 0 and \
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "ct_yaw") >= 0
    self.stage = "off"
    if not self.ok:
      return
    self.a = {model.actuator(i).name: i for i in range(model.nu) if model.actuator(i).name.startswith(("amr4_", "ct_"))}
    self.dt = model.opt.timestep
    self.go = go or (lambda: True)
    self.tab = path_table()
    x, y, h = self.tab[0]
    self.base = np.array(L.zone_point("care", *BASE))
    self.cmd: dict[str, float] = {"amr4_x": float(x), "amr4_y": float(y), "amr4_yaw": float(h), "amr4_lift": 0.0,
                                  "ct_yaw": self._yaw_to(slot_world(0)), "ct_z": LIFT_HI - 0.1, "ct_r": 0.45, "ct_vacuum": 0.0}
    self.stage = "wait"
    self.planted = 0
    self._gen = self._script()

  def _yaw_to(self, p, near: float | None = None) -> float:
    d = np.asarray(p, float) - self.base
    a = math.atan2(d[1], d[0])
    if near is not None:
      a = near + ((a - near + math.pi) % (2 * math.pi) - math.pi)
    return a

  def _reach(self, p) -> float:
    return float(np.clip(np.linalg.norm(np.asarray(p, float) - self.base), R_LO, R_HI))

  def _wait(self, sec: float):
    for _ in range(max(1, int(sec / self.dt))):
      yield

  def _move(self, sec: float, **targets: float):
    start = {k: self.cmd.get(k, 0.0) for k in targets}
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      u = i / n
      sm = u * u * u * (10 - 15 * u + 6 * u * u)
      for k, v in targets.items():
        self.cmd[k] = start[k] + (v - start[k]) * sm
      yield

  def _pad_point(self, centre, yaw_block: float):
    c, s = math.cos(yaw_block), math.sin(yaw_block)
    return np.array([centre[0] + c * PAD_OFF[0] - s * PAD_OFF[1], centre[1] + s * PAD_OFF[0] + c * PAD_OFF[1]])

  def _script(self):
    while not self.go():
      yield
    yield from self._wait(GO_DELAY)        # cart 3 (ahead in the queue) is well on its way
    self.stage = "lift"
    yield from self._move(2.0, amr4_lift=H.LIFT_UP)
    yield from self._wait(0.5)
    self.stage = "drive"
    n = max(1, int(DRIVE_T / self.dt))
    tab = self.tab
    for i in range(1, n + 1):
      u = i / n
      f = u * u * u * (10 - 15 * u + 6 * u * u) * (len(tab) - 1)
      j = min(int(f), len(tab) - 2)
      x, y, yaw = tab[j] + (tab[j + 1] - tab[j]) * (f - j)
      self.cmd.update(amr4_x=float(x), amr4_y=float(y), amr4_yaw=float(yaw))
      yield
    yield from self._wait(0.8)
    self.stage = "set_down"
    yield from self._move(2.0, amr4_lift=0.0)
    yield from self._wait(0.6)
    cart_yaw = park_pose()[2]
    row_yaw = L.zone_yaw("care", 0.0)
    deck_top = H.DECK_Z + BLOCK
    slab_top = SLAB_TOP + BLOCK
    for k in range(len(DECK_X)):
      self.stage = f"pick{k}"
      p = self._pad_point(block_world(k), cart_yaw)
      yaw = self._yaw_to(p, self.cmd["ct_yaw"])
      yield from self._move(2.2, ct_yaw=yaw, ct_r=self._reach(p), ct_z=deck_top + 0.12)
      yield from self._move(1.0, ct_z=deck_top - 0.002)
      yield from self._move(0.4, ct_vacuum=1.0)
      yield from self._wait(0.3)
      yield from self._move(1.0, ct_z=deck_top + 0.16)
      self.stage = f"place{k}"
      q = self._pad_point(slot_world(k), row_yaw)
      yaw = self._yaw_to(q, self.cmd["ct_yaw"])
      yield from self._move(4.0, ct_yaw=yaw, ct_r=self._reach(q), ct_z=slab_top + 0.12)
      yield from self._move(1.2, ct_z=slab_top + 0.003)
      yield from self._move(0.4, ct_vacuum=0.0)
      yield from self._wait(0.3)
      yield from self._move(1.0, ct_z=slab_top + 0.18)
      self.planted = k + 1
    self.stage = "park"
    yield from self._move(2.0, ct_r=0.45, ct_z=LIFT_HI - 0.1)
    self.stage = "done"
    while True:
      yield

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    next(self._gen)
    for n, v in self.cmd.items():
      i = self.a.get(n)
      if i is not None:
        data.ctrl[i] = v

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    for n in ("amr4_x", "amr4_y", "amr4_yaw", "ct_yaw", "ct_z", "ct_r"):
      data.qpos[self.m.joint(n).qposadr[0]] = self.cmd[n]
      data.ctrl[self.a[n]] = self.cmd[n]
