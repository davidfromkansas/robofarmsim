"""Seed -> Propagate hand-off: the seeded trays ride a cart to the nursery and are set out on a bench.

  germination cart (free body on four feet) parked at the end of the seeding line; the seeding gantry
  stacks the finished trays on its deck
  -> a low self-driving robot (AMR) under the cart raises its lift plate into the cart's saddle,
     carries cart + trays along a smooth floor path to the first nursery bench and sets the cart down
  -> the nursery unloader (rail along the bench, cantilever arm, hook head like the seeding gantry)
     lifts the trays off the cart one by one and sets them side by side on the bench.

Everything is physical and actuator driven: the cart is carried by contact with the lift plate (a skirt
under the saddle keeps it located), the trays ride by friction between end posts, and the unloader lifts
them by their rim lips. No welds, no teleports; the controller only uses commanded positions and time.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import mujoco
import numpy as np

import campus_layout as L
import seedline as S

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
SPH = mujoco.mjtGeom.mjGEOM_SPHERE
SLIDE = mujoco.mjtJoint.mjJNT_SLIDE
HINGE = mujoco.mjtJoint.mjJNT_HINGE

TL, TW, TH, FLANGE = S.TL, S.TW, S.TH, S.FLANGE
DECK_Z = L.SEED_LINE[4] + S.CART_Z          # cart deck top (world)
SADDLE_Z = 0.30                              # underside of the cart saddle the lift plate pushes on
PLATE_HX, PLATE_HY = 0.20, 0.13              # AMR lift plate half size
PLATE_DOWN = SADDLE_Z - 0.020                # plate top with the lift down
LIFT_UP = 0.045                              # lift stroke used: the cart rises 25 mm off its feet
CX = -FLANGE / 2                             # cart frame centre relative to the tray centre (trays carry a flange on -x)

# nursery side (Propagate zone-local u, v)
LANE_U = L.NURSERY_BENCH_U[0] - 0.40         # tray lane on the first bench (left of its centre lane)
PARK_V = -3.70                               # cart parking spot in front of the bench end
SLOT_V = (-2.03, -2.39, -2.75)               # tray slots on the bench, filled far to near
BENCH_Z = L.NURSERY_TOP_Z + 0.003            # capillary mat the trays sit on
RAIL_DU = -0.48                              # unloader rail, left of the lane
RAIL_Z = 1.52
HEAD_Z0 = 1.45                               # unloader head origin height with nu_z = 0
HOOK_LEDGE = S.HOOK_LEDGE
DRIVE_T = 16.0                               # seconds for the cart run
MAT_V = 1.90                                 # the tray of grown seedlings waiting at the far end of the lane (growline.py)
RAIL_V0, RAIL_V1 = PARK_V - 0.42, MAT_V + 0.50   # ends of the unloader rail


def seed_park() -> tuple[float, float, float]:
  """World (x, y, yaw) of the cart at the end of the seeding line."""
  su, sv, *_ = L.SEED_LINE
  x, y = L.zone_point("seed", su + S.CART_X, sv)
  return x, y, L.zone_yaw("seed")


def nursery_park() -> tuple[float, float, float]:
  x, y = L.zone_point("propagate", LANE_U, PARK_V)
  return x, y, L.zone_yaw("propagate")


def cart_path(f: float) -> tuple[float, float, float]:
  """Cart centre (x, y, yaw) along the run, f in 0..1: a cubic Bezier leaving and arriving straight."""
  x0, y0, h0 = seed_park()
  x1, y1, h1 = nursery_park()
  p0, p3 = np.array([x0, y0]), np.array([x1, y1])
  p1 = p0 + 1.25 * np.array([math.cos(h0), math.sin(h0)])
  p2 = p3 - 1.25 * np.array([math.cos(h1), math.sin(h1)])
  g = 1.0 - f
  p = g ** 3 * p0 + 3 * g * g * f * p1 + 3 * g * f * f * p2 + f ** 3 * p3
  d = 3 * g * g * (p1 - p0) + 6 * g * f * (p2 - p1) + 3 * f * f * (p3 - p2)
  yaw = math.atan2(d[1], d[0])
  yaw = h0 + ((yaw - h0 + math.pi) % (2 * math.pi) - math.pi)
  return float(p[0]), float(p[1]), yaw


def _qz(yaw: float) -> list[float]:
  return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def add_cart_unit(spec: mujoco.MjSpec, world, P, pose, k: str = "") -> None:
  """A germination cart (free body `gc_cart{k}`) with an AMR under it (`amr{k}_*`), cart at world pose (x, y, yaw)."""
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  x0, y0, h0 = pose
  # ---- germination cart: free body, origin on the floor under the tray centre -------------------------
  cart = world.add_body(name=f"gc_cart{k}", pos=[x0, y0, 0.002], quat=_qz(h0))
  cart.add_freejoint(name=f"gc_cart{k}_free")
  cart.mass = 9.0
  cart.ipos = [CX, 0, 0.42]
  cart.inertia = [0.75, 0.95, 0.45]
  cart.explicitinertial = True
  mesh_c = P(cart, "gc_cart", f"gc_cart{k}_v")
  g0 = 3 if mesh_c else 0
  dhx, dhy = (TL + FLANGE) / 2 + 0.02, 0.21
  cart.add_geom(name=f"gc{k}_deck", type=BOX, pos=[CX, 0, DECK_Z - 0.008], size=[dhx, dhy, 0.008], material="sl_green", friction=[1.0, 0.01, 0.001],
                solref=[0.015, 1.0], mass=0.0, group=g0, **col)
  for sg in (-1, 1):   # end posts keep the stack square on the move (clear of the hook fingers)
    for ex in (-1, 1):
      cart.add_geom(name=f"gc{k}_post{sg}{ex}", type=BOX, pos=[(TL / 2 + 0.010) if ex > 0 else -(TL / 2 + FLANGE + 0.010), sg * (TW / 2 - 0.03), DECK_Z + 0.085],
                    size=[0.004, 0.02, 0.085], material="sl_steel", friction=[0.1, 0.002, 0.001], mass=0.0, group=g0, **col)
  lx, ly = dhx - 0.03, dhy - 0.015
  for sx in (-1, 1):
    for sy in (-1, 1):
      cart.add_geom(name=f"gc{k}_foot{sx}{sy}", type=SPH, pos=[CX + sx * lx, sy * ly, 0.022], size=[0.022], material="sl_rubber", friction=[0.9, 0.01, 0.001],
                    mass=0.0, group=g0, **col)
      if not mesh_c:
        cart.add_geom(name=f"gc{k}_leg{sx}{sy}", type=BOX, pos=[CX + sx * lx, sy * ly, (DECK_Z + 0.03) / 2], size=[0.014, 0.014, (DECK_Z - 0.03) / 2 - 0.008], material="sl_white", **vis)
  cart.add_geom(name=f"gc{k}_saddle", type=BOX, pos=[CX, 0, SADDLE_Z + 0.006], size=[lx, ly, 0.006], material="sl_white", friction=[1.2, 0.01, 0.001],
                solref=[0.015, 1.0], mass=0.0, group=g0, **col)
  gap, sk = 0.004, 0.006
  for sg in (-1, 1):   # skirt under the saddle: the lift plate sits inside it, so the cart cannot slide off
    cart.add_geom(name=f"gc{k}_skirt_x{sg}", type=BOX, pos=[CX + sg * (PLATE_HX + gap + sk), 0, SADDLE_Z - 0.019], size=[sk, PLATE_HY + gap + 2 * sk, 0.019],
                  material="sl_steel", friction=[0.2, 0.005, 0.001], mass=0.0, group=g0, **col)
    cart.add_geom(name=f"gc{k}_skirt_y{sg}", type=BOX, pos=[CX, sg * (PLATE_HY + gap + sk), SADDLE_Z - 0.019], size=[PLATE_HX + gap, sk, 0.019],
                  material="sl_steel", friction=[0.2, 0.005, 0.001], mass=0.0, group=g0, **col)
  if not mesh_c:
    for sy in (-1, 1):
      cart.add_geom(name=f"gc{k}_rail{sy}", type=BOX, pos=[CX, sy * ly, 0.60], size=[lx, 0.010, 0.012], material="sl_white", **vis)
    cart.add_geom(name=f"gc{k}_handle", type=BOX, pos=[CX - lx, 0, DECK_Z + 0.10], size=[0.010, ly, 0.010], material="sl_yellow", **vis)
    for sy in (-1, 1):
      cart.add_geom(name=f"gc{k}_handle_p{sy}", type=BOX, pos=[CX - lx, sy * ly, DECK_Z + 0.05], size=[0.010, 0.010, 0.06], material="sl_white", **vis)

  # ---- AMR: planar base (x, y, yaw position servos) with a lift plate --------------------------------
  amr = world.add_body(name=f"amr{k}_base", pos=[0, 0, 0])
  amr.mass = 60.0
  amr.ipos = [CX, 0, 0.12]
  amr.inertia = [1.2, 2.6, 3.4]
  amr.explicitinertial = True
  for jn, ax in ((f"amr{k}_x", [1, 0, 0]), (f"amr{k}_y", [0, 1, 0])):
    amr.add_joint(name=jn, type=SLIDE, axis=ax, range=[-30, 30])
    S._pos(spec, jn, jn, 30000.0, -30.0, 30.0)
  amr.add_joint(name=f"amr{k}_yaw", type=HINGE, axis=[0, 0, 1])
  S._pos(spec, f"amr{k}_yaw", f"amr{k}_yaw", 4000.0, -1e3, 1e3)
  if not P(amr, "amr_body", f"amr{k}_body_v"):
    amr.add_geom(name=f"amr{k}_shell", type=BOX, pos=[CX, 0, 0.125], size=[0.31, 0.165, 0.085], material="sl_white", **vis)
    amr.add_geom(name=f"amr{k}_bumper", type=BOX, pos=[CX, 0, 0.07], size=[0.32, 0.172, 0.03], material="sl_dark", **vis)
    amr.add_geom(name=f"amr{k}_led", type=BOX, pos=[CX, 0, 0.165], size=[0.312, 0.167, 0.006], material="sl_green", **vis)
    amr.add_geom(name=f"amr{k}_lidar", type=CYL, pos=[CX + 0.26, 0, 0.225], size=[0.035, 0.015], material="sl_dark", **vis)
    for sy in (-1, 1):
      amr.add_geom(name=f"amr{k}_wheel{sy}", type=CYL, pos=[CX, sy * 0.15, 0.06], quat=[0.7071068, 0.7071068, 0, 0], size=[0.06, 0.02], material="sl_rubber", **vis)
  lift = amr.add_body(name=f"amr{k}_lift", pos=[CX, 0, PLATE_DOWN])
  lift.add_joint(name=f"amr{k}_lift", type=SLIDE, axis=[0, 0, 1], range=[0.0, 0.06])
  S._inertial(lift, 3.0, (0.4, 0.26, 0.05)); lift.gravcomp = 1.0
  S._pos(spec, f"amr{k}_lift", f"amr{k}_lift", 60000.0, 0.0, 0.06)
  mesh_l = P(lift, "amr_lift", f"amr{k}_lift_v")
  lift.add_geom(name=f"amr{k}_plate", type=BOX, pos=[0, 0, -0.006], size=[PLATE_HX, PLATE_HY, 0.006], material="sl_rubber", friction=[1.2, 0.01, 0.001],
                solref=[0.015, 1.0], mass=0.0, group=3 if mesh_l else 0, **col)
  if not mesh_l:
    lift.add_geom(name=f"amr{k}_column", type=CYL, pos=[0, 0, -0.05], size=[0.06, 0.04], material="sl_steel", **vis)



def add_handoff(spec: mujoco.MjSpec, world, pack=None) -> dict[str, Any]:
  """Adds the germination cart, the AMR under it and the nursery unloader. `pack(body, group, name)` optionally
  attaches Blender visual meshes and returns True if it did."""
  S._materials(spec)
  P = pack or (lambda *a, **k: False)
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  hid = dict(group=3, rgba=[0, 0, 0, 0])

  add_cart_unit(spec, world, P, seed_park())

  # ---- nursery unloader (frame: lane centre on the floor, x = zone u, y = zone v) --------------------
  ux, uy = L.zone_point("propagate", LANE_U, 0.0)
  root = world.add_body(name="nu_root", pos=[ux, uy, 0.0], quat=_qz(L.zone_yaw("propagate")))
  v0, v1 = RAIL_V0, RAIL_V1
  if not P(root, "nu_frame", "cp_nu_frame"):
    root.add_geom(name="nu_rail", type=BOX, pos=[RAIL_DU, (v0 + v1) / 2, RAIL_Z], size=[0.035, (v1 - v0) / 2 + 0.04, 0.04], material="sl_steel", **vis)
    for k, vv in enumerate((v0, v1)):
      root.add_geom(name=f"nu_post{k}", type=BOX, pos=[RAIL_DU, vv, RAIL_Z / 2 - 0.02], size=[0.035, 0.035, RAIL_Z / 2 - 0.02], material="sl_steel", **vis)
      root.add_geom(name=f"nu_foot{k}", type=BOX, pos=[RAIL_DU, vv, 0.008], size=[0.10, 0.10, 0.008], material="sl_dark", **vis)
  # the patch of bench the trays land on (the bench itself is a visual mesh)
  root.add_geom(name="nu_benchpad", type=BOX, pos=[CX, (SLOT_V[0] + SLOT_V[-1]) / 2, BENCH_Z - 0.01], size=[TL / 2 + 0.05, (SLOT_V[0] - SLOT_V[-1]) / 2 + 0.20, 0.01],
                friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)
  car = root.add_body(name="nu_carriage", pos=[RAIL_DU, 0, RAIL_Z])
  car.add_joint(name="nu_v", type=SLIDE, axis=[0, 1, 0], range=[v0 + 0.1, v1 - 0.1], damping=60.0)
  S._inertial(car, 4.0, (0.5, 0.2, 0.2)); car.gravcomp = 1.0
  S._pos(spec, "nu_v", "nu_v", 3000.0, v0 + 0.1, v1 - 0.1)
  if not P(car, "nu_carriage", "nu_carriage_v"):
    car.add_geom(name="nu_car_g", type=BOX, pos=[0.02, 0, 0], size=[0.07, 0.09, 0.07], material="sl_dark", **vis)
    car.add_geom(name="nu_arm", type=BOX, pos=[-RAIL_DU / 2 + 0.03, 0, 0.03], size=[-RAIL_DU / 2 + 0.05, 0.04, 0.03], material="sl_yellow", **vis)
  hd = car.add_body(name="nu_head", pos=[-RAIL_DU, 0, HEAD_Z0 - RAIL_Z])
  hd.add_joint(name="nu_z", type=SLIDE, axis=[0, 0, 1], range=[-0.30, 0.0], damping=60.0)
  S._inertial(hd, 2.0, (0.3, 0.3, 0.3)); hd.gravcomp = 1.0
  S._pos(spec, "nu_z", "nu_z", 3000.0, -0.30, 0.0)
  if not P(hd, "nu_head", "nu_head_v"):
    hd.add_geom(name="nu_ram", type=BOX, pos=[0, 0, 0.0], size=[0.03, 0.03, 0.16], material="sl_steel", **vis)
    hd.add_geom(name="nu_toolplate", type=BOX, pos=[0, 0, -0.15], size=[0.20, 0.19, 0.010], material="sl_white", **vis)
  for sg, nm in ((1, "l"), (-1, "r")):
    fb = hd.add_body(name=f"nu_hook_{nm}", pos=[0, sg * (TW / 2 + 0.035 + 0.004), 0])
    fb.add_joint(name=f"nu_hook_{nm}", type=SLIDE, axis=[0, -sg, 0], range=[0.0, 0.020], damping=20.0)
    S._inertial(fb, 0.2, (0.2, 0.02, 0.1)); fb.gravcomp = 1.0
    fb.add_geom(name=f"nu_hook_{nm}_arm", type=BOX, pos=[0, 0, -0.20], size=[0.02, 0.004, 0.05], material="sl_steel", **vis)
    fb.add_geom(name=f"nu_hook_{nm}_plate", type=BOX, pos=[0, 0, HOOK_LEDGE + 0.035], size=[0.11, 0.004, 0.045], material="sl_steel",
                friction=[0.6, 0.005, 0.001], **col)
    fb.add_geom(name=f"nu_hook_{nm}_ledge", type=BOX, pos=[0, -sg * 0.010, HOOK_LEDGE - 0.003], size=[0.11, 0.006, 0.003], material="sl_rubber",
                friction=[1.5, 0.01, 0.001], **col)
    S._pos(spec, f"nu_hook_{nm}", f"nu_hook_{nm}", 1500.0, 0.0, 0.020, force=25.0)
  return {"seed_park": seed_park(), "nursery_park": nursery_park()}


class HandoffController:
  """Timed, actuator-only script: wait for the seeded stack, carry the cart to the nursery, unload it."""

  def __init__(self, model: mujoco.MjModel, ready: Callable[[], bool] | None = None) -> None:
    self.m = model
    self.ok = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "amr_x") >= 0
    if not self.ok:
      return
    self.a = {model.actuator(i).name: i for i in range(model.nu) if model.actuator(i).name.startswith(("amr_", "nu_"))}
    self.ready = ready or (lambda: True)
    self.dt = model.opt.timestep
    x, y, yaw = cart_path(0.0)
    self.cmd: dict[str, float] = {"amr_x": x, "amr_y": y, "amr_yaw": yaw, "amr_lift": 0.0, "nu_v": SLOT_V[1], "nu_z": 0.0}
    self.stage = "wait"
    self._restart = False
    self._data = None
    from sprouts import Sprouts, TOTAL_T
    self.sprouts = Sprouts(model)
    self.sprouts.total = TOTAL_T
    self._gen = self._script()

  # where the misting boom should be while it tends the new trays: (target v, blend weight 0..1), and whether it must spray
  def boom_override(self) -> tuple[float, float]:
    return SLOT_V[1], float(self.cmd.get("_boom_w", 0.0)) if self.ok else 0.0

  def wants_spray(self) -> bool:
    return self.ok and self.cmd.get("_spray", 0.0) > 0.5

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

  @staticmethod
  def _z(z_world: float) -> float:
    """nu_z that puts the hook ledge tops at world height z."""
    return z_world - HOOK_LEDGE - HEAD_Z0

  def _script(self):
    while True:
      yield from self._cycle()
      self.stage = "done"
      while not self._restart:               # the living farm (lifecycle.py) starts the next batch
        yield
      self._restart = False
      self.stage = "wait"

  def restart(self) -> None:
    """Next batch: wait for the seeding line again (call once the cart is back at the seeding line)."""
    self._restart = True

  def _cycle(self):
    while not self.ready():
      yield
    yield from self._wait(1.5)
    self.stage = "lift"
    yield from self._move(2.0, amr_lift=LIFT_UP)
    yield from self._wait(0.5)
    self.stage = "drive"
    n = max(1, int(DRIVE_T / self.dt))
    for i in range(1, n + 1):
      u = i / n
      x, y, yaw = cart_path(u * u * u * (10 - 15 * u + 6 * u * u))
      self.cmd.update(amr_x=x, amr_y=y, amr_yaw=yaw)
      yield
    yield from self._wait(1.0)
    self.stage = "set_down"
    yield from self._move(2.0, amr_lift=0.0)
    yield from self._wait(0.8)
    for n_done, order in enumerate(reversed(range(S.N_TRAYS))):      # top tray first
      self.stage = "unload"
      lip = DECK_Z + order * (TH + 0.001) + TH - 0.004               # underside of the rim lips
      yield from self._move(2.2, nu_v=PARK_V, nu_z=0.0)
      yield from self._wait(0.3)
      yield from self._move(1.3, nu_z=self._z(lip - 0.004))
      yield from self._move(0.5, nu_hook_l=0.019, nu_hook_r=0.019)
      yield from self._wait(0.2)
      yield from self._move(1.2, nu_z=0.0)
      yield from self._move(2.6, nu_v=SLOT_V[n_done])
      yield from self._wait(0.3)
      yield from self._move(1.5, nu_z=self._z(BENCH_Z + TH - 0.004 - 0.003))
      yield from self._move(0.5, nu_hook_l=0.0, nu_hook_r=0.0)
      yield from self._wait(0.3)
      yield from self._move(1.0, nu_z=0.0)
    yield from self._move(1.5, nu_v=SLOT_V[0] + 0.25)
    # the mist boom parks over the new trays and sprays; the seeds sprout (time-lapse), then the boom goes back to its sweep
    self.stage = "mist"
    self.cmd["_spray"] = 1.0
    yield from self._move(2.5, _boom_w=1.0)
    yield from self._wait(2.5)
    self.stage = "sprout"
    t0 = float(self._data.time)
    while float(self._data.time) - t0 < self.sprouts.total:
      self.sprouts.update(self._data, float(self._data.time) - t0)
      if float(self._data.time) - t0 > 4.5:
        self.cmd["_spray"] = 0.0
      yield
    self.sprouts.update(self._data, 1e3)
    self.cmd["_spray"] = 0.0
    yield from self._move(3.0, _boom_w=0.0)

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    self._data = data
    next(self._gen)
    for n, v in self.cmd.items():
      i = self.a.get(n)
      if i is not None:
        data.ctrl[i] = v

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    for n in ("amr_x", "amr_y", "amr_yaw", "nu_v"):
      data.qpos[self.m.joint(n).qposadr[0]] = self.cmd[n]
      data.ctrl[self.a[n]] = self.cmd[n]
