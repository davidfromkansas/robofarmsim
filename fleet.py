"""The RoboFarm One zone fleet: SimReady robots + motorized set pieces.

Everything here is part of the MuJoCo physics model and is driven only through
actuators (no welds, no teleports):

  * SimReady robots converted from USD (`tools/usd_robot_extract.py` +
    `blender/reduce_robot_meshes.py`): DEEP Robotics Lite3 and M20, AgiBot G2,
    FANUC CRX-10iA/L. Like the Unitree G1s, mobile robots ride an actuated
    planar base (x, y, yaw) while their own joints are position-controlled.
  * Motorized machines built from primitives: Harvest Express roller conveyor,
    rack shuttle lifts, tower carousels, seeding line (seedline.py), misting boom,
    pollinator drones, UV-C robot, robot forklift, harvest turntable.

`FleetController.pre_step` writes actuator targets every physics step.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Callable

import mujoco
import numpy as np

import campus_layout as L

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROBOT_DIR = os.path.join(BASE_DIR, "assets", "robots")

_VIS = dict(contype=0, conaffinity=0, group=1)
HINGE, SLIDE = mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE
BOX, CYL, SPH, MESH = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
                       mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_MESH)


def quat_z(yaw: float) -> list[float]:
  return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def _pos_act(spec, name: str, joint: str, kp: float, lo: float, hi: float) -> None:
  a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
  a.set_to_position(kp=kp, dampratio=1.0)
  a.ctrllimited = True
  a.ctrlrange = [lo, hi]


def _vel_act(spec, name: str, joint: str, kv: float) -> None:
  a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
  a.set_to_velocity(kv=kv)


def _inertial(body, mass: float, size=(0.2, 0.2, 0.2), ipos=(0.0, 0.0, 0.0)) -> None:
  sx, sy, sz = (max(float(s), 0.03) for s in size)
  body.mass = mass
  body.ipos = [float(v) for v in ipos]
  body.inertia = [mass * (sy * sy + sz * sz) / 12.0, mass * (sx * sx + sz * sz) / 12.0, mass * (sx * sx + sy * sy) / 12.0]
  body.explicitinertial = True
  body.gravcomp = 1.0


# ----------------------------------------------------------------------------
# SimReady USD robots
# ----------------------------------------------------------------------------
_registered: set[str] = set()


def load_robot(rid: str) -> dict[str, Any] | None:
  p = os.path.join(ROBOT_DIR, rid, "robot.json")
  if not os.path.isfile(p):
    return None
  with open(p, "r", encoding="utf-8") as fh:
    return json.load(fh)


def _register_robot_meshes(spec, rid: str, pkg: dict[str, Any], tint: dict[int, list[float]] | None = None) -> None:
  key = f"{id(spec)}:{rid}"
  if key in _registered:
    return
  _registered.add(key)
  cols: dict[tuple, str] = {}
  for b in pkg["bodies"]:
    for p in b["parts"]:
      mname = f"rb_{rid}_{p['obj'][:-4]}_mesh"
      m = spec.add_mesh(name=mname, file=os.path.join(ROBOT_DIR, rid, "meshes", p["obj"]))
      m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
      m.maxhullvert = 8
      c = tuple(p["rgb"])
      if c not in cols:
        cols[c] = f"rb_{rid}_m{len(cols)}"
        spec.add_material(name=cols[c], rgba=[*c, 1.0], specular=0.35, shininess=0.5)
      p["_mesh"], p["_mat"] = mname, cols[c]


def add_usd_robot(spec, parent, rid: str, prefix: str, pos, quat=(1, 0, 0, 0), keep: Callable[[str], bool] | None = None,
                  kp: float = 120.0) -> list[str]:
  """Adds a converted SimReady robot under `parent`. Returns the actuated joint names (unprefixed)."""
  pkg = load_robot(rid)
  if pkg is None:
    return []
  _register_robot_meshes(spec, rid, pkg)
  made: dict[str, Any] = {}
  joints: list[str] = []
  pending = list(pkg["bodies"])
  guard = 0
  while pending and guard < 10000:
    guard += 1
    b = pending.pop(0)
    par = parent if b["parent"] is None else made.get(b["parent"])
    if par is None:
      pending.append(b)
      continue
    root = b["parent"] is None
    body = par.add_body(name=prefix + b["name"], pos=list(pos) if root else b["pos"], quat=list(quat) if root else b["quat"])
    made[b["name"]] = body
    bb = b.get("bbox")
    size = [bb[1][i] - bb[0][i] for i in range(3)] if bb else (0.06, 0.06, 0.06)
    ctr = b.get("com") or ([0.5 * (bb[0][i] + bb[1][i]) for i in range(3)] if bb else (0, 0, 0))
    _inertial(body, max(float(b.get("mass") or 0.3), 0.05), size, ctr)
    j = b.get("joint")
    if j and not root and (keep is None or keep(j["name"])):
      kw: dict[str, Any] = dict(name=prefix + j["name"], type=HINGE if j["type"] == "hinge" else SLIDE,
                                pos=j["pos"], axis=j["axis"], damping=1.0, armature=0.02)
      rng = j.get("range")
      if rng:
        kw["range"] = [math.radians(r) for r in rng] if j["type"] == "hinge" else rng
      body.add_joint(**kw)
      if rng:
        _pos_act(spec, prefix + j["name"], prefix + j["name"], kp, *kw["range"])
      else:
        _vel_act(spec, prefix + j["name"], prefix + j["name"], 2.0)
      joints.append(j["name"])
    for k, p in enumerate(b["parts"]):
      body.add_geom(name=f"{prefix}{b['name']}_g{k}", type=MESH, meshname=p["_mesh"], material=p["_mat"], mass=0.0, **_VIS)
  return joints


def add_planar_base(spec, world, prefix: str, xy, yaw: float, z: float, mass: float, extent: float = 30.0):
  """Actuated planar carrier (x, y, yaw) like the G1 pelvis base. Returns the carrier body."""
  b = world.add_body(name=prefix + "base", pos=[0.0, 0.0, z])
  _inertial(b, mass, (0.5, 0.4, 0.3))
  kp = 55.0 * mass
  for jn, ax in (("base_x", [1, 0, 0]), ("base_y", [0, 1, 0])):
    b.add_joint(name=prefix + jn, type=SLIDE, axis=ax, range=[-extent, extent], damping=0.05 * kp)
    _pos_act(spec, prefix + jn, prefix + jn, kp, -extent, extent)
  b.add_joint(name=prefix + "base_yaw", type=HINGE, axis=[0, 0, 1], damping=2.0 * mass)
  _pos_act(spec, prefix + "base_yaw", prefix + "base_yaw", 30.0 * mass, -1e4, 1e4)
  return b


# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
class Path:
  """Closed polyline followed at constant speed; gives (x, y, yaw) at time t."""

  def __init__(self, pts: list[tuple[float, float]], speed: float, phase: float = 0.0) -> None:
    self.p = np.asarray(pts + [pts[0]], dtype=np.float64)
    seg = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
    self.cum = np.concatenate([[0.0], np.cumsum(seg)])
    self.total = float(self.cum[-1])
    self.speed = speed
    self.phase = phase * self.total
    self._yaw: float | None = None

  def at(self, t: float) -> tuple[float, float, float]:
    s = (self.phase + self.speed * t) % self.total
    i = int(np.searchsorted(self.cum, s, side="right") - 1)
    i = min(i, len(self.p) - 2)
    a, b = self.p[i], self.p[i + 1]
    f = (s - self.cum[i]) / max(self.cum[i + 1] - self.cum[i], 1e-9)
    x, y = a + f * (b - a)
    # look-ahead tangent for smooth heading
    s2 = (s + 0.35) % self.total
    j = min(int(np.searchsorted(self.cum, s2, side="right") - 1), len(self.p) - 2)
    f2 = (s2 - self.cum[j]) / max(self.cum[j + 1] - self.cum[j], 1e-9)
    x2, y2 = self.p[j] + f2 * (self.p[j + 1] - self.p[j])
    yaw = math.atan2(y2 - y, x2 - x)
    if self._yaw is None:
      self._yaw = yaw
    else:
      d = (yaw - self._yaw + math.pi) % (2.0 * math.pi) - math.pi
      self._yaw += d
    return float(x), float(y), float(self._yaw)


def racetrack(zone: str, u0: float, u1: float, v0: float, v1: float, n: int = 10) -> list[tuple[float, float]]:
  """Zone-local racetrack: out along u0 (v0->v1), back along u1 (v1->v0), with half-circle ends."""
  r = abs(u1 - u0) / 2.0
  um = 0.5 * (u0 + u1)
  sg = 1.0 if u1 > u0 else -1.0
  pts: list[tuple[float, float]] = []
  for v in np.linspace(v0 + r, v1 - r, 8):
    pts.append((u0, float(v)))
  for k in range(1, n):
    a = math.pi * k / n
    pts.append((um - sg * r * math.cos(a), v1 - r + r * math.sin(a)))
  for v in np.linspace(v1 - r, v0 + r, 8):
    pts.append((u1, float(v)))
  for k in range(1, n):
    a = math.pi * k / n
    pts.append((um + sg * r * math.cos(a), v0 + r - r * math.sin(a)))
  return [L.zone_point(zone, u, v) for u, v in pts]


def loop_circle(radius: float, n: int = 96, clockwise: bool = True) -> list[tuple[float, float]]:
  sg = -1.0 if clockwise else 1.0
  return [L.polar(radius, 180.0 + sg * 360.0 * k / n) for k in range(n)]


PATHS: dict[str, Path] = {}


def _paths() -> dict[str, Path]:
  return {
      "scout": Path(loop_circle(8.55), 0.75),
      "m20": Path(racetrack("grow", -0.55, 0.55, -4.6, 4.2), 0.9),
      "g2": Path(racetrack("harvest", -0.45, 0.45, -4.4, 3.6), 0.45),
      "uvc": Path([L.zone_point("reset", 2.25 * math.cos(a), -2.3 + 2.25 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)], 0.35),
      "tug": Path(loop_circle(7.4, clockwise=False), 1.1, phase=0.4),
  }


# ----------------------------------------------------------------------------
# Scene construction
# ----------------------------------------------------------------------------
def _place_props_on(body, catalog: dict[str, Any], asset_id: str, name: str, pos, yaw: float = 0.0) -> bool:
  """Visual SimReady asset geoms attached to a moving body."""
  a = catalog.get(asset_id)
  if not a:
    return False
  for i in range(len(a["parts"])):
    body.add_geom(name=f"{name}_p{i}", type=MESH, meshname=f"sr_{asset_id}_p{i}_mesh", material=f"sr_{asset_id}_p{i}_mat",
                  pos=list(pos), quat=quat_z(yaw), mass=0.0, **_VIS)
  return True


def add_fleet(spec, world, catalog: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
  info: dict[str, Any] = {"express_acts": [], "express_crates": []}
  paths = _paths()
  mat = lambda name, rgba, **kw: spec.add_material(name=name, rgba=rgba, **kw)
  mat("fl_white", [0.93, 0.94, 0.95, 1], specular=0.3, shininess=0.5)
  mat("fl_dark", [0.16, 0.18, 0.21, 1], specular=0.3, shininess=0.5)
  mat("fl_steel", [0.62, 0.66, 0.70, 1], specular=0.6, shininess=0.7)
  mat("fl_yellow", [0.98, 0.78, 0.12, 1], specular=0.3, shininess=0.4)
  mat("fl_green", [0.16, 0.74, 0.42, 1], specular=0.3, shininess=0.4)
  mat("fl_uv", [0.55, 0.45, 1.0, 1], emission=1.0)
  mat("fl_glow", [0.35, 0.95, 0.85, 1], emission=0.9)
  mat("fl_mist", [0.75, 0.9, 1.0, 0.28])

  # Hard-surface meshes authored in Blender (blender/build_fleet_pack.py). Each group is modelled in the
  # local frame of the body it rides on; without the pack every machine falls back to its primitive look.
  try:
    import campus as _campus
    pack = _campus.register_pack(spec, "fleet")
  except Exception:  # pack is optional
    pack = {}
  groups: dict[str, list[dict[str, Any]]] = {}
  for me in pack.get("meshes", []):
    groups.setdefault(me["group"], []).append(me)

  def P(body, group: str, name: str, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), remap: dict[str, str] | None = None,
        skip: tuple[str, ...] = ()) -> bool:
    """Attaches every mesh of a pack group to `body` as visual-only geoms. False if the pack lacks the group.

    Names starting with `cp_` (used on static bodies) keep the geoms out of the static batcher, like the campus meshes.
    """
    parts = groups.get(group)
    if not parts:
      return False
    for me in parts:
      mt = me["material"]
      if mt in skip:
        continue
      body.add_geom(name=f"{name}_{mt.replace('cp_fleet_', '')}", type=MESH, meshname=f"{me['name']}_mesh",
                    material=(remap or {}).get(mt, mt), pos=[float(v) for v in pos], quat=[float(v) for v in quat],
                    mass=0.0, contype=0, conaffinity=0, group=2)
    return True

  # ---- Scout quadruped (DEEP Robotics Lite3) patrols The Loop ---------------
  x, y, yaw = paths["scout"].at(0.0)
  base = add_planar_base(spec, world, "scout_", (x, y), yaw, 0.335, 14.0)
  add_usd_robot(spec, base, "deeprobotics_lite3", "scout_", [0, 0, 0], kp=60.0)
  if not P(base, "scout_mast", "scout_mast"):
    base.add_geom(name="scout_cam_mast", type=CYL, pos=[0.16, 0, 0.11], size=[0.018, 0.06], material="fl_dark", mass=0.0, **_VIS)
    base.add_geom(name="scout_cam_head", type=BOX, pos=[0.17, 0, 0.19], size=[0.035, 0.05, 0.025], material="fl_glow", mass=0.0, **_VIS)

  # ---- Rack scanner (DEEP Robotics M20 wheel-leg) in the Grow aisle ----------
  x, y, yaw = paths["m20"].at(0.0)
  base = add_planar_base(spec, world, "m20_", (x, y), yaw, 0.50, 34.0)
  add_usd_robot(spec, base, "deeprobotics_m20", "m20_", [0, 0, 0], kp=160.0)
  if not P(base, "m20_mast", "m20_mast"):
    base.add_geom(name="m20_mast", type=CYL, pos=[0, 0, 0.55], size=[0.025, 0.45], material="fl_dark", mass=0.0, **_VIS)
    for k in range(3):
      base.add_geom(name=f"m20_scan_{k}", type=BOX, pos=[0, 0, 0.45 + 0.28 * k], size=[0.04, 0.12, 0.03], material="fl_glow", mass=0.0, **_VIS)

  mat("fl_scan", [0.30, 1.0, 0.55, 0.16], emission=1.0, specular=0.0, shininess=0.0)
  mat("fl_scan_line", [0.55, 1.0, 0.70, 0.9], emission=1.0, specular=0.0, shininess=0.0)
  for sg, nm in ((1, "l"), (-1, "r")):      # sweeping scan light towards the rack on each side
    sc = base.add_body(name=f"m20_scan_{nm}", pos=[0, sg * 0.05, 1.02])
    _inertial(sc, 0.2, (0.1, 0.1, 0.1))
    sc.add_joint(name=f"m20_scan_{nm}", type=HINGE, axis=[sg, 0, 0], range=[-0.7, 1.2], damping=0.5)
    _pos_act(spec, f"m20_scan_{nm}", f"m20_scan_{nm}", 40.0, -0.7, 1.2)
    sc.add_geom(name=f"m20_scan_{nm}_head", type=BOX, pos=[0, sg * 0.03, 0], size=[0.05, 0.03, 0.02], material="fl_dark", mass=0.0, **_VIS)
    sc.add_geom(name=f"m20_scan_{nm}_fan", type=BOX, pos=[0, sg * 0.95, 0], size=[0.22, 0.90, 0.0015], material="fl_scan", mass=0.0, **_VIS)
    sc.add_geom(name=f"m20_scan_{nm}_line", type=BOX, pos=[0, sg * 1.85, 0], size=[0.24, 0.006, 0.006], material="fl_scan_line", mass=0.0, **_VIS)

  # ---- Harvest porter (AgiBot G2) in the berry rows --------------------------
  x, y, yaw = paths["g2"].at(0.0)
  base = add_planar_base(spec, world, "g2_", (x, y), yaw, 0.0, 120.0)
  keep = lambda n: ("body_joint" in n) or ("head_joint" in n) or ("arm_" in n and "gripper" not in n)
  add_usd_robot(spec, base, "agibot_g2", "g2_", [0, 0, 0], keep=keep, kp=400.0)
  _place_props_on(base, catalog, "palatial_harvest_basket_handle", "g2_basket", [-0.32, 0.0, 0.42])

  # ---- Vine-care cobot (FANUC CRX-10iA/L) on a rail cart in the Care zone ----
  cx, cy = L.zone_point("care", L.CARE_CART_U, 0.0)
  cyaw = L.zone_yaw("care")
  rail = world.add_body(name="care_rail", pos=[cx, cy, 0.0], quat=quat_z(cyaw))
  for sg in (() if P(rail, "care_rail", "cp_fl_care_rail") else (-1, 1)):
    rail.add_geom(name=f"care_rail_{sg}", type=BOX, pos=[sg * 0.28, 0.5, 0.03], size=[0.025, 3.3, 0.03], material="fl_steel", mass=0.0, contype=0, conaffinity=0, group=2)
  cart = rail.add_body(name="care_cart", pos=[0, 0, 0.0])
  _inertial(cart, 60.0, (0.8, 0.9, 0.5))
  cart.add_joint(name="care_cart_slide", type=SLIDE, axis=[0, 1, 0], range=[-2.4, 3.4], damping=300.0)
  _pos_act(spec, "care_cart_slide", "care_cart_slide", 3000.0, -2.4, 3.4)
  if not P(cart, "care_cart", "care_cart"):
    cart.add_geom(name="care_cart_deck", type=BOX, pos=[0, 0, 0.30], size=[0.36, 0.48, 0.20], material="fl_white", mass=0.0, **_VIS)
    cart.add_geom(name="care_cart_band", type=BOX, pos=[0, 0, 0.12], size=[0.37, 0.49, 0.03], material="fl_green", mass=0.0, **_VIS)
    for sx in (-1, 1):
      for sy in (-1, 1):
        cart.add_geom(name=f"care_cart_w{sx}{sy}", type=CYL, pos=[sx * 0.28, sy * 0.34, 0.085], quat=[0.7071068, 0, 0.7071068, 0], size=[0.055, 0.02], material="fl_dark", mass=0.0, **_VIS)
  add_usd_robot(spec, cart, "fanuc_crx10ia_l", "care_", [0, 0, 0.50], kp=900.0)
  tip = spec.body("care_J6_link")
  has_rg2 = tip is not None and load_robot("onrobot_rg2") is not None
  # with the OnRobot RG2 mounted, the tool keeps its flange, housing, camera pod and ring light but not its shear blades
  if tip is not None and not P(tip, "care_tool", "care_tool", skip=("cp_fleet_steel",) if has_rg2 else ()):
    tip.add_geom(name="care_tool_body", type=CYL, pos=[0.07, 0, 0], quat=[0.7071068, 0, 0.7071068, 0], size=[0.04, 0.05], material="fl_dark", mass=0.0, **_VIS)
    for sg in (-1, 1):
      tip.add_geom(name=f"care_tool_f{sg}", type=BOX, pos=[0.16, sg * 0.03, 0], size=[0.045, 0.008, 0.012], material="fl_steel", mass=0.0, **_VIS)
    tip.add_geom(name="care_tool_light", type=SPH, pos=[0.11, 0, 0.05], size=[0.018], material="fl_glow", mass=0.0, **_VIS)
  if tip is not None:
    # SimReady OnRobot RG2 two-finger gripper on the tool flange (tool axis = +x of the J6 link). Its four-bar
    # linkage is driven as six position-controlled hinges that FleetController keeps in step (RG2_COUPLING).
    if has_rg2:
      add_usd_robot(spec, tip, "onrobot_rg2", "care_rg2_", [0.14, 0.0, 0.0], quat=[0.7071068, 0.0, 0.7071068, 0.0],
                    keep=lambda n: n in RG2_COUPLING, kp=4.0)
      for jn in RG2_COUPLING:
        j = spec.joint("care_rg2_" + jn)
        j.range = [-1.3, 1.3]
        a = spec.actuator("care_rg2_" + jn)
        a.ctrlrange = [-1.3, 1.3]
    tip.add_site(name="care_tcp", pos=[0.36 if has_rg2 else 0.20, 0.0, 0.0], size=[0.008], rgba=[0.2, 1.0, 0.8, 0.0])

  # ---- Pollinator drones in the vine aisles ---------------------------------
  for d, ua in enumerate(L.CARE_DRONE_AISLES):
    px, py = L.zone_point("care", ua, 0.0)
    dr = world.add_body(name=f"drone{d}", pos=[px, py, 0.0], quat=quat_z(cyaw))
    _inertial(dr, 0.8, (0.3, 0.3, 0.1))
    dr.add_joint(name=f"drone{d}_v", type=SLIDE, axis=[0, 1, 0], range=[-3.0, 4.0], damping=6.0)
    dr.add_joint(name=f"drone{d}_z", type=SLIDE, axis=[0, 0, 1], range=[0.0, 4.5], damping=6.0)
    dr.add_joint(name=f"drone{d}_u", type=SLIDE, axis=[1, 0, 0], range=[-0.9, 0.9], damping=6.0)
    _pos_act(spec, f"drone{d}_v", f"drone{d}_v", 40.0, -3.0, 4.0)
    _pos_act(spec, f"drone{d}_z", f"drone{d}_z", 40.0, 0.0, 4.5)
    _pos_act(spec, f"drone{d}_u", f"drone{d}_u", 40.0, -0.9, 0.9)
    dmesh = P(dr, "drone", f"drone{d}")
    if not dmesh:
      dr.add_geom(name=f"drone{d}_hull", type=BOX, size=[0.07, 0.07, 0.022], material="fl_white", mass=0.0, **_VIS)
      dr.add_geom(name=f"drone{d}_eye", type=SPH, pos=[0, 0.07, -0.01], size=[0.02], material="fl_glow", mass=0.0, **_VIS)
      dr.add_geom(name=f"drone{d}_brush", type=CYL, pos=[0, 0, -0.07], size=[0.012, 0.05], material="fl_yellow", mass=0.0, **_VIS)
    for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
      if not dmesh:
        dr.add_geom(name=f"drone{d}_arm{k}", type=BOX, pos=[sx * 0.075, sy * 0.075, 0.0], quat=quat_z(math.atan2(sy, sx)), size=[0.06, 0.008, 0.006], material="fl_dark", mass=0.0, **_VIS)
      pr = dr.add_body(name=f"drone{d}_prop{k}", pos=[sx * 0.12, sy * 0.12, 0.028])
      _inertial(pr, 0.01, (0.1, 0.02, 0.01))
      pr.add_joint(name=f"drone{d}_prop{k}_j", type=HINGE, axis=[0, 0, 1], damping=0.0002)
      _vel_act(spec, f"drone{d}_prop{k}", f"drone{d}_prop{k}_j", 0.002)
      if not P(pr, "drone_prop", f"drone{d}_prop{k}"):
        pr.add_geom(name=f"drone{d}_prop{k}_g", type=BOX, size=[0.075, 0.009, 0.002], material="fl_dark", mass=0.0, **_VIS)

  # ---- Rack shuttle lifts in the Grow zone ----------------------------------
  gyaw = L.zone_yaw("grow")
  shuttle_cars = []
  for s, ua in enumerate(L.GROW_SHUTTLE_AISLES):
    px, py = L.zone_point("grow", ua, 1.2)
    mast = world.add_body(name=f"shuttle{s}", pos=[px, py, 0.0], quat=quat_z(gyaw))
    _inertial(mast, 80.0, (0.5, 0.6, 4.0), (0, 0, 2.0))
    mast.add_joint(name=f"shuttle{s}_run", type=SLIDE, axis=[0, 1, 0], range=[-3.3, 2.3], damping=400.0)
    _pos_act(spec, f"shuttle{s}_run", f"shuttle{s}_run", 4000.0, -3.3, 2.3)
    P(world, "shuttle_rail", f"cp_fl_shuttle{s}_rail", pos=(px, py, 0.0), quat=quat_z(gyaw))
    smesh = P(mast, "shuttle_mast", f"shuttle{s}_mast")
    if not smesh:
      mast.add_geom(name=f"shuttle{s}_foot", type=BOX, pos=[0, 0, 0.10], size=[0.24, 0.34, 0.07], material="fl_dark", mass=0.0, **_VIS)
    for sy in (() if smesh else (-1, 1)):
      mast.add_geom(name=f"shuttle{s}_col{sy}", type=BOX, pos=[0, sy * 0.30, 2.2], size=[0.035, 0.035, 2.1], material="fl_yellow", mass=0.0, **_VIS)
    if not smesh:
      mast.add_geom(name=f"shuttle{s}_cap", type=BOX, pos=[0, 0, 4.32], size=[0.05, 0.34, 0.03], material="fl_yellow", mass=0.0, **_VIS)
    car = mast.add_body(name=f"shuttle{s}_car", pos=[0, 0, 0.45])
    _inertial(car, 12.0, (0.6, 0.6, 0.2))
    car.add_joint(name=f"shuttle{s}_lift", type=SLIDE, axis=[0, 0, 1], range=[0.0, 3.5], damping=120.0)
    _pos_act(spec, f"shuttle{s}_lift", f"shuttle{s}_lift", 6000.0, 0.0, 3.5)
    if not P(car, "shuttle_car", f"shuttle{s}_car"):
      car.add_geom(name=f"shuttle{s}_plate", type=BOX, pos=[0, 0, 0.0], size=[0.20, 0.27, 0.02], material="fl_steel", mass=0.0, **_VIS)
    shuttle_cars.append(car)      # both carry the real tray gripper (growline.py)

  # ---- Tower carousels in the Grow zone -------------------------------------
  import growline as _gl
  carousel_hubs = []
  for c, (u, v) in enumerate(L.GROW_CAROUSELS):
    px, py = L.zone_point("grow", u, v)
    hub = world.add_body(name=f"carousel{c}", pos=[px, py, 0.12])
    carousel_hubs.append(hub)
    _inertial(hub, 40.0, (1.6, 1.6, 2.6), (0, 0, 1.3))
    hub.add_joint(name=f"carousel{c}_j", type=HINGE, axis=[0, 0, 1], damping=4.0)
    _vel_act(spec, f"carousel{c}", f"carousel{c}_j", 30.0)
    cmesh = P(hub, "carousel", f"carousel{c}")
    if not cmesh:
      hub.add_geom(name=f"carousel{c}_deck", type=CYL, pos=[0, 0, 0.04], size=[0.86, 0.04], material="fl_white", mass=0.0, **_VIS)
      hub.add_geom(name=f"carousel{c}_mast", type=CYL, pos=[0, 0, 1.45], size=[0.05, 1.40], material="fl_steel", mass=0.0, **_VIS)
      hub.add_geom(name=f"carousel{c}_led", type=CYL, pos=[0, 0, 1.45], size=[0.065, 1.0], material="led_magenta_mat", mass=0.0, **_VIS)
      hub.add_geom(name=f"carousel{c}_crown", type=CYL, pos=[0, 0, 2.86], size=[0.72, 0.025], material="fl_steel", mass=0.0, **_VIS)
    for t in range(6):
      a = 2 * math.pi * t / 6
      tx, ty = 0.62 * math.cos(a), 0.62 * math.sin(a)
      if not cmesh:
        hub.add_geom(name=f"carousel{c}_t{t}", type=CYL, pos=[tx, ty, 1.45], size=[0.075, 1.36], material="fl_white", mass=0.0, **_VIS)
      for ring in range(7):
        for p in range(3):
          ang = a + p * 2.1 + ring * 0.7
          ax = np.array([math.cos(ang), math.sin(ang), 0.75]); ax /= np.linalg.norm(ax)
          if c == 0 and (t, ring, p) in _gl.PL_POCKETS:      # empty cup: the tower planter sets a seedling in here
            continue
          hub.add_geom(name=f"carousel{c}_t{t}_l{ring}_{p}", type=MESH, meshname="lettuce_aero_mesh",
                       material="lettuce_red_mat" if (ring + t) % 4 == 2 else "lettuce_green_mat",
                       pos=[tx + 0.075 * math.cos(ang), ty + 0.075 * math.sin(ang), 0.35 + ring * 0.34], zaxis=ax.tolist(), mass=0.0, **_VIS)

  # ---- Seeding line on the Seed table: destack, fill, dibble, vacuum-sow, cover ----
  su, sv, slen, swid, sz = L.SEED_LINE
  px, py = L.zone_point("seed", su, sv)
  import seedline
  seedline.add_seed_line(spec, world, [px, py, sz], L.zone_yaw("seed"), pack=P)
  # ---- Seed -> Propagate hand-off: germination cart on an AMR, nursery unloader ----
  import handoff
  handoff.add_handoff(spec, world, pack=P)
  # ---- Propagate -> Grow: tray of grown seedlings, cart run to rack A, shuttle 0 shelves it ----
  import growline
  _gm = lambda g: (f"{groups[g][0]['name']}_mesh", groups[g][0]["material"]) if groups.get(g) else (None, None)
  growline.add_growline(spec, world, shuttle_cars[0], pack=P, leaf_meshes=(_gm("gh_leaf0"), _gm("gh_leaf1")), car1=shuttle_cars[1], hub=carousel_hubs[0])
  # ---- Propagate -> Care: cart 4 brings vine starts, the transplanter plants them in Row 1 (carehandoff.py) ----
  import carehandoff
  info["carehandoff"] = carehandoff.add_care_handoff(spec, world, pack=P)
  # ---- the batch loop: bench twins, harvest cell at the rack A station (lifecycle.py) ----
  import lifecycle
  info["lifecycle"] = lifecycle.add_lifecycle(spec, world, groups)
  # ---- crate flow: porter, lidder, palletiser, dispenser (flow.py) ----
  import flow
  info["flow"] = flow.add_flow(spec, world, groups, lifecycle.attach)
  # ---- Grow lights: individual RGB LED chips on every rack bar + real RGB light rigs (runtime adjustable) ----
  import growlights
  growlights.add_grow_lights(spec, world, carousel_hubs)

  # ---- Misting boom over the nursery benches --------------------------------
  px, py = L.zone_point("propagate", 0.0, 0.0)
  pyaw = L.zone_yaw("propagate")
  span = (L.NURSERY_BENCH_U[-1] - L.NURSERY_BENCH_U[0]) + L.NURSERY_BENCH_W + 0.5
  nb = world.add_body(name="boom_rails", pos=[px, py, L.NURSERY_BOOM_Z], quat=quat_z(pyaw))
  for sg in (() if P(nb, "boom_frame", "cp_fl_boom_frame") else (-1, 1)):
    nb.add_geom(name=f"boom_rail{sg}", type=BOX, pos=[sg * span / 2, 0.5 * (L.NURSERY_V0 + L.NURSERY_V1), 0.0], size=[0.03, 0.5 * (L.NURSERY_V1 - L.NURSERY_V0) + 0.2, 0.03], material="fl_steel", mass=0.0, contype=0, conaffinity=0, group=2)
    for vv in (L.NURSERY_V0 - 0.15, L.NURSERY_V1 + 0.15):
      nb.add_geom(name=f"boom_post{sg}_{vv:.1f}", type=BOX, pos=[sg * span / 2, vv, -L.NURSERY_BOOM_Z / 2], size=[0.035, 0.035, L.NURSERY_BOOM_Z / 2], material="fl_steel", mass=0.0, contype=0, conaffinity=0, group=2)
  bm = nb.add_body(name="boom", pos=[0, 0, -0.06])
  _inertial(bm, 10.0, (span, 0.1, 0.1))
  bm.add_joint(name="boom_v", type=SLIDE, axis=[0, 1, 0], range=[L.NURSERY_V0, L.NURSERY_V1], damping=80.0)
  _pos_act(spec, "boom_v", "boom_v", 800.0, L.NURSERY_V0, L.NURSERY_V1)
  bmesh_ok = P(bm, "boom", "boom")
  if not bmesh_ok:
    bm.add_geom(name="boom_beam", type=BOX, size=[span / 2, 0.035, 0.03], material="fl_white", mass=0.0, **_VIS)
  for k in range(0 if bmesh_ok else 15):
    ux = -span / 2 + 0.3 + k * (span - 0.6) / 14
    bm.add_geom(name=f"boom_nozzle{k}", type=CYL, pos=[ux, 0, -0.06], size=[0.012, 0.03], material="fl_steel", mass=0.0, **_VIS)

  # fine mist from the nozzles over the benches (visual only; mist.py)
  import mist
  puffs = [f"{groups[f'mist_puff{q}'][0]['name']}_mesh" for q in range(mist.N_VARIANTS) if groups.get(f"mist_puff{q}")]
  mat("fl_droplet", [0.90, 0.97, 1.0, 0.85], emission=0.45)
  mat("fl_haze", [0.90, 0.96, 1.0, 0.04], emission=0.7, specular=0.0, shininess=0.0)
  import sprouts
  gm = lambda g: (f"{groups[g][0]['name']}_mesh", groups[g][0]["material"]) if groups.get(g) else (None, None)
  (stem_mesh, stem_mat), (leaf_mesh, leaf_mat) = gm("sprout_stem"), gm("sprout_leaf")
  mat("fl_sprout_stem", [0.80, 0.90, 0.62, 1]); mat("fl_sprout_leaf", [0.36, 0.75, 0.25, 1])
  sprouts.add_sprouts(spec, world, stem_mesh, leaf_mesh, stem_mat or "fl_sprout_stem", leaf_mat or "fl_sprout_leaf")
  mist.add_mist(spec, world, puffs, groups["mist_puff0"][0]["material"] if puffs else "fl_droplet", "fl_haze")

  # ---- UV-C robot circling the Reset pond ----------------------------------
  x, y, yaw = paths["uvc"].at(0.0)
  ub = add_planar_base(spec, world, "uvc_", (x, y), yaw, 0.0, 40.0)
  if not _place_props_on(ub, catalog, "lamp_uvc_robot_a01", "uvc_body", [0, 0, 0]):
    ub.add_geom(name="uvc_drive", type=CYL, pos=[0, 0, 0.14], size=[0.24, 0.12], material="fl_white", mass=0.0, **_VIS)
    for k in range(4):
      a = k * math.pi / 2
      ub.add_geom(name=f"uvc_tube{k}", type=CYL, pos=[0.09 * math.cos(a), 0.09 * math.sin(a), 0.95], size=[0.018, 0.65], material="fl_uv", mass=0.0, **_VIS)
  if not P(ub, "uvc_halo", "uvc_halo"):
    ub.add_geom(name="uvc_halo", type=CYL, pos=[0, 0, 0.012], size=[0.42, 0.004], material="fl_uv", mass=0.0, **_VIS)

  # ---- Tray tug (SimReady small bot) running the inner Loop ------------------
  x, y, yaw = paths["tug"].at(0.0)
  tb = add_planar_base(spec, world, "tug_", (x, y), yaw, 0.0, 30.0)
  if not _place_props_on(tb, catalog, "robotics_small_bot_a01", "tug_body", [0, 0, 0]):
    tb.add_geom(name="tug_body", type=BOX, pos=[0, 0, 0.12], size=[0.32, 0.22, 0.09], material="fl_white", mass=0.0, **_VIS)
  if not P(tb, "tug_beacon", "tug_beacon"):
    tb.add_geom(name="tug_beacon", type=SPH, pos=[0.0, 0, 0.34], size=[0.03], material="fl_glow", mass=0.0, **_VIS)

  # ---- Robot forklift in Store + Ship ---------------------------------------
  px, py = L.zone_point("store", L.FORKLIFT_LANE_U, 0.0)
  fyaw = L.zone_yaw("store")
  fk = world.add_body(name="forklift", pos=[px, py, 0.0], quat=quat_z(fyaw))
  _inertial(fk, 900.0, (1.2, 2.4, 2.0), (0, 0, 0.8))
  fk.add_joint(name="forklift_drive", type=SLIDE, axis=[0, 1, 0], range=[L.FORKLIFT_PICK_V - 0.5, L.FORKLIFT_DROP_V + 0.5], damping=4000.0)
  _pos_act(spec, "forklift_drive", "forklift_drive", 30000.0, L.FORKLIFT_PICK_V - 0.5, L.FORKLIFT_DROP_V + 0.5)
  info["forklift_mesh"] = P(fk, "lv_forklift", "forklift_body") or _place_props_on(fk, catalog, "vehicle_forklift_blue_a01", "forklift_body", [0, 0, 0], yaw=math.pi)   # forks towards the dock
  if not info["forklift_mesh"]:
    fk.add_geom(name="forklift_body", type=BOX, pos=[0, -0.6, 0.6], size=[0.5, 0.8, 0.45], material="fl_yellow", mass=0.0, **_VIS)
  lf = fk.add_body(name="forklift_load", pos=[0, 0.58, 0.10])     # the pallet rides on the forks
  _inertial(lf, 60.0, (1.0, 1.2, 0.8))
  lf.add_joint(name="forklift_lift", type=SLIDE, axis=[0, 0, 1], range=[0.0, 1.6], damping=600.0)
  _pos_act(spec, "forklift_lift", "forklift_lift", 6000.0, 0.0, 1.6)
  P(lf, "lv_fork", "forklift_fork")
  if not _place_props_on(lf, catalog, "pallet_rackable_blue_a01", "forklift_pallet", [0, 0, 0]):
    lf.add_geom(name="forklift_pallet", type=BOX, pos=[0, 0, 0.07], size=[0.5, 0.6, 0.07], material="fl_steel", mass=0.0, **_VIS)
  # (the crates on the pallet are the living farm's own: flow.py)

  # ---- Harvest Hall turntable ----------------------------------------------
  px, py = L.zone_point("hall", *L.HALL_CENTER)
  tt = world.add_body(name="hall_turntable", pos=[px, py, 0.58])
  _inertial(tt, 30.0, (1.8, 1.8, 0.6))
  tt.add_joint(name="hall_turntable_j", type=HINGE, axis=[0, 0, 1], damping=3.0)
  _vel_act(spec, "hall_turntable", "hall_turntable_j", 25.0)
  if not P(tt, "hall_tt", "hall_tt"):
    tt.add_geom(name="hall_tt_disc", type=CYL, pos=[0, 0, 0.02], size=[0.9, 0.02], material="fl_white", mass=0.0, **_VIS)
    tt.add_geom(name="hall_tt_cone", type=CYL, pos=[0, 0, 0.22], size=[0.42, 0.18], material="fl_white", mass=0.0, **_VIS)
    tt.add_geom(name="hall_tt_top", type=CYL, pos=[0, 0, 0.52], size=[0.2, 0.12], material="fl_white", mass=0.0, **_VIS)
  hero = [a for a in ("palatial_harvest_basket_wicker", "projectsim_picking_basket", "crate_green_a20", "crate_red_a19", "palatial_cabbage",
                      "palatial_napa_cabbage", "food_produce_squash_a01", "food_produce_bellPepper_b01", "food_produce_tomato_b01",
                      "food_produce_eggplant_b01", "palatial_potted_basil", "food_produce_mango_a01") if a in catalog]
  for k in range(8):
    if not hero:
      break
    a = 2 * math.pi * k / 8
    _place_props_on(tt, catalog, hero[k % len(hero)], f"hall_tt_item{k}", [0.66 * math.cos(a), 0.66 * math.sin(a), 0.04], yaw=a)
  for k in range(5):
    if len(hero) < 6:
      break
    a = 2 * math.pi * k / 5 + 0.3
    _place_props_on(tt, catalog, hero[(k + 5) % len(hero)], f"hall_tt_mid{k}", [0.3 * math.cos(a), 0.3 * math.sin(a), 0.40], yaw=a)

  # ---- Harvest Express roller conveyor: cold dock -> Harvest Hall ------------
  ex_yaw = math.radians(L.EXPRESS_DIR_DEG)
  s0, s1 = 0.55, L.EXPRESS_LEN
  ox, oy = L.express_point(s0)
  cv = world.add_body(name="express", pos=[ox, oy, 0.0], quat=quat_z(ex_yaw))
  length, hw, rr, top = s1 - s0, L.EXPRESS_WIDTH / 2, 0.03, L.EXPRESS_TOP_Z
  # With the pack, the collision primitives (guides, rollers, deck, stop, crates) stay exactly as they are but move to
  # the hidden geom group 3; visual-only meshes of the same shape are drawn instead (the roller mesh rides the roller body).
  xmesh = P(cv, "express_frame", "cp_fl_express_frame") and P(cv, "express_deck", "cp_fl_express_deck")
  rmesh = xmesh and "express_roller" in groups
  cmesh = xmesh and "crate" in groups
  cgrp = 3 if xmesh else 0
  for sg in (-1, 1):
    if not xmesh:
      cv.add_geom(name=f"express_frame{sg}", type=BOX, pos=[length / 2, sg * (hw + 0.02), top - 0.05], size=[length / 2 + 0.03, 0.016, 0.05], material="fl_dark", mass=0.0, contype=0, conaffinity=0, group=2)
    cv.add_geom(name=f"express_guide{sg}", type=BOX, pos=[length / 2, sg * (hw + 0.012), top + 0.035], size=[length / 2, 0.008, 0.035], rgba=[0.62, 0.68, 0.74, 0.9],
                friction=[0.08, 0.002, 0.001], condim=3, contype=1, conaffinity=3, group=cgrp)
    for lx in (() if xmesh else np.linspace(0.1, length - 0.1, 6)):
      cv.add_geom(name=f"express_leg{sg}_{lx:.2f}", type=BOX, pos=[float(lx), sg * hw, (top - 0.1) / 2], size=[0.025, 0.025, (top - 0.1) / 2], material="fl_dark", mass=0.0, contype=0, conaffinity=0, group=2)
  if not xmesh:
    cv.add_geom(name="express_glow", type=BOX, pos=[length / 2, 0, top - 0.11], size=[length / 2, hw, 0.004], material="fl_glow", mass=0.0, contype=0, conaffinity=0, group=2)
  pitch = 0.11
  n = int(length / pitch)
  for i in range(n):
    rb = cv.add_body(name=f"express_r{i}", pos=[(i + 0.5) * pitch, 0, top - rr])
    rb.add_joint(name=f"express_rj{i}", type=HINGE, axis=[0, 1, 0], damping=0.02, armature=0.002)
    sh = 0.26 if i % 3 == 0 else 0.36
    rb.add_geom(name=f"express_rg{i}", type=CYL, quat=[0.7071068, 0.7071068, 0, 0], size=[rr, hw - 0.004], rgba=[sh, sh + 0.03, sh + 0.05, 1],
                friction=[1.4, 0.02, 0.025], solref=[0.015, 1.0], condim=6, mass=0.12, contype=2, conaffinity=1, group=3 if rmesh else 0)
    if rmesh:
      P(rb, "express_roller", f"express_r{i}")
    _vel_act(spec, f"express_ra{i}", f"express_rj{i}", 4.0)
    info["express_acts"].append(f"express_ra{i}")
  # arrivals deck top (collidable) + end stop
  dx = length + 0.75
  cv.add_geom(name="express_deck", type=BOX, pos=[dx, 0, 0.72], size=[0.74, 0.74, 0.03], rgba=[0.80, 0.62, 0.42, 1], friction=[0.9, 0.01, 0.002], contype=1, conaffinity=3, group=cgrp)
  cv.add_geom(name="express_stop", type=BOX, pos=[dx + 0.70, 0, 0.80], size=[0.02, 0.5, 0.05], material="fl_yellow", contype=1, conaffinity=3, group=cgrp)
  for sg in (-1, 1):
    cv.add_geom(name=f"express_deckrail{sg}", type=BOX, pos=[dx, sg * 0.42, 0.79], size=[0.7, 0.012, 0.04], rgba=[0.62, 0.68, 0.74, 0.9], friction=[0.08, 0.002, 0.001], contype=1, conaffinity=3, group=cgrp)
  # harvest crates riding the Express (free bodies carried only by roller friction)
  cols = ([0.16, 0.62, 0.34, 1], [0.86, 0.24, 0.2, 1], [0.95, 0.72, 0.14, 1], [0.2, 0.5, 0.85, 1])
  fills = [a for a in ("food_produce_tomato_b01", "food_produce_bellPepper_b01", "palatial_cabbage", "food_produce_cucumber_b01", "palatial_strawberry") if a in catalog]
  c, s_ = math.cos(ex_yaw), math.sin(ex_yaw)
  for k in range(4):
    sx = 0.5 + 1.45 * k
    wx, wy = ox + c * sx, oy + s_ * sx
    cb = world.add_body(name=f"express_crate{k}", pos=[wx, wy, top + 0.012], quat=quat_z(ex_yaw))
    cb.add_freejoint(name=f"express_crate{k}_free")
    cl, cw, ch, th = 0.20, 0.15, 0.07, 0.008
    cb.add_geom(name=f"express_crate{k}_base", type=BOX, pos=[0, 0, th], size=[cl, cw, th], rgba=cols[k], mass=0.5, friction=[1.2, 0.02, 0.01], condim=4, contype=1, conaffinity=3, group=3 if cmesh else 0)
    for nm, p, sz_ in (("n", [0, cw - th, ch], [cl, th, ch]), ("s", [0, -cw + th, ch], [cl, th, ch]), ("e", [cl - th, 0, ch], [th, cw, ch]), ("w", [-cl + th, 0, ch], [th, cw, ch])):
      cb.add_geom(name=f"express_crate{k}_{nm}", type=BOX, pos=p, size=sz_, rgba=cols[k], mass=0.08, contype=1, conaffinity=3, group=3 if cmesh else 0)
    if cmesh:
      P(cb, "crate", f"express_crate{k}_vis", remap={"cp_fleet_crate": f"cp_fleet_crate_{('green', 'red', 'yellow', 'blue')[k]}"})
    if fills:
      fid = fills[k % len(fills)]
      fs = catalog[fid].get("size_xyz", [0.08, 0.08, 0.08])
      nx = max(1, min(4, int(0.36 / max(fs[0], 0.05)))); ny = max(1, min(3, int(0.26 / max(fs[1], 0.05))))
      for i in range(nx):
        for j in range(ny):
          _place_props_on(cb, catalog, fid, f"express_crate{k}_f{i}{j}", [-0.15 + (i + 0.5) * 0.30 / nx, -0.11 + (j + 0.5) * 0.22 / ny, 2 * th], yaw=float(rng.uniform(0, 6.28)))
    else:
      cb.add_geom(name=f"express_crate{k}_fill", type=BOX, pos=[0, 0, 0.07], size=[0.17, 0.12, 0.04], rgba=[0.85, 0.2, 0.15, 1], mass=0.0, **_VIS)
    info["express_crates"].append(f"express_crate{k}")
  # ---- Perception targets + on-board cameras for the camera-guided behaviours (fleet_vision.py) ----
  # Targets are mocap bodies (visual only), so a test can move them and watch the robots follow what they see.
  mat("fl_blossom", [1.0, 0.90, 0.12, 1], emission=0.9)
  mat("fl_tag", [0.95, 0.10, 0.85, 1], emission=0.9)
  mat("fl_shoot", [0.22, 0.52, 0.20, 1])
  trng = np.random.default_rng(7)
  care_yaw = L.zone_yaw("care")

  def target(name: str, u: float, v: float, z: float, row_u: float, kind: str) -> None:
    x, y = L.zone_point("care", u, v)
    tb = world.add_body(name=name, pos=[x, y, z], quat=quat_z(care_yaw), mocap=True)
    reach = row_u - u                                   # side shoot back to the vine row
    tb.add_geom(name=name + "_shoot", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, -0.02, reach, 0, -0.10], size=[0.006],
                material="fl_shoot", mass=0.0, **_VIS)
    if kind == "flower":
      for k, (dy, dz) in enumerate(((0, 0), (0.035, 0.02), (-0.035, 0.015), (0.0, 0.045), (0.02, -0.03))):
        tb.add_geom(name=f"{name}_b{k}", type=SPH, pos=[0, dy, dz], size=[0.024], material="fl_blossom", mass=0.0, **_VIS)
    else:
      tb.add_geom(name=name + "_ribbon", type=BOX, pos=[0, 0, 0], size=[0.012, 0.045, 0.045], material="fl_tag", mass=0.0, **_VIS)

  info["flowers"], info["tags"] = [], []
  for d, ua in enumerate(L.CARE_DRONE_AISLES):
    row_u = L.VINE_ROWS_U[0] if ua < 0 else L.VINE_ROWS_U[-1]
    side = 1.0 if row_u > ua else -1.0
    for k, v in enumerate(np.linspace(-1.9, 2.9, 4)):
      nm = f"care_flower{d}_{k}"
      target(nm, row_u - side * FLOWER_OFFSET, float(v + trng.uniform(-0.3, 0.3)), float(trng.uniform(1.5, 2.5)), row_u, "flower")
      info["flowers"].append(nm)
    dr = spec.body(f"drone{d}")
    if dr is not None:   # camera looks sideways at the outer vine row
      dr.add_camera(name=f"drone{d}_cam", pos=[side * 0.10, 0.0, -0.02], xyaxes=[0, -side, 0, 0, 0, 1], fovy=90.0)
  cart = spec.body("care_cart")
  for si, side in enumerate((-1.0, 1.0)):
    row_u = L.CARE_CART_U + side * 1.1
    for k, v in enumerate((-1.2, 0.6, 2.3)):
      nm = f"care_tag{si}_{k}"
      target(nm, L.CARE_CART_U + side * TAG_OFFSET, float(v + side * 0.45 + trng.uniform(-0.2, 0.2)), float(trng.uniform(1.05, 1.6)), row_u, "tag")
      info["tags"].append(nm)
    if cart is not None:  # mast camera on the far corner of the cart, looking across it at one vine row
      cart.add_camera(name=f"care_cam{si}", pos=[-side * 0.30, -0.44, 1.38], xyaxes=[0, -side, 0, 0, 0, 1], fovy=72.0)
  import crops
  info["crops"] = crops.add_crops(spec, world, info["flowers"], lifecycle.attach, groups)   # fruit stages of every truss
  sb = spec.body("scout_base")
  if sb is not None:      # forward depth camera on the scout
    sb.add_camera(name="scout_cam", pos=[0.40, 0.0, 0.10], xyaxes=[0, -1, 0, 0, 0, 1], fovy=58.0)
  # a movable floor sign parked beside the scout's lane (move it into the lane and the scout stops for it)
  ox, oy = L.polar(*OBSTACLE_PARK)
  ob = world.add_body(name="loop_obstacle", pos=[ox, oy, 0.0], quat=quat_z(math.radians(OBSTACLE_PARK[1])), mocap=True)
  if not _place_props_on(ob, catalog, "sign_wetFloor_a01", "loop_obstacle", [0, 0, 0]):
    ob.add_geom(name="loop_obstacle_g", type=BOX, pos=[0, 0, 0.3], size=[0.15, 0.03, 0.3], material="fl_yellow", mass=0.0, **_VIS)
  return info


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------
LITE3_STAND = (0.0, -0.80, 1.60)
# OnRobot RG2 linkage: joint -> sign relative to the grip angle (0 = open, RG2_CLOSED = fingertips together)
RG2_COUPLING = {"finger_joint": -1.0, "left_outer_proximal_finger_joint": -1.0, "right_inner_proximal_finger_joint": -1.0,
                "left_inner_proximal_finger_joint": -1.0, "right_finger_base_joint": 1.0, "left_finger_base_joint": 1.0}
RG2_CLOSED = math.radians(62.0)
FLOWER_OFFSET = 0.25   # flower trusses hang this far off the vine row plane, on the drone-aisle side
OBSTACLE_PARK = (6.85, 150.0)   # (radius, angle deg): the floor sign waits here, inside the Loop, clear of both robot lanes
TAG_OFFSET = 0.62      # pruning tags hang this far from the cart rail centre line
G2_POSE = {
    "idx01_body_joint1": -0.25, "idx02_body_joint2": 0.5, "idx03_body_joint3": -0.25,
}


def _tri(t: float, period: float) -> float:
  """0..1..0 smooth triangle wave."""
  return 0.5 - 0.5 * math.cos(2.0 * math.pi * (t % period) / period)


class FleetController:
  """Scripted actuator targets for the zone fleet."""

  def __init__(self, model: mujoco.MjModel, enable_vision: bool | None = None) -> None:
    """enable_vision: camera-guided drones / vine-care arm / scout (fleet_vision.py). None reads the
    ROBOFARM_FLEET_VISION environment variable (default on). Off, or if no renderer can be created,
    every machine follows its scripted routine."""
    self.model = model
    if enable_vision is None:
      enable_vision = os.environ.get("ROBOFARM_FLEET_VISION", "1") not in ("0", "false", "off")
    self.enable_vision = bool(enable_vision)
    self.vision = None                      # FleetVision, created lazily on the simulation thread
    from living_plants import LivingPlants
    self.plants = LivingPlants(model)       # breeze on the vine shoots + Growth Lab time-lapse (visual only)
    from growlights import GrowLights
    self.lights = GrowLights(model)         # adjustable RGB grow lights; growth speeds follow them
    self.plants.rate = self.lights.rate_avg
    self._lag: dict[str, float] = {}        # seconds a mobile base has been held back along its path
    self._held: dict[str, float] = {}       # sim time of the last hold request per base
    self.paths = _paths()
    import mars_fleet
    self.mars_rover = mars_fleet.RoverDriver()   # RF1-04 on the Martian haul road (outside the dome)
    self._a: dict[str, int] = {}
    for i in range(model.nu):
      self._a[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)] = i
    self.express_ids = np.array([i for n, i in self._a.items() if n.startswith("express_ra")], dtype=int)
    self.express_speed = 0.16
    self.enabled = True
    self._t_now = 0.0
    from seedline import SeedLineController
    self.seedline = SeedLineController(model)
    from mist import MistFX
    self.mist = MistFX(model)
    from handoff import HandoffController
    self.handoff = HandoffController(model, ready=lambda: self.seedline.stage == "done")
    from growline import GrowController
    self.grow = GrowController(model, self.handoff)
    self.grow.light_rate = lambda: self.lights.rate(0)
    from growline import ShuttleLoop
    self.shuttle1 = ShuttleLoop(model)
    from carehandoff import CareHandoffController
    self._convoy_seen = False
    def _care_go() -> bool:          # first round: once the grow convoy has left (cart 3 rolls 9 s after cart 1)
      self._convoy_seen = self._convoy_seen or self.grow.stage == "drive"
      return self._convoy_seen
    self.care_h = CareHandoffController(model, go=_care_go)
    from flow import FlowController, Ledger
    self.ledger = Ledger()                  # totals, event feed, batch traces (stats panel, end-to-end check)
    self.flow = FlowController(model, self, self.ledger)   # crates: harvest -> pack -> pallet -> dock -> rover
    from crops import CropController
    self.crops = CropController(model, self, [f"care_flower{d}_{k}" for d in range(len(L.CARE_DRONE_AISLES)) for k in range(4)])
    from lifecycle import Lifecycle
    self.life = Lifecycle(model, self)      # batch after batch: harvest cell, bench flow, restocks

  def has(self, name: str) -> bool:
    return name in self._a

  def _set(self, ctrl, name: str, val: float) -> None:
    i = self._a.get(name)
    if i is not None:
      ctrl[i] = val

  def hold(self, key: str, dt: float) -> None:
    """Keeps a path-following base where it is for this step (it resumes its path from the same spot)."""
    self._lag[key] = self._lag.get(key, 0.0) + dt
    self._held[key] = self._t_now

  def is_held(self, key: str) -> bool:
    return self._t_now - self._held.get(key, -1e9) < 0.05

  def set_rg2(self, ctrl, grip: float) -> None:
    """grip 0 (open) .. 1 (closed) for the RG2 on the vine-care arm."""
    q = RG2_CLOSED * min(1.0, max(0.0, grip))
    for jn, sg in RG2_COUPLING.items():
      self._set(ctrl, "care_rg2_" + jn, sg * q)

  def _base(self, ctrl, prefix: str, key: str, t: float) -> None:
    if (prefix + "base_x") not in self._a:
      return
    x, y, yaw = self.paths[key].at(t - self._lag.get(key, 0.0))
    self._set(ctrl, prefix + "base_x", x)
    self._set(ctrl, prefix + "base_y", y)
    self._set(ctrl, prefix + "base_yaw", yaw)

  def targets(self, t: float) -> dict[str, float]:
    """All targets as a dict (also used to initialise qpos)."""
    c: dict[int, float] = {}

    class _C(dict):
      pass
    ctrl = _C()
    self._write(ctrl, t)
    return {k: v for k, v in ctrl.items()}

  def pre_step(self, data: mujoco.MjData) -> None:
    self.lights.pre_step(data)
    self.plants.pre_step(data)
    if not self.enabled:
      return
    self._t_now = float(data.time)
    self._write(data.ctrl, self._t_now)
    self.seedline.pre_step(data)
    self.handoff.pre_step(data)
    self.grow.pre_step(data)
    self.life.pre_step(data)
    self.flow.pre_step(data)
    self.crops.pre_step(data)
    self.shuttle1.pre_step(data)
    self.care_h.pre_step(data)
    self.mist.pre_step(data, self.handoff.wants_spray())
    if self.enable_vision:
      if self.vision is None:
        try:
          from fleet_vision import FleetVision
          self.vision = FleetVision(self.model, self)
        except Exception as ex:  # no GL context etc.: scripted routines keep running
          print(f"[fleet] camera-guided behaviours disabled ({ex})")
          self.enable_vision = False
          return
      self.vision.step(data.ctrl, data)

  def initialize_pose(self, data: mujoco.MjData) -> None:
    """Start every position-controlled fleet joint on its t=0 target (no start-up lurch)."""
    m = self.model
    self.lights.initialize_pose(data)
    self.plants.initialize_pose(data)
    self.seedline.initialize_pose(data)
    self.handoff.initialize_pose(data)
    tmp = np.zeros(m.nu)
    self._write(tmp, 0.0)
    for name, i in self._a.items():
      if m.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
        continue
      if m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_NONE:
        continue   # velocity/motor actuators
      if m.actuator_biasprm[i, 1] == 0.0:
        continue
      if not self._is_fleet(name):
        continue
      j = m.actuator_trnid[i, 0]
      data.qpos[m.jnt_qposadr[j]] = tmp[i]
      data.ctrl[i] = tmp[i]
    self.shuttle1.initialize_pose(data)
    self.care_h.initialize_pose(data)
    self.grow.initialize_pose(data)
    self.life.initialize_pose(data)
    self.flow.initialize_pose(data)
    self.crops.initialize_pose(data)

  _PREFIXES = ("scout_", "m20_", "g2_", "care_", "drone", "shuttle", "boom_", "uvc_", "tug_", "forklift_", "mrover_")

  def _is_fleet(self, name: str) -> bool:
    return name.startswith(self._PREFIXES)

  # ------------------------------------------------------------------
  def _write(self, ctrl, t: float) -> None:
    S = self._set
    # mobile bases
    self._base(ctrl, "scout_", "scout", t)
    self._base(ctrl, "m20_", "m20", t)
    S(ctrl, "m20_scan_l", 0.30 + 0.75 * math.sin(2 * math.pi * t / 3.2))
    S(ctrl, "m20_scan_r", 0.30 + 0.75 * math.sin(2 * math.pi * t / 3.2 + 1.3))
    self._base(ctrl, "g2_", "g2", t)
    self._base(ctrl, "uvc_", "uvc", t)
    self._base(ctrl, "tug_", "tug", t)
    import mars_fleet
    mars_fleet.write(self, ctrl, self.flow.rover_t if self.flow.rover is not None else t, self.mars_rover)

    # Lite3 trot
    ph = 2.0 * math.pi * 2.2 * t
    trot = 0.0 if self.is_held("scout") else 1.0       # stands still while its depth camera sees its lane blocked
    for leg, off in (("FL", 0.0), ("HR", 0.0), ("FR", math.pi), ("HL", math.pi)):
      sw = math.sin(ph + off)
      lift = max(0.0, math.cos(ph + off))
      S(ctrl, f"scout_{leg}_HipX_joint", 0.0)
      S(ctrl, f"scout_{leg}_HipY_joint", LITE3_STAND[1] + 0.22 * sw * trot)
      S(ctrl, f"scout_{leg}_Knee_joint", LITE3_STAND[2] + 0.45 * lift * trot)

    # M20: wheel-leg stance, wheels spin with travel speed, gentle body bob
    bob = 0.06 * math.sin(0.9 * t)
    for leg in ("fl", "fr", "hl", "hr"):
      sg = 1.0 if leg[0] == "f" else -1.0
      S(ctrl, f"m20_{leg}_hipx_joint", 0.0)
      S(ctrl, f"m20_{leg}_hipy_joint", sg * (-0.62 + bob))
      S(ctrl, f"m20_{leg}_knee_joint", sg * (1.24 - 2.0 * bob))
      S(ctrl, f"m20_{leg}_wheel_joint", self.paths["m20"].speed / 0.09)

    # AgiBot G2: torso posture + alternating reach-to-pick arms
    for jn, v in G2_POSE.items():
      S(ctrl, "g2_" + jn, v)
    rl, rr_ = _tri(t, 7.0), _tri(t + 3.5, 7.0)
    S(ctrl, "g2_idx05_body_joint5", 0.35 * math.sin(2 * math.pi * t / 7.0))
    S(ctrl, "g2_idx11_head_joint1", 0.5 * math.sin(2 * math.pi * t / 7.0))
    for side, r, sg in (("l", rl, 1.0), ("r", rr_, -1.0)):
      S(ctrl, f"g2_idx{'2' if side == 'l' else '6'}1_arm_{side}_joint1", sg * (0.3 + 0.9 * r))
      S(ctrl, f"g2_idx{'2' if side == 'l' else '6'}2_arm_{side}_joint2", sg * (-0.4 - 0.5 * r))
      S(ctrl, f"g2_idx{'2' if side == 'l' else '6'}4_arm_{side}_joint4", -1.2 + 0.8 * r)
      S(ctrl, f"g2_idx{'2' if side == 'l' else '6'}6_arm_{side}_joint6", 0.3 * math.sin(3.0 * t))

    # FANUC rail cart: creep along the row, arm alternates left/right vine reaches
    cyc = 9.0
    k = int(t // cyc)
    stops = np.linspace(-2.0, 3.0, 6)
    idx = k % (2 * len(stops) - 2)
    idx = idx if idx < len(stops) else 2 * len(stops) - 2 - idx
    S(ctrl, "care_cart_slide", float(stops[idx]))
    f = (t % cyc) / cyc
    side = 1.0 if (k % 2 == 0) else -1.0
    reach = math.sin(math.pi * min(1.0, max(0.0, (f - 0.25) / 0.6))) if f > 0.25 else 0.0
    S(ctrl, "care_J1", side * (math.pi / 2) * min(1.0, f / 0.25) if f < 0.9 else side * (math.pi / 2) * (1.0 - (f - 0.9) / 0.1))
    S(ctrl, "care_J2", 0.15 + 0.55 * reach)
    S(ctrl, "care_J3", 0.35 - 0.75 * reach + 0.12 * math.sin(6.0 * t) * reach)
    S(ctrl, "care_J4", 0.0)
    S(ctrl, "care_J5", -0.5 + 0.4 * reach)
    S(ctrl, "care_J6", 1.5 * math.sin(2.0 * t) * reach)
    self.set_rg2(ctrl, 1.0 if reach > 0.8 else 0.0)        # snip / grasp at full reach

    # Pollinator drones: fly the vine aisles, dip to flower trusses
    for d in range(2):
      td = t + 11.0 * d
      S(ctrl, f"drone{d}_v", 0.5 + 3.0 * math.sin(2 * math.pi * td / 26.0))
      S(ctrl, f"drone{d}_z", 2.45 + 0.55 * math.sin(2 * math.pi * td / 5.2))
      S(ctrl, f"drone{d}_u", 0.42 * math.sin(2 * math.pi * td / 3.7))
      for k2 in range(4):
        S(ctrl, f"drone{d}_prop{k2}", 60.0 if k2 % 2 == 0 else -60.0)

    # Rack shuttles: travel, lift to a tier, reach into the rack, retract
    for s in range(1):      # shuttle 1 is run by growline.ShuttleLoop
      ts = t + 9.0 * s
      cyc_s = 16.0
      ks = int(ts // cyc_s)
      fs = (ts % cyc_s) / cyc_s
      run = (-1.8, 0.2, 1.9, -0.6, 1.1)[ks % 5]
      tier = (1, 4, 2, 5, 3)[ks % 5]
      S(ctrl, f"shuttle{s}_run", run)
      rsg = 1.0 if (ks % 2 == 0) else -1.0
      if s == 0:      # empty tray gripper checking shelves until the grow hand-off takes it over (growline.py)
        S(ctrl, "shuttle0_lift", tier * L.RACK_PITCH + 0.2 if fs > 0.2 else 0.5)
        for jn in ("shuttle0_reach", "shuttle0_reach2"):
          S(ctrl, jn, rsg * 0.3 if 0.5 < fs < 0.8 else 0.0)
        continue
      S(ctrl, f"shuttle{s}_lift", tier * L.RACK_PITCH if fs > 0.2 else 0.3)
      S(ctrl, f"shuttle{s}_reach", rsg * 0.7 if 0.5 < fs < 0.8 else 0.0)

    # Carousels + turntable + fan-like constant spins
    S(ctrl, "carousel0", 0.35)
    S(ctrl, "carousel1", -0.35)
    S(ctrl, "hall_turntable", 0.3)

    # Misting boom sweeps the nursery
    bv = L.NURSERY_V0 + (L.NURSERY_V1 - L.NURSERY_V0) * _tri(t, 28.0)
    tv, tw = self.handoff.boom_override()          # while the new trays are being misted the boom parks over them
    S(ctrl, "boom_v", (1.0 - tw) * bv + tw * tv)

    # Forklift: takes the pallet to the dock when it is full enough (flow.py decides)
    S(ctrl, "forklift_drive", self.flow.fork["drive"])
    S(ctrl, "forklift_lift", self.flow.fork["lift"])

    # Harvest Express rollers
    if len(self.express_ids):
      ctrl[self.express_ids] = self.express_speed / 0.03
