"""The driving cargo rover outside RoboFarm One (Mars exterior).

RF1-04 runs the harvest out: it comes in from the crater-rim cut along the haul road, swings round on
the dispatch apron next to RF1-03 (docked and loading through the bellows tunnel), waits while its bay
is topped up, then drives the load back out through the rim and returns empty. It is a real body:
planar base (x, y, yaw) on position actuators plus six free-spinning wheel hinges on velocity
actuators, driven from FleetController like the indoor machines. Visual only (contype 0).

Meshes: assets/packs/mars (python blender/build_mars_pack.py). Without the pack nothing is added.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import campus_layout as L

PREFIX = "mrover_"
WHEEL_R = 0.80
WHEELS_X = (-3.0, 0.0, 3.0)            # axle positions in the body frame (middle axle at the origin)
WHEEL_Y = 1.86
SPEED = 3.2                            # m/s on the haul road
TURN_SPEED = 1.6                       # m/s through the apron turn
WAIT_APRON = 9.0                       # s parked on the apron while the bay is loaded
WAIT_OUT = 7.0                         # s out of sight beyond the rim cut
EXTENT = 95.0


def _yard_pt(u: float, v: float) -> tuple[float, float]:
  """Dispatch-yard frame of blender/bl_mars.yard_frame(): +v outward from the dock portal."""
  store = L.ZONE_BY_KEY["store"].theta
  fx, fy = L.polar(L.DOME_BASE_R + 0.36, store)
  yaw = math.radians(store) - math.pi / 2
  c, s = math.cos(yaw), math.sin(yaw)
  return fx + c * u - s * v, fy + s * u + c * v


def _route() -> list[tuple[str, list[tuple[float, float]], float]]:
  """Legs of one cycle: (kind, world points, speed or wait seconds)."""
  inbound = [(56.0, 16.6), (40.0, 16.6), (18.0, 16.6), (9.0, 16.6)]
  turn = []
  cu, cv, r = 7.0, 14.75, 1.85                       # U-turn on the apron mouth, clear of the docked rover
  for k in range(1, 12):
    a = math.pi / 2 + math.pi * k / 11
    turn.append((cu + r * math.cos(a) - 2.0 * math.sin(math.pi * k / 11), cv + r * math.sin(a)))
  outbound = [(9.0, 12.9), (18.0, 12.9), (40.0, 12.9), (56.0, 12.9)]
  back = [(59.5, 14.75), (56.0, 16.6)]
  W = lambda pts: [_yard_pt(u, v) for u, v in pts]
  return [("drive", W(inbound), SPEED), ("drive", W([(9.0, 16.6)] + turn + [(9.0, 12.9)]), TURN_SPEED),
          ("wait", W([(9.0, 12.9)]), WAIT_APRON), ("drive", W(outbound), SPEED),
          ("drive", W([(56.0, 12.9)] + back), TURN_SPEED), ("wait", W([(56.0, 16.6)]), WAIT_OUT)]


class RoverDriver:
  """Time -> (x, y, yaw, wheel speed) along the cycle, with a smooth heading."""

  def __init__(self) -> None:
    self.legs = []
    t = 0.0
    for kind, pts, val in _route():
      p = np.asarray(pts, float)
      if kind == "wait":
        self.legs.append((t, t + val, kind, p, None, 0.0))
        t += val
        continue
      seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
      cum = np.concatenate([[0.0], np.cumsum(seg)])
      dur = cum[-1] / val
      self.legs.append((t, t + dur, kind, p, cum, val))
      t += dur
    self.period = t
    self._yaw = None
    self.origin = tuple(self.legs[0][3][0])          # route start = the base body's zero pose

  def _pos(self, leg, tt: float):
    t0, t1, kind, p, cum, v = leg
    if kind == "wait":
      return p[0], 0.0
    s = min(max((tt - t0) * v, 0.0), cum[-1])
    i = min(int(np.searchsorted(cum, s, side="right") - 1), len(p) - 2)
    f = (s - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)
    return p[i] + f * (p[i + 1] - p[i]), v

  def at(self, t: float) -> tuple[float, float, float, float]:
    tt = t % self.period
    leg = next(l for l in self.legs if l[0] <= tt < l[1]) if tt < self.legs[-1][1] else self.legs[-1]
    xy, v = self._pos(leg, tt)
    # heading from a short look-ahead along the whole cycle (keeps the last heading while parked)
    ahead = None
    for dt in (0.4, 0.8, 1.6):
      t2 = (t + dt) % self.period
      l2 = next((l for l in self.legs if l[0] <= t2 < l[1]), self.legs[-1])
      xy2, _ = self._pos(l2, t2)
      if np.linalg.norm(xy2 - xy) > 0.05:
        ahead = xy2
        break
    yaw = self._yaw if self._yaw is not None else 0.0
    if ahead is not None:
      yaw_t = math.atan2(ahead[1] - xy[1], ahead[0] - xy[0])
      if self._yaw is None:
        yaw = yaw_t
      else:
        yaw = self._yaw + ((yaw_t - self._yaw + math.pi) % (2 * math.pi) - math.pi)
    self._yaw = yaw
    return float(xy[0]), float(xy[1]), float(yaw), float(v / WHEEL_R)


def add_mars_rover(spec, world) -> dict[str, Any]:
  """Adds RF1-04 if the mars pack is built. Returns {} otherwise."""
  import campus
  from fleet import _inertial, _pos_act, _vel_act
  import mujoco
  pack = campus.register_pack(spec, "mars")
  if not pack:
    return {}
  groups: dict[str, list[dict[str, Any]]] = {}
  for me in pack["meshes"]:
    groups.setdefault(me["group"], []).append(me)
  # planar base whose zero pose is the start of the route (so even an un-initialised model keeps the
  # rover outside on the haul road, never in the robot core)
  x0, y0, yaw0, _ = RoverDriver().at(0.0)
  mass = 900.0
  base = world.add_body(name=PREFIX + "base", pos=[x0, y0, 0.0])
  _inertial(base, mass, (4.0, 2.0, 1.5))
  kp = 55.0 * mass
  for jn, ax in (("base_x", [1, 0, 0]), ("base_y", [0, 1, 0])):
    base.add_joint(name=PREFIX + jn, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=[-EXTENT, EXTENT], damping=0.05 * kp)
    _pos_act(spec, PREFIX + jn, PREFIX + jn, kp, -EXTENT, EXTENT)
  base.add_joint(name=PREFIX + "base_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=2.0 * mass)
  _pos_act(spec, PREFIX + "base_yaw", PREFIX + "base_yaw", 30.0 * mass, -1e4, 1e4)
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  for me in groups.get("rover_body", []):
    base.add_geom(name=f"{PREFIX}{me['name']}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{me['name']}_mesh",
                  material=me["material"], **vis)
  for side, yy in (("l", WHEEL_Y), ("r", -WHEEL_Y)):
    for k, xx in enumerate(WHEELS_X):
      w = base.add_body(name=f"{PREFIX}wheel_{side}{k}", pos=[xx, yy, WHEEL_R])
      _inertial(w, 20.0, (0.8, 0.3, 0.8))
      jn = f"{PREFIX}wheel_{side}{k}"
      w.add_joint(name=jn, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=4.0)
      _vel_act(spec, jn, jn, 400.0)
      for me in groups.get(f"rover_wheel_{side}", []):
        w.add_geom(name=f"{PREFIX}{side}{k}_{me['name']}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{me['name']}_mesh",
                   material=me["material"], **vis)
  return {"mars_rover": base.name}


def write(fleet, ctrl, t: float, driver: RoverDriver) -> None:
  """FleetController hook: base pose + wheel spin for time t."""
  if (PREFIX + "base_x") not in fleet._a:
    return
  x, y, yaw, w = driver.at(t)
  x0, y0 = driver.origin
  fleet._set(ctrl, PREFIX + "base_x", x - x0)
  fleet._set(ctrl, PREFIX + "base_y", y - y0)
  fleet._set(ctrl, PREFIX + "base_yaw", yaw)
  for side in ("l", "r"):
    for k in range(3):
      fleet._set(ctrl, f"{PREFIX}wheel_{side}{k}", w)
