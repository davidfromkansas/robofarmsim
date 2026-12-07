"""Crops that change: tomato trusses in the Care zone go from blossom to ripe fruit and get picked.

Each blossom truss (`care_flower*`, the yellow clusters the pollinator drones look for) has a life:

  blossom -> (a drone hovers at it) fruit set: small green fruit -> full-size green fruit -> ripe red fruit
          -> the next drone that passes picks the truss, carries it under its hull and drops it in the
             harvest tote at the Loop end of its aisle -> a new blossom grows out of the vine

While a truss carries fruit its blossoms are tucked away behind the vine row, so the drones' cameras only
find trusses that really need pollinating. The fruit stages are pre-built mocap bodies (geom group 1) that
swap places, because the web viewer only streams poses (no colour or size changes at runtime). Nothing
here is yellow, orange or tan (station and drone cameras key on those colours).
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

import campus_layout as L

SPH = mujoco.mjtGeom.mjGEOM_SPHERE
BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
CAP = mujoco.mjtGeom.mjGEOM_CAPSULE

STAGES = ("set", "green", "ripe")
FRUIT_R = (0.011, 0.024, 0.031)
# seconds a truss spends in each state (time-lapse)
T_SET, T_GREEN, T_RIPE_MIN, T_BARE = 28.0, 45.0, 6.0, 14.0
SWAP_T = 1.6
TOTE_V = -2.55                         # harvest tote at the Loop end of each drone aisle (Care-local v)
TOTE_Z = 0.72
FRUIT_PER_TRUSS = 6
PARK = np.array([0.0, 0.0, -3.0])
# fruit positions on a truss (y along the row, z down), largest at the top like a real tomato truss
LAYOUT = ((0.0, 0.0), (0.045, -0.035), (-0.042, -0.04), (0.012, -0.085), (-0.03, -0.115), (0.03, -0.13))


def add_crops(spec: mujoco.MjSpec, world, flowers: list[str], attach=None, groups=None) -> dict[str, Any]:
  have = {m.name for m in spec.materials}
  for n, c, kw in (("cr_green", [0.42, 0.62, 0.20, 1], {}), ("cr_set", [0.50, 0.70, 0.28, 1], {}),
                   ("cr_ripe", [0.80, 0.07, 0.05, 1], dict(specular=0.8, shininess=0.9)), ("cr_calyx", [0.12, 0.36, 0.12, 1], {}),
                   ("cr_tote", [0.12, 0.42, 0.75, 1], {}), ("cr_stand", [0.80, 0.82, 0.84, 1], {})):
    if n not in have:
      spec.add_material(name=n, rgba=c, **({"specular": 0.3, "shininess": 0.4} | kw))
  v1 = dict(mass=0.0, contype=0, conaffinity=0, group=1)
  v2 = dict(mass=0.0, contype=0, conaffinity=0, group=2)
  yaw = L.zone_yaw("care")
  q = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
  for i, _ in enumerate(flowers):
    for s, st in enumerate(STAGES):
      b = world.add_body(name=f"cr_{st}{i}", pos=PARK.tolist(), quat=q, mocap=True)
      r = FRUIT_R[s]
      k_sc = (0.45, 0.85, 1.0)[s]
      b.add_geom(name=f"cr_{st}{i}_stem", type=CAP, fromto=[0, 0, 0.03, 0, 0, -0.13 * k_sc], size=[0.0035], material="cr_calyx", **v1)
      for k, (dy, dz) in enumerate(LAYOUT):
        rr = r * (1.0 - 0.07 * k)
        px = 0.012 * ((k % 2) * 2 - 1)
        b.add_geom(name=f"cr_{st}{i}_f{k}", type=SPH, pos=[px, dy * k_sc, dz * k_sc - rr], size=[rr], material=("cr_set", "cr_green", "cr_ripe")[s], **v1)
        b.add_geom(name=f"cr_{st}{i}_c{k}", type=CYL, pos=[px, dy * k_sc, dz * k_sc - 0.002], size=[rr * 0.55, 0.002], material="cr_calyx", **v1)
  # harvest totes at the Loop end of the two drone aisles
  for d, ua in enumerate(L.CARE_DRONE_AISLES):
    x, y = L.zone_point("care", ua, TOTE_V)
    tb = world.add_body(name=f"cr_tote{d}", pos=[x, y, 0.0], quat=q)
    for sx in (-1, 1):
      for sy in (-1, 1):
        tb.add_geom(name=f"cr_tote{d}_leg{sx}{sy}", type=BOX, pos=[sx * 0.17, sy * 0.12, TOTE_Z / 2 - 0.08], size=[0.012, 0.012, TOTE_Z / 2 - 0.08], material="cr_stand", **v2)
    tb.add_geom(name=f"cr_tote{d}_shelf", type=BOX, pos=[0, 0, TOTE_Z - 0.165], size=[0.20, 0.15, 0.008], material="cr_stand", **v2)
    if not (attach and attach(tb, groups, "crate", f"cr_tote{d}_crate", pos=(0, 0, TOTE_Z - 0.155), grp=2,
                              remap={"cp_fleet_crate": "cp_fleet_crate_blue"} if "cp_fleet_crate_blue" in have else None)):
      for i, (px, py, sx, sy) in enumerate(((0.2, 0, 0.006, 0.15), (-0.2, 0, 0.006, 0.15), (0, 0.15, 0.2, 0.006), (0, -0.15, 0.2, 0.006))):
        tb.add_geom(name=f"cr_tote{d}_w{i}", type=BOX, pos=[px, py, TOTE_Z - 0.085], size=[sx, sy, 0.07], material="cr_tote", **v2)
    # a heap of picked fruit in the tote (static: the tote is emptied through the floor chute below it)
    for k in range(9):
      tb.add_geom(name=f"cr_tote{d}_h{k}", type=SPH, pos=[-0.12 + 0.12 * (k % 3), -0.07 + 0.07 * (k // 3), TOTE_Z - 0.125 + 0.012 * ((k * 7) % 3)],
                  size=[0.03], material="cr_ripe", **v2)
  return {"trusses": len(flowers)}


def _smooth(u: float) -> float:
  u = min(1.0, max(0.0, u))
  return u * u * (3 - 2 * u)


class CropController:
  def __init__(self, model: mujoco.MjModel, fleet, flowers: list[str]) -> None:
    self.m, self.fleet, self.led = model, fleet, fleet.ledger
    self.dt = model.opt.timestep

    def mid(n: str) -> int:
      b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
      return int(model.body_mocapid[b]) if b >= 0 else -1
    self.flower = [mid(n) for n in flowers]
    self.var = [[mid(f"cr_{st}{i}") for st in STAGES] for i in range(len(flowers))]
    self.drone = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"drone{d}") for d in range(len(L.CARE_DRONE_AISLES))]
    self.ok = bool(flowers) and min(self.flower + [v for vs in self.var for v in vs] + self.drone) >= 0
    if not self.ok:
      return
    self.home = [model.body_pos[model.body(n).id].copy() for n in flowers]        # truss point (world)
    yaw = L.zone_yaw("care")
    self.u_axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    self.v_axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    # which way is "back into the vine row" for each truss
    self.back = []
    for i, n in enumerate(flowers):
      d = int(n.split("care_flower")[1].split("_")[0])
      ua = L.CARE_DRONE_AISLES[d]
      row_u = L.VINE_ROWS_U[0] if ua < 0 else L.VINE_ROWS_U[-1]
      self.back.append(self.u_axis * (0.30 if row_u > ua else -0.30))
    self.aisle = [int(n.split("care_flower")[1].split("_")[0]) for n in flowers]
    self.state = ["flower"] * len(flowers)
    self.t_in = [-10.0] * len(flowers)        # sim time the state began
    self.near = [0.0] * len(flowers)          # seconds a drone has hovered at the blossom
    self.carry: list[int | None] = [None] * len(self.drone)      # truss index a drone carries
    self.fly: list[tuple[int, np.ndarray, float]] = []           # (truss, start pos, t0): fruit dropping into the tote
    self.tote = [np.array([*L.zone_point("care", ua, TOTE_V), TOTE_Z - 0.06]) for ua in L.CARE_DRONE_AISLES]
    self.picked = 0
    # start with the trusses at different ages so there is always something to see
    for i in range(len(flowers)):
      if i % 4 == 1:
        self.state[i], self.t_in[i] = "green", -20.0 - 5.0 * i
      elif i % 4 == 3:
        self.state[i], self.t_in[i] = "set", -6.0 * i

  def counts(self) -> dict[str, int]:
    return {s: self.state.count(s) for s in ("flower", "set", "green", "ripe")}

  def _place(self, data, i: int, t: float) -> None:
    """Poses of truss i's blossom and fruit bodies for its state (a swap slides the old one back into the vine)."""
    st, age = self.state[i], t - self.t_in[i]
    f = _smooth(age / SWAP_T)
    home, back = self.home[i], self.back[i]
    mp = data.mocap_pos
    order = ("flower",) + STAGES
    for k, name in enumerate(order):
      mid = self.flower[i] if k == 0 else self.var[i][k - 1]
      if name == st:
        mp[mid] = home + back * (1.0 - f)                    # grows out of the vine
      elif st in order and order.index(st) == (k + 1) % 4 and f < 1.0 and st != "flower":
        mp[mid] = home + back * f                            # the stage before: back behind the leaves
      elif k == 0:
        mp[mid] = home + back * 1.0 + (0, 0, -6.0) if st != "flower" else home     # blossom tucked away out of the cameras' sight
      else:
        mp[mid] = PARK

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    t = float(data.time)
    led = self.led
    dpos = [data.xpos[b] for b in self.drone]
    vision = getattr(self.fleet, "vision", None) is not None
    for i in range(len(self.state)):
      st, age = self.state[i], t - self.t_in[i]
      if st == "flower" and age > SWAP_T:
        self.home[i] = data.mocap_pos[self.flower[i]].copy()     # a blossom at rest stays wherever it is (tests move them)
      if st == "flower":
        dp = dpos[self.aisle[i]] - self.home[i]
        close = abs(float(dp @ self.v_axis)) < 0.22 and abs(dp[2] - 0.15) < 0.35 and (abs(float(dp @ self.u_axis)) < 0.5 or not vision)
        self.near[i] = self.near[i] + self.dt if close else 0.0
        if self.near[i] > (1.6 if vision else 0.5) and age > SWAP_T:
          self.state[i], self.t_in[i], self.near[i] = "set", t, 0.0
          led.add("trusses_set")
          led.say("care", f"Fruit set on a tomato truss after drone {self.aisle[i] + 1}'s visit")
      elif st == "set" and age > T_SET:
        self.state[i], self.t_in[i] = "green", t
      elif st == "green" and age > T_GREEN:
        self.state[i], self.t_in[i] = "ripe", t
        led.say("care", "A tomato truss is ripe")
      elif st == "ripe" and age > T_RIPE_MIN:
        d = self.aisle[i]
        dp = dpos[d] - self.home[i]
        if self.carry[d] is None and abs(float(dp @ self.v_axis)) < 0.45:
          self.carry[d] = i
          self.state[i], self.t_in[i] = "carried", t
      elif st == "bare" and age > T_BARE:
        self.state[i], self.t_in[i] = "flower", t
      if st not in ("carried", "bare", "drop") and not (st == "flower" and age > SWAP_T):
        self._place(data, i, t)
    # picked trusses: fly to the drone, ride under it, drop into the tote at the end of the aisle
    for d, i in enumerate(self.carry):
      if i is None:
        continue
      mid = self.var[i][2]
      age = t - self.t_in[i]
      under = dpos[d] + (0, 0, -0.10)
      f = _smooth(age / 0.9)
      data.mocap_pos[mid] = self.home[i] + (under - self.home[i]) * f + (0, 0, 0.12 * math.sin(math.pi * f))
      data.mocap_pos[self.flower[i]] = self.home[i] + self.back[i] + (0, 0, -6.0)
      for k in (0, 1):
        data.mocap_pos[self.var[i][k]] = PARK
      if age > 1.2 and float((dpos[d] - self.tote[d]) @ self.v_axis) < 1.0:
        self.fly.append((i, under.copy(), t))
        self.state[i] = "drop"
        self.carry[d] = None
    for i, p0, t0 in list(self.fly):
      d = self.aisle[i]
      f = (t - t0) / 0.9
      if f >= 1.0:
        self.fly.remove((i, p0, t0))
        data.mocap_pos[self.var[i][2]] = PARK
        self.state[i], self.t_in[i] = "bare", t
        self.picked += 1
        led.add("tomatoes_picked", FRUIT_PER_TRUSS); led.add("trusses_picked")
        led.say("harvest", f"Drone {d + 1} dropped a ripe truss in the Care tote ({FRUIT_PER_TRUSS} tomatoes)")
        continue
      g = f * f
      data.mocap_pos[self.var[i][2]] = p0 + (self.tote[d] - p0) * np.array([f, f, g])

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if self.ok:
      for i in range(len(self.state)):
        self._place(data, i, float(data.time) + SWAP_T)
