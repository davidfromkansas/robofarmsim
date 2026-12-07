"""The batch loop that keeps the Seed -> Propagate -> Grow chain running for ever.

seedline.py, handoff.py and growline.py each run one batch. This module closes the loop so that batch
follows batch with nobody touching anything:

  * Harvest cell at the rack A station: when shuttle 0 has set the grown tray back on the cart, a cutter
    bridge sweeps over it, the heads travel into a crate and the crate goes down a floor hatch to the
    cold dock (it comes out again on the Harvest Express, see hall.py). The cut tray keeps its seedlings
    (cut-and-come-again), rides the cart back to the nursery and the loader sets it back on the bench:
    the grow tray and all three carts make the whole round trip by contact only.
  * Bench flow: the seeded trays the loader set out stay on the bench as visual twins and move one stage
    down the bench lane with every batch (sprouts -> seedlings -> ready), so the nursery always shows
    every age. The real trays, seeds and cover granules go back to the supply end of the seeding line
    (`SeedLineController.restock`): that is the one place consumables are refilled out of thin air, at the
    moment the twins take their place, so nothing on the bench changes.
  * The three tower plugs are put back in cart 2's tray once the convoy is home.

Visual twins and effects are mocap bodies in geom group 1 (like mist.py and sprouts.py).
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

import campus_layout as L
import growline as G
import handoff as H
import seedline as S

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
MESH = mujoco.mjtGeom.mjGEOM_MESH
SLIDE = mujoco.mjtJoint.mjJNT_SLIDE

# ---- bench lane stages (Propagate v of the three trays of each stage; stage 0 = the slots the loader fills) ----
STAGE_DV = 1.08
N_STAGE = 4
STAGE_RISE = (0.0, 0.38, 0.72, 1.0)          # how far the seedlings of each stage have come up
CANOPY_H = 0.125                              # height of the grown seedlings above the growing mix
SHIFT_T = 7.0                                 # seconds a bench shift takes

# ---- harvest cell (Grow zone-local u, v): column on the far side of the cart from the shuttle ----
HV_COL = (G.RACK_U - 0.78, G.STATION_V)       # column base
HV_RAIL_Z = 1.62                              # cantilever rail height
HV_HEAD_Z0 = 1.50                             # cutter head origin height with hv_z = 0
HV_CRATE = (G.RACK_U - 0.80, G.STATION_V + 0.62)   # crate stand / floor hatch centre
HV_CRATE_Z = 0.62                             # crate underside when it is up
CRATE_L, CRATE_W = 0.40, 0.30


def attach(body, groups: dict[str, list[dict[str, Any]]], group: str, name: str, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0),
           grp: int = 1, skip: tuple[str, ...] = (), remap: dict[str, str] | None = None) -> bool:
  """Pack meshes of `group` on a body as visual-only geoms (geom group 1: never merged by the static batcher)."""
  parts = groups.get(group)
  if not parts:
    return False
  for me in parts:
    if me["material"] in skip:
      continue
    body.add_geom(name=f"{name}_{me['material'].replace('cp_fleet_', '')}", type=MESH, meshname=f"{me['name']}_mesh",
                  material=(remap or {}).get(me["material"], me["material"]), pos=[float(v) for v in pos],
                  quat=[float(v) for v in quat], mass=0.0, contype=0, conaffinity=0, group=grp)
  return True


def _qz(yaw: float) -> list[float]:
  return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def add_lifecycle(spec: mujoco.MjSpec, world, groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
  S._materials(spec)
  have = {m.name for m in spec.materials}
  for n, c in (("lc_verm", [0.86, 0.80, 0.66, 1]), ("lc_leaf", [0.30, 0.68, 0.22, 1]), ("lc_hatch", [0.05, 0.06, 0.07, 1]),
               ("lc_crate", [0.16, 0.62, 0.34, 1])):
    if n not in have:
      spec.add_material(name=n, rgba=c, specular=0.2, shininess=0.3)
  if "lc_glow" not in have:
    spec.add_material(name="lc_glow", rgba=[0.35, 0.95, 0.85, 1], emission=0.9)
  vis1 = dict(mass=0.0, contype=0, conaffinity=0, group=1)
  vis2 = dict(mass=0.0, contype=0, conaffinity=0, group=2)
  verm = "cp_fleet_vermiculite" if "cp_fleet_vermiculite" in have else "lc_verm"

  # ---- bench twins: a tray shell with its vermiculite cover, and a canopy of seedlings that rises out of it ----
  for n in range(3 * N_STAGE):
    tb = world.add_body(name=f"nb_tray{n}", pos=[0, 0, -2.0], mocap=True)
    if not attach(tb, groups, "sl_tray", f"nb_tray{n}"):
      tb.add_geom(name=f"nb_tray{n}_g", type=BOX, pos=[0, 0, S.TH / 2], size=[S.TL / 2, S.TW / 2, S.TH / 2], material="sl_tray", **vis1)
    tb.add_geom(name=f"nb_tray{n}_cover", type=BOX, pos=[0, 0, S.CAP_TOP - 0.0015], size=[S.TL / 2 - 0.006, S.TW / 2 - 0.006, 0.003], material=verm, **vis1)
    cb = world.add_body(name=f"nb_can{n}", pos=[0, 0, -2.0], mocap=True)
    if not attach(cb, groups, "gt_fill", f"nb_can{n}", skip=("cp_fleet_soil",)):
      cb.add_geom(name=f"nb_can{n}_g", type=BOX, pos=[0, 0, S.CAP_TOP + 0.04], size=[S.TL / 2 - 0.03, S.TW / 2 - 0.03, 0.04], material="lc_leaf", **vis1)

  # ---- harvest cell: column, cantilever rail, cutter head (two real slides), crate stand with a floor hatch ----
  gyaw = L.zone_yaw("grow")
  cx, cy = L.zone_point("grow", *HV_COL)
  root = world.add_body(name="hv_root", pos=[cx, cy, 0.0], quat=_qz(gyaw))
  reach = 1.35
  root.add_geom(name="hv_foot", type=BOX, pos=[0, 0, 0.012], size=[0.16, 0.16, 0.012], material="fl_dark", **vis2)
  root.add_geom(name="hv_column", type=BOX, pos=[0, 0, HV_RAIL_Z / 2], size=[0.05, 0.05, HV_RAIL_Z / 2], material="fl_white", **vis2)
  root.add_geom(name="hv_band", type=BOX, pos=[0, 0, 0.30], size=[0.053, 0.053, 0.04], material="fl_green", **vis2)
  root.add_geom(name="hv_rail", type=BOX, pos=[reach / 2 - 0.05, 0, HV_RAIL_Z], size=[reach / 2 + 0.05, 0.035, 0.04], material="fl_steel", **vis2)
  root.add_geom(name="hv_brace", type=BOX, pos=[0.20, 0, HV_RAIL_Z - 0.20], quat=[math.cos(-math.pi / 8), 0, math.sin(-math.pi / 8), 0],
                size=[0.25, 0.015, 0.015], material="fl_steel", **vis2)
  root.add_geom(name="hv_beacon", type=CYL, pos=[0, 0, HV_RAIL_Z + 0.07], size=[0.03, 0.03], material="lc_glow", **vis2)
  car = root.add_body(name="hv_carriage", pos=[0.30, 0, HV_RAIL_Z])
  car.add_joint(name="hv_x", type=SLIDE, axis=[1, 0, 0], range=[0.0, 1.0], damping=60.0)
  S._inertial(car, 4.0, (0.2, 0.2, 0.2)); car.gravcomp = 1.0
  S._pos(spec, "hv_x", "hv_x", 3000.0, 0.0, 1.0)
  car.add_geom(name="hv_car_g", type=BOX, pos=[0, 0, -0.02], size=[0.08, 0.06, 0.07], material="fl_dark", **vis1)
  hd = car.add_body(name="hv_head", pos=[0, 0, HV_HEAD_Z0 - HV_RAIL_Z])
  hd.add_joint(name="hv_z", type=SLIDE, axis=[0, 0, 1], range=[-0.60, 0.0], damping=60.0)
  S._inertial(hd, 2.0, (0.2, 0.3, 0.3)); hd.gravcomp = 1.0
  S._pos(spec, "hv_z", "hv_z", 3000.0, -0.60, 0.0)
  hd.add_geom(name="hv_ram", type=BOX, pos=[0, 0, 0.20], size=[0.025, 0.025, 0.30], material="fl_steel", **vis1)
  hd.add_geom(name="hv_bar", type=BOX, pos=[0, 0, -0.10], size=[0.035, S.TW / 2 + 0.03, 0.02], material="fl_white", **vis1)
  hd.add_geom(name="hv_blade", type=BOX, pos=[0.03, 0, -0.125], size=[0.012, S.TW / 2 + 0.02, 0.004], material="fl_steel", **vis1)
  hd.add_geom(name="hv_light", type=BOX, pos=[-0.036, 0, -0.10], size=[0.002, S.TW / 2 + 0.02, 0.008], material="lc_glow", **vis1)
  for k in range(3):       # suction cups that lift the cut heads
    hd.add_geom(name=f"hv_cup{k}", type=CYL, pos=[-0.01, (k - 1) * S.PY, -0.135], size=[0.018, 0.012], material="fl_dark", **vis1)
  # crate stand: a hatch in the floor with a glowing rim; the crate rides a lift plate up out of it
  hx, hy = L.zone_point("grow", *HV_CRATE)
  st = world.add_body(name="hv_stand", pos=[hx, hy, 0.0], quat=_qz(gyaw))
  st.add_geom(name="hv_hatch", type=BOX, pos=[0, 0, 0.004], size=[CRATE_L / 2 + 0.06, CRATE_W / 2 + 0.06, 0.004], material="lc_hatch", **vis2)
  for k, (px, py, sx, sy) in enumerate(((0, CRATE_W / 2 + 0.075, CRATE_L / 2 + 0.09, 0.015), (0, -CRATE_W / 2 - 0.075, CRATE_L / 2 + 0.09, 0.015),
                                        (CRATE_L / 2 + 0.075, 0, 0.015, CRATE_W / 2 + 0.06), (-CRATE_L / 2 - 0.075, 0, 0.015, CRATE_W / 2 + 0.06))):
    st.add_geom(name=f"hv_rim{k}", type=BOX, pos=[px, py, 0.010], size=[sx, sy, 0.010], material="lc_glow", **vis2)
  lift = world.add_body(name="hv_lift", pos=[hx, hy, -2.0], quat=_qz(gyaw), mocap=True)
  lift.add_geom(name="hv_lift_plate", type=BOX, pos=[0, 0, -0.012], size=[CRATE_L / 2 + 0.03, CRATE_W / 2 + 0.03, 0.012], material="fl_steel", **vis1)
  lift.add_geom(name="hv_lift_post", type=CYL, pos=[0, 0, -0.012 - 0.40], size=[0.035, 0.40], material="fl_steel", **vis1)
  if not attach(lift, groups, "crate", "hv_crate"):
    lift.add_geom(name="hv_crate_g", type=BOX, pos=[0, 0, 0.07], size=[CRATE_L / 2, CRATE_W / 2, 0.07], material="lc_crate", **vis1)
  return {"harvest_cell": (cx, cy)}


def _smooth(u: float) -> float:
  u = min(1.0, max(0.0, u))
  return u * u * u * (10 - 15 * u + 6 * u * u)


class BenchFlow:
  """Visual twins of the seeded trays, moving one stage down the nursery bench lane with every batch."""

  def __init__(self, model: mujoco.MjModel) -> None:
    def mid(n: str) -> int:
      b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
      return int(model.body_mocapid[b]) if b >= 0 else -1
    self.tray = [mid(f"nb_tray{n}") for n in range(3 * N_STAGE)]
    self.can = [mid(f"nb_can{n}") for n in range(3 * N_STAGE)]
    self.ok = min(self.tray + self.can) >= 0
    self.yaw = L.zone_yaw("propagate")
    self.q = np.array(_qz(self.yaw))
    # rows: each twin has a stage (0..3, or -1 = spare, parked under the floor) and a slot 0..2 within the stage
    self.stage = [-1, -1, -1] + [s for s in (1, 2, 3) for _ in range(3)]
    self.slot = [0, 1, 2] * N_STAGE
    self.off = np.zeros((3 * N_STAGE, 3))        # pose offset of a twin from its nominal slot (it replaced a real tray)
    self._anim: float | None = None
    self.shifts = 0

  def _pose(self, n: int, f: float) -> tuple[np.ndarray, float] | None:
    """World position of twin n and the rise of its seedlings, f = progress of the running shift (0 = at rest)."""
    s = self.stage[n]
    if s < 0:
      return None
    if s == N_STAGE - 1:
      f = 0.0                                  # the ready trays stay; the stage behind slides in over them
    v = H.SLOT_V[self.slot[n]] + (s + f) * STAGE_DV
    x, y = L.zone_point("propagate", H.LANE_U, v)
    r0 = STAGE_RISE[s]
    r1 = STAGE_RISE[min(s + 1, N_STAGE - 1)]
    return np.array([x, y, H.BENCH_Z]) + self.off[n] * (1.0 - f), r0 + (r1 - r0) * f

  def write(self, data: mujoco.MjData, f: float = 0.0) -> None:
    if not self.ok:
      return
    for n in range(3 * N_STAGE):
      p = self._pose(n, f)
      if p is None:
        data.mocap_pos[self.tray[n]] = data.mocap_pos[self.can[n]] = (0, 0, -2.0)
        continue
      pos, rise = p
      data.mocap_pos[self.tray[n]] = pos
      data.mocap_quat[self.tray[n]] = self.q
      data.mocap_pos[self.can[n]] = pos + (0, 0, -(1.0 - rise) * CANOPY_H) if rise > 0.02 else (0, 0, -2.0)
      data.mocap_quat[self.can[n]] = self.q

  def take_over(self, data: mujoco.MjData, poses: list[np.ndarray]) -> None:
    """The spare twins take the place of the real trays in the loader's slots (same pose, so nothing is seen)."""
    spare = [n for n in range(3 * N_STAGE) if self.stage[n] < 0]
    for k, n in enumerate(spare[:3]):
      self.stage[n], self.slot[n] = 0, k
      x, y = L.zone_point("propagate", H.LANE_U, H.SLOT_V[k])
      self.off[n] = poses[k] - np.array([x, y, H.BENCH_Z]) if k < len(poses) else 0.0
    self._anim = 0.0

  def step(self, data: mujoco.MjData, dt: float) -> None:
    if not self.ok or self._anim is None:
      return
    self._anim += dt
    f = _smooth(self._anim / SHIFT_T)
    if self._anim >= SHIFT_T:
      # the oldest stage has been met by the one behind it: its twins become the spares
      for n in range(3 * N_STAGE):
        if self.stage[n] == N_STAGE - 1:
          self.stage[n] = -1
        elif self.stage[n] >= 0:
          self.stage[n] += 1
      self.off[:] = 0.0
      self._anim = None
      self.shifts += 1
      self.write(data, 0.0)
      return
    self.write(data, f)


class HarvestCell:
  """Cutter bridge at the rack A station: cuts the grown heads off the tray on the cart and crates them."""

  def __init__(self, model: mujoco.MjModel, grow) -> None:
    self.m = model
    self.grow = grow
    self.a = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ("hv_x", "hv_z")}
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hv_lift")
    self.head = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hv_head")
    self.ok = min(self.a.values()) >= 0 and b >= 0 and grow.ok and grow.fx.ok
    if not self.ok:
      return
    self.lift = int(model.body_mocapid[b])
    self.dt = model.opt.timestep
    self.cmd = {"hv_x": 0.0, "hv_z": 0.0}
    hx, hy = L.zone_point("grow", *HV_CRATE)
    self.crate_xy = np.array([hx, hy])
    self.crate_z = -0.5                     # crate underside height (it starts down the hatch)
    self.yaw = L.zone_yaw("grow")
    self._leaf: tuple[np.ndarray, np.ndarray] | None = None     # leaf poses while this cell owns them
    self.heads = 0
    self.crates = 0
    self.busy = False
    self.on_crate = None                    # callback(heads) when a crate leaves down the hatch

  _wait = G.GrowController._wait

  def _move(self, sec: float, **targets: float):
    start = {k: self.cmd.get(k, 0.0) for k in targets}
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      sm = _smooth(i / n)
      for k, v in targets.items():
        self.cmd[k] = start[k] + (v - start[k]) * sm
      yield

  def _crate(self, sec: float, z: float):
    z0 = self.crate_z
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      self.crate_z = z0 + (z - z0) * _smooth(i / n)
      yield

  def run(self):
    """Generator run by GrowController (stage `harvest`) once the grown tray is back on the cart."""
    g, fx = self.grow, self.grow.fx
    d = g._data
    self.busy = True
    # where the tray is along the cantilever: the tray centre is the station, tray x points along the rail
    x_mid = (G.RACK_U - HV_COL[0]) - 0.30
    cut_z = H.DECK_Z + S.CAP_TOP + 0.035                 # blade height: just above the seedlings' growing mix
    z_cmd = cut_z + 0.125 - HV_HEAD_Z0
    yield from self._crate(2.5, HV_CRATE_Z)              # an empty crate comes up out of the hatch
    yield from self._move(2.0, hv_x=x_mid - S.TL / 2 - 0.06)
    yield from self._move(1.5, hv_z=z_cmd)
    pos, quat = fx.poses(d, 1e3)
    g._tau = None                                        # from here the leaves belong to this cell
    self._leaf = (pos.copy(), quat.copy())
    n_plant = S.NX * S.NY
    plant = np.repeat(np.arange(n_plant), G.N_LEAF)
    centre = np.array([pos[plant == p].mean(axis=0) for p in range(n_plant)])
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    slot = np.zeros((n_plant, 3))
    for p in range(n_plant):
      i, j = divmod(p, S.NY)
      lx, ly = (i - (S.NX - 1) / 2) * 0.068, (j - (S.NY - 1) / 2) * 0.085
      slot[p] = (self.crate_xy[0] + c * lx - s * ly, self.crate_xy[1] + s * lx + c * ly, HV_CRATE_Z + 0.075)
    t_cut = np.full(n_plant, 1e9)
    sweep_t = 6.0
    n = int(sweep_t / self.dt)
    x0, x1 = self.cmd["hv_x"], x_mid + S.TL / 2 + 0.06
    fly = 0.9
    for k in range(n + int((fly + 0.3) / self.dt)):
      t = k * self.dt
      u = min(1.0, k / n)
      self.cmd["hv_x"] = x0 + (x1 - x0) * u
      bar = self.cmd["hv_x"] - x_mid                       # blade position along the tray
      for i in range(S.NX):
        if S.cell_xy(i, 0)[0] < bar - 0.02:
          for j in range(S.NY):
            p = i * S.NY + j
            if t_cut[p] > 1e8:
              t_cut[p] = t + 0.08 * j
              self.heads += 1
      f = np.clip((t - t_cut) / fly, 0.0, 1.0)
      f = f * f * (3 - 2 * f)
      arc = 0.30 * np.sin(np.pi * f)
      cur = centre + (slot - centre) * f[:, None]
      cur[:, 2] += arc
      self._leaf[0][:] = pos + (cur - centre)[plant]
      yield
    yield from self._move(1.5, hv_z=0.0)
    mv = self._move(2.0, hv_x=0.0)
    z_top = self._leaf[0][:, 2].copy()
    z0 = self.crate_z
    for k in range(int(3.0 / self.dt)):                  # the full crate rides the lift down the hatch
      next(mv, None)
      self.crate_z = z0 + (-0.5 - z0) * _smooth(k * self.dt / 3.0)
      self._leaf[0][:, 2] = z_top + (self.crate_z - z0)
      yield
    self._leaf = None
    fx.park(d)
    self.crates += 1
    self.busy = False
    if self.on_crate is not None:
      self.on_crate(n_plant)

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    for n, i in self.a.items():
      data.ctrl[i] = self.cmd[n]
    data.mocap_pos[self.lift] = (self.crate_xy[0], self.crate_xy[1], self.crate_z)
    if self._leaf is not None:
      ids = self.grow.fx.ids
      data.mocap_pos[ids] = self._leaf[0]
      data.mocap_quat[ids] = self._leaf[1]


class Lifecycle:
  """Glue: hooks the harvest cell, the bench flow and the restocks into the three batch controllers."""

  def __init__(self, model: mujoco.MjModel, fleet) -> None:
    self.m = model
    self.fleet = fleet
    self.bench = BenchFlow(model)
    self.cell = HarvestCell(model, fleet.grow)
    self.events: list[tuple[str, str]] = []            # (kind, text) picked up by the conductor
    self._data = None
    self._restock_plugs = False
    self._new_round = False
    g = fleet.grow
    if g.ok:
      if self.cell.ok:
        g.harvest_hook = self.cell.run
      g.round_hook = self._round_done
      g.convoy_home_hook = self._convoy_home
    self.seed_trays = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"sl_tray{k}") for k in range(S.N_TRAYS)]
    self.plugs = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"gp_plug{k}") for k in range(len(G.PL_CELLS))]
    self.plug_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gp_tray")

  def _round_done(self) -> None:
    self._new_round = True

  def _convoy_home(self) -> None:
    self._restock_plugs = True

  def initialize_pose(self, data: mujoco.MjData) -> None:
    self.bench.write(data, 0.0)
    if self.cell.ok:
      self.cell.pre_step(data)

  def pre_step(self, data: mujoco.MjData) -> None:
    self._data = data
    m, f = self.m, self.fleet
    if self._new_round:
      self._new_round = False
      # the cart is back at the seeding line: twins take over on the bench, the line is restocked, next batch starts
      order = sorted((b for b in self.seed_trays if b >= 0), key=lambda b: -float(np.dot(data.xpos[b, :2], [-math.sin(self.bench.yaw), math.cos(self.bench.yaw)])))
      self.bench.take_over(data, [data.xpos[b].copy() for b in order])
      f.handoff.sprouts.park(data)
      f.seedline.restock(data)
      f.handoff.restart()
      self.events.append(("batch", f"Batch {f.grow.batch + 1} starts: clean trays and seed on the line"))
    if self._restock_plugs and self.plug_tray >= 0 and min(self.plugs) >= 0:
      self._restock_plugs = False
      R = data.xmat[self.plug_tray].reshape(3, 3)
      for k, b in enumerate(self.plugs):
        lx, ly = G.plug_local(k)
        j = m.body_jntadr[b]
        qa, da = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        data.qpos[qa:qa + 3] = data.xpos[self.plug_tray] + R @ np.array([lx, ly, 0.005 + G.PLUG_H / 2])
        data.qpos[qa + 3:qa + 7] = data.xquat[self.plug_tray]
        data.qvel[da:da + 6] = 0.0
      self.events.append(("plugs", "Tower plugs restocked on cart 2"))
    self.bench.step(data, m.opt.timestep)
    self.cell.pre_step(data)
