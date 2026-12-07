"""The batch loop that keeps the Seed -> Propagate -> Grow -> Harvest chain running for ever.

seedline.py, handoff.py and growline.py each run one batch. This module closes the loop so that batch
follows batch with nobody touching anything:

  * Harvest cell at the rack A station: when shuttle 0 has set the grown tray back on the cart, the porter
    (flow.py) pulls up behind the cart with an empty crate, a cutter bridge sweeps over the tray and the
    heads travel into the crate, which the porter takes to Pack. The cut tray rides the cart back to the
    seeding line, where the gantry lifts it into the tray magazine: trays go round and round.
  * Bench flow: the seeded trays the loader set out stay on the bench as visual twins and move one stage
    down the bench lane with every batch (sprouts -> seedlings -> ready), so the nursery always shows
    every age and every cohort keeps its batch number. The cohort that reaches the far end becomes the
    real tray (`gt_tray`) the loader fetches for the racks in the next round.
  * Restock, the one place things appear out of thin air: at the end of a round the real seed trays on
    the bench are replaced by their twins (same pose, nothing is seen), and trays, seeds and cover
    granules are back at the supply end of the seeding line; the used tray leaves the magazine.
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
N_STAGE = 4
STAGE_V = (H.SLOT_V, tuple(v + 1.08 for v in H.SLOT_V), tuple(v + 2.16 for v in H.SLOT_V), (H.MAT_V, H.MAT_V - 0.36, H.MAT_V - 0.72))
STAGE_RISE = (0.0, 0.38, 0.72, 1.0)          # how far the seedlings of each stage have come up
CANOPY_H = 0.125                              # height of the grown seedlings above the growing mix
SHIFT_T = 7.0                                 # seconds a bench shift takes
N_TWIN = 12

# ---- harvest cell (Grow zone-local u, v): column on the far side of the cart from the shuttle ----
HV_COL = (G.RACK_U - 0.78, G.STATION_V)       # column base
HV_RAIL_Z = 1.62                              # cantilever rail height
HV_HEAD_Z0 = 1.50                             # cutter head origin height with hv_z = 0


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
  for n in range(N_TWIN):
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
  return {"harvest_cell": (cx, cy)}


def _smooth(u: float) -> float:
  u = min(1.0, max(0.0, u))
  return u * u * u * (10 - 15 * u + 6 * u * u)


class BenchFlow:
  """Visual twins of the seeded trays, moving one stage down the nursery bench lane with every batch."""

  def __init__(self, model: mujoco.MjModel, d0: np.ndarray | None) -> None:
    def mid(n: str) -> int:
      b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
      return int(model.body_mocapid[b]) if b >= 0 else -1
    self.tray = [mid(f"nb_tray{n}") for n in range(N_TWIN)]
    self.can = [mid(f"nb_can{n}") for n in range(N_TWIN)]
    self.ok = min(self.tray + self.can) >= 0
    self.yaw = L.zone_yaw("propagate")
    self.q = np.array(_qz(self.yaw))
    self.d0 = d0                                 # exact resting place of the real tray of grown seedlings (stage 3, slot 0)
    # each twin: stage 0..3 (-1 = spare, parked under the floor), slot 0..2, batch number. At the start the bench
    # already holds the two younger cohorts and the two ready trays next to the real one (batch 1).
    self.stage = [-1] * N_TWIN
    self.slot = [0] * N_TWIN
    self.batch = [0] * N_TWIN
    n = 0
    for s, b, slots in ((1, 3, (0, 1, 2)), (2, 2, (0, 1, 2)), (3, 1, (1, 2))):
      for k in slots:
        self.stage[n], self.slot[n], self.batch[n] = s, k, b
        n += 1
    self.off = np.zeros((N_TWIN, 3))             # pose offset of a twin from its nominal slot (it replaced a real tray)
    self._anim: float | None = None
    self.arrived: int | None = None              # batch whose first tray has just reached the far end (set when a shift ends)

  def _slot_pos(self, s: int, k: int) -> np.ndarray:
    if s == N_STAGE - 1 and k == 0 and self.d0 is not None:
      return self.d0
    x, y = L.zone_point("propagate", H.LANE_U, STAGE_V[s][k])
    return np.array([x, y, H.BENCH_Z])

  def write(self, data: mujoco.MjData, f: float = 0.0) -> None:
    if not self.ok:
      return
    for n in range(N_TWIN):
      s, k = self.stage[n], self.slot[n]
      if s < 0:
        data.mocap_pos[self.tray[n]] = data.mocap_pos[self.can[n]] = (0, 0, -2.0)
        continue
      if s == N_STAGE - 1:
        pos, rise = self._slot_pos(s, k), 1.0     # the ready trays stay; the cohort behind slides in over them
      else:
        p0, p1 = self._slot_pos(s, k), self._slot_pos(s + 1, k)
        pos = p0 + (p1 - p0) * f + self.off[n] * (1.0 - f)
        rise = STAGE_RISE[s] + (STAGE_RISE[s + 1] - STAGE_RISE[s]) * f
      data.mocap_pos[self.tray[n]] = pos
      data.mocap_quat[self.tray[n]] = self.q
      data.mocap_pos[self.can[n]] = pos + (0, 0, -(1.0 - rise) * CANOPY_H) if rise > 0.02 else (0, 0, -2.0)
      data.mocap_quat[self.can[n]] = self.q

  def take_over(self, poses: list[np.ndarray], batch: int) -> None:
    """The spare twins take the place of the real trays in the loader's slots (same pose, so nothing is seen)."""
    spare = [n for n in range(N_TWIN) if self.stage[n] < 0]
    for k, n in enumerate(spare[:3]):
      self.stage[n], self.slot[n], self.batch[n] = 0, k, batch
      self.off[n] = poses[k] - self._slot_pos(0, k) if k < len(poses) else 0.0
    self._anim = 0.0

  @property
  def moving(self) -> bool:
    return self._anim is not None

  def step(self, data: mujoco.MjData, dt: float) -> None:
    if not self.ok or self._anim is None:
      return
    self._anim += dt
    if self._anim < SHIFT_T:
      self.write(data, _smooth(self._anim / SHIFT_T))
      return
    # the ready stage has been met by the cohort behind it: its twins become spares, and so does the new
    # arrival in slot 0, whose place the real tray takes (Lifecycle puts it there)
    for n in range(N_TWIN):
      if self.stage[n] == N_STAGE - 1:
        self.stage[n] = -1
    for n in range(N_TWIN):
      if self.stage[n] >= 0:
        self.stage[n] += 1
        if self.stage[n] == N_STAGE - 1 and self.slot[n] == 0:
          self.arrived = self.batch[n]
          self.stage[n] = -1
    self.off[:] = 0.0
    self._anim = None
    self.write(data, 0.0)

  def wip(self) -> list[int]:
    return [sum(1 for n in range(N_TWIN) if self.stage[n] == s) for s in range(N_STAGE)]


class HarvestCell:
  """Cutter bridge at the rack A station: cuts the grown heads off the tray on the cart into the porter's crate."""

  def __init__(self, model: mujoco.MjModel, grow, flow, ledger) -> None:
    self.m = model
    self.grow, self.flow, self.led = grow, flow, ledger
    self.a = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ("hv_x", "hv_z")}
    self.ok = min(self.a.values()) >= 0 and grow.ok and grow.fx.ok and flow.ok
    self.dt = model.opt.timestep
    self.cmd = {"hv_x": 0.0, "hv_z": 0.0}
    self._leaf: tuple[np.ndarray, np.ndarray] | None = None     # leaf poses while this cell owns them
    self.heads = 0
    self.busy = False
    self.batch: int | None = None           # batch on the tray being cut (set by Lifecycle)

  _wait = G.GrowController._wait

  def _move(self, sec: float, **targets: float):
    start = {k: self.cmd.get(k, 0.0) for k in targets}
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      sm = _smooth(i / n)
      for k, v in targets.items():
        self.cmd[k] = start[k] + (v - start[k]) * sm
      yield

  def run(self):
    """Generator run by GrowController (stage `harvest`) once the grown tray is back on the cart."""
    g, fx, fl = self.grow, self.grow.fx, self.flow
    d = g._data
    self.busy = True
    while g.side_ok and not g.c2_clear:                  # carts 2 and 3 leave through the lane first
      yield
    fl.req_grow = True                                   # the porter brings its empty crate up behind the cart
    x_mid = (G.RACK_U - HV_COL[0]) - 0.30                # tray centre along the cantilever (tray x runs along the rail)
    cut_z = H.DECK_Z + S.CAP_TOP + 0.035                 # blade height: just above the seedlings' growing mix
    z_cmd = cut_z + 0.125 - HV_HEAD_Z0
    yield from self._move(2.0, hv_x=x_mid - S.TL / 2 - 0.06)
    yield from self._move(1.5, hv_z=z_cmd)
    while not fl.at_grow:
      yield
    yield from self._wait(0.6)
    crate = fl.on_porter
    pos, quat = fx.poses(d, 1e3)
    g._tau = None                                        # from here the leaves belong to this cell
    self._leaf = (pos.copy(), quat.copy())
    n_plant = S.NX * S.NY
    plant = np.repeat(np.arange(n_plant), G.N_LEAF)
    centre = np.array([pos[plant == p].mean(axis=0) for p in range(n_plant)])
    c, s = math.cos(crate.yaw), math.sin(crate.yaw)
    slot = np.zeros((n_plant, 3))
    for p in range(n_plant):
      i, j = divmod(p, S.NY)
      lx, ly = (i - (S.NX - 1) / 2) * 0.066, (j - (S.NY - 1) / 2) * 0.082
      slot[p] = (crate.pos[0] + c * lx - s * ly, crate.pos[1] + s * lx + c * ly, crate.pos[2] + 0.075)
    t_cut = np.full(n_plant, 1e9)
    n = int(6.0 / self.dt)
    x0, x1 = self.cmd["hv_x"], x_mid + S.TL / 2 + 0.06
    fly = 1.1
    for k in range(n + int((fly + 0.3) / self.dt)):
      t = k * self.dt
      self.cmd["hv_x"] = x0 + (x1 - x0) * min(1.0, k / n)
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
      cur = centre + (slot - centre) * f[:, None]
      cur[:, 2] += 0.45 * np.sin(np.pi * f)
      self._leaf[0][:] = pos + (cur - centre)[plant]
      yield
    # the heads are in the crate: from here they ride with it (flow.py) until the lid goes on
    crate.cargo = (np.asarray(fx.ids), self._leaf[0] - crate.pos, self._leaf[1].copy(), crate.yaw)
    crate.batch, crate.items, crate.kind = self.batch, n_plant, "lettuce heads"
    self._leaf = None
    self.led.add("heads_cut", n_plant); self.led.add("crates_filled"); self.led.mark(self.batch, "harvested")
    self.led.say("harvest", f"Batch {self.batch}: {n_plant} heads cut and crated at rack A")
    fl.loaded = True
    self.busy = False
    self.grow._side.append(self._retract())

  def _retract(self):
    for _ in self._move(1.5, hv_z=0.0):
      yield None
    for _ in self._move(2.0, hv_x=0.0):
      yield None

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    for n, i in self.a.items():
      data.ctrl[i] = self.cmd[n]
    if self._leaf is not None:
      ids = self.grow.fx.ids
      data.mocap_pos[ids] = self._leaf[0]
      data.mocap_quat[ids] = self._leaf[1]


class Lifecycle:
  """Glue: hooks the harvest cell, the bench flow and the restocks into the three batch controllers."""

  def __init__(self, model: mujoco.MjModel, fleet) -> None:
    self.m = model
    self.fleet = fleet
    self.led = fleet.ledger
    g = fleet.grow
    self.gt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gt_tray")
    self.gt_q = self.gt_d = None
    if self.gt >= 0:
      j = model.body_jntadr[self.gt]
      self.gt_q, self.gt_d = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
    d0 = model.qpos0[self.gt_q:self.gt_q + 3].copy() if self.gt_q is not None else None
    self.bench = BenchFlow(model, d0)
    self.cell = HarvestCell(model, g, fleet.flow, self.led)
    self._restock_plugs = False
    self._new_round = False
    self._gt_parked = False
    self.sow_batch = 4                      # batch on the seeding line (1-3 are already growing on the bench at the start)
    self.gt_batch = 1                       # batch on the real tray of grown seedlings
    self.cell.batch = 1
    self.rounds = 0
    self._last = {}
    if g.ok:
      if self.cell.ok:
        g.harvest_hook = self.cell.run
      g.round_hook = self._round_done
      g.convoy_home_hook = self._convoy_home
      g.tray_return_hook = self._tray_return
    self.seed_trays = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"sl_tray{k}") for k in range(S.N_TRAYS)]
    self.plugs = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"gp_plug{k}") for k in range(len(G.PL_CELLS))]
    self.plug_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gp_tray")

  def _round_done(self) -> None:
    self._new_round = True

  def _convoy_home(self) -> None:
    self._restock_plugs = True

  def _tray_return(self):
    """Run by GrowController: the seeding gantry lifts the cut tray off the cart into the tray magazine."""
    sl = self.fleet.seedline
    sl.return_tray()
    while sl.stage != "returned":
      yield
    self.led.say("seed", "Used tray is back in the seeding line's magazine")

  def initialize_pose(self, data: mujoco.MjData) -> None:
    self.bench.write(data, 0.0)
    if self.cell.ok:
      self.cell.pre_step(data)

  def _watch(self) -> None:
    f, led = self.fleet, self.led
    now = dict(seed=f.seedline.stage, hand=f.handoff.stage, grow=f.grow.stage)
    was, self._last = self._last, now
    if not was:
      return
    if now["seed"] != was["seed"] and now["seed"] == "done":
      led.add("trays_sown", S.N_TRAYS); led.add("seeds_sown", S.N_TRAYS * S.NX * S.NY); led.mark(self.sow_batch, "sown")
      led.say("seed", f"Batch {self.sow_batch}: {S.N_TRAYS} trays sown, on the cart to the nursery")
    if now["hand"] != was["hand"] and now["hand"] == "done":
      led.add("trays_nursery", S.N_TRAYS); led.mark(self.sow_batch, "nursery")
      led.say("nursery", f"Batch {self.sow_batch}: trays set out on the bench, misted, sprouting")
    if now["grow"] != was["grow"]:
      if now["grow"] == "grow":
        led.add("trays_shelved"); led.mark(self.gt_batch, "shelved")
        led.say("grow", f"Batch {self.gt_batch}: tray shelved on rack A under the grow lights")
      elif now["grow"] == "drive":
        led.say("grow", f"Batch {self.gt_batch}: cart convoy leaves the nursery for the racks")

  def pre_step(self, data: mujoco.MjData) -> None:
    m, f = self.m, self.fleet
    self._watch()
    if self._new_round:
      self._new_round = False
      self.rounds += 1
      # the cart is back at the seeding line and the used tray is in the magazine: twins take over on the bench,
      # the line is restocked, the next batch starts
      yaw = self.bench.yaw
      order = sorted((b for b in self.seed_trays if b >= 0), key=lambda b: -float(np.dot(data.xpos[b, :2], [-math.sin(yaw), math.cos(yaw)])))
      self.bench.take_over([data.xpos[b].copy() for b in order], self.sow_batch)
      self._gt_parked = True
      f.handoff.sprouts.park(data)
      f.seedline.restock(data)
      f.handoff.restart()
      self.sow_batch += 1
      self.led.add("rounds")
      self.led.say("seed", f"Batch {self.sow_batch} starts: clean trays and seed on the line")
    if self._gt_parked and self.gt_q is not None:           # the real tray waits out of sight until its cohort arrives
      data.qpos[self.gt_q:self.gt_q + 3] = (0.0, 0.0, -3.0)
      data.qvel[self.gt_d:self.gt_d + 6] = 0.0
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
    self.bench.step(data, m.opt.timestep)
    if self.bench.arrived is not None:                       # the cohort has reached the far end: its first tray is the real one
      self.gt_batch = self.cell.batch = self.bench.arrived
      self.bench.arrived = None
      self._gt_parked = False
      if self.gt_q is not None:
        data.qpos[self.gt_q:self.gt_q + 7] = m.qpos0[self.gt_q:self.gt_q + 7]
        data.qvel[self.gt_d:self.gt_d + 6] = 0.0
      self.led.mark(self.gt_batch, "ready")
      self.led.say("nursery", f"Batch {self.gt_batch}: seedlings ready for the racks")
    self.cell.pre_step(data)

  def status(self) -> dict[str, Any]:
    f = self.fleet
    return dict(seed=f.seedline.stage, hand=f.handoff.stage, grow=f.grow.stage, sow_batch=self.sow_batch, gt_batch=self.gt_batch,
                bench=self.bench.wip(), rounds=self.rounds, cutting=self.cell.busy)
