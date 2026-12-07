"""Crate flow: harvest -> Pack -> Store + Ship -> dispatch dock -> cargo rover.

One conveyor-top robot (the porter) carries a crate round the Loop:

  * it waits at the mouth of the rack A lane with an empty crate, drives up behind the cart when a tray
    is due to be cut, and the harvest cell (lifecycle.py) drops the heads straight into its crate;
  * at the Pack apron it stops under the lidder, whose ram presses a lid on;
  * at Store + Ship a cantilever palletiser lifts the crate over the forklift onto the pallet on its
    forks, then hands the porter the next empty crate from the dispenser;
  * the forklift takes the pallet to the dock when it holds enough crates (or the first one has waited
    long enough); the crates run off into the dock airlock and count as stock waiting for the rover;
  * the rover RF1-04 (mars_fleet.py) stays parked on the apron until enough stock has piled up, then
    hauls it away and comes back empty.

Everything here is visual and kinematic: crates, lids, the porter and the palletiser are mocap bodies in
geom group 1 (never merged by the static batcher) and a carried crate simply follows its carrier's pose,
so nothing is dropped. The forklift and the rover keep their real joints; this module only tells
`FleetController` where they should be. `Ledger` keeps the running totals, the event feed and the trace
of every batch (sown -> ... -> hauled) for the stats panel and tools/check_living_farm.py.
"""
from __future__ import annotations

import collections
import math
from typing import Any, Callable

import mujoco
import numpy as np

import campus_layout as L

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
MESH = mujoco.mjtGeom.mjGEOM_MESH

N_CRATE = 10
CR_L, CR_W, CR_H = 0.41, 0.31, 0.14
LID_T = 0.014
PARK = np.array([0.0, 0.0, -3.0])

# ---- porter ----
RING_R = 8.0                         # its lane on the Loop (tug 7.4 inside, scout 8.55 outside)
DECK = 0.40                          # roller deck top
SPEED = 1.15                         # m/s
GROW_LANE_U, GROW_STOP_V = -4.02, -2.80        # rack A cart lane; stop just behind the cart at the station
PACK_U, PACK_V = 1.0, -4.40                    # lidder on the Pack apron
STORE_U, STORE_V = 1.30, -2.95                 # under the palletiser, in front of the forklift bay
HOME_DEG = 6.0                                 # degrees clockwise of the lane mouth where it waits

# ---- palletiser (Store-local) ----
PZ_RAIL_U, PZ_RAIL_Z = 2.45, 3.05
PZ_V0, PZ_V1 = -3.35, 1.15
PZ_TOP = 2.72                                   # gripper height while travelling (clears the forklift mast)
DISP_U, DISP_V, DISP_Z = 2.02, -2.86, 0.86      # empties dispenser: crate underside on its top
FORK_LOAD_Y = 0.58                              # pallet centre ahead of the forklift origin
FORK_PICK_V = -0.30
FORK_DROP_V = L.FORKLIFT_DROP_V - 0.56
PALLET_SLOTS = [(-0.25, -0.30, 0), (0.25, -0.30, 0), (-0.25, 0.30, 0), (0.25, 0.30, 0),
                (-0.25, -0.30, 1), (0.25, -0.30, 1), (-0.25, 0.30, 1), (0.25, 0.30, 1)]
PALLET_Z = 0.16
FORK_MIN = 2                                    # crates on the pallet that send the forklift off ...
FORK_WAIT = 150.0                               # ... or seconds the first crate has waited
ROVER_MIN = 3                                   # crates of stock at the dock that send the rover off ...
ROVER_WAIT = 420.0                              # ... or seconds the first one has waited
ROVER_AWAY = 50.0                               # seconds it stays away beyond the crater rim


def _qz(yaw: float) -> np.ndarray:
  return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _smooth(u: float) -> float:
  u = min(1.0, max(0.0, u))
  return u * u * u * (10 - 15 * u + 6 * u * u)


def _wrap(a: float) -> float:
  return (a + math.pi) % (2 * math.pi) - math.pi


def _ring_v(zone: str, u: float) -> float:
  """Zone-local v where the line u = const meets the porter's ring."""
  lo, hi = -12.0, 0.0
  for _ in range(50):
    mid = (lo + hi) / 2
    if math.hypot(*L.zone_point(zone, u, mid)) < RING_R:
      lo = mid
    else:
      hi = mid
  return (lo + hi) / 2


def _ang(zone: str, u: float) -> float:
  return math.atan2(*L.zone_point(zone, u, _ring_v(zone, u))[::-1])


class Ledger:
  """Running totals, an event feed and the trace of every batch. Shared by lifecycle.py, flow.py and the HUD."""

  STAGES = ("sown", "nursery", "ready", "shelved", "harvested", "packed", "palletised", "dock", "hauled")

  def __init__(self) -> None:
    self.count: dict[str, float] = collections.defaultdict(float)
    self.trace: dict[int, dict[str, float]] = {}
    self.events: collections.deque = collections.deque(maxlen=120)
    self.seq = 0
    self.t = 0.0

  def add(self, key: str, n: float = 1.0) -> None:
    self.count[key] += n

  def mark(self, batch: int | None, stage: str) -> None:
    if batch is not None:
      self.trace.setdefault(int(batch), {}).setdefault(stage, round(self.t, 1))

  def say(self, kind: str, text: str) -> None:
    self.seq += 1
    self.events.append((self.seq, round(self.t, 1), kind, text))

  def complete(self) -> list[int]:
    """Batches that went the whole way, seed to rover."""
    return sorted(b for b, tr in self.trace.items() if all(s in tr for s in self.STAGES))


class Crate:
  def __init__(self, k: int, mid: int, lid: int) -> None:
    self.k, self.mid, self.lid_id = k, mid, lid
    self.pos = PARK.copy()
    self.yaw = 0.0
    self.follow: Callable[[mujoco.MjData], tuple[np.ndarray, float]] | None = None
    self.lid = False                     # lid seated
    self.lid_pos: np.ndarray | None = None      # lid on its way down (lidder ram)
    self.cargo: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None   # mocap ids, rel pos, quats, yaw0
    self.batch: int | None = None
    self.items = 0
    self.kind = ""
    self.where = "pool"
    self.since = 0.0


# ------------------------------------------------------------------------------------------------------------------
# Build
# ------------------------------------------------------------------------------------------------------------------
def add_flow(spec: mujoco.MjSpec, world, groups: dict[str, list[dict[str, Any]]], attach) -> dict[str, Any]:
  have = {m.name for m in spec.materials}
  for n, c, kw in (("fw_white", [0.93, 0.94, 0.95, 1], {}), ("fw_dark", [0.10, 0.11, 0.13, 1], {}), ("fw_steel", [0.62, 0.66, 0.70, 1], dict(specular=0.7, shininess=0.8)),
                   ("fw_green", [0.10, 0.62, 0.36, 1], {}), ("fw_blue", [0.16, 0.38, 0.86, 1], {}), ("fw_orange", [0.93, 0.36, 0.08, 1], {}),
                   ("fw_lid", [0.90, 0.92, 0.93, 1], {}), ("fw_rubber", [0.05, 0.05, 0.06, 1], {}),
                   ("fw_glow", [0.30, 0.95, 0.85, 1], dict(emission=0.9)), ("fw_glow_blue", [0.35, 0.60, 1.0, 1], dict(emission=0.9))):
    if n not in have:
      spec.add_material(name=n, rgba=c, **({"specular": 0.3, "shininess": 0.4} | kw))
  v1 = dict(mass=0.0, contype=0, conaffinity=0, group=1)
  v2 = dict(mass=0.0, contype=0, conaffinity=0, group=2)
  crate_cols = ("green", "blue", "green", "red", "green", "blue", "green", "yellow", "green", "blue")

  # ---- crate pool: crate + lid ----
  for k in range(N_CRATE):
    cb = world.add_body(name=f"fc_crate{k}", pos=PARK.tolist(), mocap=True)
    col = f"cp_fleet_crate_{crate_cols[k % len(crate_cols)]}"
    if not attach(cb, groups, "crate", f"fc_crate{k}", remap={"cp_fleet_crate": col} if col in have else None):
      cb.add_geom(name=f"fc_crate{k}_g", type=BOX, pos=[0, 0, CR_H / 2], size=[CR_L / 2, CR_W / 2, CR_H / 2], material="fw_green", **v1)
    lb = world.add_body(name=f"fc_lid{k}", pos=PARK.tolist(), mocap=True)
    if not attach(lb, groups, "lv_lid", f"fc_lid{k}"):
      lb.add_geom(name=f"fc_lid{k}_g", type=BOX, pos=[0, 0, LID_T / 2], size=[CR_L / 2 + 0.006, CR_W / 2 + 0.006, LID_T / 2], material="fw_lid", **v1)
      lb.add_geom(name=f"fc_lid{k}_band", type=BOX, pos=[0, 0, LID_T + 0.001], size=[CR_L / 2 - 0.05, 0.035, 0.001], material="fw_green", **v1)
      for sx in (-1, 1):
        lb.add_geom(name=f"fc_lid{k}_clip{sx}", type=BOX, pos=[sx * (CR_L / 2 + 0.004), 0, 0.0], size=[0.004, 0.05, 0.016], material="fw_green", **v1)

  # ---- porter: AMR base, conveyor deck on four posts ----
  pb = world.add_body(name="fp_porter", pos=[0, 0, 0], mocap=True)
  if not attach(pb, groups, "amr_body", "fp_porter_base"):
    pb.add_geom(name="fp_porter_base", type=BOX, pos=[0, 0, 0.12], size=[0.33, 0.20, 0.11], material="fw_white", **v1)
  if not attach(pb, groups, "lv_porter", "fp_porter_deck"):
    for i, (px, py) in enumerate(((-0.20, -0.13), (0.20, -0.13), (-0.20, 0.13), (0.20, 0.13))):
      pb.add_geom(name=f"fp_porter_post{i}", type=CYL, pos=[px, py, 0.30], size=[0.012, 0.07], material="fw_steel", **v1)
    pb.add_geom(name="fp_porter_bed", type=BOX, pos=[0, 0, DECK - 0.035], size=[0.27, 0.185, 0.008], material="fw_dark", **v1)
    for sy in (-1, 1):
      pb.add_geom(name=f"fp_porter_rail{sy}", type=BOX, pos=[0, sy * 0.178, DECK - 0.012], size=[0.27, 0.008, 0.022], material="fw_white", **v1)
      pb.add_geom(name=f"fp_porter_led{sy}", type=BOX, pos=[0, sy * 0.187, DECK - 0.012], size=[0.22, 0.002, 0.006], material="fw_glow", **v1)
    for i in range(8):
      pb.add_geom(name=f"fp_porter_roll{i}", type=CYL, pos=[-0.238 + i * 0.068, 0, DECK - 0.014], quat=[0.7071, 0.7071, 0, 0], size=[0.014, 0.168],
                  material="fw_steel", **v1)
    pb.add_geom(name="fp_porter_mast", type=CYL, pos=[-0.255, 0.15, DECK + 0.10], size=[0.008, 0.12], material="fw_steel", **v1)
    pb.add_geom(name="fp_porter_beacon", type=CYL, pos=[-0.255, 0.15, DECK + 0.235], size=[0.018, 0.016], material="fw_glow", **v1)

  # ---- lidder on the Pack apron: portal over the porter's spur, ram with a lid plate ----
  pyaw = L.zone_yaw("pack")
  lx, ly = L.zone_point("pack", PACK_U, PACK_V)
  ld = world.add_body(name="fp_lidder", pos=[lx, ly, 0.0], quat=_qz(pyaw).tolist())
  if not attach(ld, groups, "lv_lidder", "fp_lidder", grp=2):
    for sx in (-1, 1):
      ld.add_geom(name=f"fp_lidder_post{sx}", type=BOX, pos=[sx * 0.46, 0, 0.80], size=[0.04, 0.05, 0.80], material="fw_white", **v2)
      ld.add_geom(name=f"fp_lidder_foot{sx}", type=BOX, pos=[sx * 0.46, 0, 0.012], size=[0.09, 0.14, 0.012], material="fw_dark", **v2)
      ld.add_geom(name=f"fp_lidder_band{sx}", type=BOX, pos=[sx * 0.46, 0, 0.42], size=[0.043, 0.053, 0.03], material="fw_orange", **v2)
      ld.add_geom(name=f"fp_lidder_curt{sx}", type=BOX, pos=[sx * 0.415, 0, 0.75], size=[0.004, 0.012, 0.30], material="fw_glow", **v2)
    ld.add_geom(name="fp_lidder_beam", type=BOX, pos=[0, 0, 1.66], size=[0.52, 0.07, 0.06], material="fw_white", **v2)
    ld.add_geom(name="fp_lidder_mag", type=BOX, pos=[0, 0, 1.36], size=[0.25, 0.20, 0.24], material="fw_orange", **v2)       # lid magazine
    ld.add_geom(name="fp_lidder_mag_trim", type=BOX, pos=[0, 0, 1.115], size=[0.255, 0.205, 0.008], material="fw_dark", **v2)
    ld.add_geom(name="fp_lidder_lamp", type=BOX, pos=[0, -0.074, 1.66], size=[0.30, 0.004, 0.012], material="fw_glow", **v2)
  ram = world.add_body(name="fp_lid_ram", pos=[lx, ly, 1.10], quat=_qz(pyaw).tolist(), mocap=True)
  if not attach(ram, groups, "lv_lid_ram", "fp_lid_ram"):
    ram.add_geom(name="fp_lid_ram_rod", type=CYL, pos=[0, 0, 0.36], size=[0.022, 0.34], material="fw_steel", **v1)
    ram.add_geom(name="fp_lid_ram_plate", type=BOX, pos=[0, 0, 0.012], size=[0.15, 0.11, 0.012], material="fw_dark", **v1)
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
      ram.add_geom(name=f"fp_lid_ram_cup{i}", type=CYL, pos=[sx * 0.11, sy * 0.07, -0.006], size=[0.018, 0.008], material="fw_rubber", **v1)

  # ---- palletiser at Store + Ship: two posts, a rail along the forklift bay, cantilever carriage, hoist ----
  syaw = L.zone_yaw("store")
  ox, oy = L.zone_point("store", PZ_RAIL_U, 0.0)
  pz = world.add_body(name="fp_pz", pos=[ox, oy, 0.0], quat=_qz(syaw).tolist())
  if not attach(pz, groups, "lv_pz_frame", "fp_pz", grp=2):
    for i, pv in enumerate((PZ_V0 - 0.05, PZ_V1 + 0.05)):
      pz.add_geom(name=f"fp_pz_post{i}", type=BOX, pos=[0.0, pv, PZ_RAIL_Z / 2], size=[0.06, 0.06, PZ_RAIL_Z / 2], material="fw_white", **v2)
      pz.add_geom(name=f"fp_pz_foot{i}", type=BOX, pos=[0.0, pv, 0.015], size=[0.20, 0.20, 0.015], material="fw_dark", **v2)
      pz.add_geom(name=f"fp_pz_band{i}", type=BOX, pos=[0.0, pv, 0.45], size=[0.064, 0.064, 0.05], material="fw_blue", **v2)
    pz.add_geom(name="fp_pz_rail", type=BOX, pos=[0.0, (PZ_V0 + PZ_V1) / 2, PZ_RAIL_Z + 0.07], size=[0.07, (PZ_V1 - PZ_V0) / 2 + 0.16, 0.07], material="fw_steel", **v2)
    pz.add_geom(name="fp_pz_rack", type=BOX, pos=[-0.074, (PZ_V0 + PZ_V1) / 2, PZ_RAIL_Z + 0.07], size=[0.004, (PZ_V1 - PZ_V0) / 2 + 0.10, 0.018], material="fw_glow_blue", **v2)
  car = world.add_body(name="fp_pz_car", pos=[ox, oy, PZ_RAIL_Z], quat=_qz(syaw).tolist(), mocap=True)
  if not attach(car, groups, "lv_pz_car", "fp_pz_car"):
    car.add_geom(name="fp_pz_car_g", type=BOX, pos=[0, 0, 0.07], size=[0.11, 0.16, 0.11], material="fw_blue", **v1)
    car.add_geom(name="fp_pz_arm", type=BOX, pos=[-0.80, 0, -0.03], size=[0.80, 0.05, 0.045], material="fw_white", **v1)
    car.add_geom(name="fp_pz_arm_tip", type=BOX, pos=[-1.61, 0, -0.03], size=[0.012, 0.055, 0.05], material="fw_blue", **v1)
    car.add_geom(name="fp_pz_brace", type=BOX, pos=[-0.36, 0, 0.13], quat=[math.cos(0.19), 0, math.sin(0.19), 0], size=[0.40, 0.012, 0.012], material="fw_steel", **v1)
  hd = world.add_body(name="fp_pz_head", pos=[ox, oy, PZ_TOP], quat=_qz(syaw).tolist(), mocap=True)
  if not attach(hd, groups, "lv_pz_head", "fp_pz_head"):
    hd.add_geom(name="fp_pz_mast", type=BOX, pos=[0, 0, 1.36], size=[0.028, 0.028, 1.30], material="fw_steel", **v1)
    hd.add_geom(name="fp_pz_wrist", type=CYL, pos=[0, 0, 0.045], size=[0.045, 0.02], material="fw_dark", **v1)
    hd.add_geom(name="fp_pz_frame", type=BOX, pos=[0, 0, 0.014], size=[CR_W / 2 + 0.03, CR_L / 2 + 0.03, 0.012], material="fw_blue", **v1)
    for sy in (-1, 1):
      hd.add_geom(name=f"fp_pz_jaw{sy}", type=BOX, pos=[0, sy * (CR_L / 2 + 0.018), -0.04], size=[CR_W / 2 - 0.02, 0.006, 0.055], material="fw_dark", **v1)
    hd.add_geom(name="fp_pz_led", type=BOX, pos=[CR_W / 2 + 0.032, 0, 0.014], size=[0.002, 0.10, 0.006], material="fw_glow_blue", **v1)
  trol = world.add_body(name="fp_pz_trolley", pos=[ox, oy, PZ_RAIL_Z], quat=_qz(syaw).tolist(), mocap=True)
  if not attach(trol, groups, "lv_pz_trolley", "fp_pz_trolley"):
    trol.add_geom(name="fp_pz_trolley_g", type=BOX, pos=[0, 0, -0.03], size=[0.09, 0.075, 0.075], material="fw_dark", **v1)

  # ---- empties dispenser: a cabinet the next clean crate rises out of ----
  dx, dy = L.zone_point("store", DISP_U, DISP_V)
  dp = world.add_body(name="fp_disp", pos=[dx, dy, 0.0], quat=_qz(syaw).tolist())
  if not attach(dp, groups, "lv_disp", "fp_disp", grp=2):
    hw, hl = CR_W / 2 + 0.04, CR_L / 2 + 0.04
    for i, (px, py, sx, sy) in enumerate(((hw, 0, 0.012, hl + 0.012), (-hw, 0, 0.012, hl + 0.012), (0, hl, hw, 0.012), (0, -hl, hw, 0.012))):
      dp.add_geom(name=f"fp_disp_wall{i}", type=BOX, pos=[px, py, DISP_Z / 2 - 0.01], size=[sx, sy, DISP_Z / 2 - 0.01], material="fw_white", **v2)
      dp.add_geom(name=f"fp_disp_rim{i}", type=BOX, pos=[px, py, DISP_Z - 0.012], size=[sx + 0.004, sy + 0.004, 0.008], material="fw_glow_blue", **v2)
    dp.add_geom(name="fp_disp_plinth", type=BOX, pos=[0, 0, 0.02], size=[hw + 0.05, hl + 0.05, 0.02], material="fw_dark", **v2)
    dp.add_geom(name="fp_disp_band", type=BOX, pos=[hw + 0.013, 0, 0.50], size=[0.002, hl - 0.03, 0.06], material="fw_blue", **v2)
  return {"lidder": (lx, ly), "palletiser": (ox, oy)}


# ------------------------------------------------------------------------------------------------------------------
# Run
# ------------------------------------------------------------------------------------------------------------------
class FlowController:
  def __init__(self, model: mujoco.MjModel, fleet, ledger: Ledger) -> None:
    self.m, self.fleet, self.led = model, fleet, ledger
    self.dt = model.opt.timestep

    def mid(n: str) -> int:
      b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
      return int(model.body_mocapid[b]) if b >= 0 else -1
    self.crates = [Crate(k, mid(f"fc_crate{k}"), mid(f"fc_lid{k}")) for k in range(N_CRATE)]
    self.porter_id, self.ram_id = mid("fp_porter"), mid("fp_lid_ram")
    self.car_id, self.head_id, self.trol_id = mid("fp_pz_car"), mid("fp_pz_head"), mid("fp_pz_trolley")
    self.load_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "forklift_load")
    self.ok = min([c.mid for c in self.crates] + [self.porter_id, self.ram_id, self.car_id, self.head_id, self.trol_id, self.load_b]) >= 0
    self._data: mujoco.MjData | None = None
    # ---- porter geometry ----
    self.a_lane = _ang("grow", GROW_LANE_U)
    self.a_home = self.a_lane - math.radians(HOME_DEG)
    self.a_pack = _ang("pack", PACK_U)
    self.a_store = _ang("store", STORE_U)
    self.px, self.py = RING_R * math.cos(self.a_home), RING_R * math.sin(self.a_home)
    self.pyaw = self.a_home - math.pi / 2          # heading clockwise
    self.p_state = "idle"
    # ---- lidder ----
    self.lid_xy = np.array(L.zone_point("pack", PACK_U, PACK_V))
    self.ram_z = 1.10
    # ---- palletiser: v along the rail, u of the trolley on the arm, gripper height, wrist yaw (relative to the zone) ----
    self.syaw = L.zone_yaw("store")
    self.pz = dict(v=STORE_V, u=DISP_U, z=PZ_TOP)
    self.pz_state = "idle"
    self.pallet: list[Crate | None] = [None] * len(PALLET_SLOTS)
    self.disp_z = DISP_Z                           # underside of the crate showing in the dispenser
    self.disp: Crate | None = None
    # ---- forklift ----
    self.fork = dict(drive=FORK_PICK_V, lift=0.05)
    self.fork_state = "wait"
    self.fork_away = False
    # ---- rover ----
    drv = fleet.mars_rover if hasattr(fleet, "mars_rover") else None
    self.rover = drv
    self.rover_state = "none"
    if drv is not None:
      apron = next(l for l in drv.legs if l[2] == "wait")
      for tt in np.arange(max(0.0, apron[0] - 12.0), apron[0] + 0.5, 0.2):   # warm the driver's heading filter up
        drv.at(float(tt))
      self.rover_t = apron[0] + 0.5
      self._apron = (apron[0], apron[1])
      self._out = [l for l in drv.legs if l[2] == "wait"][-1][:2]
      self._away = 0.0
      self.rover_state = "loading"
    self.stock: list[Crate] = []                   # crates gone into the dock airlock, waiting for the rover
    self.stock_n = 0
    self.stock_since = 0.0
    self.onboard = 0
    # ---- harvest cell handshake ----
    self.req_grow = False                          # lifecycle: a tray is about to be cut, bring the crate
    self.at_grow = False
    self.loaded = False
    self.on_porter: Crate | None = None
    self._gens = [self._porter(), self._forklift(), self._dispenser()] if self.ok else []
    if self.ok:
      c = self._take_pool()
      self._ride_porter(c)
      self.on_porter = c
      self.disp = self._take_pool()
      self.disp.where = "dispenser"

  # ---- small helpers ----
  def _take_pool(self) -> Crate:
    c = next((c for c in self.crates if c.where == "pool"), None)
    if c is None:                                  # never runs dry: the oldest crate at the dock is recycled
      c = self.stock.pop(0) if self.stock else self.crates[0]
    c.lid, c.lid_pos, c.cargo, c.batch, c.items, c.kind, c.follow = False, None, None, None, 0, "", None
    c.where = "taken"
    return c

  def _ride_porter(self, c: Crate) -> None:
    c.follow = lambda d: (np.array([self.px, self.py, DECK]), self.pyaw)
    c.where = "porter"

  def _wait(self, sec: float):
    for _ in range(max(1, int(sec / self.dt))):
      yield

  def _ramp(self, sec: float, obj: dict, **targets: float):
    start = {k: obj[k] for k in targets}
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      s = _smooth(i / n)
      for k, v in targets.items():
        obj[k] = start[k] + (v - start[k]) * s
      yield

  # ---- porter moves ----
  def _spin(self, yaw: float):
    d = _wrap(yaw - self.pyaw)
    if abs(d) < 0.02:
      return
    y0 = self.pyaw
    n = max(1, int((1.0 + abs(d) / 1.3) / self.dt))
    for i in range(1, n + 1):
      self.pyaw = y0 + d * _smooth(i / n)
      yield

  def _line(self, x: float, y: float, reverse: bool = False):
    x0, y0 = self.px, self.py
    dist = math.hypot(x - x0, y - y0)
    if dist < 1e-3:
      return
    if not reverse:
      yield from self._spin(math.atan2(y - y0, x - x0))
    n = max(1, int((dist / SPEED + 1.4) / self.dt))
    for i in range(1, n + 1):
      s = _smooth(i / n)
      self.px, self.py = x0 + (x - x0) * s, y0 + (y - y0) * s
      yield

  def _arc(self, a1: float):
    a0 = math.atan2(self.py, self.px)
    d = _wrap(a1 - a0)
    if abs(d) < 1e-3:
      return
    sg = 1.0 if d > 0 else -1.0
    yield from self._spin(a0 + sg * math.pi / 2)
    y0 = self.pyaw
    n = max(1, int((abs(d) * RING_R / SPEED + 1.6) / self.dt))
    for i in range(1, n + 1):
      a = a0 + d * _smooth(i / n)
      self.px, self.py, self.pyaw = RING_R * math.cos(a), RING_R * math.sin(a), y0 + (a - a0)
      yield

  def _spur(self, zone: str, u: float, v: float):
    yield from self._line(*L.zone_point(zone, u, v))

  def _spur_back(self, zone: str, u: float):
    yield from self._line(*L.zone_point(zone, u, _ring_v(zone, u)), reverse=True)

  def _porter(self):
    led = self.led
    while True:
      self.p_state = "idle"
      while not self.req_grow:
        yield
      # ---- up the rack A lane, behind the cart ----
      self.p_state = "to_harvest"
      yield from self._arc(self.a_lane)
      yield from self._spur("grow", GROW_LANE_U, GROW_STOP_V)
      self.at_grow = True
      self.p_state = "loading"
      while not self.loaded:
        yield
      self.at_grow = self.req_grow = self.loaded = False
      c = self.on_porter
      yield from self._wait(0.8)
      self.p_state = "to_pack"
      yield from self._spur_back("grow", GROW_LANE_U)
      yield from self._arc(self.a_pack)
      yield from self._spur("pack", PACK_U, PACK_V)
      # ---- lidder ----
      self.p_state = "lidding"
      yield from self._wait(0.6)
      top = DECK + CR_H
      c.lid_pos = np.array([self.lid_xy[0], self.lid_xy[1], self.ram_z - 0.008 - LID_T])
      z0 = self.ram_z
      for i in range(1, int(2.2 / self.dt) + 1):
        self.ram_z = z0 + (top + LID_T + 0.008 - z0) * _smooth(i * self.dt / 2.2)
        c.lid_pos[2] = self.ram_z - 0.008 - LID_T
        yield
      yield from self._wait(0.7)
      c.lid, c.lid_pos = True, None
      if c.cargo is not None:                      # the heads are under the lid now: free the leaf bodies
        self.fleet.grow.fx.park(self._data)
        c.cargo = None
      led.add("crates_packed"); led.mark(c.batch, "packed")
      led.say("pack", f"Crate lidded at Pack ({c.items} {c.kind})")
      for i in range(1, int(1.8 / self.dt) + 1):
        self.ram_z = top + LID_T + 0.008 + (z0 - top - LID_T - 0.008) * _smooth(i * self.dt / 1.8)
        yield
      self.p_state = "to_store"
      yield from self._spur_back("pack", PACK_U)
      yield from self._arc(self.a_store)
      yield from self._spur("store", STORE_U, STORE_V)
      # ---- palletiser: full crate off, empty crate on ----
      self.p_state = "unloading"
      while self.fork_away:
        yield
      yield from self._palletise(c)
      self.on_porter = None
      yield from self._hand_empty()
      self.p_state = "to_home"
      yield from self._spur_back("store", STORE_U)
      yield from self._arc(self.a_home)
      yield from self._spin(self.a_home - math.pi / 2)

  # ---- palletiser ----
  def _pz_world(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, s = math.cos(self.syaw), math.sin(self.syaw)
    cx, cy = L.zone_point("store", PZ_RAIL_U, self.pz["v"])
    hx, hy = L.zone_point("store", self.pz["u"], self.pz["v"])
    return np.array([cx, cy, PZ_RAIL_Z]), np.array([hx, hy, PZ_RAIL_Z]), np.array([hx, hy, self.pz["z"]])

  def _grip(self, c: Crate) -> None:
    top = CR_H + (LID_T if c.lid else 0.0)
    c.follow = lambda d: (self._pz_world()[2] - (0, 0, top), self.syaw + math.pi / 2)
    c.where = "palletiser"

  def _pz_to(self, u: float, v: float, z: float):
    """Raise, travel, lower: z is the height of the top of the crate to grip or set down."""
    if self.pz["z"] < PZ_TOP - 0.01:
      yield from self._ramp(max(1.2, (PZ_TOP - self.pz["z"]) / 0.9), self.pz, z=PZ_TOP)
    dist = math.hypot(u - self.pz["u"], v - self.pz["v"])
    yield from self._ramp(max(1.0, dist / 0.8 + 0.8), self.pz, u=u, v=v)
    yield from self._ramp(max(1.2, (PZ_TOP - z) / 0.9), self.pz, z=z)
    yield from self._wait(0.5)

  def _palletise(self, c: Crate):
    self.pz_state = "pick"
    top = CR_H + LID_T
    yield from self._pz_to(STORE_U, STORE_V, DECK + top)
    # crates sit long side across the porter; the gripper frame is square to the pallet, so it turns the crate as it lifts
    y_from, y_to = self.pyaw, self.syaw + math.pi / 2
    self._grip(c)
    turn = [0.0]
    c.follow = lambda d: (self._pz_world()[2] - (0, 0, top), y_from + _wrap(y_to - y_from) * turn[0])
    k = self.pallet.index(None) if None in self.pallet else 0
    sx, sy, lay = PALLET_SLOTS[k]
    R = self._data.xmat[self.load_b].reshape(3, 3)
    w = self._data.xpos[self.load_b] + R @ np.array([sx, sy, PALLET_Z + lay * (top + 0.004)])
    cz, sz = math.cos(self.syaw), math.sin(self.syaw)
    cx0, cy0 = L.zone_point("store", 0.0, 0.0)
    du, dv = cz * (w[0] - cx0) + sz * (w[1] - cy0), -sz * (w[0] - cx0) + cz * (w[1] - cy0)
    self.pz_state = "carry"
    g = self._pz_to(du, dv, w[2] + top)
    n = 0
    for _ in g:
      n += 1
      turn[0] = _smooth(n * self.dt / 2.5)
      yield
    self.pallet[k] = c
    c.where = "pallet"
    c.since = self.led.t
    c.follow = lambda d, s=(sx, sy, PALLET_Z + lay * (top + 0.004)): (d.xpos[self.load_b] + d.xmat[self.load_b].reshape(3, 3) @ np.array(s), self.syaw + math.pi / 2)
    self.led.add("crates_palletised"); self.led.mark(c.batch, "palletised")
    self.led.say("store", f"Crate stacked on the dispatch pallet ({sum(p is not None for p in self.pallet)} on it)")
    self.pz_state = "idle"

  def _hand_empty(self):
    """The palletiser takes the clean crate off the dispenser and sets it on the porter."""
    while self.disp is None or self.disp_z < DISP_Z - 1e-4:
      yield
    c = self.disp
    self.pz_state = "empty"
    yield from self._pz_to(DISP_U, DISP_V, DISP_Z + CR_H)
    self.disp = None
    y_from = self.syaw + math.pi / 2
    turn = [0.0]
    c.follow = lambda d: (self._pz_world()[2] - (0, 0, CR_H), y_from + _wrap(self.pyaw - y_from) * turn[0])
    c.where = "palletiser"
    n = 0
    for _ in self._pz_to(STORE_U, STORE_V, DECK + CR_H):
      n += 1
      turn[0] = _smooth(n * self.dt / 2.5)
      yield
    self._ride_porter(c)
    self.on_porter = c
    yield from self._ramp(1.6, self.pz, z=PZ_TOP)
    self.pz_state = "idle"

  def _dispenser(self):
    """Keeps one clean crate showing on top of the dispenser (it rises out of the cabinet)."""
    x, y = L.zone_point("store", DISP_U, DISP_V)
    while True:
      if self.disp is None:
        yield from self._wait(1.5)
        c = self._take_pool()
        c.where = "dispenser"
        self.disp_z = DISP_Z - 0.55
        self.disp = c
        st = dict(z=self.disp_z)
        for _ in self._ramp(2.2, st, z=DISP_Z):
          self.disp_z = st["z"]
          yield
        self.disp_z = DISP_Z
      c = self.disp
      if c is not None and c.where == "dispenser":
        c.pos, c.yaw = np.array([x, y, self.disp_z]), self.syaw + math.pi / 2
      yield

  # ---- forklift ----
  def _forklift(self):
    led = self.led
    while True:
      self.fork_state = "wait"
      while True:
        on = [c for c in self.pallet if c is not None]
        if self.pz_state == "idle" and on and (len(on) >= FORK_MIN or led.t - min(c.since for c in on) > FORK_WAIT):
          break
        yield
      self.fork_away = True
      self.fork_state = "to_dock"
      led.say("store", f"Forklift takes {len(on)} crate{'s' if len(on) != 1 else ''} to the dock")
      yield from self._ramp(2.5, self.fork, lift=0.32)
      yield from self._ramp(13.0, self.fork, drive=FORK_DROP_V)
      yield from self._ramp(2.5, self.fork, lift=0.06)
      # ---- the crates run off the pallet into the dock airlock, one after another ----
      self.fork_state = "unload"
      c_, s_ = math.cos(self.syaw), math.sin(self.syaw)
      out = np.array([-s_, c_, 0.0])
      for k in sorted(range(len(self.pallet)), key=lambda k: (-PALLET_SLOTS[k][2], -PALLET_SLOTS[k][1])):
        c = self.pallet[k]
        if c is None:
          continue
        p0, y0 = c.follow(self._data)
        c.follow = None
        c.where = "airlock"
        self.pallet[k] = None
        base = self._data.xpos[self.load_b][2] + PALLET_Z
        for i in range(1, int(2.6 / self.dt) + 1):
          u = _smooth(i * self.dt / 2.6)
          c.pos = p0 + out * 2.6 * u + (0, 0, (base - p0[2]) * min(1.0, 2 * u))
          c.yaw = y0
          yield
        c.pos = PARK.copy()
        c.where = "dock"
        if not self.stock:
          self.stock_since = led.t
        self.stock.append(c)
        self.stock_n += 1
        led.add("crates_dock"); led.mark(c.batch, "dock")
      led.say("dock", f"{self.stock_n} crate{'s' if self.stock_n != 1 else ''} waiting at the dock for the rover")
      self.fork_state = "return"
      yield from self._ramp(2.0, self.fork, lift=0.25)
      yield from self._ramp(13.0, self.fork, drive=FORK_PICK_V)
      yield from self._ramp(2.0, self.fork, lift=0.05)
      self.fork_away = False

  # ---- rover: its clock only runs while it drives; it leaves the apron when the dock is full enough ----
  def _rover_step(self) -> None:
    if self.rover is None:
      return
    led = self.led
    tt = self.rover_t % self.rover.period
    if self._apron[0] <= tt < self._apron[1]:
      if self.rover_state == "returning":
        self.rover_state = "loading"
        led.say("rover", "Cargo rover RF1-04 is back on the apron")
      if self.rover_state == "loading" and tt > self._apron[1] - 1.0:
        if not (self.stock_n >= ROVER_MIN or (self.stock_n > 0 and led.t - self.stock_since > ROVER_WAIT)):
          return                                    # hold here until there is enough to haul
        n = self.stock_n
        for c in self.stock:
          led.mark(c.batch, "hauled")
          led.add("items_hauled", c.items)
          c.where = "pool"
        self.stock, self.stock_n, self.onboard = [], 0, n
        led.add("crates_hauled", n); led.add("rover_trips")
        led.say("rover", f"Cargo rover RF1-04 hauls {n} crate{'s' if n != 1 else ''} away")
        self.rover_state = "hauling"
        self._away = 0.0
    elif self.rover_state == "hauling" and tt >= self._out[0] + 1.0 and self._away < ROVER_AWAY:
      self._away += self.dt                       # out of sight beyond the rim: unloading at the base
      return
    elif self.rover_state == "hauling" and tt < self._apron[0]:
      self.rover_state = "returning"
      self.onboard = 0
    self.rover_t += self.dt

  # ---- per step ----
  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    self._data = data
    self.led.t = float(data.time)
    for g in self._gens:
      next(g)
    self._rover_step()
    self._n = getattr(self, "_n", 0) + 1
    if self._n % 250 == 0:
      import production
      production.absorb_vision(self.fleet)
    self.write(data)

  def write(self, data: mujoco.MjData) -> None:
    mp, mq = data.mocap_pos, data.mocap_quat
    mp[self.porter_id] = (self.px, self.py, 0.0)
    mq[self.porter_id] = _qz(self.pyaw)
    mp[self.ram_id] = (self.lid_xy[0], self.lid_xy[1], self.ram_z)
    car, trol, head = self._pz_world()
    mp[self.car_id], mp[self.trol_id], mp[self.head_id] = car, trol, head
    for c in self.crates:
      if c.follow is not None:
        c.pos, c.yaw = c.follow(data)
      mp[c.mid] = c.pos
      q = _qz(c.yaw)
      mq[c.mid] = q
      if c.lid_pos is not None:
        mp[c.lid_id], mq[c.lid_id] = c.lid_pos, q
      elif c.lid and c.where != "pool":
        mp[c.lid_id], mq[c.lid_id] = c.pos + (0, 0, CR_H), q
      else:
        mp[c.lid_id] = PARK
      if c.cargo is not None:
        ids, rel, quat, yaw0 = c.cargo
        a = c.yaw - yaw0
        ca, sa = math.cos(a), math.sin(a)
        mp[ids, 0] = c.pos[0] + ca * rel[:, 0] - sa * rel[:, 1]
        mp[ids, 1] = c.pos[1] + sa * rel[:, 0] + ca * rel[:, 1]
        mp[ids, 2] = c.pos[2] + rel[:, 2]
        w, z = math.cos(a / 2), math.sin(a / 2)               # qz(a) * quat
        mq[ids, 0] = w * quat[:, 0] - z * quat[:, 3]
        mq[ids, 1] = w * quat[:, 1] - z * quat[:, 2]
        mq[ids, 2] = w * quat[:, 2] + z * quat[:, 1]
        mq[ids, 3] = w * quat[:, 3] + z * quat[:, 0]

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if self.ok:
      self._data = data
      x, y = L.zone_point("store", DISP_U, DISP_V)
      self.disp.pos, self.disp.yaw = np.array([x, y, DISP_Z]), self.syaw + math.pi / 2
      self.write(data)

  # ---- what the stats panel shows ----
  def status(self) -> dict[str, Any]:
    return dict(porter=self.p_state, palletiser=self.pz_state, forklift=self.fork_state, rover=self.rover_state,
                pallet=sum(c is not None for c in self.pallet), stock=self.stock_n, onboard=self.onboard)
