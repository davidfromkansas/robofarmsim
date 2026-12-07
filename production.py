"""Keeps the robot core producing without ever resetting the whole farm.

The six core stations (farm_controller.py) run one production cycle of about a minute. The living farm
never resets the world (the zone machines, crates, crops and the rover carry on), so when a core cycle is
over the core alone is restocked: every core joint (robots, produce, trays, clamshells, crates on the
belts and on the Harvest Express) goes back to its pose at the start, a fresh `FarmController` takes
over the same `FleetController`, and what the cycle produced is added to the farm's ledger. This is the
core's supply side being refilled; it is the only place besides the seeding line's restock
(lifecycle.py) where things are put back by hand.
"""
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

# joints that belong to the zone fleet and the living-farm machines: never touched by a core restock
FLEET_JOINTS = ("amr", "boom_", "care_", "carousel", "drone", "forklift_", "g2_", "gc_", "gp_", "gt_", "hall_", "hv_", "hvls_", "lp_",
                "m20_", "mrover_", "nu_", "pl_", "scout_", "shuttle", "sl_", "tug_", "uvc_", "express_rj")
CORE_CYCLE_S = 54.0
# what one unit of each core counter is worth in the farm totals (items of produce)
PRODUCE_KEYS = ("lettuce_harvested", "fruits_harvested_ripe", "produce_packed_grade_a")


class CoreCycle:
  def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Call right after the first FarmController is built (t = 0 pose)."""
    q, v = [], []
    for j in range(model.njnt):
      n = model.joint(j).name
      if n.startswith(FLEET_JOINTS):
        continue
      qa, da = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
      nq, nv = {mujoco.mjtJoint.mjJNT_FREE: (7, 6), mujoco.mjtJoint.mjJNT_BALL: (4, 3)}.get(model.jnt_type[j], (1, 1))
      q.extend(range(qa, qa + nq)); v.extend(range(da, da + nv))
    self.q, self.v = np.array(q, int), np.array(v, int)
    core_dof = np.zeros(model.nv, bool); core_dof[self.v] = True
    self.u = np.array([i for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                       and core_dof[model.jnt_dofadr[model.actuator_trnid[i, 0]]]], int)
    self.qpos, self.ctrl = data.qpos[self.q].copy(), data.ctrl[self.u].copy()
    self.cycles = 0

  def due(self, ctrl, data: mujoco.MjData) -> bool:
    return CORE_CYCLE_S > 0 and float(data.time) - ctrl.t0 >= CORE_CYCLE_S

  def restock(self, model: mujoco.MjModel, data: mujoco.MjData, ctrl, **kw: Any):
    """Ends the core cycle: books its output, restores the core, returns the FarmController for the next cycle."""
    from farm_controller import FarmController
    fleet = ctrl.fleet
    led = getattr(fleet, "ledger", None)
    if led is not None:
      for k, n in ctrl.metrics.items():
        if n:
          led.add("core_" + k, n)
      led.add("core_cycles")
      made = sum(ctrl.metrics.get(k, 0) for k in PRODUCE_KEYS)
      led.add("core_items", made)
      led.say("core", f"Robot core finished cycle {self.cycles + 1}: {made} items picked and packed, {ctrl.metrics.get('crates_dispatched', 0)} crate sent to the Hall")
    self.cycles += 1
    vision = ctrl.vision is not None
    paused = ctrl.paused_autonomy
    ctrl.close()
    data.qpos[self.q] = self.qpos
    data.qvel[self.v] = 0.0
    data.ctrl[self.u] = self.ctrl
    new = FarmController(model, data, ctrl.meta, enable_vision=vision, fleet=fleet, **kw)
    new.paused_autonomy = paused
    return new


# ------------------------------------------------------------------------------------------------------------------
# Live snapshot for the "Farm Live" stats panel (farm_hud.py) and the hosted viewer
# ------------------------------------------------------------------------------------------------------------------
SEED_ORDER = ("destack", "fill", "to_seed", "dibble", "sow", "cover", "to_pickup", "to_cart")
SEED_TEXT = dict(start="Starting", destack="Taking a tray off the stack", fill="Filling with growing mix", to_seed="Rolling to the seeder",
                 dibble="Dibbling holes", sow="Sowing seeds", cover="Covering with vermiculite", to_pickup="Rolling out", to_cart="Stacking on the cart",
                 done="Batch sown, waiting for the cart", return_tray="Taking the used tray back", returned="Used tray in the magazine",
                 restock="Restocked: clean trays and seed")
HAND_ORDER = ("lift", "drive", "set_down", "unload", "mist", "sprout")
HAND_TEXT = dict(wait="Waiting for the next cart", lift="Robot lifts the cart", drive="Cart on its way to the nursery", set_down="Parking at the bench",
                 unload="Loader sets trays on the bench", mist="Misting the new trays", sprout="Seeds sprouting", done="Bench growing")
GROW_ORDER = ("fetch", "to_cart", "lift", "drive", "turn", "set_down", "pick", "to_shelf", "shelve", "grow", "unshelve", "to_station", "done", "harvest")
GROW_TEXT = dict(wait="Waiting for seedlings", fetch="Loader fetches ready seedlings", to_cart="Seedlings onto the cart", lift="Robot lifts the cart",
                 drive="Convoy drives to the racks", turn="Lining up at rack A", set_down="Parking at rack A", pick="Shuttle picks the tray",
                 to_shelf="Shuttle climbs to the shelf", shelve="Shelving the tray", grow="Growing under the lights", unshelve="Shuttle takes the grown tray",
                 to_station="Tray back to the cart", done="Ready to cut", harvest="Cutting and crating the heads", to_nursery="Cart heads back",
                 to_seed="Cart returns to the seeding line", tray_return="Used tray goes back to the line")
PORTER_TEXT = dict(idle="Waiting with an empty crate", to_harvest="Driving to rack A", loading="Taking the harvest", to_pack="Carrying a full crate to Pack",
                   lidding="Under the lid press", to_store="Carrying the crate to Store", unloading="At the palletiser", to_home="Heading back with an empty crate")
PZ_TEXT = dict(idle="Standing by", pick="Picking the crate off the porter", carry="Stacking the crate on the pallet", empty="Handing over an empty crate")
FORK_TEXT = dict(wait="Waiting for a full pallet", to_dock="Taking the pallet to the dock", unload="Unloading into the airlock", **{"return": "Driving back"})
ROVER_TEXT = dict(none="Not in this scene", loading="On the apron, waiting for cargo", hauling="Hauling cargo away", returning="Coming back empty")
HEAD_KG = 0.18
CORE_ITEM_KG = 0.12


def _prog(order: tuple[str, ...], stage: str) -> float:
  return (order.index(stage) + 1) / len(order) if stage in order else (1.0 if stage in ("done", "returned") else 0.0)


def absorb_vision(fleet) -> None:
  """Books what the camera-guided Care robots did and keeps their event list short."""
  vis, led = getattr(fleet, "vision", None), fleet.ledger
  if vis is None:
    return
  ev = vis.events
  for e in ev[getattr(fleet, "_ev_seen", 0):]:
    if e.get("kind") == "pollinate":
      led.add("flowers_pollinated")
      if int(led.count["flowers_pollinated"]) % 6 == 1:
        led.say("care", f"Drone {e.get('who', '')[-1:]} pollinated a tomato truss (camera-guided)")
    elif e.get("kind") == "snip":
      led.add("leaves_pruned")
      led.say("care", "Vine-care arm pruned a tagged leaf")
  if len(ev) > 400:
    del ev[:-100]
  fleet._ev_seen = len(ev)


class LiveStats:
  """Builds the FarmLive message fields. Keeps a short history of the output for the panel's chart."""

  def __init__(self) -> None:
    self.hist: list[tuple[float, float, float]] = []      # (t, items produced, crates hauled)

  def snapshot(self, ctrl, data: mujoco.MjData) -> dict[str, Any]:
    f = ctrl.fleet
    led, fl, life, g = f.ledger, f.flow, f.life, f.grow
    c = led.count
    t = float(data.time)
    cur = ctrl.metrics
    core_items = c["core_items"] + sum(cur.get(k, 0) for k in PRODUCE_KEYS)
    items = c["heads_cut"] + core_items + c["tomatoes_picked"]
    kg = c["heads_cut"] * HEAD_KG + (core_items + c["tomatoes_picked"]) * CORE_ITEM_KG
    cc = f.crops.counts() if f.crops.ok else {}
    if not self.hist or t - self.hist[-1][0] >= 10.0:
      self.hist.append((t, items, c["crates_hauled"]))
      del self.hist[:-180]
    ls, fs = life.status(), fl.status()
    growth = 0.0
    if g.stage == "grow" and g._tau is not None:
      import growline
      growth = min(1.0, max(0.0, g._tau / growline.GROW_T))
    elif g.stage in ("unshelve", "to_station", "done", "harvest"):
      growth = 1.0
    bench = ls["bench"]
    flowers = c["flowers_pollinated"] + c["core_flowers_pollinated"] + cur.get("flowers_pollinated", 0)
    pruned = c["leaves_pruned"] + c["core_leaves_pruned"] + cur.get("leaves_pruned", 0)
    pipeline = (
        ("Seed", SEED_TEXT.get(ls["seed"], ls["seed"]), _prog(SEED_ORDER, ls["seed"]), f"batch {ls['sow_batch']} | {int(c['trays_sown'])} trays"),
        ("Nursery", HAND_TEXT.get(ls["hand"], ls["hand"]), _prog(HAND_ORDER, ls["hand"]), f"{sum(bench) + 1} trays on bench"),
        ("Grow", GROW_TEXT.get(ls["grow"], ls["grow"]), growth if growth else 0.6 * _prog(GROW_ORDER, ls["grow"]), f"batch {ls['gt_batch']} | {int(c['trays_shelved'])} grown"),
        ("Care", f"{cc.get('flower', 0)} in flower, {cc.get('set', 0) + cc.get('green', 0)} growing, {cc.get('ripe', 0)} ripe" if cc else "Drones pollinate, arm prunes",
         (cc.get("green", 0) + 2 * cc.get("ripe", 0) + 0.5 * cc.get("set", 0)) / 8.0 if cc else 0.0, f"{int(c['trusses_set'])} set | {int(c['tomatoes_picked'])} picked"),
        ("Harvest", "Cutting heads" if ls["cutting"] else "Robots picking in the core", 1.0 if ls["cutting"] else (t - ctrl.t0) / CORE_CYCLE_S,
         f"{int(c['heads_cut'])} heads | {int(core_items + c['tomatoes_picked'])} fruit"),
        ("Pack", PORTER_TEXT.get(fs["porter"], fs["porter"]) if fs["porter"] in ("to_pack", "lidding") else "Packing clamshells in the core",
         1.0 if fs["porter"] == "lidding" else 0.5 if fs["porter"] == "to_pack" else (t - ctrl.t0) / CORE_CYCLE_S,
         f"{int(c['crates_packed'])} crates | {int(c['core_clamshells_closed'] + cur.get('clamshells_closed', 0))} packs"),
        ("Store + Ship", FORK_TEXT.get(fs["forklift"], fs["forklift"]), min(1.0, fs["pallet"] / 2.0), f"pallet {fs['pallet']} | dock {fs['stock']}"),
        ("Mars haul", ROVER_TEXT.get(fs["rover"], fs["rover"]), min(1.0, fs["stock"] / 3.0) if fs["rover"] == "loading" else 1.0,
         f"{int(c['crates_hauled'])} crates | {int(c['rover_trips'])} trips"),
    )
    robots = (
        ("Seeding line", SEED_TEXT.get(ls["seed"], ls["seed"])),
        ("Cart robots (3)", GROW_TEXT.get(ls["grow"], "") if ls["grow"] in ("lift", "drive", "turn", "set_down", "to_nursery", "to_seed") else HAND_TEXT.get(ls["hand"], "")),
        ("Rack shuttle", GROW_TEXT.get(ls["grow"], "") if ls["grow"] in ("pick", "to_shelf", "shelve", "unshelve", "to_station") else "Checking shelves"),
        ("Harvest cutter", "Cutting heads" if ls["cutting"] else "Standing by"),
        ("Crate porter", PORTER_TEXT.get(fs["porter"], fs["porter"])),
        ("Palletiser", PZ_TEXT.get(fs["palletiser"], fs["palletiser"])),
        ("Forklift", FORK_TEXT.get(fs["forklift"], fs["forklift"])),
        ("Cargo rover RF1-04", ROVER_TEXT.get(fs["rover"], fs["rover"])),
    )
    stages = led.STAGES
    done = led.complete()
    rows = sorted(led.trace)[-6:]
    return dict(
        sim_time=t,
        items=int(items), kilograms=round(kg, 1), per_hour=round(items / max(t, 30.0) * 3600.0, 0),
        crates_packed=int(c["crates_packed"]), crates_hauled=int(c["crates_hauled"]), rover_trips=int(c["rover_trips"]),
        stock=int(fs["stock"]), pallet=int(fs["pallet"]), rover=ROVER_TEXT.get(fs["rover"], fs["rover"]),
        batches_done=len(done), rounds=int(ls["rounds"]), core_cycles=int(c["core_cycles"]),
        pipeline=pipeline, robots=robots,
        events=tuple((e[1], e[2], e[3]) for e in list(led.events)[-12:]),
        batches=tuple((b, tuple(float(led.trace[b].get(s, -1.0)) for s in stages)) for b in rows),
        hist_t=tuple(h[0] for h in self.hist), hist_items=tuple(h[1] for h in self.hist), hist_hauled=tuple(h[2] for h in self.hist),
    )
