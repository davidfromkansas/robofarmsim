"""End-to-end check of the living farm: one batch from seed to hauled off, with nobody touching anything.

Runs the whole farm headless (no global reset) and follows the first batch that starts on the seeding line
(batch 4; batches 1-3 are already on the nursery bench at the start) through every step:

  sown -> nursery -> ready -> shelved -> harvested -> packed -> palletised -> dock -> hauled

Each step is booked by the machine that does it (flow.Ledger), and on top of the bookkeeping this script
checks the physical evidence at each step: seeds really in the trays, trays really on the bench, the tray
really on the rack shelf, the crate really under the lid press / on the pallet, the rover really away.
It also checks that the farm keeps producing (items grown, core cycles) and that nothing blows up.

  MUJOCO_GL=egl python tools/check_living_farm.py            # about 40 sim minutes, 30-60 min wall
  ROBOFARM_FAST_BUILD=1 ... --model /tmp/farm.mjb            # reuse / cache a compiled model
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
import numpy as np


def load(path: str | None):
  if path and os.path.isfile(path) and os.path.isfile(path + ".meta"):
    return mujoco.MjModel.from_binary_path(path), pickle.load(open(path + ".meta", "rb"))
  from facility_spec import FarmBuildConfig, build_farm_spec
  spec, meta = build_farm_spec(FarmBuildConfig())
  spec.memory = 96 * 1024 * 1024
  m = spec.compile()
  if path:
    mujoco.mj_saveModel(m, path)
    pickle.dump(meta, open(path + ".meta", "wb"))
  return m, meta


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", default=None, help="cache file for the compiled model")
  ap.add_argument("--batch", type=int, default=4)
  ap.add_argument("--t-max", type=float, default=3300.0)
  ap.add_argument("--vision", action="store_true", help="run the station cameras too (slower)")
  ap.add_argument("--save", default=None, help="folder for state snapshots at each step of the batch")
  a = ap.parse_args()
  m, meta = load(a.model)
  d = mujoco.MjData(m)
  from farm_controller import FarmController
  import campus_layout as L
  import flow as F
  import handoff as H
  import production
  import seedline as S
  c = FarmController(m, d, meta, enable_vision=a.vision)
  core = production.CoreCycle(m, d)
  live = production.LiveStats()
  f = c.fleet
  led = f.ledger
  bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
  trays = [bid(f"sl_tray{k}") for k in range(S.N_TRAYS)]
  seeds = [b for b in range(m.nbody) if m.body(b).name.startswith("sl_seed")]
  gt, rover = bid("gt_tray"), bid("mrover_base")
  rover_home = None
  problems: list[str] = []
  seen: set[str] = set()
  evidence: dict[str, str] = {}
  t0 = time.time()
  n_ev = 0

  def check(stage: str) -> None:
    """Physical evidence at the moment a step of the traced batch is booked."""
    ok, note = True, ""
    if stage == "sown":
      inside = 0
      for s_ in seeds:
        p = d.xpos[s_]
        inside += any(np.linalg.norm(p[:2] - d.xpos[t][:2]) < 0.34 and abs(p[2] - d.xpos[t][2]) < 0.08 for t in trays)
      ok, note = inside >= 0.8 * len(seeds), f"{inside} of {len(seeds)} seeds in the trays"
    elif stage == "nursery":
      zs = [float(d.xpos[t][2]) for t in trays]
      ok, note = all(abs(z - H.BENCH_Z) < 0.03 for z in zs), f"trays on the bench at z = {np.round(zs, 3).tolist()}"
    elif stage == "ready":
      x, y = L.zone_point("propagate", H.LANE_U, H.MAT_V)
      dist = float(np.hypot(d.xpos[gt][0] - x, d.xpos[gt][1] - y))
      ok, note = dist < 0.05, f"tray of ready seedlings at the far end of the bench (off by {dist:.3f} m)"
    elif stage == "shelved":
      ok, note = abs(float(d.xpos[gt][2]) - 1.711) < 0.03, f"tray on the rack A shelf at z = {d.xpos[gt][2]:.3f}"
    elif stage == "harvested":
      cr = f.flow.on_porter
      ok = cr is not None and cr.cargo is not None and cr.batch == a.batch
      note = f"{cr.items if cr else 0} heads in the porter's crate" + ("" if ok else " (crate missing)")
    elif stage == "packed":
      cr = next((x for x in f.flow.crates if x.batch == a.batch), None)
      dist = float(np.linalg.norm(cr.pos[:2] - f.flow.lid_xy)) if cr else 9.0
      ok, note = cr is not None and cr.lid and dist < 0.05, f"lid on, crate under the press (off by {dist:.3f} m)"
    elif stage == "palletised":
      cr = next((x for x in f.flow.crates if x.batch == a.batch), None)
      load = d.xpos[f.flow.load_b]
      dist = float(np.linalg.norm(cr.pos[:2] - load[:2])) if cr else 9.0
      ok, note = cr is not None and cr.where == "pallet" and dist < 0.6, f"crate on the forklift's pallet ({dist:.2f} m from its centre)"
    elif stage == "dock":
      r = math.hypot(*d.xpos[f.flow.load_b][:2])
      ok, note = r > 18.0, f"forklift pallet at the dock (r = {r:.1f} m)"
    elif stage == "hauled":
      ok, note = True, "rover left the apron"
    evidence[stage] = note
    if not ok:
      problems.append(f"{stage}: {note}")
    print(f"[{d.time:7.1f} s] batch {a.batch} {stage:<10} {'ok ' if ok else 'BAD'} {note}", flush=True)
    if a.save:
      os.makedirs(a.save, exist_ok=True)
      pickle.dump(dict(qpos=d.qpos.copy(), time=d.time, mocap_pos=d.mocap_pos.copy(), mocap_quat=d.mocap_quat.copy()), open(os.path.join(a.save, f"{stage}.pkl"), "wb"))

  far = 0.0
  t_hauled = None
  while d.time < a.t_max:
    c.pre_step(d); mujoco.mj_step(m, d); c.post_step(d)
    if core.due(c, d):
      c = core.restock(m, d, c)
    if rover >= 0:
      if rover_home is None and d.time > 2.0:
        rover_home = d.xpos[rover][:2].copy()
      if t_hauled is not None and rover_home is not None:
        far = max(far, float(np.linalg.norm(d.xpos[rover][:2] - rover_home)))
    for st in led.trace.get(a.batch, {}):
      if st not in seen:
        seen.add(st)
        check(st)
        if st == "hauled":
          t_hauled = d.time
    while led.seq > n_ev:
      n_ev += 1
      e = next((e for e in led.events if e[0] == n_ev), None)
      if e:
        print(f"[{e[1]:7.1f} s]   {e[2]}: {e[3]}", flush=True)
    if int(d.time / m.opt.timestep) % 7500 == 0:
      if not np.all(np.isfinite(d.qpos)):
        problems.append("NaN in qpos")
        break
      live.snapshot(c, d)
    if t_hauled is not None and d.time - t_hauled > 60.0:
      break
  snap = live.snapshot(c, d)
  tr = led.trace.get(a.batch, {})
  missing = [s for s in led.STAGES if s not in tr]
  times = [tr[s] for s in led.STAGES if s in tr]
  if missing:
    problems.append(f"batch {a.batch} never reached: {', '.join(missing)}")
  if times != sorted(times):
    problems.append("steps out of order")
  if t_hauled is not None and rover >= 0 and far < 20.0:
    problems.append(f"rover only moved {far:.1f} m after loading")
  if snap["items"] < 30 or led.count["core_cycles"] < 5:
    problems.append(f"farm output too low: {snap['items']} items, {int(led.count['core_cycles'])} core cycles")
  print("\n=== Living farm end-to-end ===")
  for s in led.STAGES:
    print(f"  {s:<10} {('%7.1f s' % tr[s]) if s in tr else '   never':>10}   {evidence.get(s, '')}")
  print(f"  totals: {snap['items']} items, {snap['kilograms']} kg, {snap['crates_packed']} crates packed, {snap['crates_hauled']} hauled, "
        f"{snap['rover_trips']} rover trips, {int(led.count['core_cycles'])} core cycles, rover went {far:.0f} m away")
  print(f"  sim {d.time:.0f} s in {time.time() - t0:.0f} s wall (x{d.time / max(time.time() - t0, 1):.2f})")
  print("RESULT:", "PASS" if not problems else "FAIL: " + "; ".join(problems))
  return 0 if not problems else 1


if __name__ == "__main__":
  sys.exit(main())
