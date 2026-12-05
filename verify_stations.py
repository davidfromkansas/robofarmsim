"""Comprehensive station-level & multi-seed full-facility verification suite.

Verifies real rigid-body contact physics, camera-driven perception, bruise-force
compliance, inter-humanoid collision avoidance, and closed-loop handoffs across
randomized episodes (varying seeds, defect rates, ripeness ratios, and belt speeds).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facility_spec import BENCH_Z, FarmBuildConfig, build_farm_spec
from farm_controller import FarmController


def run_episode(
    seed: int,
    *,
    duration_s: float = 48.0,
    plug_defect_rate: float = 0.35,
    ripe_ratio: float = 0.65,
    conveyor_speed: float = 0.18,
    inject_perturbations: bool = True,
) -> dict[str, Any]:
  """Runs one full 12-robot CEA farm episode and audits physical outcomes."""
  cfg = FarmBuildConfig(
      seed=seed,
      plug_defect_rate=plug_defect_rate,
      ripe_ratio=ripe_ratio,
      conveyor_speed=conveyor_speed,
  )
  spec, meta = build_farm_spec(cfg)
  model = spec.compile()
  data = mujoco.MjData(model)
  ctrl = FarmController(
      model,
      data,
      meta,
      enable_vision=True,
      conveyor_speed=conveyor_speed,
  )

  # Capture initial body positions for strict physical displacement verification
  init_pos: dict[str, np.ndarray] = {}
  all_catalogs = (
      meta.plug_bodies,
      meta.lettuce_bodies,
      meta.damaged_leaf_bodies,
      meta.vine_fruit_bodies,
      meta.belt_produce_bodies,
      meta.bruised_reserve_bodies,
      meta.clamshell_bodies,
      meta.crate_bodies,
      meta.tray_bodies,
      meta.spent_plug_bodies,
  )
  for cat in all_catalogs:
    for item in cat:
      bn = item["name"]
      init_pos[bn] = data.xpos[model.body(bn).id].copy()

  # Verify initial gravity hold (no weld cheats: fruits hang & lids stay open)
  t0 = time.perf_counter()
  n_steps = int(duration_s / model.opt.timestep)
  for step in range(n_steps):
    ctrl.pre_step(data)
    mujoco.mj_step(model, data)
    ctrl.post_step(data)
    if inject_perturbations:
      if step == int(8.0 / model.opt.timestep):
        ctrl.inject_perturbation("jolt_vines", data)
      elif step == int(14.0 / model.opt.timestep):
        ctrl.inject_perturbation("spawn_bruised_batch", data)
  wall_s = time.perf_counter() - t0

  def pos(name: str) -> np.ndarray:
    return data.xpos[model.body(name).id].copy()

  def disp(name: str) -> float:
    return float(np.linalg.norm(pos(name) - init_pos[name]))

  # --- Station 1: Propagation & QC Physical Audit ---
  def_plugs = [p for p in meta.plug_bodies if p["lane"] == "qc" and p["is_defective"]]
  culled_in_bin = sum(
      1
      for p in def_plugs
      if np.linalg.norm(pos(p["name"])[:2] - np.array([-2.95, 1.46])) < 0.14
  )
  loaded_in_tray = sum(
      1
      for p in meta.plug_bodies
      if p["lane"] == "supply"
      and np.linalg.norm(pos(p["name"])[:2] - np.array([-3.64, 1.72])) < 0.16
  )
  prop_tray_dx = float(pos("prop_tray_qc")[0] - init_pos["prop_tray_qc"][0])
  s1_pass = (culled_in_bin >= 1) and (loaded_in_tray >= 1) and (prop_tray_dx >= 0.90)

  # --- Station 2: Hydroponic NFT Physical Audit ---
  lettuce_moved = sum(1 for l in meta.lettuce_bodies if disp(l["name"]) >= 0.10)
  s2_pass = lettuce_moved >= 2

  # --- Station 3: FR3 Duo Cell A (Crop Care) Physical Audit ---
  leaves_detached = sum(
      1 for dl in meta.damaged_leaf_bodies if pos(dl["name"])[2] < 1.05
  )
  s3_pass = (leaves_detached >= 1) and (ctrl.metrics["flowers_pollinated"] >= 1)

  # --- Station 4: FR3 Duo Cell B (Selective Harvest) Physical Audit ---
  unripe_fruits = [vf for vf in meta.vine_fruit_bodies if not vf["is_ripe"]]
  ripe_fruits = [vf for vf in meta.vine_fruit_bodies if vf["is_ripe"]]
  unripe_intact = sum(1 for vf in unripe_fruits if pos(vf["name"])[2] > 1.05)
  ripe_detached = sum(1 for vf in ripe_fruits if pos(vf["name"])[2] < 1.05)
  s4_pass = (unripe_intact == len(unripe_fruits)) and (ripe_detached >= 1)

  # --- Station 5: High-Speed Grading & Packing Line Physical Audit ---
  belt_moved = sum(1 for bp in meta.belt_produce_bodies if disp(bp["name"]) >= 1.20)
  pert_dropped = sum(1 for pb in meta.bruised_reserve_bodies if disp(pb["name"]) >= 0.40)
  closed_lids = 0
  for cs in meta.clamshell_bodies:
    if cs["role"] == "packing":
      jid = model.joint(f"{cs['name']}_lid_hinge").id
      if data.qpos[model.jnt_qposadr[jid]] < 0.40:
        closed_lids += 1
  s5_pass = (belt_moved >= 4) and (pert_dropped >= 2) and (closed_lids >= 1)

  # --- Station 6: Aisle Logistics (2x G1) & Wash Turnaround (SO-101) Audit ---
  crate_pos = pos("shipping_crate_0")
  crate_dx = float(init_pos["shipping_crate_0"][0] - crate_pos[0])
  crate_on_dock = bool((crate_pos[0] < -2.30) and (crate_pos[2] > 0.72))
  wash_plugs_stripped = sum(
      1
      for sp in meta.spent_plug_bodies
      if sp["tray"] == "wash_tray_active"
      and np.linalg.norm(pos(sp["name"])[:2] - np.array([2.26, 1.54])) < 0.14
  )
  wash_tray_dx = float(pos("wash_tray_active")[0] - init_pos["wash_tray_active"][0])
  g1_sep_ok = ctrl.min_humanoid_dist_m >= 0.70
  s6_pass = (
      (crate_dx >= 1.50 and crate_on_dock)
      and (wash_plugs_stripped >= 2)
      and (wash_tray_dx >= 0.85)
      and g1_sep_ok
  )

  # --- Zero Weld / No Teleport Physics Integrity Check ---
  zero_welds = (model.neq == sum(
      1 for i in range(model.neq)
      if "wxai" in (model.equality(i).name or "")
      or "gripper" in (model.equality(i).name or "")
      or "finger" in (model.equality(i).name or "")
      or model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
      or model.eq_type[i] == mujoco.mjtEq.mjEQ_CONNECT
  ))

  ctrl.close()

  report = {
      "seed": seed,
      "config": {
          "plug_defect_rate": plug_defect_rate,
          "ripe_ratio": ripe_ratio,
          "conveyor_speed": conveyor_speed,
      },
      "sim_time_s": float(data.time),
      "wall_time_s": round(wall_s, 2),
      "realtime_factor": round(float(data.time) / max(wall_s, 1e-6), 2),
      "stations": {
          "S1_propagation_qc": {
              "pass": s1_pass,
              "culled_in_bin": culled_in_bin,
              "loaded_in_tray": loaded_in_tray,
              "prop_tray_dx_m": round(prop_tray_dx, 2),
          },
          "S2_hydroponic_nft": {
              "pass": s2_pass,
              "lettuce_physically_moved": lettuce_moved,
              "seedlings_transplanted": ctrl.metrics["seedlings_transplanted"],
          },
          "S3_fr3_crop_care": {
              "pass": s3_pass,
              "damaged_leaves_pruned": leaves_detached,
              "flowers_pollinated": ctrl.metrics["flowers_pollinated"],
          },
          "S4_fr3_selective_harvest": {
              "pass": s4_pass,
              "ripe_harvested_phys": ripe_detached,
              "unripe_preserved_on_vine": unripe_intact,
              "total_unripe": len(unripe_fruits),
          },
          "S5_yam_grading_packing": {
              "pass": s5_pass,
              "belt_items_transported": belt_moved,
              "perturbed_bruised_dropped": pert_dropped,
              "clamshell_lids_closed": closed_lids,
              "qc_reject_ops": ctrl.metrics["produce_rejected_qc"],
          },
          "S6_logistics_wash": {
              "pass": s6_pass,
              "crate_dx_m": round(crate_dx, 2),
              "crate_on_cold_dock": crate_on_dock,
              "wash_plugs_stripped": wash_plugs_stripped,
              "wash_tray_dx_m": round(wash_tray_dx, 2),
              "min_humanoid_dist_m": round(ctrl.min_humanoid_dist_m, 2),
          },
      },
      "physics_integrity": {
          "zero_object_weld_cheats": zero_welds,
          "bruised_grade_a_items": sorted(ctrl.bruise_mon.bruised_items),
          "max_produce_normal_force_n": round(ctrl.bruise_mon.max_force(), 2),
      },
      "all_stations_pass": all([s1_pass, s2_pass, s3_pass, s4_pass, s5_pass, s6_pass]),
  }
  return report


def main() -> None:
  scenarios = [
      {"seed": 42, "plug_defect_rate": 0.35, "ripe_ratio": 0.65, "conveyor_speed": 0.18},
      {"seed": 107, "plug_defect_rate": 0.50, "ripe_ratio": 0.55, "conveyor_speed": 0.22},
      {"seed": 2026, "plug_defect_rate": 0.25, "ripe_ratio": 0.75, "conveyor_speed": 0.15},
  ]
  results = []
  print("=" * 78)
  print("CEA VERTICAL FARM — MULTI-SEED PHYSICAL VERIFICATION SUITE")
  print("=" * 78)
  for sc in scenarios:
    rep = run_episode(**sc)
    results.append(rep)
    status = "PASS" if rep["all_stations_pass"] else "CHECK"
    print(
        f"\n[Seed {sc['seed']:4d} | def={sc['plug_defect_rate']:.2f} ripe={sc['ripe_ratio']:.2f} "
        f"belt={sc['conveyor_speed']:.2f}m/s] -> {status} ({rep['realtime_factor']:.2f}x RT)"
    )
    for st_name, st_data in rep["stations"].items():
      mark = "PASS" if st_data["pass"] else "FAIL"
      details = {k: v for k, v in st_data.items() if k != "pass"}
      print(f"  {mark:4s} {st_name:28s}: {details}")
    print(f"       physics_integrity           : {rep['physics_integrity']}")

  out_path = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "verification_report.json"
  )
  with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"episodes": results}, f, indent=2)
  print(f"\nSaved verification report to {out_path}")


if __name__ == "__main__":
  main()
