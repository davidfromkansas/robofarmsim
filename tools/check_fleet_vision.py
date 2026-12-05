"""Proves the fleet's camera-guided behaviours react to what their cameras see.

  MUJOCO_GL=egl python tools/check_fleet_vision.py [--mjb model.mjb] [--only drone,care,scout]

Each test moves a target (a mocap blossom truss, a pruning tag, a floor sign) and checks that the robot ends up
where the target now is. Ground truth is read here only to grade the result; the controllers never see it.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

import campus_layout as L
import fleet


def load():
  if "--mjb" in sys.argv:
    return mujoco.MjModel.from_binary_path(sys.argv[sys.argv.index("--mjb") + 1])
  import facility_spec as F
  spec, _ = F.build_farm_spec()
  return spec.compile()


def mocap(m, name):
  return int(m.body_mocapid[m.body(name).id])


def run(m, setup, seconds, on_event=None, until=None):
  d = mujoco.MjData(m)
  fc = fleet.FleetController(m, enable_vision=True)
  fc.initialize_pose(d)
  setup(d)
  mujoco.mj_forward(m, d)
  seen = 0
  while d.time < seconds:
    fc.pre_step(d)
    mujoco.mj_step(m, d)
    ev = fc.vision.events if fc.vision else []
    for e in ev[seen:]:
      if on_event:
        on_event(e, d, fc)
    seen = len(ev)
    if until and until(d, fc):
      break
  return d, fc


def care_frame():
  cx, cy = L.zone_point("care", 0.0, 0.0)
  yaw = L.zone_yaw("care")
  return np.array([cx, cy, 0.0]), np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])


def test_drone(m):
  o, eu, ev = care_frame()
  mid = mocap(m, "care_flower0_1")
  results = []
  for label, shift in (("as built", None), ("moved", (0.55, -0.35))):
    hits = []

    def setup(d):
      if shift:
        d.mocap_pos[mid] += shift[0] * ev + np.array([0, 0, shift[1]])

    def on_event(e, d, fc):
      if e["who"] == "drone0" and e["kind"] == "pollinate":
        wand = d.body("drone0").xpos - np.array([0, 0, 0.15])
        hits.append(float(np.linalg.norm((wand - d.mocap_pos[mid])[[0, 1, 2]] * 1.0 - ((wand - d.mocap_pos[mid]) @ eu) * eu)))

    run(m, setup, 70.0, on_event, until=lambda d, fc: len(hits) >= 4)
    best = min(hits) if hits else 9.0
    results.append(best)
    print(f"  drone0, truss {label}: visited {len(hits)} trusses, closest pass to the test truss {best:.3f} m (in the truss plane)")
  return all(r < 0.08 for r in results)


def test_care(m):
  o, eu, ev = care_frame()
  mid = mocap(m, "care_tag1_0")
  results = []
  for label, shift in (("as built", None), ("moved", (0.40, 0.18))):
    hits = []

    def setup(d):
      if shift:
        d.mocap_pos[mid] += shift[0] * ev + np.array([0, 0, shift[1]])

    def on_event(e, d, fc):
      if e["who"] == "care" and e["kind"] == "snip":
        hits.append(float(np.linalg.norm(d.site("care_tcp").xpos - d.mocap_pos[mid])))
      elif e["who"] == "care":
        print("    ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e.items()})

    run(m, setup, 110.0, on_event, until=lambda d, fc: bool(hits) and min(hits) < 0.07)
    best = min(hits) if hits else 9.0
    results.append(best)
    print(f"  vine-care arm, tag {label}: {len(hits)} snips, gripper tip to the test tag {best:.3f} m")
  return all(r < 0.07 for r in results)


def test_scout(m):
  mid = mocap(m, "loop_obstacle")
  path = fleet._paths()["scout"]
  sx, sy, _ = path.at(4.0 / path.speed + 0.0)            # 4 m along the lane from the start
  out = {}

  def dist_travelled(d):
    return float(np.hypot(*(d.body("scout_base").xpos[:2] - np.array(path.at(0.0)[:2]))))

  park = np.array([*L.polar(*fleet.OBSTACLE_PARK), 0.0])

  def parked(d):
    d.mocap_pos[mid] = park
  d, fc = run(m, parked, 12.0)
  out["free"] = dist_travelled(d)

  def block(d):
    d.mocap_pos[mid] = [sx, sy, 0.0]
  d, fc = run(m, block, 12.0)
  out["blocked"] = dist_travelled(d)
  gap = float(np.hypot(*(d.body("scout_base").xpos[:2] - np.array([sx, sy]))))
  # take the sign away again: it should walk on
  d.mocap_pos[mid] = park
  p0 = d.body("scout_base").xpos[:2].copy()
  t_end = d.time + 8.0
  while d.time < t_end:
    fc.pre_step(d)
    mujoco.mj_step(m, d)
  moved = float(np.hypot(*(d.body("scout_base").xpos[:2] - p0)))
  print(f"  scout: free lane {out['free']:.2f} m in 12 s; sign in the lane -> {out['blocked']:.2f} m, stopped {gap:.2f} m short of it; "
        f"sign removed -> walked on {moved:.2f} m in 8 s")
  return out["free"] > 6.0 and 0.5 < gap < 2.6 and out["blocked"] < 3.9 and moved > 2.5


if __name__ == "__main__":
  only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else ["drone", "care", "scout"]
  m = load()
  ok = True
  for name, fn in (("drone", test_drone), ("care", test_care), ("scout", test_scout)):
    if name in only:
      t0 = time.time()
      r = fn(m)
      print(f"{name}: {'PASS' if r else 'FAIL'}  ({time.time() - t0:.0f} s)")
      ok &= r
  sys.exit(0 if ok else 1)
