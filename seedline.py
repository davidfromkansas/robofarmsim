"""Seeding line for the Seed zone: a real nursery workflow, driven only by actuators.

Flow along local +x (the line frame sits on the table top):

  tray stack -> [gantry lifts an empty tray onto the rollers] -> FILL (growing mix) ->
  SEED (gantry dibbles the cells, vacuum needles sow one seed per cell) -> FINISH (vermiculite cover) -> PICKUP (the gantry lifts the finished
  tray onto the germination cart).

What is physical: trays (free bodies) are lifted by hook fingers under their rim, ride motorized
rollers and are squared up against pop-up gates; seeds are free spheres held on the needle tips by
MuJoCo adhesion actuators and dropped into the cells; the dibble pins really push the dimples
down.
What is animated: growing mix and the vermiculite cover are rigid inserts on slide joints inside
each tray (MuJoCo has no granular media).
"""
from __future__ import annotations

import math
import os
from typing import Any

import mujoco
import numpy as np

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
SPH = mujoco.mjtGeom.mjGEOM_SPHERE
SLIDE = mujoco.mjtJoint.mjJNT_SLIDE
HINGE = mujoco.mjtJoint.mjJNT_HINGE

# ---- layout (metres, line frame: x along the line, y across, z up from the table top) ----
N_TRAYS = 3                      # trays in the stack
TL, TW, TH = 0.54, 0.28, 0.05    # tray shell
FLANGE = 0.035                   # handling flange on the trailing end
NX, NY = 5, 3                    # cells along / across
PX, PY = 0.10, 0.085             # cell pitch
ROLL_R, ROLL_TOP = 0.02, 0.06
PITCH = 0.09
CONV_X0 = -1.55
N_ROLL = 34
GATE_K = {"seed": 20}
END_STOP_X = CONV_X0 + 34 * PITCH                      # fixed stop at the pickup zone
STACK_X, STACK_Z = -1.84, 0.02
PLACE_X = -1.25
CART_X, CART_Z = 2.52, 0.02          # tray centre on the germination cart (handoff.py), parked past the table end
PLATE_Y, PLATE_Z = 0.34, 0.10
HEAD_Z0 = 0.62                   # head origin height with gz = 0
HOOK_LEDGE = -0.30               # ledge top below the head origin
PIN_TIP, PIN_STROKE = -0.24, 0.12
NEEDLE_TIP, NEEDLE_STROKE = -0.26, 0.12
NEEDLE_DX = 0.05                 # needle row offset from the head centre (between pin rows)
SEED_R = 0.004
SOIL_RISE = 0.036
DIMPLE = 0.010
CAP_TOP = 0.043                  # dimple cap top above the tray bottom when not pressed (keeps cover granules below the rim)
FILL_X, COVER_X = -0.66, 0.60    # centres of the filler and coverer hoods the trays roll through
HOOD_LEN = 0.24
PASS_SPEED = 0.11                # m/s through the hoods
DROP_X = COVER_X + 0.20          # where the granule doser starts dropping
SHELF_Z = 0.19                   # doser floor height above the table
BEAD_R = 0.002
LANES, SLOTS_PER_TRAY, SLOT_PITCH = 5, 3, 0.012
DOSE = SLOTS_PER_TRAY * SLOT_PITCH   # doser floor travel per tray
ROLL_SPEED = 0.22                # m/s tray speed


def gate_x(name: str) -> float:
  return CONV_X0 + GATE_K[name] * PITCH


def zone_center(name: str) -> float:
  lead = END_STOP_X if name == "pickup" else gate_x(name)
  return lead - 0.008 - TL / 2


def line_info() -> dict[str, Any]:
  """Where the seeds start (line frame). Shared by the builder and the controller."""
  n_rows = NX * N_TRAYS
  row_dx = 0.028
  x0 = zone_center("seed") - (n_rows - 1) * row_dx / 2 - 0.02
  return {"seed_x0": x0, "row_dx": row_dx}


def cell_xy(i: int, j: int) -> tuple[float, float]:
  """Cell (i along x, j across y) relative to the tray centre."""
  return (i - (NX - 1) / 2) * PX, (j - (NY - 1) / 2) * PY


def _pos(spec, name, joint, kp, lo, hi, kv=None, force=None):
  a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
  if kv is None:
    a.set_to_position(kp=kp, dampratio=1.0)
  else:
    a.set_to_position(kp=kp, kv=kv)
  a.ctrllimited = True
  a.ctrlrange = [lo, hi]
  if force is not None:
    a.forcelimited = True
    a.forcerange = [-force, force]
  return a


def _inertial(body, mass, size):
  sx, sy, sz = (max(float(s), 0.02) for s in size)
  body.mass = mass
  body.inertia = [mass * (sy * sy + sz * sz) / 12, mass * (sx * sx + sz * sz) / 12, mass * (sx * sx + sy * sy) / 12]
  body.explicitinertial = True


_M: dict[str, list[float]] = {
    "sl_steel": [0.72, 0.74, 0.77, 1], "sl_dark": [0.16, 0.17, 0.19, 1], "sl_yellow": [0.96, 0.74, 0.10, 1],
    "sl_white": [0.93, 0.94, 0.95, 1], "sl_tray": [0.70, 0.76, 0.85, 1], "sl_soil": [0.50, 0.38, 0.26, 1],
    "sl_dimple": [0.36, 0.27, 0.18, 1], "sl_verm": [0.62, 0.54, 0.38, 1], "sl_seed": [0.10, 0.62, 0.95, 1], "sl_bead": [0.88, 0.80, 0.60, 1],
    "sl_green": [0.18, 0.70, 0.42, 1],
    "sl_rubber": [0.08, 0.08, 0.09, 1], "sl_plate": [0.86, 0.88, 0.90, 1], "sl_soilfall": [0.50, 0.38, 0.26, 0.9],
}


def _materials(spec):
  have = {m.name for m in spec.materials}
  for n, c in _M.items():
    if n not in have:
      spec.add_material(name=n, rgba=c, specular=0.3, shininess=0.4)


def add_seed_line(spec: mujoco.MjSpec, world, pos, yaw: float, pack=None) -> dict[str, Any]:
  """Adds the seeding line. `pos` is the world position of the line frame origin (table top centre).

  `pack(body, group, name)` optionally attaches Blender visual meshes and returns True if it did.
  """
  _materials(spec)
  P = pack or (lambda *a, **k: False)
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  root = world.add_body(name="seedline", pos=[float(v) for v in pos], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])

  # ---- conveyor: rollers, guides, gates, end stop -------------------------------------------
  conv_len = N_ROLL * PITCH
  mesh_conv = P(root, "sl_conveyor", "cp_sl_conveyor")
  for sg in (-1, 1):
    root.add_geom(name=f"sl_guide{sg}", type=BOX, pos=[CONV_X0 + conv_len / 2 + 0.03, sg * (TW / 2 + 0.006 + 0.006), ROLL_TOP + 0.014],
                  size=[conv_len / 2 + 0.03, 0.006, 0.016], material="sl_steel", friction=[0.08, 0.002, 0.001],
                  contype=1, conaffinity=1, group=3 if mesh_conv else 0)
    if not mesh_conv:
      root.add_geom(name=f"sl_side{sg}", type=BOX, pos=[CONV_X0 + conv_len / 2, sg * (TW / 2 + 0.03), ROLL_TOP / 2 - 0.005],
                    size=[conv_len / 2 + 0.02, 0.012, ROLL_TOP / 2 - 0.005], material="sl_dark", **vis)
  mesh_roll = False
  for i in range(N_ROLL):
    rb = root.add_body(name=f"sl_r{i}", pos=[CONV_X0 + (i + 0.5) * PITCH, 0, ROLL_TOP - ROLL_R])
    rb.add_joint(name=f"sl_rj{i}", type=HINGE, axis=[0, 1, 0], damping=0.02, armature=0.002)
    sh = 0.30 if i % 3 else 0.42
    mesh_roll = P(rb, "sl_roller", f"sl_rv{i}")
    rb.add_geom(name=f"sl_rg{i}", type=CYL, quat=[0.7071068, 0.7071068, 0, 0], size=[ROLL_R, TW / 2 + 0.004],
                rgba=[sh, sh + 0.02, sh + 0.04, 1], friction=[1.4, 0.02, 0.02], solref=[0.015, 1.0], condim=3, mass=0.10,
                contype=2, conaffinity=1, group=3 if mesh_roll else 0)
    a = spec.add_actuator(name=f"sl_ra{i}", target=f"sl_rj{i}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_velocity(kv=2.0)
  for g, k in GATE_K.items():
    gb = root.add_body(name=f"sl_gate_{g}", pos=[CONV_X0 + k * PITCH, 0, 0.0])
    gb.add_joint(name=f"sl_gate_{g}", type=SLIDE, axis=[0, 0, 1], range=[0.0, 0.035], damping=40.0)
    _inertial(gb, 0.3, (0.02, 0.2, 0.04)); gb.gravcomp = 1.0
    gb.add_geom(name=f"sl_gate_{g}_g", type=BOX, pos=[0, 0, ROLL_TOP - 0.03], size=[0.006, 0.10, 0.024], material="sl_yellow",
                friction=[0.3, 0.005, 0.001], contype=1, conaffinity=1)
    _pos(spec, f"sl_gate_{g}", f"sl_gate_{g}", 4000.0, 0.0, 0.035)
  root.add_geom(name="sl_endstop", type=BOX, pos=[END_STOP_X, 0, ROLL_TOP + 0.016], size=[0.006, 0.12, 0.018], material="sl_yellow",
                friction=[0.3, 0.005, 0.001], contype=1, conaffinity=1)

  # ---- stack pad, seed plate ------------------------------------------
  root.add_geom(name="sl_stackpad", type=BOX, pos=[STACK_X - FLANGE / 2, 0, STACK_Z / 2], size=[(TL + FLANGE) / 2 + 0.01, TW / 2 + 0.01, STACK_Z / 2],
                material="sl_dark", friction=[1.0, 0.01, 0.001], contype=1, conaffinity=1)
  for sg in (-1, 1):   # corner posts that keep the stack square (clear of the hook fingers)
    for ex in (-1, 1):
      root.add_geom(name=f"sl_stackpost{sg}{ex}", type=BOX,
                    pos=[STACK_X + (ex * (TL / 2 + 0.008) if ex > 0 else -(TL / 2 + FLANGE + 0.008)), sg * (TW / 2 - 0.03), 0.13],
                    size=[0.004, 0.02, 0.13], material="sl_steel", friction=[0.1, 0.002, 0.001], contype=1, conaffinity=1)
  px = zone_center("seed")
  root.add_geom(name="sl_seedplate", type=BOX, pos=[px, PLATE_Y, PLATE_Z / 2], size=[0.24, 0.125, PLATE_Z / 2], material="sl_plate",
                friction=[1.0, 0.02, 0.01], condim=6, contype=1, conaffinity=1)

  # ---- filler and coverer: low hoods the tray rolls through, each with a levelling brush at its exit ----
  for nm, hx_ in (("fill", FILL_X), ("cover", COVER_X)):
    if not P(root, f"sl_{nm}_hood", f"cp_sl_{nm}_hood"):
      root.add_geom(name=f"sl_{nm}_hood", type=BOX, pos=[hx_, 0, 0.19], size=[HOOD_LEN / 2, TW / 2 + 0.05, 0.07], material="sl_white", **vis)
      for sg in (-1, 1):
        root.add_geom(name=f"sl_{nm}_leg{sg}", type=BOX, pos=[hx_, sg * (TW / 2 + 0.06), 0.06], size=[HOOD_LEN / 2, 0.01, 0.06], material="sl_steel", **vis)
    bb = root.add_body(name=f"sl_brush_{nm}", pos=[hx_ + HOOD_LEN / 2 + 0.035, 0, ROLL_TOP + TH + 0.03])
    bb.add_joint(name=f"sl_brush_{nm}", type=HINGE, axis=[0, 1, 0], damping=0.01, armature=0.001)
    _inertial(bb, 0.2, (0.05, 0.28, 0.05))
    if not P(bb, "sl_brush", f"sl_brush_{nm}_v"):
      bb.add_geom(name=f"sl_brush_{nm}_g", type=CYL, quat=[0.7071068, 0.7071068, 0, 0], size=[0.024, TW / 2 - 0.006], material="sl_yellow", **vis)
      bb.add_geom(name=f"sl_brush_{nm}_m", type=BOX, pos=[0, 0, 0.012], size=[0.004, TW / 2 - 0.008, 0.013], material="sl_dark", **vis)
    a = spec.add_actuator(name=f"sl_brush_{nm}", target=f"sl_brush_{nm}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_velocity(kv=0.5)

  # ---- granule doser after the coverer: vermiculite beads sit in pockets on a sliding floor; as the floor
  #      retracts, each pocket loses its floor and its beads fall onto the tray rolling underneath -------------
  bead = dict(contype=8, conaffinity=8)
  half_w = TW / 2 - 0.006
  lane_w = 2 * half_w / LANES
  n_slots = SLOTS_PER_TRAY * N_TRAYS
  depth = n_slots * SLOT_PITCH + 0.02
  if not P(root, "sl_doser", "cp_sl_doser"):
    for sg in (-1, 1):
      root.add_geom(name=f"sl_doser_side{sg}", type=BOX, pos=[DROP_X + depth / 2, sg * (half_w + 0.004), SHELF_Z + 0.004], size=[depth / 2 + 0.01, 0.003, 0.012], material="sl_steel", **vis)
      root.add_geom(name=f"sl_doser_post{sg}", type=BOX, pos=[DROP_X + depth / 2, sg * (TW / 2 + 0.06), SHELF_Z / 2], size=[0.012, 0.012, SHELF_Z / 2], material="sl_steel", **vis)
      root.add_geom(name=f"sl_doser_arm{sg}", type=BOX, pos=[DROP_X + depth / 2, sg * (TW / 2 + 0.03), SHELF_Z + 0.004], size=[0.012, 0.03, 0.006], material="sl_steel", **vis)
  for sg in (-1, 1):
    root.add_geom(name=f"sl_doser_wall{sg}", type=BOX, pos=[DROP_X + depth / 2, sg * (half_w + 0.004), SHELF_Z + 0.0085], size=[depth / 2 + 0.01, 0.003, 0.008], group=3, rgba=[0, 0, 0, 0], **bead)
  for ln in range(1, LANES):
    root.add_geom(name=f"sl_doser_lane{ln}", type=BOX, pos=[DROP_X + depth / 2, -half_w + ln * lane_w, SHELF_Z + 0.0035], size=[depth / 2, 0.0008, 0.003],
                  material="sl_steel", friction=[0.3, 0.005, 0.0005], **bead)
  for ln in range(LANES):
    off = 0.6 * ln * SLOT_PITCH / LANES              # staggered pockets: the lanes release one after another, a steady sprinkle
    for sl in range(n_slots + 1):
      root.add_geom(name=f"sl_doser_rib{ln}_{sl}", type=BOX, pos=[DROP_X + off + sl * SLOT_PITCH, -half_w + (ln + 0.5) * lane_w, SHELF_Z + 0.0035],
                    size=[0.0008, lane_w / 2, 0.003], material="sl_steel", friction=[0.3, 0.005, 0.0005], **bead)
  fl = root.add_body(name="sl_doser_floor", pos=[DROP_X - 0.004, 0, SHELF_Z])
  fl.add_joint(name="sl_doser", type=SLIDE, axis=[1, 0, 0], range=[0.0, depth + 0.01], damping=40.0)
  _inertial(fl, 0.3, (0.2, 0.28, 0.02)); fl.gravcomp = 1.0
  fl.add_geom(name="sl_doser_floor_g", type=BOX, pos=[depth / 2 + 0.01, 0, -0.002], size=[depth / 2 + 0.01, half_w + 0.0005, 0.002], material="sl_plate",
              friction=[0.6, 0.02, 0.002], condim=6, **bead)
  _pos(spec, "sl_doser", "sl_doser", 2000.0, 0.0, depth + 0.01)

  # ---- gantry: bridge (x), head (y, z), hook fingers, dibble pins, vacuum needles ------------
  rail_y, rail_z = 0.58, 0.86
  if not P(root, "sl_gantry_frame", "cp_sl_gantry_frame"):
    for sg in (-1, 1):
      root.add_geom(name=f"sl_rail{sg}", type=BOX, pos=[0, sg * rail_y, rail_z], size=[2.08, 0.03, 0.03], material="sl_steel", **vis)
      for ex in (-1, 0, 1):
        root.add_geom(name=f"sl_post{sg}{ex}", type=BOX, pos=[ex * 2.05, sg * rail_y, rail_z / 2 - 0.2], size=[0.03, 0.03, rail_z / 2 + 0.2], material="sl_steel", **vis)
  br = root.add_body(name="sl_bridge", pos=[0, 0, rail_z + 0.05])
  br.add_joint(name="sl_gx", type=SLIDE, axis=[1, 0, 0], range=[-1.95, 2.60], damping=80.0)
  _inertial(br, 6.0, (0.1, 1.2, 0.1)); br.gravcomp = 1.0
  if not P(br, "sl_bridge", "sl_bridge_v"):
    br.add_geom(name="sl_beam", type=BOX, size=[0.05, rail_y + 0.05, 0.04], material="sl_yellow", **vis)
  _pos(spec, "sl_gx", "sl_gx", 3000.0, -1.95, 2.60)
  car = br.add_body(name="sl_carriage", pos=[0, 0, 0])
  car.add_joint(name="sl_gy", type=SLIDE, axis=[0, 1, 0], range=[-0.45, 0.45], damping=40.0)
  _inertial(car, 2.0, (0.2, 0.2, 0.2)); car.gravcomp = 1.0
  if not P(car, "sl_carriage", "sl_carriage_v"):
    car.add_geom(name="sl_car_g", type=BOX, pos=[0, 0, -0.02], size=[0.09, 0.09, 0.07], material="sl_dark", **vis)
  _pos(spec, "sl_gy", "sl_gy", 1500.0, -0.45, 0.45)
  hd = car.add_body(name="sl_head", pos=[0, 0, HEAD_Z0 - (rail_z + 0.05)])
  hd.add_joint(name="sl_gz", type=SLIDE, axis=[0, 0, 1], range=[-0.30, 0.0], damping=60.0)
  _inertial(hd, 2.0, (0.3, 0.3, 0.3)); hd.gravcomp = 1.0
  _pos(spec, "sl_gz", "sl_gz", 3000.0, -0.30, 0.0)
  if not P(hd, "sl_head", "sl_head_v"):
    hd.add_geom(name="sl_ram", type=BOX, pos=[0, 0, 0.08], size=[0.035, 0.035, 0.22], material="sl_steel", **vis)
    hd.add_geom(name="sl_toolplate", type=BOX, pos=[0, 0, -0.15], size=[0.24, 0.20, 0.012], material="sl_white", **vis)
  # hook fingers (close under the tray rim lips)
  for sg, nm in ((1, "l"), (-1, "r")):
    fb = hd.add_body(name=f"sl_hook_{nm}", pos=[0, sg * (TW / 2 + 0.035 + 0.004), 0])
    fb.add_joint(name=f"sl_hook_{nm}", type=SLIDE, axis=[0, -sg, 0], range=[0.0, 0.020], damping=20.0)
    _inertial(fb, 0.2, (0.2, 0.02, 0.1)); fb.gravcomp = 1.0
    fb.add_geom(name=f"sl_hook_{nm}_arm", type=BOX, pos=[0, 0, -0.20], size=[0.02, 0.004, 0.05], material="sl_steel", **vis)
    fb.add_geom(name=f"sl_hook_{nm}_plate", type=BOX, pos=[0, 0, HOOK_LEDGE + 0.035], size=[0.11, 0.004, 0.045], material="sl_steel",
                friction=[0.6, 0.005, 0.001], contype=1, conaffinity=1)
    fb.add_geom(name=f"sl_hook_{nm}_ledge", type=BOX, pos=[0, -sg * 0.010, HOOK_LEDGE - 0.003], size=[0.11, 0.006, 0.003], material="sl_rubber",
                friction=[1.5, 0.01, 0.001], contype=1, conaffinity=1)
    _pos(spec, f"sl_hook_{nm}", f"sl_hook_{nm}", 1500.0, 0.0, 0.020, force=25.0)
  # dibble pin plate
  pb = hd.add_body(name="sl_pins", pos=[0, 0, 0])
  pb.add_joint(name="sl_pins", type=SLIDE, axis=[0, 0, 1], range=[-PIN_STROKE, 0.0], damping=30.0)
  _inertial(pb, 0.4, (0.4, 0.2, 0.05)); pb.gravcomp = 1.0
  pb.add_geom(name="sl_pinplate", type=BOX, pos=[0, 0, PIN_TIP + 0.05], size=[0.23, 0.11, 0.005], material="sl_dark", **vis)
  for i in range(NX):
    for j in range(NY):
      cx, cy = cell_xy(i, j)
      pb.add_geom(name=f"sl_pin{i}{j}", type=CYL, pos=[cx, cy, PIN_TIP + 0.025], size=[0.011, 0.025], material="sl_steel",
                  contype=4, conaffinity=4, friction=[0.2, 0.005, 0.001])
  _pos(spec, "sl_pins", "sl_pins", 4000.0, -PIN_STROKE, 0.0, force=60.0)
  # vacuum needle bar
  nb = hd.add_body(name="sl_needles", pos=[NEEDLE_DX, 0, 0])
  nb.add_joint(name="sl_needles", type=SLIDE, axis=[0, 0, 1], range=[-NEEDLE_STROKE, 0.0], damping=30.0)
  _inertial(nb, 0.3, (0.05, 0.25, 0.1)); nb.gravcomp = 1.0
  nb.add_geom(name="sl_needlebar", type=BOX, pos=[0, 0, NEEDLE_TIP + 0.07], size=[0.012, 0.11, 0.012], material="sl_green", **vis)
  for j in range(NY):
    y = (j - (NY - 1) / 2) * PY
    nb.add_geom(name=f"sl_needle{j}_tube", type=CYL, pos=[0, y, NEEDLE_TIP + 0.035], size=[0.0025, 0.03], material="sl_steel", **vis)
    nb.add_geom(name=f"sl_needle{j}", type=CYL, pos=[0, y, NEEDLE_TIP + 0.004], size=[0.0045, 0.004], material="sl_rubber",
                friction=[1.5, 0.05, 0.02], condim=6, margin=0.0015, gap=0.0015, contype=1, conaffinity=1)
  _pos(spec, "sl_needles", "sl_needles", 3000.0, -NEEDLE_STROKE, 0.0)
  ad = spec.add_actuator(name="sl_vacuum", target="sl_needles", trntype=mujoco.mjtTrn.mjTRN_BODY)
  ad.set_to_adhesion(gain=0.08)   # gentle: a stronger pull tunnels the 0.4 g seeds through the tip
  ad.ctrllimited = True
  ad.ctrlrange = [0.0, 1.0]

  # ---- trays (stacked), each with growing-mix, dimple and cover inserts ----------------------
  c, s = math.cos(yaw), math.sin(yaw)

  def wpos(x, y, z):
    return [pos[0] + c * x - s * y, pos[1] + s * x + c * y, pos[2] + z]

  q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
  th = 0.004
  for k in range(N_TRAYS):
    tb = world.add_body(name=f"sl_tray{k}", pos=wpos(STACK_X, 0, STACK_Z + k * TH + 0.001 * (k + 1)), quat=q)
    tb.add_freejoint(name=f"sl_tray{k}_free")
    shell = dict(material="sl_tray", contype=1, conaffinity=3, friction=[1.1, 0.01, 0.002], condim=4)
    mesh_t = P(tb, "sl_tray", f"sl_tray{k}_v")
    grp = 3 if mesh_t else 0
    tb.add_geom(name=f"sl_tray{k}_bot", type=BOX, pos=[0, 0, th / 2], size=[TL / 2, TW / 2, th / 2], mass=0.12, solref=[0.015, 1.0], group=grp, **shell)
    for nm, p, sz in (("n", [0, TW / 2 - th / 2, TH / 2], [TL / 2, th / 2, TH / 2]), ("s", [0, -TW / 2 + th / 2, TH / 2], [TL / 2, th / 2, TH / 2]),
                      ("e", [TL / 2 - th / 2, 0, TH / 2], [th / 2, TW / 2, TH / 2]), ("w", [-TL / 2 + th / 2, 0, TH / 2], [th / 2, TW / 2, TH / 2])):
      tb.add_geom(name=f"sl_tray{k}_{nm}", type=BOX, pos=p, size=sz, mass=0.03, group=grp, **shell)
    for sg in (-1, 1):   # rim lips the hooks lift by
      tb.add_geom(name=f"sl_tray{k}_lip{sg}", type=BOX, pos=[0, sg * (TW / 2 + 0.0075), TH - 0.002], size=[TL / 2, 0.0075, 0.002], mass=0.01, group=grp, **shell)
    tb.add_geom(name=f"sl_tray{k}_flange", type=BOX, pos=[-TL / 2 - FLANGE / 2, 0, TH - 0.002], size=[FLANGE / 2, TW / 2, 0.002], mass=0.01, group=grp, **shell)
    if not mesh_t:
      for i in range(1, NX):
        tb.add_geom(name=f"sl_tray{k}_dx{i}", type=BOX, pos=[(i - NX / 2) * PX, 0, TH / 2], size=[0.0015, TW / 2 - th, TH / 2 - 0.001], material="sl_tray", **vis)
      for j in range(1, NY):
        tb.add_geom(name=f"sl_tray{k}_dy{j}", type=BOX, pos=[0, (j - NY / 2) * PY, TH / 2], size=[TL / 2 - th, 0.0015, TH / 2 - 0.001], material="sl_tray", **vis)
    if not mesh_t:   # plastic end ledges between the last cell row and the end walls
      for sg in (-1, 1):
        e0, e1 = NX * PX / 2, TL / 2 - th
        tb.add_geom(name=f"sl_tray{k}_ledge{sg}", type=BOX, pos=[sg * (e0 + e1) / 2, 0, (CAP_TOP + 0.002) / 2], size=[(e1 - e0) / 2, TW / 2 - th, (CAP_TOP + 0.002) / 2], material="sl_tray", **vis)
    hole, zt, iy = 0.034, CAP_TOP - SOIL_RISE, TW / 2 - th - 0.001
    for i in range(NX):
      cx = cell_xy(i, 0)[0]
      # growing mix of this cell row: rises while the row is inside the filler hood
      sb = tb.add_body(name=f"sl_tray{k}_soil{i}", pos=[cx, 0, 0])
      sb.add_joint(name=f"sl_tray{k}_soil{i}", type=SLIDE, axis=[0, 0, 1], range=[0.0, SOIL_RISE], damping=2.0)
      _inertial(sb, 0.02, (0.1, 0.2, 0.02)); sb.gravcomp = 1.0
      if not P(sb, "sl_soil_row", f"sl_tray{k}_soil{i}_v"):
        w = (PX - hole) / 2
        for sg in (-1, 1):   # strips before / after the dimple openings, then the bits between them
          sb.add_geom(name=f"sl_tray{k}_soil{i}_x{sg}", type=BOX, pos=[sg * (PX / 2 - w / 2), 0, zt - 0.006], size=[w / 2 - 0.0002, iy, 0.006], material="sl_soil", **vis)
        for j in range(NY + 1):
          y = (j - NY / 2) * PY
          lo, hi = max(y - (PY - hole) / 2, -iy), min(y + (PY - hole) / 2, iy)
          sb.add_geom(name=f"sl_tray{k}_soil{i}_y{j}", type=BOX, pos=[0, (lo + hi) / 2, zt - 0.006], size=[hole / 2, (hi - lo) / 2, 0.006], material="sl_soil", **vis)
        sb.add_geom(name=f"sl_tray{k}_soil{i}_sub", type=BOX, pos=[0, 0, zt - DIMPLE - 0.012], size=[PX / 2 - 0.0002, iy, 0.006], material="sl_dimple", **vis)
      _pos(spec, f"sl_tray{k}_soil{i}", f"sl_tray{k}_soil{i}", 40.0, 0.0, SOIL_RISE)
      # dimple caps: flush with the mix until the dibble pins push them down; they are the floor seeds land on
      cb = sb.add_body(name=f"sl_tray{k}_caps{i}", pos=[0, 0, CAP_TOP - SOIL_RISE])
      cb.add_joint(name=f"sl_tray{k}_caps{i}", type=SLIDE, axis=[0, 0, 1], range=[-DIMPLE, 0.0], damping=1.0, frictionloss=0.4)
      _inertial(cb, 0.01, (0.1, 0.2, 0.02)); cb.gravcomp = 1.0
      cb.add_geom(name=f"sl_tray{k}_caps{i}_c", type=BOX, pos=[0, 0, -0.002], size=[PX / 2 - 0.0005, TW / 2 - th - 0.002, 0.002], rgba=[0, 0, 0, 0],
                  friction=[1.2, 0.05, 0.03], condim=6, contype=4, conaffinity=4, group=3, mass=0.0)
      if not P(cb, "sl_caps_row", f"sl_tray{k}_caps{i}_v"):
        for j in range(NY):
          cb.add_geom(name=f"sl_tray{k}_cap{i}{j}", type=BOX, pos=[0, cell_xy(0, j)[1], -0.003], size=[0.0168, 0.0168, 0.003], material="sl_soil", **vis)
      # vermiculite cover of this row: rises over the seeds while the row is inside the coverer hood. Its
      # collision slab only meets the cover granules (bit 8), so it passes the seeds without lifting them.
      vb = sb.add_body(name=f"sl_tray{k}_cover{i}", pos=[0, 0, CAP_TOP - SOIL_RISE - DIMPLE - 0.020])
      vb.add_joint(name=f"sl_tray{k}_cover{i}", type=SLIDE, axis=[0, 0, 1], range=[0.0, DIMPLE + 0.0215], damping=2.0)
      _inertial(vb, 0.01, (0.1, 0.2, 0.02)); vb.gravcomp = 1.0
      vb.add_geom(name=f"sl_tray{k}_cover{i}_c", type=BOX, pos=[0, 0, -0.008], size=[PX / 2, TW / 2 - th - 0.001, 0.008], rgba=[0, 0, 0, 0],
                  friction=[1.0, 0.05, 0.02], condim=6, contype=8, conaffinity=8, group=3, mass=0.0)
      if not P(vb, "sl_cover_row", f"sl_tray{k}_cover{i}_v"):
        vb.add_geom(name=f"sl_tray{k}_cover{i}_g", type=BOX, pos=[0, 0, -0.001], size=[PX / 2 - 0.0002, TW / 2 - th - 0.0015, 0.001], material="sl_verm", **vis)
      _pos(spec, f"sl_tray{k}_cover{i}", f"sl_tray{k}_cover{i}", 40.0, 0.0, DIMPLE + 0.0215)

  # ---- cover granules in the doser pockets (2 per pocket) -------------------------------------------
  rng = np.random.default_rng(11)
  nb = 0
  for ln in range(LANES):
    off = 0.6 * ln * SLOT_PITCH / LANES
    for sl in range(n_slots):
      for sg in (-1, 1):
        bx = DROP_X + off + (sl + 0.5) * SLOT_PITCH + rng.uniform(-0.002, 0.002)
        by = -half_w + (ln + 0.5) * lane_w + sg * lane_w * 0.25 + rng.uniform(-0.004, 0.004)
        b = world.add_body(name=f"sl_bead{nb}", pos=wpos(bx, by, SHELF_Z + BEAD_R + 0.0003))
        b.add_freejoint(name=f"sl_bead{nb}_free")
        b.add_geom(name=f"sl_bead{nb}_g", type=SPH, size=[BEAD_R], material="sl_bead", mass=0.0002, friction=[1.0, 0.05, 0.02], condim=6,
                   contype=8, conaffinity=9, solref=[0.02, 1.0], margin=0.003)
        nb += 1

  # ---- seeds on the seed plate (one row per tray row) ----
  seeds: list[dict[str, Any]] = []
  li = line_info()
  n_rows, row_dx, x0 = NX * N_TRAYS, li["row_dx"], li["seed_x0"]
  sid = 0
  for r in range(n_rows):
    for j in range(NY):
      y = PLATE_Y + (j - (NY - 1) / 2) * PY
      b = world.add_body(name=f"sl_seed{sid}", pos=wpos(x0 + r * row_dx, y, PLATE_Z + SEED_R + 0.0005))
      b.add_freejoint(name=f"sl_seed{sid}_free")
      b.add_geom(name=f"sl_seed{sid}_g", type=SPH, size=[SEED_R], material="sl_seed", mass=0.0004, friction=[1.2, 0.05, 0.03], condim=6,
                 contype=5, conaffinity=5, solref=[0.01, 1.0])
      seeds.append({"row": r, "j": j})
      sid += 1
  return {**li, "n_seeds": sid, "n_beads": nb}


# ================================================================================================
# Controller
# ================================================================================================
class SeedLineController:
  """Runs the seeding workflow as a script of timed, actuator-only moves (generator based)."""

  def __init__(self, model: mujoco.MjModel, info: dict[str, Any] | None = None) -> None:
    self.m = model
    self.ok = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "sl_gx") >= 0
    if not self.ok:
      return
    self.a = {model.actuator(i).name: i for i in range(model.nu) if model.actuator(i).name.startswith("sl_")}
    self.rollers = np.array([i for n, i in self.a.items() if n.startswith("sl_ra")], dtype=int)
    self.info = info or line_info()
    self.cmd: dict[str, float] = {"sl_gx": STACK_X, "sl_gy": 0.0, "sl_gz": 0.0}
    self.roll = 0.0
    self.dt = model.opt.timestep
    self.log: list[tuple[float, str]] = []
    self.stage = "start"
    self._restart = False
    self._return_tray = False
    self.batch = 0                 # batches finished so far
    self._gen = self._script()
    self._data = None

  # ---- low level helpers -------------------------------------------------------------------
  def _say(self, text: str) -> None:
    self.stage = text
    self.log.append((float(self._data.time) if self._data is not None else 0.0, text))

  def _wait(self, sec: float):
    for _ in range(max(1, int(sec / self.dt))):
      yield

  def _move(self, sec: float, **targets: float):
    """Min-jerk interpolation of actuator targets over `sec` seconds."""
    start = {k: self.cmd.get(k, 0.0) for k in targets}
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      u = i / n
      sm = u * u * u * (10 - 15 * u + 6 * u * u)
      for k, v in targets.items():
        self.cmd[k] = start[k] + (v - start[k]) * sm
      yield

  def _set(self, **targets: float) -> None:
    self.cmd.update(targets)

  # head z so that a tool point (offset below the head origin) reaches line-frame height z
  @staticmethod
  def _gz(z: float, tool: float) -> float:
    return z - tool - HEAD_Z0

  # ---- the workflow ---------------------------------------------------------------------------
  def _script(self):
    while True:
      yield from self._wait(0.6)
      for k in reversed(range(N_TRAYS)):          # top tray first
        level = k
        yield from self._tray_cycle(k, level, N_TRAYS - 1 - k)
      self._say("done")
      while not self._restart:                    # the living farm (lifecycle.py) restocks the line for the next batch
        if self._return_tray:                     # the cart is back with the cut tray: set it down in the tray magazine
          self._return_tray = False
          self._say("return_tray")
          yield from self._grab(CART_X, CART_Z + TH - 0.004)
          yield from self._move(1.0, sl_gz=0.0)
          yield from self._move(4.5, sl_gx=STACK_X)
          yield from self._wait(0.3)
          yield from self._move(1.3, sl_gz=self._gz(STACK_Z + TH - 0.004 - 0.003, HOOK_LEDGE))
          yield from self._move(0.5, sl_hook_l=0.0, sl_hook_r=0.0)
          yield from self._wait(0.3)
          yield from self._move(0.9, sl_gz=0.0)
          self._say("returned")
        yield
      self._restart = False
      self.batch += 1

  def return_tray(self) -> None:
    """The cart is back at the end of the line with a used tray on it: lift it off into the tray magazine."""
    self._return_tray = True

  GANTRY = ("sl_gx", "sl_gy", "sl_gz", "sl_hook_l", "sl_hook_r", "sl_pins", "sl_needles")

  def restock(self, data: mujoco.MjData) -> None:
    """New batch: clean trays on the stack, fresh seeds on the plate, cover granules back in the doser. Everything
    of the line except the gantry returns to its start pose (the seeded trays have left for the nursery; this is
    the supply side of the line being refilled). Only call it once the line reports `done`."""
    if not self.ok:
      return
    m = self.m
    for j in range(m.njnt):
      n = m.joint(j).name
      if not n.startswith("sl_") or n in self.GANTRY:
        continue
      qa, da = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
      nq, nv = (7, 6) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else (1, 1)
      data.qpos[qa:qa + nq] = m.qpos0[qa:qa + nq]
      data.qvel[da:da + nv] = 0.0
    for n in list(self.cmd):
      if n not in self.GANTRY:
        self.cmd[n] = 0.0
    self.roll = 0.0
    self.stage = "restock"
    self._restart = True

  def _grab(self, x: float, lip_z: float):
    """Hover over a tray at x, come down with the hooks open, close under the rim lips."""
    travel = abs(x - self.cmd.get("sl_gx", x))
    yield from self._move(max(1.6, travel / 0.7), sl_gx=x, sl_gy=0.0, sl_gz=0.0)   # long runs take longer, so the head arrives settled
    yield from self._wait(0.3)
    yield from self._move(1.2, sl_gz=self._gz(lip_z - 0.004, HOOK_LEDGE))
    yield from self._move(0.5, sl_hook_l=0.019, sl_hook_r=0.019)
    yield from self._wait(0.15)

  def _tray_cycle(self, k: int, level: int, order: int):
    top = ROLL_TOP + TH                       # rim height of a tray on the rollers
    lip_on_rollers = ROLL_TOP + TH - 0.004    # underside of the rim lips
    # 1. de-stack: lift the top empty tray and set it on the rollers
    self._say("destack")
    yield from self._grab(STACK_X, STACK_Z + level * (TH + 0.001) + TH - 0.004)
    yield from self._move(1.0, sl_gz=0.0)
    yield from self._move(1.6, sl_gx=PLACE_X)
    yield from self._move(1.1, sl_gz=self._gz(lip_on_rollers + 0.001, HOOK_LEDGE))
    yield from self._move(0.4, sl_hook_l=0.0, sl_hook_r=0.0)
    yield from self._move(0.8, sl_gz=0.0)
    # 2. roll through the filler: each cell row fills as it passes under the hood, the brush levels it
    self._say("fill")
    self._set(sl_gate_seed=0.035)
    yield from self._pass(f"sl_tray{k}_soil{{}}", SOIL_RISE, PLACE_X + TL / 2, FILL_X, FILL_X + TL - 0.07 + 0.08, "sl_brush_fill")
    # 3. on to the seeding zone; the gantry dibbles, then sows row by row
    self._say("to_seed")
    yield from self._roll_to(gate_x("seed") - 0.008 - self._lead)
    sx = zone_center("seed")
    self._say("dibble")
    yield from self._move(1.5, sl_gx=sx, sl_gy=0.0, sl_gz=0.0)
    cap_z = ROLL_TOP + CAP_TOP
    yield from self._move(0.8, sl_pins=-PIN_STROKE)
    yield from self._move(0.9, sl_gz=self._gz(cap_z - DIMPLE + 0.0005, PIN_TIP - PIN_STROKE))
    yield from self._wait(0.25)
    yield from self._move(0.7, sl_gz=0.0)
    yield from self._move(0.5, sl_pins=0.0)
    self._say("sow")
    yield from self._move(0.6, sl_needles=-NEEDLE_STROKE)
    tip = NEEDLE_TIP - NEEDLE_STROKE
    pick_z = self._gz(PLATE_Z + 2 * SEED_R + 0.0003, tip)
    drop_z = self._gz(cap_z - DIMPLE + 2 * SEED_R + 0.004, tip)
    hover = self._gz(top + 0.05, tip)
    x0, dx = self.info["seed_x0"], self.info["row_dx"]
    for i in range(NX):
      row = order * NX + i
      yield from self._move(0.9, sl_gx=x0 + row * dx - NEEDLE_DX, sl_gy=PLATE_Y, sl_gz=hover)
      yield from self._move(0.45, sl_gz=pick_z)
      self._set(sl_vacuum=1.0)
      yield from self._wait(0.25)
      yield from self._move(0.45, sl_gz=hover)
      cx, _ = cell_xy(i, 0)
      yield from self._move(1.0, sl_gx=sx + cx - NEEDLE_DX, sl_gy=0.0)
      yield from self._move(0.45, sl_gz=drop_z)
      self._set(sl_vacuum=0.0)
      yield from self._wait(0.3)
      yield from self._move(0.4, sl_gz=hover)
    yield from self._move(0.8, sl_gz=0.0, sl_needles=0.0, sl_gy=0.0)
    # 5. roll through the coverer (vermiculite layer row by row), then under the granule doser
    self._say("cover")
    self._set(sl_gate_seed=0.0)
    yield from self._wait(0.25)
    yield from self._pass(f"sl_tray{k}_cover{{}}", DIMPLE + 0.0215, sx + TL / 2, COVER_X, DROP_X + N_TRAYS * DOSE + TL - 0.03, "sl_brush_cover", dose=order)
    # 6. pickup zone: onto the germination cart
    self._say("to_pickup")
    yield from self._roll_to(END_STOP_X - 0.008 - self._lead)
    ux = zone_center("pickup")
    self._say("to_cart")
    yield from self._grab(ux, lip_on_rollers)
    yield from self._move(1.0, sl_gz=0.0)
    yield from self._move(2.4, sl_gx=CART_X)
    yield from self._wait(0.3)
    yield from self._move(1.2, sl_gz=self._gz(CART_Z + order * (TH + 0.001) + TH - 0.004 - 0.003, HOOK_LEDGE))   # ledges drop clear of the lips
    yield from self._move(0.5, sl_hook_l=0.0, sl_hook_r=0.0)
    yield from self._wait(0.3)                                 # both hooks fully open before the head lifts
    yield from self._move(0.9, sl_gz=0.0)

  def _pass(self, rows: str, target: float, lead0: float, hood_x: float, lead_end: float, brush: str, dose: int | None = None):
    """Roll a tray (leading edge at lead0) steadily through a hood; raise each cell row's insert while that row
    is under the hood. With `dose`, the granule doser floor retracts while the tray passes beneath it.
    The tray position is dead-reckoned from the roller speed (no privileged state)."""
    lead_in = hood_x - HOOD_LEN / 2 - 0.04
    self.roll = ROLL_SPEED / ROLL_R
    yield from self._wait(max(lead_in - lead0, 0.0) / ROLL_SPEED + 0.25)
    self.roll = PASS_SPEED / ROLL_R
    self._set(**{brush: 14.0})
    lead, raised = lead_in + 0.075, set()        # measured: the tray coasts this far ahead while the rollers slow down
    while lead < lead_end:
      for i in range(NX):
        if i not in raised and lead - TL / 2 + cell_xy(i, 0)[0] >= hood_x - 0.03:
          self._set(**{rows.format(i): target}); raised.add(i)
      if dose is not None:
        f = min(1.0, max(0.0, (lead - (DROP_X + dose * DOSE + 0.02)) / (TL - 0.06)))
        self._set(sl_doser=(dose + f) * DOSE + 0.010)
      yield
      lead += PASS_SPEED * self.dt
      self._dbg_lead = lead
    self._set(**{brush: 0.0})
    self._lead = lead

  def _roll_to(self, dist: float):
    """Run the rollers long enough to carry the tray `dist` metres to the next raised gate, then stop."""
    self.roll = ROLL_SPEED / ROLL_R
    yield from self._wait(dist / ROLL_SPEED + 0.5)
    self.roll = 0.25 * ROLL_SPEED / ROLL_R                  # creep: presses the tray square against the gate without bouncing
    yield from self._wait(1.6)
    self.roll = 0.0
    yield from self._wait(0.35)

  # ---- step ----------------------------------------------------------------------------------------
  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    self._data = data
    next(self._gen)
    ctrl = data.ctrl
    for n, v in self.cmd.items():
      i = self.a.get(n)
      if i is not None:
        ctrl[i] = v
    ctrl[self.rollers] = self.roll

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    j = self.m.joint("sl_gx")
    data.qpos[j.qposadr[0]] = STACK_X
