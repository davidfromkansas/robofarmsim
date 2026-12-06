"""Seeding line for the Seed zone: a real nursery workflow, driven only by actuators.

Flow along local +x (the line frame sits on the table top):

  tray stack -> [gantry lifts an empty tray onto the rollers] -> FILL (growing mix) ->
  SEED (gantry dibbles the cells, vacuum needles sow one seed per cell, camera checks and
  re-sows misses) -> FINISH (vermiculite cover + mist) -> PICKUP (label, then the gantry
  lifts the finished tray onto the germination cart).

What is physical: trays (free bodies) are lifted by hook fingers under their rim, ride motorized
rollers and are squared up against pop-up gates; seeds are free spheres held on the needle tips by
MuJoCo adhesion actuators and dropped into the cells; the dibble pins really push the dimples
down; labels are free cards carried by the same vacuum needle.
What is animated: growing mix and the vermiculite cover are rigid inserts on slide joints inside
each tray (MuJoCo has no granular media), and the mist is a set of translucent cones.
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
FLANGE = 0.035                   # label flange on the trailing end
NX, NY = 5, 3                    # cells along / across
PX, PY = 0.10, 0.085             # cell pitch
ROLL_R, ROLL_TOP = 0.02, 0.06
PITCH = 0.09
CONV_X0 = -1.55
N_ROLL = 34
GATE_K = {"fill": 13, "seed": 20, "finish": 27}
END_STOP_X = CONV_X0 + 34 * PITCH                      # fixed stop at the pickup zone
STACK_X, STACK_Z = -1.84, 0.02
PLACE_X = -1.25
CART_X, CART_Z = 1.86, 0.02
PLATE_Y, PLATE_Z = 0.34, 0.10
LABEL_Y, LABEL_Z = 0.33, 0.10
HEAD_Z0 = 0.62                   # head origin height with gz = 0
HOOK_LEDGE = -0.30               # ledge top below the head origin
PIN_TIP, PIN_STROKE = -0.24, 0.12
NEEDLE_TIP, NEEDLE_STROKE = -0.26, 0.12
NEEDLE_DX = 0.05                 # needle row offset from the head centre (between pin rows)
SEED_R = 0.004
SOIL_RISE = 0.036
DIMPLE = 0.010
CAP_TOP = 0.0465                 # dimple cap top above the tray bottom when not pressed
ROLL_SPEED = 0.22                # m/s tray speed


def gate_x(name: str) -> float:
  return CONV_X0 + GATE_K[name] * PITCH


def zone_center(name: str) -> float:
  lead = END_STOP_X if name == "pickup" else gate_x(name)
  return lead - 0.008 - TL / 2


def line_info() -> dict[str, Any]:
  """Where the seeds, spares and labels start (line frame). Shared by the builder and the controller."""
  n_rows = NX * N_TRAYS
  row_dx = 0.028
  x0 = zone_center("seed") - (n_rows - 1) * row_dx / 2 - 0.02
  return {"seed_x0": x0, "row_dx": row_dx, "spare_x": [x0 + (n_rows - 1) * row_dx + 0.026 + 0.026 * k for k in range(2)],
          "label_x": [zone_center("pickup") - 0.07 + 0.07 * k for k in range(N_TRAYS)], "miss": (2, 1)}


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
    "sl_white": [0.93, 0.94, 0.95, 1], "sl_tray": [0.13, 0.13, 0.14, 1], "sl_soil": [0.20, 0.13, 0.08, 1],
    "sl_dimple": [0.12, 0.075, 0.045, 1], "sl_verm": [0.62, 0.54, 0.38, 1], "sl_seed": [0.10, 0.62, 0.95, 1],
    "sl_label": [0.98, 0.98, 0.96, 1], "sl_green": [0.18, 0.70, 0.42, 1], "sl_mist": [0.75, 0.90, 1.0, 0.28],
    "sl_rubber": [0.08, 0.08, 0.09, 1], "sl_plate": [0.86, 0.88, 0.90, 1], "sl_soilfall": [0.24, 0.16, 0.10, 0.9],
}


def _materials(spec):
  have = {m.name for m in spec.materials}
  for n, c in _M.items():
    if n not in have:
      spec.add_material(name=n, rgba=c, specular=0.3, shininess=0.4,
                        emission=0.5 if n == "sl_mist" else 0.0)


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

  # ---- stack pad, cart shelf, seed plate, label pad ------------------------------------------
  root.add_geom(name="sl_stackpad", type=BOX, pos=[STACK_X - FLANGE / 2, 0, STACK_Z / 2], size=[(TL + FLANGE) / 2 + 0.01, TW / 2 + 0.01, STACK_Z / 2],
                material="sl_dark", friction=[1.0, 0.01, 0.001], contype=1, conaffinity=1)
  for sg in (-1, 1):   # corner posts that keep the stack square (clear of the hook fingers)
    for ex in (-1, 1):
      root.add_geom(name=f"sl_stackpost{sg}{ex}", type=BOX,
                    pos=[STACK_X + (ex * (TL / 2 + 0.008) if ex > 0 else -(TL / 2 + FLANGE + 0.008)), sg * (TW / 2 - 0.03), 0.13],
                    size=[0.004, 0.02, 0.13], material="sl_steel", friction=[0.1, 0.002, 0.001], contype=1, conaffinity=1)
  root.add_geom(name="sl_cartshelf", type=BOX, pos=[CART_X - FLANGE / 2, 0, CART_Z / 2], size=[(TL + FLANGE) / 2 + 0.015, TW / 2 + 0.02, CART_Z / 2],
                material="sl_green", friction=[1.0, 0.01, 0.001], contype=1, conaffinity=1)
  px = zone_center("seed")
  root.add_geom(name="sl_seedplate", type=BOX, pos=[px, PLATE_Y, PLATE_Z / 2], size=[0.24, 0.125, PLATE_Z / 2], material="sl_plate",
                friction=[1.0, 0.02, 0.01], condim=6, contype=1, conaffinity=1)
  root.add_geom(name="sl_labelpad", type=BOX, pos=[zone_center("pickup"), LABEL_Y, LABEL_Z / 2], size=[0.12, 0.05, LABEL_Z / 2], material="sl_plate",
                friction=[1.0, 0.02, 0.01], contype=1, conaffinity=1)

  # ---- fill hopper and finishing bar (low, cantilevered from the -y side so the gantry flies over) ----
  fx, nx_ = zone_center("fill"), zone_center("finish")
  if not P(root, "sl_fill", "cp_sl_fill"):
    root.add_geom(name="sl_fill_body", type=BOX, pos=[fx, -0.33, 0.20], size=[0.26, 0.11, 0.09], material="sl_white", **vis)
    root.add_geom(name="sl_fill_leg", type=BOX, pos=[fx, -0.33, 0.055], size=[0.05, 0.05, 0.055], material="sl_steel", **vis)
    root.add_geom(name="sl_fill_spout", type=BOX, pos=[fx, -0.11, 0.255], size=[0.25, 0.12, 0.012], material="sl_steel", **vis)
    root.add_geom(name="sl_fill_lip", type=BOX, pos=[fx, 0.0, 0.245], size=[0.25, 0.012, 0.02], material="sl_steel", **vis)
  fall = root.add_body(name="sl_soilfall", pos=[fx, 0.0, 0.245])
  fall.add_joint(name="sl_soilfall", type=SLIDE, axis=[0, 0, 1], range=[-0.12, 0.0], damping=5.0)
  _inertial(fall, 0.05, (0.3, 0.02, 0.1)); fall.gravcomp = 1.0
  fall.add_geom(name="sl_soilfall_g", type=BOX, pos=[0, 0, 0.055], size=[0.24, 0.005, 0.055], material="sl_soilfall", **vis)
  _pos(spec, "sl_soilfall", "sl_soilfall", 60.0, -0.12, 0.0)
  if not P(root, "sl_finish", "cp_sl_finish"):
    root.add_geom(name="sl_fin_body", type=BOX, pos=[nx_ - 0.14, -0.33, 0.20], size=[0.12, 0.10, 0.09], material="sl_white", **vis)
    root.add_geom(name="sl_fin_leg", type=BOX, pos=[nx_, -0.33, 0.055], size=[0.05, 0.05, 0.055], material="sl_steel", **vis)
    root.add_geom(name="sl_fin_spout", type=BOX, pos=[nx_ - 0.14, -0.11, 0.255], size=[0.11, 0.12, 0.012], material="sl_steel", **vis)
    root.add_geom(name="sl_mistbar", type=BOX, pos=[nx_ + 0.14, -0.10, 0.26], size=[0.015, 0.26, 0.015], material="sl_steel", **vis)
    root.add_geom(name="sl_mistpost", type=BOX, pos=[nx_ + 0.14, -0.33, 0.13], size=[0.02, 0.02, 0.13], material="sl_steel", **vis)
  mist = root.add_body(name="sl_mist", pos=[nx_ + 0.14, 0.0, 0.25])
  mist.add_joint(name="sl_mist", type=SLIDE, axis=[0, 0, 1], range=[0.0, 0.12], damping=5.0)
  _inertial(mist, 0.05, (0.1, 0.3, 0.1)); mist.gravcomp = 1.0
  for j in range(NY):   # cones hidden inside the bar until the valve "opens" (slides them down)
    mist.add_geom(name=f"sl_mistcone{j}", type=CYL, pos=[0, (j - 1) * PY, 0.06], size=[0.035, 0.05], material="sl_mist", **vis)
  _pos(spec, "sl_mist", "sl_mist", 60.0, -0.12, 0.0)
  spec.actuators[-1].ctrlrange = [-0.12, 0.0]
  mist.joints[0].range = [-0.12, 0.0]

  # ---- gantry: bridge (x), head (y, z), hook fingers, dibble pins, vacuum needles ------------
  rail_y, rail_z = 0.58, 0.86
  if not P(root, "sl_gantry_frame", "cp_sl_gantry_frame"):
    for sg in (-1, 1):
      root.add_geom(name=f"sl_rail{sg}", type=BOX, pos=[0, sg * rail_y, rail_z], size=[2.08, 0.03, 0.03], material="sl_steel", **vis)
      for ex in (-1, 0, 1):
        root.add_geom(name=f"sl_post{sg}{ex}", type=BOX, pos=[ex * 2.05, sg * rail_y, rail_z / 2 - 0.2], size=[0.03, 0.03, rail_z / 2 + 0.2], material="sl_steel", **vis)
  br = root.add_body(name="sl_bridge", pos=[0, 0, rail_z + 0.05])
  br.add_joint(name="sl_gx", type=SLIDE, axis=[1, 0, 0], range=[-1.95, 1.95], damping=80.0)
  _inertial(br, 6.0, (0.1, 1.2, 0.1)); br.gravcomp = 1.0
  if not P(br, "sl_bridge", "sl_bridge_v"):
    br.add_geom(name="sl_beam", type=BOX, size=[0.05, rail_y + 0.05, 0.04], material="sl_yellow", **vis)
  _pos(spec, "sl_gx", "sl_gx", 3000.0, -1.95, 1.95)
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
    hd.add_geom(name="sl_camera", type=BOX, pos=[-0.17, 0, -0.12], size=[0.02, 0.03, 0.02], material="sl_dark", **vis)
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
    # growing mix: rises inside the cells while the tray is under the filler
    sb = tb.add_body(name=f"sl_tray{k}_soil", pos=[0, 0, 0])
    sb.add_joint(name=f"sl_tray{k}_soil", type=SLIDE, axis=[0, 0, 1], range=[0.0, SOIL_RISE], damping=2.0)
    _inertial(sb, 0.02, (0.4, 0.2, 0.02)); sb.gravcomp = 1.0
    if not P(sb, "sl_soil", f"sl_tray{k}_soil_v"):
      # mix surface with a square opening per cell (strips between the dimples), over a darker sub-layer
      hole, zt = 0.034, CAP_TOP - SOIL_RISE
      for i in range(NX + 1):
        x = (i - NX / 2) * PX
        hw = (PX - hole) / 2
        lo, hi = max(x - hw, -TL / 2 + th), min(x + hw, TL / 2 - th)
        sb.add_geom(name=f"sl_tray{k}_soil_x{i}", type=BOX, pos=[(lo + hi) / 2, 0, zt - 0.006], size=[(hi - lo) / 2, TW / 2 - th - 0.001, 0.006], material="sl_soil", **vis)
      for j in range(NY + 1):
        y = (j - NY / 2) * PY
        hw = (PY - hole) / 2
        lo, hi = max(y - hw, -TW / 2 + th), min(y + hw, TW / 2 - th)
        for i in range(NX):   # only between the x strips, so no two coplanar faces overlap
          sb.add_geom(name=f"sl_tray{k}_soil_y{j}_{i}", type=BOX, pos=[cell_xy(i, 0)[0], (lo + hi) / 2, zt - 0.006], size=[hole / 2, (hi - lo) / 2, 0.006], material="sl_soil", **vis)
      sb.add_geom(name=f"sl_tray{k}_soil_sub", type=BOX, pos=[0, 0, zt - DIMPLE - 0.012], size=[TL / 2 - th - 0.001, TW / 2 - th - 0.001, 0.006], material="sl_dimple", **vis)
    _pos(spec, f"sl_tray{k}_soil", f"sl_tray{k}_soil", 40.0, 0.0, SOIL_RISE)
    # dimple caps: flush with the mix until the dibble pins push them down; they are the floor seeds land on
    cb = sb.add_body(name=f"sl_tray{k}_caps", pos=[0, 0, CAP_TOP - SOIL_RISE])
    cb.add_joint(name=f"sl_tray{k}_caps", type=SLIDE, axis=[0, 0, 1], range=[-DIMPLE, 0.0], damping=3.0, frictionloss=1.5)
    _inertial(cb, 0.02, (0.4, 0.2, 0.02)); cb.gravcomp = 1.0
    cb.add_geom(name=f"sl_tray{k}_caps_c", type=BOX, pos=[0, 0, -0.002], size=[TL / 2 - th - 0.002, TW / 2 - th - 0.002, 0.002], rgba=[0, 0, 0, 0],
                friction=[1.2, 0.05, 0.03], condim=6, contype=4, conaffinity=4, group=3, mass=0.0)
    if not P(cb, "sl_caps", f"sl_tray{k}_caps_v"):
      for i in range(NX):
        for j in range(NY):
          cx, cy = cell_xy(i, j)
          cb.add_geom(name=f"sl_tray{k}_cap{i}{j}", type=BOX, pos=[cx, cy, -0.003], size=[0.0168, 0.0168, 0.003], material="sl_soil", **vis)
    # vermiculite cover: rises over the seeds at the finishing station
    vb = sb.add_body(name=f"sl_tray{k}_cover", pos=[0, 0, CAP_TOP - SOIL_RISE - DIMPLE - 0.020])
    vb.add_joint(name=f"sl_tray{k}_cover", type=SLIDE, axis=[0, 0, 1], range=[0.0, DIMPLE + 0.0215], damping=2.0)
    _inertial(vb, 0.02, (0.4, 0.2, 0.02)); vb.gravcomp = 1.0
    if not P(vb, "sl_cover", f"sl_tray{k}_cover_v"):
      vb.add_geom(name=f"sl_tray{k}_cover_g", type=BOX, pos=[0, 0, -0.001], size=[TL / 2 - th - 0.0015, TW / 2 - th - 0.0015, 0.001], material="sl_verm", **vis)
    _pos(spec, f"sl_tray{k}_cover", f"sl_tray{k}_cover", 40.0, 0.0, DIMPLE + 0.0215)

  # ---- seeds on the seed plate (one row per tray row; one deliberate gap; spares for re-sowing) ----
  seeds: list[dict[str, Any]] = []
  li = line_info()
  n_rows, row_dx, x0, miss = NX * N_TRAYS, li["row_dx"], li["seed_x0"], li["miss"]   # row 2 of the first tray lacks its middle seed
  sid = 0
  for r in range(n_rows):
    for j in range(NY):
      if (r, j) == miss:
        continue
      y = PLATE_Y + (j - (NY - 1) / 2) * PY
      b = world.add_body(name=f"sl_seed{sid}", pos=wpos(x0 + r * row_dx, y, PLATE_Z + SEED_R + 0.0005))
      b.add_freejoint(name=f"sl_seed{sid}_free")
      b.add_geom(name=f"sl_seed{sid}_g", type=SPH, size=[SEED_R], material="sl_seed", mass=0.0004, friction=[1.2, 0.05, 0.03], condim=6,
                 contype=5, conaffinity=5, solref=[0.01, 1.0])
      seeds.append({"row": r, "j": j})
      sid += 1
  spare_x = li["spare_x"]
  for k, sx in enumerate(spare_x):
    b = world.add_body(name=f"sl_seed{sid}", pos=wpos(sx, PLATE_Y, PLATE_Z + SEED_R + 0.0005))
    b.add_freejoint(name=f"sl_seed{sid}_free")
    b.add_geom(name=f"sl_seed{sid}_g", type=SPH, size=[SEED_R], material="sl_seed", mass=0.0004, friction=[1.2, 0.05, 0.03], condim=6,
               contype=5, conaffinity=5, solref=[0.01, 1.0])
    sid += 1
  # ---- labels on the label pad -----------------------------------------------------------------
  lab_x = li["label_x"]
  for k, lx in enumerate(lab_x):
    b = world.add_body(name=f"sl_label{k}", pos=wpos(lx, LABEL_Y, LABEL_Z + 0.002), quat=q)
    b.add_freejoint(name=f"sl_label{k}_free")
    b.add_geom(name=f"sl_label{k}_g", type=BOX, size=[0.012, 0.035, 0.0012], material="sl_label", mass=0.002, friction=[1.5, 0.05, 0.01], condim=6,
               contype=1, conaffinity=1, solref=[0.01, 1.0])
    b.add_geom(name=f"sl_label{k}_bar", type=BOX, pos=[0, 0.0, 0.0013], size=[0.007, 0.026, 0.0002], material="sl_dark", **vis)
  # overhead check camera above the seeding zone (looks straight down)
  root.add_camera(name="sl_checkcam", pos=[zone_center("seed"), 0, 0.75], quat=[1, 0, 0, 0], fovy=40.0)
  return {**li, "n_seeds": sid}


# ================================================================================================
# Controller
# ================================================================================================
class SeedLineController:
  """Runs the seeding workflow as a script of timed, actuator-only moves (generator based)."""

  def __init__(self, model: mujoco.MjModel, info: dict[str, Any] | None = None, enable_vision: bool = True) -> None:
    self.m = model
    self.ok = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "sl_gx") >= 0
    if not self.ok:
      return
    self.a = {model.actuator(i).name: i for i in range(model.nu) if model.actuator(i).name.startswith("sl_")}
    self.rollers = np.array([i for n, i in self.a.items() if n.startswith("sl_ra")], dtype=int)
    self.info = info or line_info()
    self.enable_vision = enable_vision
    self.renderer = None
    self.cmd: dict[str, float] = {"sl_gx": STACK_X, "sl_gy": 0.0, "sl_gz": 0.0}
    self.roll = 0.0
    self.dt = model.opt.timestep
    self.log: list[tuple[float, str]] = []
    self.stage = "start"
    self.missing: list[tuple[int, int]] = []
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
    yield from self._wait(0.6)
    for k in reversed(range(N_TRAYS)):          # top tray first
      level = k
      yield from self._tray_cycle(k, level, N_TRAYS - 1 - k)
    self._say("done")
    while True:
      yield

  def _grab(self, x: float, lip_z: float):
    """Hover over a tray at x, come down with the hooks open, close under the rim lips."""
    yield from self._move(1.6, sl_gx=x, sl_gy=0.0, sl_gz=0.0)
    yield from self._move(1.2, sl_gz=self._gz(lip_z - 0.004, HOOK_LEDGE))
    yield from self._move(0.5, sl_hook_l=0.019, sl_hook_r=0.019)
    yield from self._wait(0.15)

  def _tray_cycle(self, k: int, level: int, order: int):
    soil, cover = f"sl_tray{k}_soil", f"sl_tray{k}_cover"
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
    # 2. fill with growing mix
    self._say("to_fill")
    self._set(sl_gate_fill=0.035)
    yield from self._roll_to(zone_center("fill") - PLACE_X)
    self._say("fill")
    yield from self._move(0.5, sl_soilfall=-0.12)
    yield from self._move(2.2, **{soil: SOIL_RISE})
    yield from self._move(0.4, sl_soilfall=0.0)
    # 3. roll to the seeding zone; the gantry dibbles, then sows row by row
    self._say("to_seed")
    self._set(sl_gate_fill=0.0, sl_gate_seed=0.035)
    yield from self._wait(0.25)
    yield from self._roll_to(zone_center("seed") - zone_center("fill"))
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
    # 4. camera check, re-sow any empty cell with a single needle
    self._say("check")
    yield from self._move(0.9, sl_gx=sx - 0.50, sl_gy=0.0, sl_gz=0.0, sl_needles=0.0)   # clear the camera's view
    yield from self._wait(0.3)
    self.missing = self._find_missing(k)
    spare = list(self.info.get("spare_x", []))
    for (i, j) in self.missing[: len(spare)]:
      self._say(f"resow_{i}{j}")
      yield from self._move(0.5, sl_needles=-NEEDLE_STROKE)
      yield from self._move(1.0, sl_gx=spare.pop(0) - NEEDLE_DX, sl_gy=PLATE_Y, sl_gz=hover)
      yield from self._move(0.45, sl_gz=pick_z)
      self._set(sl_vacuum=1.0)
      yield from self._wait(0.25)
      yield from self._move(0.45, sl_gz=hover)
      cx, cy = cell_xy(i, j)
      yield from self._move(1.0, sl_gx=sx + cx - NEEDLE_DX, sl_gy=cy)     # middle needle over the empty cell
      yield from self._move(0.45, sl_gz=drop_z)
      self._set(sl_vacuum=0.0)
      yield from self._wait(0.3)
      yield from self._move(0.4, sl_gz=hover)
    yield from self._move(0.8, sl_gz=0.0, sl_needles=0.0, sl_gy=0.0)
    # 5. finishing: vermiculite cover, then mist
    self._say("to_finish")
    self._set(sl_gate_seed=0.0, sl_gate_finish=0.035)
    yield from self._wait(0.25)
    yield from self._roll_to(zone_center("finish") - zone_center("seed"))
    self._say("cover")
    yield from self._move(1.6, **{cover: DIMPLE + 0.0215})
    self._say("mist")
    yield from self._move(0.4, sl_mist=-0.12)
    yield from self._wait(1.3)
    yield from self._move(0.4, sl_mist=0.0)
    # 6. pickup zone: label, then onto the germination cart
    self._say("to_pickup")
    self._set(sl_gate_finish=0.0)
    yield from self._wait(0.25)
    yield from self._roll_to(zone_center("pickup") - zone_center("finish"))
    self._say("label")
    ux = zone_center("pickup")
    lx = self.info["label_x"][order]
    yield from self._move(0.5, sl_needles=-NEEDLE_STROKE)
    yield from self._move(1.2, sl_gx=lx - NEEDLE_DX, sl_gy=LABEL_Y, sl_gz=hover)
    yield from self._move(0.5, sl_gz=self._gz(LABEL_Z + 0.0044 + 0.0003, tip))
    self._set(sl_vacuum=1.0)
    yield from self._wait(0.3)
    yield from self._move(0.5, sl_gz=hover)
    yield from self._move(1.1, sl_gx=ux - TL / 2 - FLANGE / 2 - NEEDLE_DX, sl_gy=0.0)
    yield from self._move(0.5, sl_gz=self._gz(top + 0.0024 + 0.002, tip))
    self._set(sl_vacuum=0.0)
    yield from self._wait(0.3)
    yield from self._move(0.6, sl_gz=0.0, sl_needles=0.0)
    self._say("to_cart")
    yield from self._grab(ux, lip_on_rollers)
    yield from self._move(1.0, sl_gz=0.0)
    yield from self._move(1.5, sl_gx=CART_X)
    yield from self._move(1.2, sl_gz=self._gz(CART_Z + order * (TH + 0.001) + TH - 0.004 + 0.001, HOOK_LEDGE))
    yield from self._move(0.4, sl_hook_l=0.0, sl_hook_r=0.0)
    yield from self._move(0.9, sl_gz=0.0)

  def _roll_to(self, dist: float):
    """Run the rollers long enough to carry the tray `dist` metres to the next raised gate, then stop."""
    self.roll = ROLL_SPEED / ROLL_R
    yield from self._wait(dist / ROLL_SPEED + 0.9)   # the gate (or end stop) squares the tray up
    self.roll = 0.0
    yield from self._wait(0.35)

  # ---- vision: count seeds per cell from the overhead camera -------------------------------------
  def _find_missing(self, k: int) -> list[tuple[int, int]]:
    if not self.enable_vision or self._data is None:
      return []
    try:
      if self.renderer is None:
        self.renderer = mujoco.Renderer(self.m, 240, 320)
      self.renderer.update_scene(self._data, camera="sl_checkcam")
      img = self.renderer.render().astype(np.int32)
    except Exception:
      self.enable_vision = False
      return []
    self.last_image = img.astype(np.uint8)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    seed = (b > 150) & (b - r > 70) & (g > 80)          # bright blue pelleted seed
    h, w = seed.shape
    f = 0.5 * h / math.tan(math.radians(20.0))          # fovy 40 deg
    depth = 0.75 - (ROLL_TOP + CAP_TOP - DIMPLE)
    out = []
    for i in range(NX):
      for j in range(NY):
        cx, cy = cell_xy(i, j)
        # camera looks down -z with +x right, +y up in the image
        u = int(round(w / 2 + f * cx / depth)); v = int(round(h / 2 - f * cy / depth))
        rad = int(f * 0.030 / depth)
        win = seed[max(v - rad, 0): v + rad + 1, max(u - rad, 0): u + rad + 1]
        if win.sum() < 2:
          out.append((i, j))
    self.seed_mask = seed
    return out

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
