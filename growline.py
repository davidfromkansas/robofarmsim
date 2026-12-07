"""Propagate -> Grow hand-off: a tray of grown seedlings rides the cart to the grow racks and is shelved.

  a real tray of grown seedlings waits at the far end of the first nursery bench (same shell as the seed trays)
  -> the nursery loader (handoff.py, rail extended along the whole bench) fetches it and sets it on the cart
  -> the AMR carries the cart past the front of the nursery to a pick-up station in front of rack A,
     turns on the spot so the tray faces the shuttle aisle and sets the cart down
  -> rack shuttle 0 reaches over with its telescopic tray gripper (two stages, hook fingers like the other
     tray handlers), lifts the tray off the cart, travels and lifts to the shelf slot, reaches into the rack
     and sets the tray down on the flood tray.

Physical and actuator driven like handoff.py: the tray is only ever moved by contact (hook ledges under its
rim lips, cart deck, shelf). The controller uses commanded positions and time only.
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

import campus_layout as L
import handoff as H
import seedline as S

BOX = mujoco.mjtGeom.mjGEOM_BOX
MESH = mujoco.mjtGeom.mjGEOM_MESH
SLIDE = mujoco.mjtJoint.mjJNT_SLIDE

TL, TW, TH, FLANGE = S.TL, S.TW, S.TH, S.FLANGE

# nursery side
MAT_V = H.MAT_V                               # the waiting tray of grown seedlings (Propagate v, lane H.LANE_U)
# grow side (Grow zone-local u, v)
RACK_U = L.GROW_RACKS[0][0]                   # rack A
AISLE_U = L.GROW_SHUTTLE_AISLES[0]
HOME_V = L.GROW_RACKS[0][1]                   # shuttle run = 0 here
STATION_V = -1.90                             # cart stop in front of rack A (tray centre at RACK_U)
TIER = 2
SLOT_DV = -1.63                               # shelf slot along the rack, relative to HOME_V (lettuce rows 1, 2 are left out there)


def shelf_z(tier: int) -> float:
  """Top of the flood-tray ribs a tray sits on."""
  return L.RACK_BASE_Z + tier * L.RACK_PITCH + 0.021


SHELF_Z = shelf_z(TIER)
# shuttle 1 (the other aisle) keeps moving a real tray between these two shelf slots: (rack u, tier, v relative to HOME_V)
S1_SLOTS = ((L.GROW_RACKS[2][0], 1, -1.63), (L.GROW_RACKS[3][0], 3, -0.27))
REACH = RACK_U - AISLE_U                      # total telescopic reach to the rack / station centre line
CAR_Z0 = 0.45                                 # shuttle car origin height with lift = 0 (fleet.py)
FORK_Z = 0.26                                 # gripper head origin above the car origin
HOOK_DROP = -0.13                             # hook ledge tops below the head origin
RUN_MIN = STATION_V - HOME_V - 0.10
DRIVE_T = 20.0
SPIN_T = 3.5
# growth time-lapse on the shelf (visual): leaves per plant, blade lengths of the two leaf meshes, timing
N_LEAF = 5
LEAF_LEN = (0.088, 0.060)
RISE_T, DELAY_T = 4.2, 2.6
GROW_T = RISE_T + DELAY_T + 0.4
# convoy: two more carts wait behind the first at the nursery and follow it (Propagate u, v)
Q2, Q3 = (-4.2, -4.45), (-5.4, -4.5)
CONVOY_GAP_T = 4.5                             # seconds between departures
# tower planter: a column robot west of carousel 0 plugs seedlings from cart 2's tray into the towers (Grow u, v)
PL_BASE = (-3.35, -2.85)
PL_PARK = (-3.45, -3.45)                       # cart 2 tray centre, cart heading +v
PL_CELLS = ((4, 1), (3, 1), (2, 1))            # tray cells holding the real plugs, nearest the arm first
PL_POCKETS = ((0, 1, 0), (0, 2, 0), (0, 3, 0)) # (tower, ring, cup) on carousel 0 that get planted
PLUG_H, PLUG_W = 0.055, 0.030
SOCKET_R = 0.118                               # socket centre from the tower axis
HUB_Z = 0.12


def _spline(pts, h0: float, h1: float, n: int = 400) -> np.ndarray:
  """(n, 3) table of x, y, yaw along a smooth path through world points, leaving at heading h0 and arriving at h1."""
  from scipy.interpolate import CubicSpline
  p = np.array(pts, float)
  s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
  cs = CubicSpline(s, p, bc_type=((1, (math.cos(h0), math.sin(h0))), (1, (math.cos(h1), math.sin(h1)))))
  ss = np.linspace(0.0, s[-1], 4 * n)
  q = cs(ss)
  arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
  su = np.interp(np.linspace(0.0, arc[-1], n), arc, ss)
  q, d = cs(su), cs(su, 1)
  yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
  yaw += h0 - yaw[0] + round((yaw[0] - h0) / (2 * math.pi)) * 0.0
  yaw += round((h0 - yaw[0]) / (2 * math.pi)) * 2 * math.pi
  return np.column_stack([q, yaw])


def _front():
  """Shared waypoints along the Loop end of the nursery."""
  return [L.zone_point("propagate", -1.0, -3.62), L.zone_point("propagate", 1.6, -3.70), L.zone_point("propagate", 3.15, -4.05)]


def _path_table(n: int = 400) -> np.ndarray:
  """Cart 1: nursery park -> pick-up station in front of rack A (arrives heading outward, +v)."""
  x0, y0, h0 = H.nursery_park()
  gy = L.zone_yaw("grow")
  return _spline([(x0, y0)] + _front() + [L.zone_point("grow", RACK_U, -3.45), L.zone_point("grow", RACK_U, STATION_V)], h0, gy + math.pi / 2, n)


def _path2() -> np.ndarray:
  """Cart 2: queue spot -> the corner of the rack A lane (then it side-shifts to the tower planter)."""
  py, gy = L.zone_yaw("propagate"), L.zone_yaw("grow")
  f = _front()
  end = L.zone_point("grow", RACK_U, PL_PARK[1])
  return _spline([L.zone_point("propagate", *Q2), L.zone_point("propagate", -3.0, -3.66)] + f + [end], py, math.atan2(end[1] - f[-1][1], end[0] - f[-1][0]))


def _path3() -> np.ndarray:
  """Cart 3: queue spot -> waits at the Loop end of the nursery, next in line."""
  py = L.zone_yaw("propagate")
  return _spline([L.zone_point("propagate", *Q3), L.zone_point("propagate", -4.25, -4.42), L.zone_point("propagate", -3.0, -3.66), _front()[0], L.zone_point("propagate", 1.9, -3.70)], py, py)


def plug_local(k: int) -> tuple[float, float]:
  i, j = PL_CELLS[k]
  return S.cell_xy(i, j)


def pocket_hub(k: int) -> tuple[float, float, float]:
  """Socket centre (x, y) and floor height z of planted pocket k in the carousel hub frame."""
  t, ring, p = PL_POCKETS[k]
  a = 2 * math.pi * t / 6
  ang = a + p * 2.1 + ring * 0.7
  return 0.62 * math.cos(a) + SOCKET_R * math.cos(ang), 0.62 * math.sin(a) + SOCKET_R * math.sin(ang), 0.35 + ring * 0.34 - 0.012


def station() -> tuple[float, float, float]:
  x, y = L.zone_point("grow", RACK_U, STATION_V)
  return x, y, L.zone_yaw("grow")


def _qz(yaw: float) -> list[float]:
  return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _add_tray(world, name: str, pos, yaw: float, P, fill: str = "gt_fill") -> None:
  """Free-body tray of grown seedlings: the seed-tray shell (rim lips for the hooks) with a visual fill."""
  tb = world.add_body(name=name, pos=list(pos), quat=_qz(yaw))
  tb.add_freejoint(name=f"{name}_free")
  th = 0.004
  shell = dict(material="sl_tray", contype=1, conaffinity=3, friction=[1.1, 0.01, 0.002], condim=4)
  mesh_t = P(tb, "sl_tray", f"{name}_v")
  P(tb, fill, f"{name}_fill")
  grp = 3 if mesh_t else 0
  tb.add_geom(name=f"{name}_bot", type=BOX, pos=[0, 0, th / 2], size=[TL / 2, TW / 2, th / 2], mass=0.45, solref=[0.015, 1.0], group=grp, **shell)
  for nm, p, sz in (("n", [0, TW / 2 - th / 2, TH / 2], [TL / 2, th / 2, TH / 2]), ("s", [0, -TW / 2 + th / 2, TH / 2], [TL / 2, th / 2, TH / 2]),
                    ("e", [TL / 2 - th / 2, 0, TH / 2], [th / 2, TW / 2, TH / 2]), ("w", [-TL / 2 + th / 2, 0, TH / 2], [th / 2, TW / 2, TH / 2])):
    tb.add_geom(name=f"{name}_{nm}", type=BOX, pos=p, size=sz, mass=0.03, group=grp, **shell)
  for sg in (-1, 1):
    tb.add_geom(name=f"{name}_lip{sg}", type=BOX, pos=[0, sg * (TW / 2 + 0.0075), TH - 0.002], size=[TL / 2, 0.0075, 0.002], mass=0.01, group=grp, **shell)
  tb.add_geom(name=f"{name}_flange", type=BOX, pos=[-TL / 2 - FLANGE / 2, 0, TH - 0.002], size=[FLANGE / 2, TW / 2, 0.002], mass=0.01, group=grp, **shell)


def _add_gripper(spec, car, s: int, P) -> None:
  """Two-stage telescopic tray gripper with hook fingers on the lift car of shuttle `s` (frame: car, x = reach)."""
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  n = f"shuttle{s}"
  if not P(car, "gs_bridge", f"{n}_bridge"):
    for sg in (-1, 1):
      car.add_geom(name=f"{n}_cheek{sg}", type=BOX, pos=[0, sg * 0.235, 0.16], size=[0.18, 0.006, 0.15], material="sl_white", **vis)
    car.add_geom(name=f"{n}_top", type=BOX, pos=[0, 0, 0.31], size=[0.25, 0.241, 0.012], material="sl_white", **vis)
  mid = car.add_body(name=f"{n}_mid", pos=[0, 0, FORK_Z])
  mid.add_joint(name=f"{n}_reach", type=SLIDE, axis=[1, 0, 0], range=[-0.62, 0.62], damping=60.0)
  S._inertial(mid, 2.0, (0.7, 0.3, 0.03)); mid.gravcomp = 1.0
  S._pos(spec, f"{n}_reach", f"{n}_reach", 1500.0, -0.62, 0.62)
  if not P(mid, "gs_mid", f"{n}_mid_v"):
    mid.add_geom(name=f"{n}_mid_g", type=BOX, pos=[0, 0, 0.026], size=[0.35, 0.13, 0.008], material="sl_steel", **vis)
  hd = mid.add_body(name=f"{n}_fork", pos=[0, 0, 0])
  hd.add_joint(name=f"{n}_reach2", type=SLIDE, axis=[1, 0, 0], range=[-0.62, 0.62], damping=60.0)
  S._inertial(hd, 2.0, (0.4, 0.4, 0.05)); hd.gravcomp = 1.0
  S._pos(spec, f"{n}_reach2", f"{n}_reach2", 1500.0, -0.62, 0.62)
  if not P(hd, "gs_head", f"{n}_head_v"):
    hd.add_geom(name=f"{n}_head_g", type=BOX, pos=[0, 0, 0.0], size=[0.21, 0.20, 0.010], material="sl_white", **vis)
  for sg, nm in ((1, "l"), (-1, "r")):
    fb = hd.add_body(name=f"{n}_hook_{nm}", pos=[0, sg * (TW / 2 + 0.035 + 0.004), 0])
    fb.add_joint(name=f"{n}_hook_{nm}", type=SLIDE, axis=[0, -sg, 0], range=[0.0, 0.020], damping=20.0)
    S._inertial(fb, 0.2, (0.2, 0.02, 0.1)); fb.gravcomp = 1.0
    fb.add_geom(name=f"{n}_hook_{nm}_plate", type=BOX, pos=[0, 0, HOOK_DROP + 0.012], size=[0.11, 0.004, 0.022], material="sl_steel",
                friction=[0.6, 0.005, 0.001], **col)
    for ex in (-1, 1):
      fb.add_geom(name=f"{n}_hook_{nm}_arm{ex}", type=BOX, pos=[ex * 0.085, 0, HOOK_DROP / 2 + 0.012], size=[0.012, 0.004, -HOOK_DROP / 2 - 0.012], material="sl_steel", **vis)
    fb.add_geom(name=f"{n}_hook_{nm}_ledge", type=BOX, pos=[0, -sg * 0.010, HOOK_DROP - 0.003], size=[0.11, 0.006, 0.003], material="sl_rubber",
                friction=[1.5, 0.01, 0.001], **col)
    S._pos(spec, f"{n}_hook_{nm}", f"{n}_hook_{nm}", 1500.0, 0.0, 0.020, force=25.0)


def _add_planter(spec, world, P, hub) -> None:
  """Tower planter (column robot: yaw, lift, reach, vacuum pad) and the sockets on carousel 0 it fills."""
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  gyaw = L.zone_yaw("grow")
  # ---- tower planter: column robot (yaw, lift, reach) with a vacuum pad ----------------------------------------
  ax_, ay_ = L.zone_point("grow", *PL_BASE)
  P(world, "pl_base", "cp_pl_base", pos=(ax_, ay_, 0.0), quat=_qz(gyaw))
  tur = world.add_body(name="pl_turret", pos=[ax_, ay_, 0.0])
  tur.add_joint(name="pl_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[-7.0, 7.0], damping=30.0)
  S._inertial(tur, 20.0, (0.2, 0.2, 2.0)); tur.gravcomp = 1.0
  tur.ipos = [0.0, 0.0, 1.0]                  # explicit: otherwise the inertial frame lands far off the yaw axis
  S._pos(spec, "pl_yaw", "pl_yaw", 3000.0, -7.0, 7.0)
  if not P(tur, "pl_column", "pl_column_v"):
    tur.add_geom(name="pl_col_g", type=BOX, pos=[0, 0, 1.05], size=[0.05, 0.05, 1.05], material="sl_white", **vis)
  lf = tur.add_body(name="pl_lift", pos=[0, 0, 0])
  lf.add_joint(name="pl_z", type=SLIDE, axis=[0, 0, 1], range=[0.85, 1.95], damping=80.0)
  S._inertial(lf, 3.0, (0.2, 0.2, 0.2)); lf.gravcomp = 1.0
  S._pos(spec, "pl_z", "pl_z", 4000.0, 0.85, 1.95)
  if not P(lf, "pl_carriage", "pl_carriage_v"):
    lf.add_geom(name="pl_car_g", type=BOX, pos=[0.02, 0, 0.26], size=[0.09, 0.08, 0.07], material="sl_dark", **vis)
  am = lf.add_body(name="pl_arm", pos=[0, 0, 0])
  am.add_joint(name="pl_r", type=SLIDE, axis=[1, 0, 0], range=[0.30, 1.0], damping=40.0)
  S._inertial(am, 1.0, (0.6, 0.06, 0.06)); am.gravcomp = 1.0
  S._pos(spec, "pl_r", "pl_r", 2000.0, 0.30, 1.0)
  if not P(am, "pl_arm", "pl_arm_v"):
    am.add_geom(name="pl_boom_g", type=BOX, pos=[-0.35, 0, 0.26], size=[0.40, 0.025, 0.02], material="sl_yellow", **vis)
    am.add_geom(name="pl_stem_g", type=BOX, pos=[0, 0, 0.13], size=[0.012, 0.012, 0.12], material="sl_steel", **vis)
  am.add_geom(name="pl_pad", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.006], size=[0.012, 0.006], material="sl_rubber",
              friction=[1.5, 0.05, 0.02], condim=6, margin=0.0015, gap=0.0015, mass=0.0, **col)
  ad = spec.add_actuator(name="pl_vacuum", target="pl_arm", trntype=mujoco.mjtTrn.mjTRN_BODY)
  ad.set_to_adhesion(gain=1.6)
  ad.ctrllimited = True
  ad.ctrlrange = [0.0, 1.0]
  # sockets on carousel 0 the plugs are set into (open cups: floor + four walls)
  if hub is not None:
    for n in range(len(PL_POCKETS)):
      hx, hy, hz = pocket_hub(n)
      t, ring, pcup = PL_POCKETS[n]
      ang = 2 * math.pi * t / 6 + pcup * 2.1 + ring * 0.7
      q = _qz(ang)
      inner, wt, wh = PLUG_W / 2 + 0.011, 0.003, 0.016
      cup = dict(material="sl_white", friction=[1.0, 0.01, 0.001], mass=0.0, **col)
      hub.add_geom(name=f"pl_sock{n}_f", type=BOX, pos=[hx, hy, hz - 0.004], quat=q, size=[inner + wt, inner + wt, 0.004], solref=[0.01, 1.0], **cup)
      ca, sa = math.cos(ang), math.sin(ang)
      for m, (du, dv, su_, sv_) in enumerate(((inner + wt / 2, 0, wt / 2, inner + wt), (-inner - wt / 2, 0, wt / 2, inner + wt), (0, inner + wt / 2, inner, wt / 2), (0, -inner - wt / 2, inner, wt / 2))):
        hub.add_geom(name=f"pl_sock{n}_w{m}", type=BOX, pos=[hx + ca * du - sa * dv, hy + sa * du + ca * dv, hz + wh], quat=q, size=[su_, sv_, wh], **cup)
      hub.add_geom(name=f"pl_sock{n}_b", type=BOX, pos=[hx - ca * (inner + 0.02), hy - sa * (inner + 0.02), hz - 0.004], quat=q, size=[0.02, 0.012, 0.004], material="sl_white", **vis)


def add_growline(spec: mujoco.MjSpec, world, car, pack=None, leaf_meshes=(), car1=None, hub=None) -> dict[str, Any]:
  """Adds the tray of grown seedlings, the landing pads and the tray gripper on shuttle 0's lift car (`car`)."""
  S._materials(spec)
  P = pack or (lambda *a, **k: False)
  vis = dict(contype=0, conaffinity=0, group=2, mass=0.0)
  col = dict(contype=1, conaffinity=1)
  hid = dict(group=3, rgba=[0, 0, 0, 0])
  pyaw, gyaw = L.zone_yaw("propagate"), L.zone_yaw("grow")

  # ---- tray of grown seedlings on the nursery bench (free body, same shell as the seed trays) -------------
  x, y = L.zone_point("propagate", H.LANE_U, MAT_V)
  _add_tray(world, "gt_tray", [x, y, H.BENCH_Z + 0.001], pyaw, P)
  # a second tray of the same batch stays on the bench (visual only)
  x2, y2 = L.zone_point("propagate", H.LANE_U, MAT_V + 0.37)
  if P(world, "sl_tray", "cp_gt_tray_b", pos=(x2, y2, H.BENCH_Z), quat=_qz(pyaw)):
    P(world, "gt_fill", "cp_gt_tray_b_fill", pos=(x2, y2, H.BENCH_Z), quat=_qz(pyaw))

  # ---- landing pads (the bench and the rack are visual meshes) ----------------------------------------------
  world.add_geom(name="gl_benchpad", type=BOX, pos=[x, y, H.BENCH_Z - 0.01], quat=_qz(pyaw), size=[TL / 2 + 0.06, TW / 2 + 0.06, 0.01],
                 friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)
  sx, sy = L.zone_point("grow", RACK_U, HOME_V + SLOT_DV)
  world.add_geom(name="gl_shelfpad", type=BOX, pos=[sx, sy, SHELF_Z - 0.008], quat=_qz(gyaw), size=[TL / 2 + 0.07, TW / 2 + 0.07, 0.008],
                 friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)

  # ---- telescopic tray grippers on both shuttles; shuttle 1 keeps moving a real tray between two shelves ----
  _add_gripper(spec, car, 0, P)
  if car1 is not None:
    _add_gripper(spec, car1, 1, P)
    for k, (ru, tier, dv) in enumerate(S1_SLOTS):
      px, py = L.zone_point("grow", ru, HOME_V + dv)
      z = shelf_z(tier)
      world.add_geom(name=f"gl_shelfpad_b{k}", type=BOX, pos=[px, py, z - 0.008], quat=_qz(gyaw), size=[TL / 2 + 0.07, TW / 2 + 0.07, 0.008],
                     friction=[1.0, 0.01, 0.001], solref=[0.015, 1.0], **hid, **col)
      if k == 0:
        _add_tray(world, "gt_tray_s1", [px, py, z + 0.001], gyaw, P)
  # ---- convoy: two more carts with their own AMRs wait behind the first at the nursery ----------------------
  cells_real = set(PL_CELLS)
  for k, q in (("2", Q2), ("3", Q3)):
    qx, qy = L.zone_point("propagate", *q)
    H.add_cart_unit(spec, world, P, (qx, qy, pyaw), k=k)
    if k == "3":
      _add_tray(world, "gt_tray_c3", [qx, qy, H.DECK_Z + 0.001], pyaw, P)
    else:      # cart 2: a tray of plugs for the towers (three real ones the planter handles, the rest part of the tray)
      _add_tray(world, "gp_tray", [qx, qy, H.DECK_Z + 0.001], pyaw, P, fill="gp_fill")
      c, sn = math.cos(pyaw), math.sin(pyaw)
      for n in range(len(PL_CELLS)):
        lx, ly = plug_local(n)
        pb = world.add_body(name=f"gp_plug{n}", pos=[qx + c * lx - sn * ly, qy + sn * lx + c * ly, H.DECK_Z + 0.006 + PLUG_H / 2], quat=_qz(pyaw))
        pb.add_freejoint(name=f"gp_plug{n}_free")
        mesh_p = P(pb, "gp_plug", f"gp_plug{n}_v", pos=(0, 0, -PLUG_H / 2))
        pb.add_geom(name=f"gp_plug{n}_g", type=BOX, size=[PLUG_W / 2, PLUG_W / 2, PLUG_H / 2], mass=0.02, material="sl_soil", friction=[1.2, 0.02, 0.002],
                    condim=4, solref=[0.01, 1.0], group=3 if mesh_p else 0, **col)

  _add_planter(spec, world, P, hub)

  # ---- leaves that grow out of the shelved tray (visual only: mocap bodies in group 1, see GrowthFX) --------
  kw = dict(mass=0.0, contype=0, conaffinity=0, group=1)
  for n in range(S.NX * S.NY * N_LEAF):
    q = 0 if n % N_LEAF < 3 else 1
    b = world.add_body(name=f"gh_leaf{n}", pos=[0, 0, -1.0], mocap=True)
    if len(leaf_meshes) == 2 and leaf_meshes[q][0]:
      b.add_geom(name=f"gh_leaf{n}_g", type=MESH, meshname=leaf_meshes[q][0], material=leaf_meshes[q][1], **kw)
    else:
      b.add_geom(name=f"gh_leaf{n}_g", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=[LEAF_LEN[q] / 2, 0, 0], size=[LEAF_LEN[q] / 2, LEAF_LEN[q] * 0.38, 0.002], rgba=[0.3, 0.7, 0.22, 1], **kw)
  return {"station": station()}


class GrowthFX:
  """Time-lapse growth of the shelved seedlings into lettuce heads: every leaf is a mocap body that slides out of
  the growing mix along its own blade and leans outward as it comes. The leaves ride with the tray body afterwards
  (purely visual: they have no mass and touch nothing)."""

  def __init__(self, model: mujoco.MjModel) -> None:
    n = S.NX * S.NY * N_LEAF
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"gh_leaf{k}") for k in range(n)]
    self.tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gt_tray")
    self.ok = min(ids) >= 0 and self.tray >= 0
    if not self.ok:
      return
    self.ids = np.array([int(model.body_mocapid[b]) for b in ids])
    rng = np.random.default_rng(57)
    cell = np.array([S.cell_xy(i, j) for i in range(S.NX) for j in range(S.NY)])
    self.base = np.zeros((n, 3))
    self.base[:, :2] = np.repeat(cell, N_LEAF, axis=0) + rng.uniform(-0.005, 0.005, (n, 2))
    self.base[:, 2] = S.CAP_TOP + 0.004
    k = np.tile(np.arange(N_LEAF), S.NX * S.NY)
    plant = np.repeat(np.arange(S.NX * S.NY), N_LEAF)
    outer = k < 3
    a0 = rng.uniform(0, 2 * math.pi, S.NX * S.NY)[plant]
    self.yaw = a0 + np.where(outer, k * 2.094, (k - 3) * math.pi + 1.0) + rng.uniform(-0.3, 0.3, n)
    self.len = np.where(outer, LEAF_LEN[0], LEAF_LEN[1])
    self.elev = np.radians(np.where(outer, rng.uniform(16, 34, n), rng.uniform(48, 66, n)))
    pd = rng.uniform(0.0, DELAY_T * 0.7, S.NX * S.NY)[plant]
    self.delay = pd + np.where(outer, 0.0, DELAY_T * 0.3) + rng.uniform(0, 0.25, n)

  def update(self, data: mujoco.MjData, tau: float) -> None:
    """tau: seconds since growth started."""
    if not self.ok:
      return
    data.mocap_pos[self.ids], data.mocap_quat[self.ids] = self.poses(data, tau)

  def park(self, data: mujoco.MjData) -> None:
    """Out of sight under the floor (the heads have been harvested)."""
    if self.ok:
      data.mocap_pos[self.ids, 2] = -1.0

  def poses(self, data: mujoco.MjData, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """World position and quaternion of every leaf at growth time tau (they ride the tray body)."""
    g = np.clip((tau - self.delay) / RISE_T, 0.0, 1.0)
    out = g * g * (3 - 2 * g)
    e = math.radians(78.0) + (self.elev - math.radians(78.0)) * np.clip((g - 0.25) / 0.75, 0.0, 1.0) ** 1.5
    ca, sa, ce, se = np.cos(self.yaw), np.sin(self.yaw), np.cos(e), np.sin(e)
    d = np.column_stack([ca * ce, sa * ce, se])
    loc = self.base + ((out - 1.0) * self.len)[:, None] * d
    R = data.xmat[self.tray].reshape(3, 3)
    pos = data.xpos[self.tray] + loc @ R.T
    # q = q_tray * qz(yaw) * qy(-e)
    cz, sz, cy, sy = np.cos(self.yaw / 2), np.sin(self.yaw / 2), np.cos(-e / 2), np.sin(-e / 2)
    w1, x1, y1, z1 = cz * cy, -sz * sy, cz * sy, sz * cy
    w0, x0, y0, z0 = data.xquat[self.tray]
    quat = np.column_stack([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])
    return pos, quat


class GrowController:
  """Timed, actuator-only script that follows the Seed -> Propagate hand-off. Shares the hand-off's command
  table for the AMR and the nursery loader (the hand-off controller keeps writing those), and takes shuttle 0
  over from the fleet's idle loop once the cart is on its way."""

  SH = ("shuttle0_run", "shuttle0_lift", "shuttle0_reach", "shuttle0_reach2", "shuttle0_hook_l", "shuttle0_hook_r")

  def __init__(self, model: mujoco.MjModel, handoff) -> None:
    self.m = model
    self.h = handoff
    self.ok = bool(handoff.ok) and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "shuttle0_reach2") >= 0
    self.stage = "wait"
    self.owns_shuttle = False
    if not self.ok:
      return
    self.a = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.SH}
    self.cmd = handoff.cmd
    self.dt = model.opt.timestep
    self.path = _path_table()
    self.fx = GrowthFX(model)
    # convoy carts 2 and 3, the tower planter and carousel 0 (always written by this controller)
    names = [f"amr{k}_{j}" for k in "23" for j in ("x", "y", "yaw", "lift")] + ["pl_yaw", "pl_z", "pl_r", "pl_vacuum"]
    self.b = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names}
    self.side_ok = min(self.b.values()) >= 0
    self._side: list = []
    self._car_target = None                # pocket index the carousel is turning to face the planter, or None
    self._car_ok = False
    if self.side_ok:
      self.p2, self.p3 = _path2(), _path3()
      for k, tab in (("2", self.p2), ("3", self.p3)):
        self.cmd.update({f"amr{k}_x": float(tab[0, 0]), f"amr{k}_y": float(tab[0, 1]), f"amr{k}_yaw": float(tab[0, 2]), f"amr{k}_lift": 0.0})
      self.A = np.array(L.zone_point("grow", *PL_BASE))
      self.C = np.array(L.zone_point("grow", *L.GROW_CAROUSELS[0]))
      rest = L.zone_yaw("grow") - math.pi / 2 - 0.5
      self.cmd.update(pl_yaw=rest, pl_z=1.45, pl_r=0.42, pl_vacuum=0.0)
      self.car_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "carousel0")
      self.car_q = int(model.joint("carousel0_j").qposadr[0])
    self._tau = None                       # growth dose (s at default light) since the tray was shelved
    self.light_rate = None                 # callable -> growth speed under rack A's lights (growlights.py)
    self.planting = False
    self.batch = 0                         # full seed-to-harvest rounds finished
    self.harvest_hook = None               # generator factory: the harvest cell cuts the grown heads (lifecycle.py)
    self.tray_return_hook = None           # generator factory: the seeding gantry takes the used tray off the cart
    self.round_hook = None                 # called when the cart is back at the seeding line (lifecycle.py restocks)
    self.convoy_home_hook = None           # called when cart 2 is back at its queue spot
    self._idle = False                     # shuttle 0 patrols its aisle between batches
    self.convoy_home = self.c2_clear = False
    self._data = None
    self._gen = self._script()

  def _wait(self, sec: float):
    for _ in range(max(1, int(sec / self.dt))):
      yield

  def _move(self, sec: float, **targets: float):
    if "reach" in targets:                       # both telescopic stages share the travel
      r = targets.pop("reach")
      pre = "shuttle1" if "shuttle1_run" in self.cmd and "amr_x" not in self.cmd else "shuttle0"
      targets[f"{pre}_reach"] = targets[f"{pre}_reach2"] = r / 2
    start = {k: self.cmd.get(k, 0.0) for k in targets}
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      u = i / n
      sm = u * u * u * (10 - 15 * u + 6 * u * u)
      for k, v in targets.items():
        self.cmd[k] = start[k] + (v - start[k]) * sm
      yield

  def _follow(self, k: str, tab: np.ndarray, sec: float):
    n = max(1, int(sec / self.dt))
    for i in range(1, n + 1):
      u = i / n
      f = u * u * u * (10 - 15 * u + 6 * u * u) * (len(tab) - 1)
      j = min(int(f), len(tab) - 2)
      x, y, yaw = tab[j] + (tab[j + 1] - tab[j]) * (f - j)
      self.cmd.update({f"amr{k}_x": float(x), f"amr{k}_y": float(y), f"amr{k}_yaw": float(yaw)})
      yield

  def _convoy3(self):
    yield from self._wait(2 * CONVOY_GAP_T)
    yield from self._follow("3", self.p3, 15.0)
    yield from self._wait(0.5)
    yield from self._move(2.0, amr3_lift=0.0)

  def _convoy2(self):
    """Cart 2 follows cart 1, side-shifts next to the tower planter, and the planter plugs its seedlings into the towers."""
    gy = L.zone_yaw("grow")
    yield from self._wait(CONVOY_GAP_T)
    yield from self._follow("2", self.p2, DRIVE_T)
    px, py = L.zone_point("grow", *PL_PARK)
    yaw = gy + math.pi / 2
    yield from self._move(4.0, amr2_x=px, amr2_y=py, amr2_yaw=yaw)
    yield from self._wait(0.5)
    yield from self._move(2.0, amr2_lift=0.0)
    yield from self._wait(0.8)
    self.planting = True
    top = H.DECK_Z + 0.004 + PLUG_H
    z_swing = 1.24
    c, sn = math.cos(yaw), math.sin(yaw)

    def polar(wx, wy):
      d = np.array([wx, wy]) - self.A
      az = math.atan2(d[1], d[0])
      az += round((self.cmd["pl_yaw"] - az) / (2 * math.pi)) * 2 * math.pi
      return az, float(np.hypot(*d))

    for n in range(len(PL_CELLS)):
      self._car_target, self._car_ok = n, False
      lx, ly = plug_local(n)
      az, r = polar(px + c * lx - sn * ly, py + sn * lx + c * ly)
      yield from self._move(1.6, pl_yaw=az, pl_r=r, pl_z=z_swing)
      yield from self._move(1.0, pl_z=top - 0.0005)
      self.cmd["pl_vacuum"] = 1.0
      yield from self._wait(0.4)
      yield from self._move(1.0, pl_z=z_swing)
      while not self._car_ok:
        yield
      yield from self._wait(0.3)
      hx, hy, hz = pocket_hub(n)
      th = float(self._data.qpos[self.car_q])
      wx = self.C[0] + math.cos(th) * hx - math.sin(th) * hy
      wy = self.C[1] + math.sin(th) * hx + math.cos(th) * hy
      floor = HUB_Z + hz
      az, r = polar(wx, wy)
      z_over = floor + PLUG_H + 0.08
      yield from self._move(1.2, pl_r=0.40, pl_z=max(z_swing, z_over))
      yield from self._move(1.6, pl_yaw=az)
      yield from self._move(1.2, pl_r=r, pl_z=z_over)
      yield from self._move(0.9, pl_z=floor + PLUG_H + 0.003)
      self.cmd["pl_vacuum"] = 0.0
      yield from self._wait(0.5)
      yield from self._move(0.8, pl_z=z_over + 0.04)
      yield from self._move(0.9, pl_r=0.40)
    self._car_target = None
    self.planting = False
    yield from self._move(1.5, pl_z=1.45)

  @staticmethod
  def _lift(z_world: float) -> float:
    """Shuttle lift that puts the hook ledge tops at world height z."""
    return z_world - HOOK_DROP - FORK_Z - CAR_Z0

  def _script(self):
    while True:
      yield from self._round()
      self.batch += 1
      if self.round_hook is not None:
        self.round_hook()
      self.stage = "wait"
      yield

  def _shuttle_idle(self):
    """Between batches shuttle 0 keeps checking shelves along its aisle (ramped moves, gripper retracted)."""
    k = 0
    while self._idle:
      run = (-1.8, 0.2, 1.9, -0.6, 1.1)[k % 5]
      tier = (1, 4, 2, 5, 3)[k % 5]
      mv = self._move(5.0, shuttle0_run=run, shuttle0_lift=tier * L.RACK_PITCH + 0.2)
      while self._idle and next(mv, 0) is None:
        yield None
      for _ in range(int(2.5 / self.dt)):
        if not self._idle:
          break
        yield None
      k += 1

  def _convoy_home(self):
    """Carts 3 and 2 drive back to their queue spots at the nursery, the way they came (the AMRs run both ways)."""
    while self.planting or self.stage in ("drive", "turn", "set_down"):
      yield None
    yield from self._move(2.0, amr3_lift=H.LIFT_UP)
    g3 = self._follow("3", self.p3[::-1], 15.0)
    for _ in range(int(CONVOY_GAP_T / self.dt)):
      next(g3, None)
      yield None
    yield from self._move(2.0, amr2_lift=H.LIFT_UP)
    x, y, yaw = self.p2[-1]
    mv = self._move(4.0, amr2_x=float(x), amr2_y=float(y), amr2_yaw=float(yaw))
    while next(mv, 0) is None:
      next(g3, None)
      yield None
    g2 = self._follow("2", self.p2[::-1], DRIVE_T)
    n = 0
    while next(g2, 0) is None:
      next(g3, None)
      n += 1
      self.c2_clear = n * self.dt > 7.0          # cart 2 is out of the rack A lane: cart 1 may follow
      yield None
    self.c2_clear = True
    for _ in g3:
      yield None
    yield from self._wait(0.5)
    yield from self._move(2.0, amr2_lift=0.0, amr3_lift=0.0)
    self.convoy_home = True
    if self.convoy_home_hook is not None:
      self.convoy_home_hook()

  def _round(self):
    h = self.h
    while h.stage != "done":
      yield
    self._idle = False
    self.convoy_home = self.c2_clear = False
    yield from self._wait(1.0)
    # ---- nursery loader: fetch the tray of grown seedlings and set it on the cart ----
    self.stage = "fetch"
    lip_b = H.BENCH_Z + TH - 0.004
    lip_c = H.DECK_Z + TH - 0.004
    yield from self._move(2.2, nu_v=MAT_V, nu_z=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.5, nu_z=h._z(lip_b - 0.004))
    yield from self._move(0.5, nu_hook_l=0.019, nu_hook_r=0.019)
    yield from self._wait(0.2)
    yield from self._move(1.5, nu_z=0.0)
    self.stage = "to_cart"
    yield from self._move(7.0, nu_v=H.PARK_V)
    yield from self._wait(0.4)
    yield from self._move(1.5, nu_z=h._z(lip_c - 0.003))
    yield from self._move(0.5, nu_hook_l=0.0, nu_hook_r=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.0, nu_z=0.0)
    yield from self._move(2.0, nu_v=H.SLOT_V[0] + 0.25)
    # ---- AMR: carry the cart to the grow racks; shuttle 0 comes to meet it ----
    self.stage = "lift"
    yield from self._move(2.0, amr_lift=H.LIFT_UP, **({"amr2_lift": H.LIFT_UP, "amr3_lift": H.LIFT_UP} if self.side_ok else {}))
    yield from self._wait(0.5)
    self.stage = "drive"
    if self.side_ok:
      self._side = [self._convoy2(), self._convoy3()]
    for k in self.SH:
      self.cmd[k] = float(self._data.ctrl[self.a[k]])
    self.owns_shuttle = True
    z_over = self._lift(lip_c + 0.20)                      # hooks well above the cart posts
    sh = self._move(6.0, shuttle0_run=STATION_V - HOME_V, shuttle0_lift=z_over, reach=0.0, shuttle0_hook_l=0.0, shuttle0_hook_r=0.0)
    n = max(1, int(DRIVE_T / self.dt))
    for i in range(1, n + 1):
      u = i / n
      f = u * u * u * (10 - 15 * u + 6 * u * u) * (len(self.path) - 1)
      j = min(int(f), len(self.path) - 2)
      x, y, yaw = self.path[j] + (self.path[j + 1] - self.path[j]) * (f - j)
      self.cmd.update(amr_x=float(x), amr_y=float(y), amr_yaw=float(yaw))
      next(sh, None)
      yield
    yield from self._wait(0.5)
    self.stage = "turn"
    yield from self._move(SPIN_T, amr_yaw=self.cmd["amr_yaw"] - math.pi / 2)
    yield from self._wait(0.8)
    self.stage = "set_down"
    yield from self._move(2.0, amr_lift=0.0)
    yield from self._wait(0.8)
    # ---- shuttle 0: take the tray off the cart and shelve it ----
    self.stage = "pick"
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.6, shuttle0_lift=self._lift(lip_c - 0.004))
    yield from self._move(0.5, shuttle0_hook_l=0.019, shuttle0_hook_r=0.019)
    yield from self._wait(0.2)
    yield from self._move(1.8, shuttle0_lift=z_over)
    yield from self._move(3.0, reach=0.0)
    self.stage = "to_shelf"
    lip_s = SHELF_Z + TH - 0.004
    yield from self._move(4.0, shuttle0_run=SLOT_DV, shuttle0_lift=self._lift(lip_s + 0.05))
    yield from self._wait(0.4)
    self.stage = "shelve"
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.2, shuttle0_lift=self._lift(lip_s - 0.003))
    yield from self._move(0.5, shuttle0_hook_l=0.0, shuttle0_hook_r=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.0, shuttle0_lift=self._lift(lip_s + 0.07))
    yield from self._move(3.0, reach=0.0)
    # ---- the seedlings grow into heads under the lights (time-lapse) ----
    self.stage = "grow"
    self._tau = 0.0                       # light dose: seconds of growth at the default light
    while self._tau < GROW_T:
      self._tau += self.dt * (self.light_rate() if self.light_rate else 1.0)
      yield
    self._tau = 1e3
    # ---- shuttle 0: take the grown tray off the shelf and set it back on the cart ----
    self.stage = "unshelve"
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.2, shuttle0_lift=self._lift(lip_s - 0.004))
    yield from self._move(0.5, shuttle0_hook_l=0.019, shuttle0_hook_r=0.019)
    yield from self._wait(0.2)
    yield from self._move(1.0, shuttle0_lift=self._lift(lip_s + 0.05))
    yield from self._move(3.0, reach=0.0)
    self.stage = "to_station"
    yield from self._move(4.0, shuttle0_run=STATION_V - HOME_V, shuttle0_lift=z_over)
    yield from self._wait(0.4)
    yield from self._move(3.0, reach=REACH)
    yield from self._wait(0.3)
    yield from self._move(1.8, shuttle0_lift=self._lift(lip_c - 0.003))
    yield from self._move(0.5, shuttle0_hook_l=0.0, shuttle0_hook_r=0.0)
    yield from self._wait(0.3)
    yield from self._move(1.6, shuttle0_lift=z_over)
    yield from self._move(3.0, reach=0.0)
    self.stage = "done"                    # (one-shot runs ended here; the living farm carries on)
    self._idle = True
    self._side.append(self._shuttle_idle())
    if self.side_ok:
      self._side.append(self._convoy_home())
    # ---- harvest cell: the grown heads are cut and crated right at the station ----
    if self.harvest_hook is not None:
      self.stage = "harvest"
      yield from self.harvest_hook()
    self._tau = None
    # ---- AMR: the empty cart drives back past the nursery, behind carts 3 and 2 ----
    while self.side_ok and not self.c2_clear:
      yield
    self.stage = "to_nursery"
    yield from self._move(2.0, amr_lift=H.LIFT_UP)
    yield from self._wait(0.5)
    yield from self._move(SPIN_T, amr_yaw=self.cmd["amr_yaw"] + math.pi / 2)
    yield from self._wait(0.5)
    yield from self._follow("", self.path[::-1], DRIVE_T)
    yield from self._wait(0.5)
    # ---- AMR: the empty cart goes back to the end of the seeding line ----
    self.stage = "to_seed"
    n = max(1, int(H.DRIVE_T / self.dt))
    for i in range(1, n + 1):
      u = i / n
      x, y, yaw = H.cart_path(1.0 - u * u * u * (10 - 15 * u + 6 * u * u))
      self.cmd.update(amr_x=x, amr_y=y, amr_yaw=yaw)
      yield
    yield from self._wait(1.0)
    yield from self._move(2.0, amr_lift=0.0)
    yield from self._wait(0.8)
    # ---- seeding gantry: the used tray goes from the cart into the tray magazine ----
    if self.tray_return_hook is not None:
      self.stage = "tray_return"
      yield from self.tray_return_hook()
    while self.side_ok and not self.convoy_home:
      yield

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    self._data = data
    next(self._gen)
    if self.side_ok:
      self._side = [g for g in self._side if next(g, 0) is None]
      for n, i in self.b.items():
        data.ctrl[i] = self.cmd[n]
      if self._car_target is not None:      # index carousel 0 so the next pocket faces the planter (own joint encoder)
        hx, hy, _ = pocket_hub(self._car_target)
        beta = math.atan2(self.A[1] - self.C[1], self.A[0] - self.C[0])
        err = (beta - math.atan2(hy, hx) - float(data.qpos[self.car_q]) + math.pi) % (2 * math.pi) - math.pi
        if err < -0.3:                       # far past it: go round the normal way instead of reversing
          err += 2 * math.pi
        self._car_ok = abs(err) < 0.004
        data.ctrl[self.car_act] = max(-0.35, min(0.35, 1.2 * err))
    if self.owns_shuttle:
      for n, i in self.a.items():
        data.ctrl[i] = self.cmd[n]
    if self._tau is not None:
      self.fx.update(data, self._tau)

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if not (self.ok and self.side_ok):
      return
    for n in self.b:
      if n != "pl_vacuum":
        data.qpos[self.m.joint(n).qposadr[0]] = self.cmd[n]
        data.ctrl[self.b[n]] = self.cmd[n]


class ShuttleLoop:
  """Shuttle 1: moves a real tray back and forth between two shelf slots, forever (timed, actuator only)."""

  def __init__(self, model: mujoco.MjModel) -> None:
    names = ("shuttle1_run", "shuttle1_lift", "shuttle1_reach", "shuttle1_reach2", "shuttle1_hook_l", "shuttle1_hook_r")
    self.a = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names}
    self.ok = min(self.a.values()) >= 0
    self.m = model
    self.dt = model.opt.timestep
    aisle = L.GROW_SHUTTLE_AISLES[1]
    self.slots = [(ru - aisle, shelf_z(tier) + TH - 0.004, dv) for ru, tier, dv in S1_SLOTS]      # reach, lip height, run
    r, lip, dv = self.slots[0]
    self.cmd = {n: 0.0 for n in names}
    self.cmd.update(shuttle1_run=dv, shuttle1_lift=GrowController._lift(lip + 0.07))
    self._gen = self._script()

  _wait = GrowController._wait
  _move = GrowController._move

  def _script(self):
    L_ = GrowController._lift
    k = 0
    yield from self._wait(3.0)
    while True:
      (r0, lip0, dv0), (r1, lip1, dv1) = self.slots[k], self.slots[1 - k]
      yield from self._move(3.0, reach=r0)
      yield from self._move(1.2, shuttle1_lift=L_(lip0 - 0.004))
      yield from self._move(0.5, shuttle1_hook_l=0.019, shuttle1_hook_r=0.019)
      yield from self._wait(0.2)
      yield from self._move(1.0, shuttle1_lift=L_(lip0 + 0.05))
      yield from self._move(3.0, reach=0.0)
      yield from self._move(5.0, shuttle1_run=dv1, shuttle1_lift=L_(lip1 + 0.05))
      yield from self._wait(0.4)
      yield from self._move(3.0, reach=r1)
      yield from self._move(1.2, shuttle1_lift=L_(lip1 - 0.003))
      yield from self._move(0.5, shuttle1_hook_l=0.0, shuttle1_hook_r=0.0)
      yield from self._wait(0.3)
      yield from self._move(1.0, shuttle1_lift=L_(lip1 + 0.07))
      yield from self._move(3.0, reach=0.0)
      yield from self._wait(5.0)
      k = 1 - k

  def pre_step(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    next(self._gen)
    for n, i in self.a.items():
      data.ctrl[i] = self.cmd[n]

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if not self.ok:
      return
    for n in ("shuttle1_run", "shuttle1_lift"):
      data.qpos[self.m.joint(n).qposadr[0]] = self.cmd[n]
      data.ctrl[self.a[n]] = self.cmd[n]

