"""Real, adjustable grow lights for the Grow zone racks and tower carousels, and light-driven plant growth.

What is in the model (add_grow_lights, called from fleet.py):

* Individual LED chips. Every rack LED bar (two per tier, six tiers, racks A-D) carries three rows of small domed
  chips: red, green and blue. All the chips of one colour on one rack are a single mesh on a mocap body. Dimming a
  colour slides that body up into the bar, so the chips sink into the board and their lit domes shrink; at zero they
  are hidden. (The browser viewer cannot change colours or light intensities at run time, only body poses.)
* Real light sources. Each rack tier has three spot lights (pure red, green and blue) under the middle of its bars,
  and each tower carousel has three point lights on its mast. Every light hangs on its own mocap body. The browser
  renderer (Filament) fades a light with distance and drops it past its `range`, so a colour channel is dimmed by
  pulling its lights back along their axis (a lookup table maps a level to that distance), and switched off by
  parking them far away, where they cost nothing. Mixing the three channels gives any colour.

Groups: racks A, B, C, D and the towers. Each group has an intensity (0..2, 1 = 100 %) and an RGB mix (0..1 each).

Growth (GrowLights.rate): photon flux from the group's setting, weighted by how well plants use each colour
(McCree-style: red 1.0, blue 0.85, green 0.7), with light saturation. 1.0 = the default "full spectrum" setting.
growline.GrowthFX (the tray on rack A) and living_plants (Growth Lab bench) advance by light dose instead of by
wall time, so dim or green-only light slows growth and the robots wait for the plants.
"""
from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np

import campus_layout as L

GROUPS = ("Rack A", "Rack B", "Rack C", "Rack D", "Towers")
CHANNELS = ("r", "g", "b")
CH_RGB = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
DEFAULT = (1.0, 1.0, 0.45, 0.85)          # intensity, r, g, b: the usual pink "full spectrum" grow-light mix

# LED bar geometry (must match blender/bl_zones.grow_rack + led_bar)
BAR_SU = (-0.22, 0.22)
BAR_DZ = -0.105                           # bar diffuser centre below the next tier's base
BOARD_HALF = 0.003                        # diffuser half thickness: chips sit on its underside
ROW_DU = (-0.0135, 0.0, 0.0135)             # red, green, blue chip rows across the bar
CHIP_PITCH = 0.02
CHIP_R = 0.0062                           # dome radius (= height at full level)

# Light physics
SPOT_CUTOFF = 72.0                        # spot half angle (deg)
SPOT_RANGE = 2.6                          # Filament falloff radius (m)
SPOT_H0 = 0.45                            # bar to canopy distance at full level
LIGHT_GAIN = 15.0                         # web viewer brightness per channel (>1 is allowed; attenuation is ignored there; any light intensity > 0 turns the web view black)
TOWER_RANGE = 2.2
PARK_Z = -60.0                            # off: parked under the floor
# Light pools: the web viewer renders the real lights faintly next to the dome's daylight, so each rack tier also gets a
# see-through glowing pool of light on its trays, one per colour channel. Brightness is shown by how
# many stacked copies are in place (a copy is parked under the floor when not needed).
GLOW_STEPS = 4                            # copies per channel; level 1 (100 %) shows half of them
GLOW_ALPHA = 0.18
GLOW_RGB = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))   # pure: strong emission keeps the hue (mixed values clamp to white)
PPFD_FULL = 320.0                         # µmol/m²/s at the canopy for intensity 1, r = g = b = 1
PHOTOPERIOD_H = 16.0
USE = (1.0, 0.7, 0.85)                    # photosynthetic use of red, green, blue light
PPF_SHARE = (0.42, 0.25, 0.33)            # share of the fixture's photon flux per channel at r = g = b = 1


def _window(d: float, r: float) -> float:
  return max(0.0, 1.0 - (d / r) ** 4) ** 2


def _irr(d: float, r: float) -> float:
  return _window(d, r) / (d * d)


def _dist_table(h0: float, rng: float, n: int = 256) -> tuple[np.ndarray, np.ndarray]:
  """(level, extra distance) pairs: pulling the light back by `extra` scales the canopy light by `level`."""
  e0 = _irr(h0, rng)
  ds = np.linspace(0.0, rng - h0, n)
  lv = np.array([_irr(h0 + d, rng) / e0 for d in ds])
  return lv[::-1].copy(), ds[::-1].copy()          # increasing level for np.interp


def ppfd(setting) -> float:
  i, r, g, b = setting
  return PPFD_FULL * i * (PPF_SHARE[0] * r + PPF_SHARE[1] * g + PPF_SHARE[2] * b)


def _usable(setting) -> float:
  i, r, g, b = setting
  return PPFD_FULL * i * (PPF_SHARE[0] * r * USE[0] + PPF_SHARE[1] * g * USE[1] + PPF_SHARE[2] * b * USE[2])


def _response(u: float) -> float:
  return 1.0 - math.exp(-u / 260.0)


_REF = _response(_usable(DEFAULT))


def growth_rate(setting) -> float:
  """Growth speed relative to the default light (1.0). Saturates in strong light; blue-starved light grows a bit
  slower (leggy, weak plants)."""
  i, r, g, b = setting
  rate = _response(_usable(setting)) / _REF
  tot = r + g + b
  if tot > 1e-6 and i > 0:
    blue = b / tot
    if blue < 0.12:
      rate *= 0.75 + 0.25 * blue / 0.12
  return float(max(0.0, rate))


def dli(setting) -> float:
  """Daily light integral (mol/m²/day) for the photoperiod."""
  return ppfd(setting) * PHOTOPERIOD_H * 3600.0 / 1e6


# -- model ---------------------------------------------------------------------------------------------------------
def _dome(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
  """A chip: ring of n points on the board plane and an apex CHIP_R below it (z up, board at z = 0)."""
  a = np.arange(n) * 2 * math.pi / n
  v = np.column_stack([CHIP_R * np.cos(a), CHIP_R * np.sin(a), np.zeros(n)])
  v = np.vstack([v, [0.0, 0.0, -CHIP_R]])
  f = np.array([[i, n, (i + 1) % n] for i in range(n)])      # outward normals (seen from below)
  return v, f


def _chip_mesh(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  dv, df = _dome()
  k = len(dv)
  verts = (points[:, None, :] + dv[None, :, :]).reshape(-1, 3)
  faces = (df[None, :, :] + (np.arange(len(points)) * k)[:, None, None]).reshape(-1, 3)
  return verts, faces


def rack_tiers(ri: int):
  """World (x, y, bar underside z) for each tier of rack ri, plus the rack yaw."""
  u, v = L.GROW_RACKS[ri]
  x, y = L.zone_point("grow", u, v)
  out = []
  for t in range(L.RACK_TIERS):
    z = L.RACK_BASE_Z + t * L.RACK_PITCH + L.RACK_PITCH + BAR_DZ - BOARD_HALF
    out.append((x, y, z))
  return out, L.zone_yaw("grow")


def _glow_mesh(tiers) -> tuple[np.ndarray, np.ndarray]:
  """Two-sided light pools (rack-local: x across, y along) lying just above each tier's trays."""
  hl, hw = (L.RACK_LEN - 0.30) / 2, L.RACK_DEPTH / 2 - 0.08
  verts, faces = [], []
  for t in range(len(tiers)):
    z0 = L.RACK_BASE_Z + t * L.RACK_PITCH + 0.035
    o = len(verts)
    verts += [(-hw, -hl, z0), (hw, -hl, z0), (hw, hl, z0), (-hw, hl, z0)]
    faces += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
  f = np.array(faces)
  return np.array(verts, float), np.vstack([f, f[:, ::-1]])


def _qz(a: float) -> list[float]:
  return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def add_grow_lights(spec: mujoco.MjSpec, world, carousel_hubs=()) -> dict:
  """Adds LED chip meshes and RGB light rigs. Returns the names it made (for tests)."""
  made = {"chips": [], "lights": [], "glows": []}
  for c, rgb in zip(CHANNELS, CH_RGB):
    mt = spec.add_material(name=f"gl_chip_{c}")
    mt.rgba = [*rgb, 1.0]                   # pure colour: with emission 25 any other channel clamps to white
    mt.emission = 25.0                      # >1 makes the chips glow in the web viewer (5x brighter, David 2026-12-06)
    mt.specular = 0.0
    gl = spec.add_material(name=f"gl_glow_{c}")
    gl.rgba = [*GLOW_RGB[CHANNELS.index(c)], GLOW_ALPHA]
    gl.emission = 12.0
    gl.specular = 0.0
    gl.shininess = 0.0
  ln = L.RACK_LEN - 0.30 - 0.06
  nchip = int(ln / CHIP_PITCH)
  vs = (np.arange(nchip) - (nchip - 1) / 2) * CHIP_PITCH
  for ri in range(len(L.GROW_RACKS)):
    tiers, yaw = rack_tiers(ri)
    x0, y0, _ = tiers[0]
    for ci, c in enumerate(CHANNELS):
      pts = []
      for (_, _, zb) in tiers:
        for su in BAR_SU:
          for vv in vs:
            pts.append((su + ROW_DU[ci], vv, zb))
      pts = np.array(pts)
      verts, faces = _chip_mesh(pts)
      me = spec.add_mesh(name=f"gl_chips{ri}{c}")
      me.uservert = verts.ravel().tolist()
      me.userface = faces.ravel().astype(int).tolist()
      me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
      b = world.add_body(name=f"gl_chips{ri}{c}", pos=[x0, y0, 0.0], quat=_qz(yaw), mocap=True)
      b.add_geom(name=f"gl_chips{ri}{c}_g", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=me.name, material=f"gl_chip_{c}",
                 contype=0, conaffinity=0, group=1, mass=0.0)
      made["chips"].append(b.name)
      gv, gf = _glow_mesh(tiers)
      gm = spec.add_mesh(name=f"gl_glow{ri}{c}")
      gm.uservert = gv.ravel().tolist()
      gm.userface = gf.ravel().astype(int).tolist()
      gm.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
      for k in range(GLOW_STEPS):
        gb = world.add_body(name=f"gl_glow{ri}{c}{k}", pos=[x0, y0, 0.0], quat=_qz(yaw), mocap=True)
        gb.add_geom(name=f"gl_glow{ri}{c}{k}_g", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=gm.name,
                    material=f"gl_glow_{c}", contype=0, conaffinity=0, group=1, mass=0.0)
        made["glows"].append(gb.name)
      for t, (x, y, zb) in enumerate(tiers):
        lb = world.add_body(name=f"gl_lt{ri}_{t}{c}", pos=[x, y, zb - 0.01], mocap=True)
        lt = lb.add_light(name=f"gl_lt{ri}_{t}{c}", type=mujoco.mjtLightType.mjLIGHT_SPOT, dir=[0, 0, -1])
        lt.diffuse = [LIGHT_GAIN * v for v in CH_RGB[ci]]; lt.specular = [0.0, 0.0, 0.0]; lt.ambient = [0.0, 0.0, 0.0]
        lt.cutoff = SPOT_CUTOFF; lt.exponent = 1.0; lt.range = SPOT_RANGE
        lt.castshadow = False; lt.attenuation = [0.0, 0.0, 1.0 / (SPOT_H0 * SPOT_H0)]
        made["lights"].append(lt.name)
  for k, hub in enumerate(carousel_hubs):
    hx, hy, _ = hub.pos
    for ci, c in enumerate(CHANNELS):
      lb = world.add_body(name=f"gl_tw{k}{c}", pos=[hx, hy, 1.6], mocap=True)
      lt = lb.add_light(name=f"gl_tw{k}{c}", type=mujoco.mjtLightType.mjLIGHT_POINT)
      lt.diffuse = [LIGHT_GAIN * v for v in CH_RGB[ci]]; lt.specular = [0.0, 0.0, 0.0]; lt.ambient = [0.0, 0.0, 0.0]
      lt.range = TOWER_RANGE; lt.castshadow = False
      lt.attenuation = [0.0, 0.0, 1.0 / (0.62 * 0.62)]
      made["lights"].append(lt.name)
  return made


# -- runtime -------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class _Rig:
  mocap: int
  home: np.ndarray
  axis: np.ndarray          # unit vector the light is pulled back along to dim it


class GrowLights:
  """Holds the light settings, poses the chip and light mocap bodies, and reports growth rates.

  settings[g] = (intensity, r, g, b) for group g in GROUPS. Call set_group / pre_step from the sim thread."""

  def __init__(self, model: mujoco.MjModel) -> None:
    self.model = model
    self.settings: list[tuple[float, float, float, float]] = [DEFAULT] * len(GROUPS)
    self.dirty = True
    self.chips: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    self.rigs: dict[tuple[int, int], list[_Rig]] = {}
    self._tab_spot = _dist_table(SPOT_H0, SPOT_RANGE)
    self._tab_tower = _dist_table(0.62, TOWER_RANGE)

    def mid(name):
      b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
      return -1 if b < 0 else int(model.body_mocapid[b]), b

    for ri in range(4):
      for ci, c in enumerate(CHANNELS):
        m_, b = mid(f"gl_chips{ri}{c}")
        if m_ >= 0:
          self.chips[(ri, ci)] = (m_, model.body_pos[b].copy())
        lst = []
        for t in range(L.RACK_TIERS):
          m_, b = mid(f"gl_lt{ri}_{t}{c}")
          if m_ >= 0:
            lst.append(_Rig(m_, model.body_pos[b].copy(), np.array([0.0, 0.0, 1.0])))
        self.rigs[(ri, ci)] = lst
    for ci, c in enumerate(CHANNELS):
      lst = []
      for k in range(4):
        m_, b = mid(f"gl_tw{k}{c}")
        if m_ >= 0:
          lst.append(_Rig(m_, model.body_pos[b].copy(), np.array([0.0, 0.0, 1.0])))
      self.rigs[(4, ci)] = lst
    self.glows: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
    for ri in range(4):
      for ci, c in enumerate(CHANNELS):
        lst = []
        for k in range(GLOW_STEPS):
          m_, b = mid(f"gl_glow{ri}{c}{k}")
          if m_ >= 0:
            lst.append((m_, model.body_pos[b].copy()))
        self.glows[(ri, ci)] = lst
    self.ok = bool(self.chips)

  # settings ------------------------------------------------------------------------------------------------------
  def set_group(self, g: int, setting) -> None:
    s = tuple(float(np.clip(v, 0.0, 2.0 if k == 0 else 1.0)) for k, v in enumerate(setting))
    if s != self.settings[g]:
      self.settings[g] = s
      self.dirty = True

  def level(self, g: int, ci: int) -> float:
    i, *rgb = self.settings[g]
    return i * rgb[ci]

  def rate(self, g: int) -> float:
    return growth_rate(self.settings[g])

  def rate_avg(self) -> float:
    return float(np.mean([self.rate(g) for g in range(len(GROUPS))]))

  # posing --------------------------------------------------------------------------------------------------------
  def _pull(self, lvl: float, tab) -> float | None:
    """Extra distance for a light level (>1 is brighter: the light moves closer), None = off."""
    if lvl <= 0.01:
      return None
    if lvl >= 1.0:
      # closer than home: inverse square without the window (stays under the bar, max 45 % closer)
      return -min(0.45 * SPOT_H0, SPOT_H0 * (1.0 - 1.0 / math.sqrt(lvl)))
    lv, ds = tab
    return float(np.interp(lvl, lv, ds))

  def apply(self, data: mujoco.MjData) -> None:
    for (g, ci), rigs in self.rigs.items():
      lvl = self.level(g, ci)
      d = self._pull(lvl, self._tab_tower if g == 4 else self._tab_spot)
      for rg in rigs:
        if d is None:
          data.mocap_pos[rg.mocap] = [rg.home[0], rg.home[1], PARK_Z]
        else:
          data.mocap_pos[rg.mocap] = rg.home + rg.axis * d
    for (ri, ci), (m_, home) in self.chips.items():
      lvl = min(1.0, self.level(ri, ci))
      # the dome sinks into the bar: visible height = level * CHIP_R; fully hidden (+1 mm) when off
      sink = CHIP_R * (1.0 - lvl) + (0.001 if lvl <= 0.01 else 0.0)
      data.mocap_pos[m_] = home + np.array([0.0, 0.0, sink])
    for (ri, ci), lst in self.glows.items():
      n = int(np.clip(round(self.level(ri, ci) * GLOW_STEPS / 2), 0, GLOW_STEPS))
      for k, (m_, home) in enumerate(lst):
        data.mocap_pos[m_] = home if k < n else [home[0], home[1], PARK_Z]
    self.dirty = False

  def pre_step(self, data: mujoco.MjData) -> None:
    if self.ok and self.dirty:
      self.apply(data)

  def initialize_pose(self, data: mujoco.MjData) -> None:
    if self.ok:
      self.apply(data)

  def snapshot(self) -> dict:
    return {
        "groups": GROUPS,
        "settings": tuple(self.settings),
        "ppfd": tuple(ppfd(s) for s in self.settings),
        "dli": tuple(dli(s) for s in self.settings),
        "rate": tuple(self.rate(g) for g in range(len(GROUPS))),
    }
