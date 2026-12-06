"""Fine mist under the nursery misting boom (visual effect only).

Each active nozzle owns a handful of droplet clusters (mocap bodies carrying a tiny droplet mesh) and soft translucent
haze puffs. They leave the nozzle, fan out into a cone, slow down as they drift onto the plants, then start again.
Puffs cannot change size, so small, medium and large puffs each cycle through their own height band of the plume. The boom sprays on its
outward pass and is dry on the way back. Nothing here collides or weighs anything; it does not touch the physics.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import campus_layout as L

N_NOZZLES = 15
N_VARIANTS = 4           # droplet cluster meshes in the fleet pack (mist_puff0..3)
LIFE = 1.15              # seconds from nozzle to canopy
FALL = 1.02              # metres dropped over a life
CONE = math.tan(math.radians(21.0))
BOOM_PERIOD = 28.0       # same sweep as FleetController (out for half the period, back for the other half)
NOZZLE_DROP = 0.16       # nozzle tip below the boom rails


def boom_span() -> float:
  return (L.NURSERY_BENCH_U[-1] - L.NURSERY_BENCH_U[0]) + L.NURSERY_BENCH_W + 0.5


def nozzle_u(k: int) -> float:
  span = boom_span()
  return -span / 2 + 0.3 + k * (span - 0.6) / (N_NOZZLES - 1)


def active_nozzles() -> list[int]:
  """Nozzles that hang over a bench; the ones over the aisles stay shut."""
  return [k for k in range(N_NOZZLES) if any(abs(nozzle_u(k) - bu) < L.NURSERY_BENCH_W / 2 for bu in L.NURSERY_BENCH_U)]


def boom_v(t):
  """Commanded boom position along the benches at time t (matches FleetController)."""
  return L.NURSERY_V0 + (L.NURSERY_V1 - L.NURSERY_V0) * (0.5 - 0.5 * np.cos(2.0 * np.pi * (t % BOOM_PERIOD) / BOOM_PERIOD))


def spraying(t):
  ph = (t % BOOM_PERIOD) / BOOM_PERIOD
  return (ph > 0.03) & (ph < 0.47)


# (name, clusters per nozzle, start and end of the slice of a droplet's life it covers, haze puff half-sizes or None for droplets)
LAYERS = (
    ("d", 10, 0.00, 1.00, None),                       # droplet clusters: the whole way down
    ("a", 5, 0.03, 0.26, (0.035, 0.035, 0.075)),      # haze: tight plume at the nozzle
    ("b", 5, 0.26, 0.60, (0.095, 0.095, 0.115)),      # widening
    ("c", 5, 0.60, 1.00, (0.165, 0.165, 0.120)),      # soft cloud settling on the plants
)


def add_mist(spec: mujoco.MjSpec, world, mesh_names: list[str], droplet_mat: str, haze_mat: str) -> int:
  """Adds the parked droplet clusters and haze puffs. `mesh_names` are the droplet cluster meshes (cycled)."""
  n = 0
  rng = np.random.default_rng(23)
  for k in active_nozzles():
    for name, count, _, _, size in LAYERS:
      for j in range(count):
        a = rng.uniform(0, 2 * math.pi)
        b = world.add_body(name=f"mist_{name}{k}_{j}", pos=[0, 0, -1.0], quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)], mocap=True)
        kw = dict(mass=0.0, contype=0, conaffinity=0, group=1)
        if size is not None:
          sc = rng.uniform(0.85, 1.15)
          for q, shell in enumerate((1.0, 0.72, 0.46)):       # nested shells: dense in the middle, fading at the edge
            b.add_geom(name=f"mist_{name}{k}_{j}_g{q}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[v * sc * shell for v in size], material=haze_mat, **kw)
        elif mesh_names:
          b.add_geom(name=f"mist_{name}{k}_{j}_g", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_names[n % len(mesh_names)], material=droplet_mat, **kw)
        else:
          b.add_geom(name=f"mist_{name}{k}_{j}_g", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.006], material=droplet_mat, **kw)
        n += 1
  return n


class MistFX:
  def __init__(self, model: mujoco.MjModel) -> None:
    ids, us, t0s, t1s, fill, ph = [], [], [], [], [], []
    rng = np.random.default_rng(29)
    for k in active_nozzles():
      for name, count, f0, f1, size in LAYERS:
        for j in range(count):
          b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"mist_{name}{k}_{j}")
          if b < 0:
            continue
          ids.append(int(model.body_mocapid[b])); us.append(nozzle_u(k)); t0s.append(f0 * LIFE); t1s.append(f1 * LIFE)
          fill.append(1.0 if size is None else 0.55)             # haze puffs stay nearer the axis (they have width of their own)
          ph.append((j + rng.uniform(0, 1)) / count)
    self.ok = bool(ids)
    if not self.ok:
      return
    n = len(ids)
    self.ids = np.array(ids)
    self.u = np.array(us)
    self.t0, self.span = np.array(t0s), np.array(t1s) - np.array(t0s)
    self.phase = np.array(ph) * self.span
    self.ang = rng.uniform(0, 2 * math.pi, n)
    self.rad = np.sqrt(rng.uniform(0.02, 1.0, n)) * np.array(fill)
    self.wob = rng.uniform(0, 2 * math.pi, n)
    cx, cy, yaw = L.zone_frame("propagate")
    self.c, self.s, self.cx, self.cy = math.cos(yaw), math.sin(yaw), cx, cy
    self.z0 = L.NURSERY_BOOM_Z - NOZZLE_DROP
    self.dt = model.opt.timestep
    self.nh = int(LIFE / self.dt) + 3
    self.hv = np.full(self.nh, L.NURSERY_V0)        # where the boom was (its own position reading) over the last LIFE seconds
    self.hon = np.zeros(self.nh, bool)              # and whether it was spraying
    self.head = 0
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "boom_v")
    self.qadr = int(model.jnt_qposadr[j]) if j >= 0 else -1

  def pre_step(self, data: mujoco.MjData, extra_spray: bool = False) -> None:
    if not self.ok:
      return
    t = float(data.time)
    self.head = (self.head + 1) % self.nh
    self.hv[self.head] = data.qpos[self.qadr] if self.qadr >= 0 else boom_v(t)
    self.hon[self.head] = bool(spraying(t)) or extra_spray
    age = self.t0 + (t + self.phase) % self.span          # time since this bit of mist left the nozzle
    idx = (self.head - np.minimum((age / self.dt).astype(int), self.nh - 1)) % self.nh
    on = self.hon[idx]
    f = age / LIFE
    s = FALL * (1.0 - np.exp(-2.4 * f)) / (1.0 - math.exp(-2.4))      # fast out of the nozzle, slowing to a drift
    r = CONE * s * self.rad
    du = r * np.cos(self.ang) + 0.015 * np.sin(5.0 * t + self.wob) * f
    dv = r * np.sin(self.ang) + 0.015 * np.cos(4.3 * t + self.wob) * f
    u = self.u + du
    v = self.hv[idx] + dv
    pos = data.mocap_pos
    pos[self.ids, 0] = np.where(on, self.cx + self.c * u - self.s * v, 0.0)
    pos[self.ids, 1] = np.where(on, self.cy + self.s * u + self.c * v, 0.0)
    pos[self.ids, 2] = np.where(on, self.z0 - s, -1.0)
