"""Master plan for RoboFarm One, "the indoor farm of the future".

Pure-Python layout constants shared by the Blender asset builder
(`blender/build_campus.py`) and the MuJoCo scene builder (`campus.py`).
No bpy / mujoco imports here on purpose.

The campus is a circular geodesic dome. The existing 12-robot "Robot Works"
core sits in the middle. Around it runs a ring promenade ("The Loop") that
visitors follow CLOCKWISE through eight numbered lifecycle zones, starting
and ending at the West entrance:

    1 SEED -> 2 PROPAGATE -> 3 GROW -> 4 CARE -> [R RESET] -> 5 HARVEST
      -> 6 PACK -> 7 STORE & SHIP -> 8 HARVEST HALL

World frame: Z up, +X east, +Y north. Angles in degrees, CCW from +X.
"""
from __future__ import annotations

import dataclasses
import math

# ----------------------------------------------------------------------------
# Dome + rings (metres)
# ----------------------------------------------------------------------------
DOME_BASE_R = 23.0       # footprint radius of the main dome
DOME_HEIGHT = 13.6       # apex height above floor
DOME_KNEE_Z = 1.1        # height of the concrete ring wall the glass sits on
DOME_SUBDIV = 4          # icosphere subdivision level for the geodesic frame
OCULUS_R = 3.2           # ring skylight at the apex

CORE_HALF_X = 5.2        # "Robot Works" core pad half extents
CORE_HALF_Y = 3.4
LOOP_R_IN = 7.2          # ring promenade ("The Loop")
LOOP_R_OUT = 9.2
ZONE_R_IN = 9.5          # lifecycle zone wedges
ZONE_R_OUT = 19.6
PLANTER_R_IN = 20.2      # perimeter living wall / planter
ZONE_R_MID = 0.5 * (ZONE_R_IN + ZONE_R_OUT)


@dataclasses.dataclass(frozen=True)
class Zone:
  key: str
  number: str            # label shown on signs ("1".."8", "R", "i")
  title: str             # big sign text
  subtitle: str          # small sign text
  theta: float           # wedge centre angle (deg)
  span: float            # wedge angular width (deg)
  color: tuple[float, float, float]   # accent colour (linear-ish sRGB 0..1)
  tasks: tuple[str, ...]  # robot tasks listed on the totem


ZONES: tuple[Zone, ...] = (
    Zone("entrance", "i", "ROBOFARM ONE", "THE INDOOR FARM OF THE FUTURE", 180.0, 20.0,
         (0.93, 0.93, 0.90), ("START HERE", "FOLLOW THE LOOP CLOCKWISE")),
    Zone("seed", "1", "SEED", "VAULT + GERMINATION", 150.0, 36.0,
         (0.96, 0.76, 0.18), ("GANTRY SEEDER SOWS TRAYS", "GERMINATION CHAMBERS")),
    Zone("propagate", "2", "PROPAGATE", "SEEDLING NURSERY", 113.0, 36.0,
         (0.62, 0.84, 0.22), ("PLUG LOADING + CAMERA QC", "MISTING BOOM")),
    Zone("grow", "3", "GROW", "VERTICAL RACKS + TOWERS", 72.0, 44.0,
         (0.13, 0.66, 0.36), ("TRANSPLANT + RE-SPACE", "RACK SHUTTLE LIFT", "TOWER CAROUSEL")),
    Zone("care", "4", "CARE", "HIGH-WIRE VINE HOUSE", 30.0, 38.0,
         (0.10, 0.66, 0.66), ("PRUNE + POLLINATE", "POLLINATOR DRONES", "SCOUT PATROL")),
    Zone("reset", "R", "RESET", "WATER / NUTRIENTS / TRAY WASH", 0.0, 20.0,
         (0.20, 0.52, 0.90), ("TRAY WASH + RETURN", "UV-C ROBOT", "WATER RECYCLING")),
    Zone("harvest", "5", "HARVEST", "BERRY TABLES + PICK ROWS", -30.0, 38.0,
         (0.90, 0.22, 0.24), ("SELECTIVE RIPE PICKING", "HARVEST PORTER")),
    Zone("pack", "6", "PACK", "WASH / GRADE / PACK HOUSE", -72.0, 44.0,
         (0.95, 0.50, 0.14), ("BELT QC REJECT", "CLAMSHELL PACKING", "CRATE FILLING")),
    Zone("store", "7", "STORE + SHIP", "COLD CHAIN + DISPATCH", -113.0, 36.0,
         (0.36, 0.42, 0.86), ("CRATE RUNNER", "ROBOT FORKLIFT")),
    Zone("hall", "8", "HARVEST HALL", "TODAY'S HARVEST ON SHOW", -150.0, 36.0,
         (0.72, 0.36, 0.78), ("HARVEST EXPRESS CONVEYOR", "FRESH MARKET DISPLAY")),
)
ZONE_BY_KEY = {z.key: z for z in ZONES}

# Stations of the central Robot Works core (label on the floor next to each cell)
CORE_STATIONS: tuple[tuple[str, str, float, float], ...] = (
    ("S1", "PLUG LOADING + QC", -3.55, 3.05),
    ("S2", "TRANSPLANT + RE-SPACE", -1.30, 3.05),
    ("S3", "PRUNE + POLLINATE", 0.75, 3.05),
    ("S6B", "TRAY WASH", 2.75, 3.05),
    ("S4", "RIPE HARVEST", 2.85, -3.05),
    ("S5", "GRADE + PACK", 0.60, -3.05),
    ("S6A", "COLD DOCK", -3.25, -3.05),
)


def polar(r: float, theta_deg: float) -> tuple[float, float]:
  t = math.radians(theta_deg)
  return (r * math.cos(t), r * math.sin(t))


def zone_frame(zone: Zone | str) -> tuple[float, float, float]:
  """Returns (cx, cy, yaw) of a zone's local frame.

  Local +Y points radially OUTWARD (away from the dome centre) and local +X
  points along the Loop in the CLOCKWISE (visitor travel) direction.
  """
  z = ZONE_BY_KEY[zone] if isinstance(zone, str) else zone
  cx, cy = polar(ZONE_R_MID, z.theta)
  yaw = math.radians(z.theta) - math.pi / 2.0
  return (cx, cy, yaw)


def zone_point(zone: Zone | str, u: float, v: float) -> tuple[float, float]:
  """Maps zone-local (u along clockwise travel, v radially outward) to world XY."""
  cx, cy, yaw = zone_frame(zone)
  c, s = math.cos(yaw), math.sin(yaw)
  return (cx + c * u - s * v, cy + s * u + c * v)


def zone_yaw(zone: Zone | str, local_yaw: float = 0.0) -> float:
  return zone_frame(zone)[2] + local_yaw


# ----------------------------------------------------------------------------
# Zone furniture positions (zone-local u, v metres) shared by Blender + MuJoCo
# ----------------------------------------------------------------------------
# 3 GROW: four 6-tier racks (long axis radial) in two pairs around shuttle aisles
RACK_LEN, RACK_DEPTH, RACK_TIERS, RACK_PITCH, RACK_BASE_Z = 4.8, 0.9, 6, 0.62, 0.45
RACK_HEIGHT = RACK_BASE_Z + RACK_TIERS * RACK_PITCH + 0.15
GROW_RACKS = ((-4.0, 1.2), (-1.9, 1.2), (1.9, 1.2), (4.0, 1.2))
GROW_SHUTTLE_AISLES = (-2.95, 2.95)          # u of the two shuttle lift aisles
GROW_CAROUSELS = ((-2.1, -3.3), (2.1, -3.3))
# 4 CARE: high-wire vine rows (long axis radial)
VINE_ROWS_U = (-3.3, -1.1, 1.1, 3.3)
VINE_V0, VINE_V1, VINE_WIRE_Z, VINE_GUTTER_Z = -2.6, 3.6, 3.5, 0.75
VINE_CROPS = ("tomato", "cucumber", "pepper", "tomato")
CARE_CART_U = 0.0                             # rail cart aisle
CARE_DRONE_AISLES = (-2.2, 2.2)
# 1 SEED
SEED_LINE = (0.0, -2.3, 4.2, 0.9, 0.9)        # u, v, length(u), width(v), top z
SEED_VAULT = (2.0, 2.0, 2.1)                  # u, v, radius
SEED_CHAMBERS = ((-3.5, 2.9), (-2.2, 2.9), (-0.9, 2.9))
# 2 PROPAGATE
NURSERY_BENCH_U = (-2.4, 0.0, 2.4)
NURSERY_V0, NURSERY_V1, NURSERY_BENCH_W, NURSERY_TOP_Z = -3.0, 2.6, 1.5, 0.85
NURSERY_BOOM_Z = 2.2
# 5 HARVEST
BERRY_ROWS_U = (-3.0, -1.0, 1.0, 3.0)
BERRY_V0, BERRY_V1, BERRY_GUTTER_Z = -2.4, 3.4, 1.25
# 7 STORE + SHIP
COLD_ROOM = (-2.4, 1.4, 4.4, 4.8, 3.6)        # u, v, size u, size v, height
FORKLIFT_LANE_U = 1.3
FORKLIFT_PICK_V, FORKLIFT_DROP_V = -1.6, 6.2
# 8 HARVEST HALL
HALL_CENTER = (0.0, 1.2)
HALL_CANOPY_R = 3.9
# Harvest Express conveyor: cold dock (core) -> Harvest Hall arrivals
EXPRESS_START = (-4.12, -1.65)
EXPRESS_LEN = 7.3
EXPRESS_DIR_DEG = math.degrees(math.atan2(EXPRESS_START[1], EXPRESS_START[0]))   # radially outward
EXPRESS_TOP_Z = 0.78
EXPRESS_WIDTH = 0.52


def express_point(s: float) -> tuple[float, float]:
  """World XY at distance s along the Harvest Express conveyor."""
  a = math.radians(EXPRESS_DIR_DEG)
  return (EXPRESS_START[0] + s * math.cos(a), EXPRESS_START[1] + s * math.sin(a))
