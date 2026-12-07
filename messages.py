"""Shared Studio messages between sim_plugin.py and viewer_plugin.py."""

from __future__ import annotations

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class FarmConfig(messages.Snapshot):
  """UI -> sim: live farm operating parameters and randomization config."""

  seed: int = 42
  conveyor_speed: float = 0.18  # Main grading/packing belt speed (m/s).
  transfer_speed: float = 0.14  # Propagation -> NFT transfer belt speed (m/s).
  wash_speed: float = 0.14  # Wash tunnel belt speed (m/s).
  plug_defect_rate: float = 0.35  # Fraction of defective/empty seed plugs.
  ripe_ratio: float = 0.65  # Fraction of ripe vs unripe fruiting crops.
  bruise_threshold_n: float = 10.0  # Max contact force before bruising (N).
  paused_autonomy: bool = False  # Pause robot state machines while physics runs.
  rebuild_requested: bool = False  # Rebuild randomized episode when True.


@dataclasses.dataclass(frozen=True)
class PerturbationEvent(messages.Event):
  """UI -> sim: inject a physical perturbation into the running facility."""

  kind: str = ""  # "spawn_bruised_batch" | "trigger_turnaround" | "jolt_vines" | "reset_episode"


@dataclasses.dataclass(frozen=True)
class CameraSelectSnapshot(messages.Snapshot):
  """UI -> sim: which station camera feeds to stream to the Studio panel."""

  primary_cam: str = "cam_harvest_head"
  secondary_cam: str = "cam_grade_qc"
  stream_enabled: bool = True


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: bake current Python MjSpec to scene.xml."""


@dataclasses.dataclass(frozen=True)
class CameraFeedSnapshot(messages.Snapshot):
  """sim -> UI: latest-wins rendered station camera thumbnails (RGB uint8 bytes)."""

  primary_name: str = ""
  primary_w: int = 0
  primary_h: int = 0
  primary_rgb: bytes = b""
  secondary_name: str = ""
  secondary_w: int = 0
  secondary_h: int = 0
  secondary_rgb: bytes = b""


@dataclasses.dataclass(frozen=True)
class FarmTelemetry(messages.Snapshot):
  """sim -> UI: live production, QC, bruising, and fleet status metrics."""

  sim_time: float = 0.0
  seed: int = 42
  conveyor_speed: float = 0.18
  # Yield & QC counters
  plugs_loaded: int = 0
  plugs_culled: int = 0
  trays_transferred: int = 0
  seedlings_transplanted: int = 0
  lettuce_respaced: int = 0
  lettuce_harvested: int = 0
  leaves_pruned: int = 0
  flowers_pollinated: int = 0
  fruits_harvested_ripe: int = 0
  fruits_unripe_preserved: int = 0
  fruits_out_of_reach: int = 0
  produce_rejected_qc: int = 0
  produce_packed_grade_a: int = 0
  clamshells_closed: int = 0
  clamshells_palletized: int = 0
  crates_dispatched: int = 0
  clamshells_replenished: int = 0
  trays_washed_returned: int = 0
  # Safety & bruise metrics
  bruised_count: int = 0
  max_produce_force_n: float = 0.0
  min_humanoid_dist_m: float = 2.0
  collision_avoidance_events: int = 0
  # Station state strings (for live fleet table)
  station_states: tuple[tuple[str, str], ...] = ()
  # Rolling plot series (timestamps, yield, rejects, bruises)
  hist_t: tuple[float, ...] = ()
  hist_yield: tuple[float, ...] = ()
  hist_reject: tuple[float, ...] = ()
  hist_bruise: tuple[float, ...] = ()
  hist_peak_force: tuple[float, ...] = ()


@dataclasses.dataclass(frozen=True)
class GrowLightConfig(messages.Snapshot):
  """UI -> sim: grow-light settings, one (intensity 0..2, r, g, b 0..1) per growlights.GROUPS entry."""

  settings: tuple[tuple[float, float, float, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class GrowLightTelemetry(messages.Snapshot):
  """sim -> UI: live grow-light levels and the growth they give (growlights.py)."""

  settings: tuple[tuple[float, float, float, float], ...] = ()
  ppfd: tuple[float, ...] = ()        # µmol/m²/s at the plants, per group
  dli: tuple[float, ...] = ()         # mol/m²/day over a 16 h photoperiod
  rate: tuple[float, ...] = ()        # growth speed relative to the default light (1.0)
  lab_rate: float = 1.0               # Growth Lab bench growth speed
  tray_growth: float = 0.0            # rack A tray: 0 = seedlings, 1 = grown heads
  tray_stage: str = "waiting"


@dataclasses.dataclass(frozen=True)
class FarmLive(messages.Snapshot):
  """sim -> UI: the living farm's running totals, pipeline, robots, events and batch traces (production.LiveStats)."""

  sim_time: float = 0.0
  items: int = 0                       # produce items made so far (heads cut + items picked and packed in the core)
  kilograms: float = 0.0
  per_hour: float = 0.0
  crates_packed: int = 0
  crates_hauled: int = 0
  rover_trips: int = 0
  stock: int = 0                       # crates at the dock waiting for the rover
  pallet: int = 0
  rover: str = ""
  batches_done: int = 0                # batches traced all the way from seed to rover
  rounds: int = 0
  core_cycles: int = 0
  pipeline: tuple[tuple[str, str, float, str], ...] = ()      # stage, what is happening, progress 0..1, counters
  robots: tuple[tuple[str, str], ...] = ()
  events: tuple[tuple[float, str, str], ...] = ()             # time, kind, text (newest last)
  batches: tuple[tuple[int, tuple[float, ...]], ...] = ()     # batch, time each flow.Ledger.STAGES step was reached (-1 = not yet)
  hist_t: tuple[float, ...] = ()
  hist_items: tuple[float, ...] = ()
  hist_hauled: tuple[float, ...] = ()
