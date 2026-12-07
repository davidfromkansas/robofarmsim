"""Farm Live: a game-style stats panel for the living farm (Dear ImGui window, viewer side).

Shows what the farm has made so far, what every stage of the pipeline is doing right now, where each batch is on
its way from seed to the cargo rover, what the robots are busy with, and a feed of the latest events. All of it
comes from messages.FarmLive (production.LiveStats on the sim side); the panel has no controls: nobody needs to
do anything for the farm to run.
"""
from __future__ import annotations

import numpy as np

STAGE_LABELS = ("Sown", "Nursery", "Ready", "Rack", "Cut", "Packed", "Pallet", "Dock", "Hauled")
STAGE_COLORS = {"Seed": (0.55, 0.78, 0.30), "Nursery": (0.30, 0.80, 0.55), "Grow": (0.85, 0.40, 0.85), "Care": (0.35, 0.70, 0.95),
                "Harvest": (0.95, 0.35, 0.30), "Pack": (0.95, 0.55, 0.15), "Store + Ship": (0.40, 0.50, 0.95), "Mars haul": (0.90, 0.45, 0.25)}
KIND_COLORS = dict(seed=(0.55, 0.78, 0.30), nursery=(0.30, 0.80, 0.55), grow=(0.85, 0.40, 0.85), care=(0.35, 0.70, 0.95),
                   harvest=(0.95, 0.35, 0.30), pack=(0.95, 0.55, 0.15), store=(0.45, 0.55, 0.98), dock=(0.45, 0.55, 0.98),
                   rover=(0.95, 0.50, 0.25), core=(0.70, 0.72, 0.76))


def clock(t: float) -> str:
  """Farm clock: one sim second shows as one farm minute (the crops are time-lapsed), starting at 06:00 on day 1."""
  mins = 6 * 60 + int(t)
  return f"Day {1 + mins // 1440}  {mins % 1440 // 60:02d}:{mins % 60:02d}"


class FarmHud:
  WINDOW = "Farm Live###RoboFarmLive"
  WIDTH = 440.0

  def __init__(self) -> None:
    self.open = True
    self.live = None
    self._placed = False

  def on_live(self, snap) -> None:
    self.live = snap

  # -- helpers ---------------------------------------------------------------------------------------------------
  @staticmethod
  def _colored(imgui, rgb, text: str) -> None:
    if hasattr(imgui, "TextColored"):
      try:
        imgui.TextColored(imgui.Vec4(rgb[0], rgb[1], rgb[2], 1.0), text)
        return
      except Exception:
        pass
    imgui.TextUnformatted(text)

  @staticmethod
  def _scale(imgui, s: float) -> None:
    if hasattr(imgui, "SetWindowFontScale"):
      try:
        imgui.SetWindowFontScale(s)
      except Exception:
        pass

  def _big(self, imgui, value: str, label: str, rgb) -> None:
    self._scale(imgui, 1.7)
    self._colored(imgui, rgb, value)
    self._scale(imgui, 1.0)
    imgui.TextDisabled(label)

  # -- sections --------------------------------------------------------------------------------------------------
  def _totals(self, imgui, s) -> None:
    flags = int(imgui.TableFlags.SizingStretchSame)
    if imgui.BeginTable("##fl_totals", 4, flags):
      imgui.TableNextRow()
      for value, label, rgb in ((f"{s.items:,}", "items grown", (0.45, 0.90, 0.45)), (f"{s.kilograms:,.1f} kg" if s.kilograms < 100 else f"{s.kilograms:,.0f} kg", "produce", (0.45, 0.90, 0.45)),
                                (f"{s.crates_packed}", "crates packed", (0.95, 0.60, 0.20)), (f"{s.crates_hauled}", "crates hauled", (0.95, 0.50, 0.25))):
        imgui.TableNextColumn()
        self._big(imgui, value, label, rgb)
      imgui.EndTable()
    imgui.TextDisabled(f"{clock(s.sim_time)}   |   {s.per_hour:,.0f} items per hour   |   {s.batches_done} batch{'es' if s.batches_done != 1 else ''} seed-to-rover")

  def _pipeline(self, imgui, s) -> None:
    imgui.SeparatorText("Pipeline")
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.RowBg)
    if not imgui.BeginTable("##fl_pipe", 3, flags):
      return
    imgui.TableSetupColumn("Stage", 0, 0.9)
    imgui.TableSetupColumn("Now", 0, 2.2)
    imgui.TableSetupColumn("So far", 0, 1.9)
    for name, what, prog, count in s.pipeline:
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      self._colored(imgui, STAGE_COLORS.get(name, (0.8, 0.8, 0.8)), name)
      imgui.TableNextColumn()
      imgui.ProgressBar(min(1.0, max(0.0, float(prog))), (-1, 0), what)
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted(count)
    imgui.EndTable()

  def _dock(self, imgui, s) -> None:
    imgui.SeparatorText("Dispatch dock")
    imgui.AlignTextToFramePadding()
    imgui.TextUnformatted("Stock waiting")
    imgui.SameLine(130)
    imgui.ProgressBar(min(1.0, s.stock / 3.0), (-1, 0), f"{s.stock} of 3 crates")
    imgui.SetItemTooltip("Crates pile up at the dock. When there are enough, the cargo rover\nhauls them away and comes back empty.")
    imgui.TextUnformatted("Cargo rover")
    imgui.SameLine(130)
    self._colored(imgui, KIND_COLORS["rover"], f"{s.rover}  |  {s.rover_trips} trip{'s' if s.rover_trips != 1 else ''}")

  def _batches(self, imgui, s) -> None:
    imgui.SeparatorText("Batches: seed to rover")
    if not s.batches:
      imgui.TextDisabled("The first batch is on the seeding line...")
      return
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.BordersInnerV)
    if not imgui.BeginTable("##fl_batches", len(STAGE_LABELS) + 1, flags):
      return
    imgui.TableSetupColumn("#", 0, 0.7)
    for h in STAGE_LABELS:
      imgui.TableSetupColumn(h, 0, 1.0)
    imgui.TableHeadersRow()
    for b, times in s.batches:
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.TextUnformatted(f"{b}")
      last = max((i for i, t in enumerate(times) if t >= 0.0), default=-1)
      for i, t in enumerate(times):
        imgui.TableNextColumn()
        if t >= 0.0:
          self._colored(imgui, (0.95, 0.55, 0.20) if i == last and i < len(times) - 1 else (0.40, 0.88, 0.45), "done" if i != last or i == len(times) - 1 else "here")
          imgui.SetItemTooltip(f"Batch {b}: {STAGE_LABELS[i].lower()} at {clock(t)}")
        else:
          imgui.TextDisabled("-")
    imgui.EndTable()
    imgui.TextDisabled("Batches 1-3 were already growing on the bench when the farm started.")

  def _robots(self, imgui, s) -> None:
    imgui.SeparatorText("Robots at work")
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.RowBg)
    if imgui.BeginTable("##fl_robots", 2, flags):
      imgui.TableSetupColumn("Robot", 0, 1.0)
      imgui.TableSetupColumn("Doing", 0, 1.8)
      for name, what in s.robots:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.TextUnformatted(name)
        imgui.TableNextColumn()
        idle = what in ("Standing by", "Checking shelves", "") or what.startswith("Waiting")
        if idle:
          imgui.TextDisabled(what or "Standing by")
        else:
          self._colored(imgui, (0.40, 0.88, 0.45), what)
      imgui.EndTable()

  def _chart(self, imgui, implot, s) -> None:
    if implot is None or len(s.hist_t) < 2:
      return
    imgui.SeparatorText("Output over time")
    xs = np.asarray(s.hist_t, dtype=np.float64) / 60.0
    ys = np.asarray(s.hist_items, dtype=np.float64)
    yh = np.asarray(s.hist_hauled, dtype=np.float64)
    try:
      if implot.BeginPlot("###FarmLiveOutput", (-1, 130)):
        implot.SetupAxes("Minutes", "")
        implot.SetupAxisLimits(implot.Axis.X1, float(xs[0]), max(float(xs[-1]), 1.0), implot.Cond.Always)
        implot.SetupAxisLimits(implot.Axis.Y1, 0.0, max(10.0, float(ys.max()) * 1.15), implot.Cond.Always)
        implot.PlotLine("Items grown", xs, ys)
        implot.PlotLine("Crates hauled", xs, yh)
        implot.EndPlot()
    except Exception:
      pass

  def _events(self, imgui, s) -> None:
    imgui.SeparatorText("Latest")
    if not s.events:
      imgui.TextDisabled("Nothing yet.")
      return
    for t, kind, text in reversed(s.events[-7:]):
      imgui.TextDisabled(clock(t)[-5:])
      imgui.SameLine(52)
      self._colored(imgui, KIND_COLORS.get(kind, (0.8, 0.8, 0.8)), text)

  # -- window ----------------------------------------------------------------------------------------------------
  def draw(self, imgui, viewer, implot=None, left: float = 0.0) -> None:
    if not self.open:
      return
    if not self._placed:
      self._placed = True
      w = imgui.GetIO().DisplaySize.x
      x = min(max(left + 16.0, 8.0), max(8.0, w - self.WIDTH - 8.0))
      imgui.SetNextWindowPos((x, 48), imgui.Cond.FirstUseEver)
      imgui.SetNextWindowSize((min(self.WIDTH, max(300.0, w - 16.0)), 760), imgui.Cond.FirstUseEver)
    expanded, self.open = imgui.Begin(self.WINDOW, self.open)
    try:
      if not expanded:
        return
      s = self.live
      if s is None:
        imgui.TextDisabled("Waiting for the farm...")
        return
      self._totals(imgui, s)
      self._pipeline(imgui, s)
      self._dock(imgui, s)
      self._batches(imgui, s)
      self._robots(imgui, s)
      self._events(imgui, s)
      self._chart(imgui, implot, s)
    finally:
      imgui.End()
