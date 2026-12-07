"""Grow Lights panel: a Dear ImGui right-side pane (docked as a tab of Studio's Inspector pane).

Shows the live light level of every grow-light group (racks A-D, towers): colour mix, intensity, photon flux at the
plants (PPFD), daily light integral (DLI) and the growth speed it gives, and lets the user change the intensity and
the red / green / blue mix of one group or all of them. Settings go to the sim as messages.GrowLightConfig; the sim
answers with messages.GrowLightTelemetry (growlights.py does the physics and the growth model).
"""
from __future__ import annotations

import growlights as GL

PRESETS = (
    ("Full spectrum", GL.DEFAULT[1:], "The usual pink grow-light mix: lots of red and blue, some green."),
    ("Leafy growth", (0.55, 0.35, 1.0), "Blue-heavy: compact, leafy plants."),
    ("Red boost", (1.0, 0.25, 0.45), "Red-heavy: fast growth and bigger leaves."),
    ("White", (1.0, 1.0, 1.0), "Equal red, green and blue: looks white, good for inspecting plants."),
)


class GrowLightPanel:
  WINDOW = "Grow Lights###RoboFarmGrowLights"
  PANE_WIDTH = 360.0

  def __init__(self) -> None:
    self.open = True
    self.sel = 0                                   # 0 = all racks, 1..4 = rack A..D, 5 = towers
    self.settings = [list(GL.DEFAULT) for _ in GL.GROUPS]
    self.telemetry = None
    self._place_frames = 0
    self._dirty = False

  # -- placement -------------------------------------------------------------------------------------------------
  @staticmethod
  def _studio_app(viewer):
    registry = getattr(viewer, "plugins", None)
    for p in getattr(registry, "plugins", ()):
      if hasattr(p, "ux_state") and hasattr(p, "config"):
        return p
    return None

  def _place_window(self, imgui, viewer) -> None:
    """First frames only: dock as a tab of Studio's right-hand Inspector pane, else float on the right edge."""
    if self._place_frames >= 3:
      return
    self._place_frames += 1
    app = self._studio_app(viewer)
    dock_id = 0
    if app is not None and getattr(app.config, "show_inspector", False):
      imgui.Begin("Inspector")       # appends to the already-submitted Inspector window
      dock_id = int(imgui.GetWindowDockID())
      imgui.End()
    if dock_id:
      imgui.SetNextWindowDockID(dock_id, imgui.Cond.FirstUseEver)
      imgui.SetNextWindowFocus()
    elif self._place_frames == 1:
      w = imgui.GetIO().DisplaySize.x
      imgui.SetNextWindowPos((max(8.0, w - self.PANE_WIDTH - 8.0), 48), imgui.Cond.FirstUseEver)
      imgui.SetNextWindowSize((self.PANE_WIDTH, 640), imgui.Cond.FirstUseEver)

  # -- helpers ---------------------------------------------------------------------------------------------------
  def _targets(self) -> list[int]:
    return [0, 1, 2, 3] if self.sel == 0 else [self.sel - 1]

  def _set(self, idx: int, value: float) -> None:
    for g in self._targets():
      self.settings[g][idx] = value
    self._dirty = True

  def take_config(self):
    """Settings to send to the sim if they changed since the last call, else None."""
    if not self._dirty:
      return None
    self._dirty = False
    return tuple(tuple(float(v) for v in s) for s in self.settings)

  def on_telemetry(self, snap) -> None:
    self.telemetry = snap

  # -- drawing ---------------------------------------------------------------------------------------------------
  def _levels_table(self, imgui) -> None:
    tel = self.telemetry
    flags = int(imgui.TableFlags.RowBg) | int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.BordersInnerH)
    if not imgui.BeginTable("##gl_levels", 5, flags):
      return
    for h in ("Group", "Mix", "Light", "PPFD", "Growth"):
      imgui.TableSetupColumn(h)
    imgui.TableHeadersRow()
    for g, name in enumerate(GL.GROUPS):
      s = self.settings[g]
      pp = tel.ppfd[g] if tel and len(tel.ppfd) > g else GL.ppfd(s)
      rate = tel.rate[g] if tel and len(tel.rate) > g else GL.growth_rate(s)
      dl = tel.dli[g] if tel and len(tel.dli) > g else GL.dli(s)
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      if imgui.Selectable(f"{name}##glsel{g}", self.sel == (5 if g == 4 else g + 1), int(imgui.SelectableFlags.SpanAllColumns)):
        self.sel = 5 if g == 4 else g + 1
      imgui.TableNextColumn()
      k = min(1.0, s[0])
      imgui.ColorButton(f"##glsw{g}", imgui.Vec4(s[1] * k, s[2] * k, s[3] * k, 1.0), int(imgui.ColorEditFlags.NoTooltip), (28, 16))
      imgui.TableNextColumn()
      imgui.TextUnformatted(f"{s[0] * 100:.0f}%")
      imgui.TableNextColumn()
      imgui.TextUnformatted(f"{pp:.0f}")
      imgui.SetItemTooltip(f"Photon flux at the plants: {pp:.0f} µmol/m²/s\nDaily light (16 h): {dl:.1f} mol/m²/day")
      imgui.TableNextColumn()
      imgui.ProgressBar(min(1.0, rate / 1.5), (-1, 0), f"{rate * 100:.0f}%")
    imgui.EndTable()

  def _editor(self, imgui) -> None:
    names = ["All racks", "Rack A", "Rack B", "Rack C", "Rack D", "Towers"]
    imgui.SetNextItemWidth(-1)
    ch, self.sel = imgui.Combo("##gl_group", self.sel, names)
    g0 = self._targets()[0]
    s = self.settings[g0]
    imgui.TextUnformatted("Intensity")
    imgui.SetNextItemWidth(-1)
    c, v = imgui.SliderFloat("##gl_int", s[0] * 100.0, 0.0, 200.0, "%.0f %%")
    if c:
      self._set(0, v / 100.0)
    imgui.TextUnformatted("Colour mix (red, green, blue)")
    imgui.SetNextItemWidth(-1)
    c, col = imgui.ColorEdit3("##gl_rgb", [s[1], s[2], s[3]], int(imgui.ColorEditFlags.DisplayRGB) | int(imgui.ColorEditFlags.Float))
    if c:
      for k in range(3):
        self._set(k + 1, min(1.0, max(0.0, col[k])))
    for k, lbl in enumerate(("Red", "Green", "Blue")):
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted(f"{lbl:<5}")
      imgui.SameLine(60)
      imgui.SetNextItemWidth(-1)
      c, v = imgui.SliderFloat(f"##gl_ch{k}", s[k + 1] * 100.0, 0.0, 100.0, "%.0f %%")
      if c:
        self._set(k + 1, v / 100.0)
    imgui.Spacing()
    imgui.TextUnformatted("Presets")
    bw = max(60.0, (imgui.GetContentRegionAvail().x - 8.0) / 2.0)
    for i, (lbl, rgb, tip) in enumerate(PRESETS):
      if i % 2:
        imgui.SameLine()
      if imgui.Button(f"{lbl}##glp{i}", (bw, 0)):
        for k in range(3):
          self._set(k + 1, rgb[k])
        if s[0] <= 0.0:
          self._set(0, 1.0)
      imgui.SetItemTooltip(tip)
    if imgui.Button("Lights off##gloff", (bw, 0)):
      self._set(0, 0.0)
    imgui.SameLine()
    if imgui.Button("Reset##glreset", (bw, 0)):
      for k, v in enumerate(GL.DEFAULT):
        self._set(k, v)

  def _growth(self, imgui) -> None:
    tel = self.telemetry
    imgui.SeparatorText("Plants")
    if tel is None:
      imgui.TextDisabled("Waiting for the simulation...")
      return
    imgui.TextUnformatted("Tray on rack A")
    imgui.SameLine(120)
    imgui.ProgressBar(min(1.0, max(0.0, tel.tray_growth)), (-1, 0), tel.tray_stage)
    imgui.SetItemTooltip("The tray the shuttle shelves on rack A grows under rack A's lights:\nless or greener light = slower growth, and the robots wait for it.")
    imgui.TextUnformatted("Growth Lab")
    imgui.SameLine(120)
    imgui.ProgressBar(min(1.0, tel.lab_rate / 1.5), (-1, 0), f"{tel.lab_rate * 100:.0f}% speed")
    imgui.PushTextWrapPos(0.0)
    imgui.TextDisabled("Growth speed is 100% at the default full-spectrum light. Plants use red light best, then blue, "
                       "then green; too little blue makes them grow slower and leggy.")
    imgui.PopTextWrapPos()

  def draw(self, imgui, viewer) -> None:
    if not self.open:
      return
    self._place_window(imgui, viewer)
    expanded, self.open = imgui.Begin(self.WINDOW, self.open)
    try:
      if not expanded:
        return
      imgui.SeparatorText("Light levels")
      self._levels_table(imgui)
      imgui.SeparatorText("Adjust")
      self._editor(imgui)
      self._growth(imgui)
    finally:
      imgui.End()
