"""Stage 2 › Twisted region on the LUT image… (graphene, user, 2026-12-09): the step's LUT image placed on the chip,
contrast-stretched so the faint graphene edges show, and the twisted region found with a click or drawn.

Tools: Find (click in the twisted region: the area of that shade, ``lut.find_region``; Shift-click adds a piece — the
bottom gate's metal shifts every shade over it, so the part over the gate is a click of its own), the polygon tool (draw it;
Shift adds), the pointer (move / reshape, the rotate and stretch handles), add / select points, measure. Sensitivity = how
much neighbouring pixels may differ for Find to go on (lower when it runs past an edge). "From the plan" starts from where
Flake layout (or the auto design) puts the graphene layers. Every change is the step's twisted region at once."""

from __future__ import annotations

from .. import ebl_flow as ef
from .. import lut as lutmod
from ..alignment import Similarity
from .canvas import Canvas
from .style import Dialog, PALETTE, QtCore, QtWidgets, button, label, tool_strip_button
from .widgets import coord_label, modernize

Qt = QtCore.Qt


class LutDialog(Dialog):
    def __init__(self, panel, key: str):
        super().__init__(panel.app)
        self.panel, self.app, self.key = panel, panel.app, key
        self.setModal(False)
        self.resize(1100, 820)
        self.canvas = c = Canvas()
        c.empty_text = "Load the LUT image in the step's card"
        c.fit_on_resize = True
        c.drag_outlines = True
        c.scale_handles = True
        c.rotate_handles = True
        c.trackpad_gestures = True
        c.allow_twist = False
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(4)
        self.tools = {}
        group = QtWidgets.QButtonGroup(self)
        for tool, icon, tip in (("pointer", "pointer", "Drag the region's line to move it, a point to reshape it"),
                                ("wand", "mask", "Find: click inside the twisted region (Shift-click adds a piece, e.g. the part "
                                 "over the bottom gate)"),
                                ("draw", "annotate", "Draw the twisted region: click its corners, double-click to close (Shift "
                                 "adds a piece)"),
                                ("addpoint", "addPoint", "Add a point: click on the region's line"),
                                ("select", "selectPoints", "Select points: drag a box (Shift adds)"),
                                ("measure", "measure", "Measure a length: click the start, then the end")):
            b = tool_strip_button(icon, tip, checkable=True)
            group.addButton(b)
            b.toggled.connect(lambda on, t=tool: on and self.canvas.set_tool(t))
            bar.addWidget(b)
            self.tools[tool] = b
        self.tools["wand"].setChecked(True)
        self.trash = tool_strip_button("trash", "Delete the selected points")
        self.trash.clicked.connect(c.delete_selected_vertices)
        self.trash.setEnabled(False)
        bar.addWidget(self.trash)
        bar.addSpacing(6)
        for icon, tip, fn in (("fit", "Fit", c.fit), ("zoomIn", "Zoom in", lambda: c.zoom_by(1.25)),
                              ("zoomOut", "Zoom out", lambda: c.zoom_by(0.8))):
            b = tool_strip_button(icon, tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addSpacing(10)
        bar.addWidget(label("Sensitivity", "muted"))
        self.step_box = QtWidgets.QDoubleSpinBox()
        self.step_box.setRange(0.2, 6.0)
        self.step_box.setSingleStep(0.2)
        self.step_box.setDecimals(1)
        self.step_box.setValue(lutmod.FIND_STEP)
        self.step_box.setToolTip("Find goes on while neighbouring pixels differ by at most this many grey levels: lower it when "
                                 "the region runs past an edge, raise it when it stops short")
        bar.addWidget(self.step_box)
        self.contrast = QtWidgets.QCheckBox("Stretch contrast")
        self.contrast.setChecked(True)
        self.contrast.toggled.connect(lambda _on: self.redraw())
        bar.addWidget(self.contrast)
        bar.addStretch(1)
        self.info = coord_label("x -00000.00 µm   y -00000.00 µm")
        bar.addWidget(self.info)
        self.body.addLayout(bar)
        self.body.addSpacing(4)
        self.body.addWidget(c, 1)
        foot = QtWidgets.QHBoxLayout()
        self.hint = label("", "hint", wrap=True)
        foot.addWidget(self.hint, 1)
        self.plan_btn = button("From the plan", self.from_plan, None, "Start from where Flake layout (or the auto design) puts "
                               "the graphene layers on the chip, then adjust it to the LUT image")
        foot.addWidget(self.plan_btn)
        foot.addWidget(button("Clear", self.clear, None, "Remove the twisted region"))
        foot.addWidget(button("Close", self.close))
        self.body.addSpacing(4)
        self.body.addLayout(foot)
        c.wandClicked.connect(self._find)
        c.polygonDrawn.connect(self._drawn)
        c.polygonEdited.connect(self._edited)
        c.verticesSelected.connect(lambda n: self.trash.setEnabled(n > 0))
        c.message.connect(self.hint.setText)
        c.cursorMoved.connect(lambda x, y: self.info.setText(f"x {x:8.2f} µm   y {y:8.2f} µm"))
        self.setWindowTitle(f"Twisted region on the LUT image — {ef.STEPS[key].name}")
        self._display = {}
        modernize(self)
        self.redraw(fit=True)

    # ------------------------------------------------------------------ state
    @property
    def step(self) -> ef.FlowStep:
        return self.panel.flow.step(self.key)

    def _sim(self) -> Similarity | None:
        t = (self.step.lut or {}).get("transform")
        return Similarity.from_json(t) if t else None

    def _image(self):
        img = self.panel._lut_image(self.key)
        if img is None:
            return None
        if not self.contrast.isChecked():
            return img
        if "stretched" not in self._display:
            self._display["stretched"] = lutmod.stretched(img)
        return self._display["stretched"]

    # ------------------------------------------------------------------ drawing
    def redraw(self, fit: bool = False) -> None:
        c, st = self.canvas, self.step
        active = c.active_poly
        c.clear_all()
        img, sim = self._image(), self._sim()
        if img is not None and sim is not None:
            c.set_image("lut", img, (sim.scale, sim.angle_deg, sim.tx, sim.ty, sim.mirror), 1.0, 0)
        from .ebl_flow_panel import SHAPE_COLORS
        for k, other in self.panel.flow.steps.items():          # the bottom gate (and any other metal) for reference
            if k == self.key:
                continue
            for purpose, polys in other.shapes.items():
                c.add_overlay_polys(polys, SHAPE_COLORS.get(purpose, "#90a4ae"), 0.0, z=40, width=0.8)
        for i, poly in enumerate(st.twisted):
            c.set_polygon(f"twisted:{i}", poly, PALETTE["accent"], True, 60, 0.18, width=2.0)
        if active in c.polys:
            c.set_active_polygon(active)
        a = lutmod.area_um2(st.twisted) if st.twisted else 0.0
        self.hint.setText((f"Twisted region {a:.0f} µm² ({st.twisted_how}). " if st.twisted else "No twisted region yet. ")
                          + "Find: click inside it (Shift-click adds a piece, e.g. over the bottom gate); or draw it with the "
                          "polygon tool; drag its points to correct it.")
        self.plan_btn.setEnabled(bool(self.panel.planned_twisted(self.key)))
        if fit:
            pts = [q for poly in st.twisted for q in poly] or [q for poly in (st.lut or {}).get("stack") or [] for q in poly]
            if pts:
                xs, ys = [q[0] for q in pts], [q[1] for q in pts]
                m = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.6 + 5
                rect = QtCore.QRectF(min(xs) - m, min(ys) - m, max(xs) - min(xs) + 2 * m, max(ys) - min(ys) + 2 * m)
                c.fit_rect(rect)
                c._zoomed = True
                QtCore.QTimer.singleShot(0, lambda r=rect: c.fit_rect(r))
            else:
                c.fit()

    # ------------------------------------------------------------------ edits
    def _set(self, polys: list, how: str, add: bool = False) -> None:
        if add and self.step.twisted:
            polys = lutmod.join(list(self.step.twisted) + list(polys))
        self.panel.set_twisted_from_lut(self.key, polys, how)
        self.redraw()

    @staticmethod
    def _shift() -> bool:
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)

    def _find(self, key: str, px: float, py: float) -> None:
        img, sim = self.panel._lut_image(self.key), self._sim()
        if img is None or sim is None:
            return
        found = lutmod.find_region(img, (px, py), float(self.step_box.value()), sim.scale)
        if not found:
            self.hint.setText("Nothing found there: click inside the twisted region on the image.")
            return
        self._set(lutmod.to_chip(sim, found[:1]), "found", add=self._shift())

    def find_at(self, px: float, py: float, add: bool = False, step: float | None = None) -> None:
        """Find (as a click) at image px — for scripts."""
        if step is not None:
            self.step_box.setValue(step)
        img, sim = self.panel._lut_image(self.key), self._sim()
        found = lutmod.find_region(img, (px, py), float(self.step_box.value()), sim.scale)
        if found:
            self._set(lutmod.to_chip(sim, found[:1]), "found", add=add)

    def _drawn(self, pts: list) -> None:
        if len(pts) >= 3:
            self._set([pts], "drawn", add=self._shift())
        self.tools["pointer"].setChecked(True)

    def _edited(self, key: str, pts: list) -> None:
        if not key.startswith("twisted:"):
            return
        polys = [list(p) for p in self.step.twisted]
        i = int(key.split(":")[1])
        if i < len(polys):
            polys[i] = pts
            self._set(polys, "edited")

    def from_plan(self) -> None:
        polys = self.panel.planned_twisted(self.key)
        if not polys:
            self.hint.setText("No plan: place the graphene layers in Flake layout (or run Auto design) first.")
            return
        self._set(polys, "from the plan, to adjust")
        self.tools["pointer"].setChecked(True)

    def clear(self) -> None:
        self.panel.set_twisted_from_lut(self.key, [], "cleared")
        self.redraw()
