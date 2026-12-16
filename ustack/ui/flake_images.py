"""Flake images: one optical image per flake, its border traced, and the stack built from the traced
borders. Three windows, so none is cramped:

- **the panel** (right-hand tab "Flake images", between Stack and Pattern): every layer (top → bottom)
  with its image state; Upload all… / Trace all, and for the selected flake Upload, View, Trace
  flake…, Clear and the image scale. The ticks choose the layers shown in the 3D stack.
- **the image**: View opens the image alone in its own window (zoom, scale bar).
- **the trace**: Trace flake… opens :class:`TraceDialog`, the image with its border — auto trace,
  next candidate, the wand (click the flake), drawing by hand, dragging points, and **Cut** (user,
  2026-11-22): a line drawn across the border splits it; each piece goes to a layer chosen in
  :class:`CutDialog` (e.g. both halves of one WSe2 flake → WSe2 ×2 of a twisted device, tear and stack).
  Every layer given a piece gets a copy of the image record (same file, same scale and reference angle)
  and its piece as border (how = "cut", kept by Trace all).

Trace all traces every flake that has an image, *whole flake* mode, without a click; borders you
traced by clicking, drew or edited are kept. The Structure tab's 3D view stacks the real borders
(each centred on the design origin until it is placed in the Flake layout tab)."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

from .. import geometry as geo
from .. import graphene_layers as gl
from .. import imaging, thickness
from ..config import OBJECTIVES, MissingValues, apply_answers
from ..model import Q
from ..scene3d import layer_color
from ..validation import category
from .canvas import Canvas, image_transform
from .dialogs import MissingValuesDialog
from .style import (Card, CheckBox, ComboBox, Dialog, QtCore, QtGui, QtWidgets, button, clear_layout, label, scroll,
                    tool_strip_button)
from .widgets import (CheckDelegate, NumberField, PickTree, coord_label, buttons_row, clickable_rows, confirm, help_button,
                      modernize, open_file, row)

Qt = QtCore.Qt
STATUS_TEXT = {"auto": "auto-traced", "click": "traced", "drawn": "drawn", "edited": "edited", "cut": "cut from one image"}
HAND_MADE = ("click", "drawn", "edited", "chip", "cut")   # chip: taken from the flake found on the chip (Stage 2)
#: Colours of the pieces of a cut (Trace flake › Cut), piece 1, 2, …
PIECE_COLOURS = ("#2f7d4a", "#c0572b", "#6a4fb3", "#b38b00", "#1f6f8b", "#a33a6b")
REF_ANGLE_HELP = (
    "The direction of this flake's crystal lattice, measured from the long side of the uploaded image (degrees, "
    "counter-clockwise as the image is shown; 0 = the lattice runs along the long side). Measure it for example by AFM "
    "(lattice-resolved image) or from straight cleaved edges.\n\n"
    "UStack uses it to plan the relative rotation between layers: each device layer is turned so its lattice lies at "
    "its twist (Stack tab › Twist) to the device layer below; any other flake given a twist (e.g. an hBN for a "
    "graphene–hBN moiré) is turned to that angle from the nearest device layer. Flake layout, the Structure tab and the "
    "auto design show the layers turned that way.\n\nLeave it at 0 if you have not measured it.")


def is_flake(config, layer) -> bool:
    return category(config, layer) not in ("metal", "substrate", None)


def prefers_faint(config, layer) -> bool:
    """Device layers of graphene or a semiconductor are usually a thin piece attached to thicker ones:
    look for the faintest region first."""
    cat = category(config, layer)
    thin = layer.layer_count.value is None or layer.layer_count.value <= 3
    return layer.function == "device_layer" and cat in ("2d_semiconductor", "2d_conductor") and thin and layer.material != "graphite"


class FlakeImagesPanel(QtWidgets.QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.current: str | None = None
        self._ctx: dict[str, tuple] = {}            # uid → (image array, TraceContext)
        self._skip: dict[str, int] = {}             # uid → candidate shown by "Next candidate"
        self._lm: dict[str, tuple] = {}             # uid → ((image id, µm/px), graphene_layers.LayerMap)
        self._viewers = []
        self.trace_dialog: TraceDialog | None = None
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(content)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(6)
        up = Card("Flake Images", "Upload one image per flake, then trace the borders: Trace all (whole flakes, no click) or "
                                  "Trace flake… for one flake in its own window.")
        self.objective = ComboBox()
        for o in OBJECTIVES:
            fov = self.app.config.field_of_view_um(o)
            self.objective.addItem(f"{o}  ({fov[0]:g} µm wide)" if fov else o, o)
        self.objective.addItem("Other (enter µm/px)", "")
        self.objective.setCurrentIndex(self.objective.findData("100x"))
        self.objective.setToolTip("Objective of the images you upload (sets µm per pixel from the field of view)")
        up.layout.addLayout(row("Objective", self.objective, width=70, stretch=False))
        up.layout.addLayout(buttons_row(button("Upload all…", self.upload_all, "primary",
                                               "Ask for an image of every flake that has none yet, bottom to top", "image"),
                                        button("Trace all", self.trace_all, None,
                                               "Trace every flake that has an image (whole flake, no click). Borders you traced by "
                                               "clicking, drew or edited are kept.")))
        v.addWidget(up)
        self.list = clickable_rows(PickTree(), boxes=False)   # its ticks show / hide the flakes
        self.list.setItemDelegate(CheckDelegate(self.list))
        self.list.setHeaderLabels(["Layer (top → bottom)", "Image"])
        self.list.setRootIsDecorated(False)
        self.list.header().setStretchLastSection(False)
        self.list.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.list.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setMinimumHeight(220)
        self.list.setToolTip("Tick = shown in the 3D stack. Shift- or Ctrl-click adds or removes a row (any combination), then 'Only selected'. "
                             "Double-click a flake to trace it.")
        self.list.currentItemChanged.connect(lambda it, _p: self._select(it.data(0, Qt.ItemDataRole.UserRole) if it else None))
        self.list.itemChanged.connect(self._checked)
        self.list.itemDoubleClicked.connect(lambda it, _c: self.trace(it.data(0, Qt.ItemDataRole.UserRole)))
        v.addWidget(self.list, 2)
        v.addLayout(buttons_row(button("Show all", self.show_all, None, "Show every layer in the 3D stack"),
                                button("Only selected", self.show_selected, None, "Show only the layers selected in the list"),
                                button("Only flakes", self.show_flakes, None, "Hide the substrate and the metal layers")))
        self.details = Card("Selected Flake")
        v.addWidget(self.details)
        v.addStretch(1)
        outer.addWidget(scroll(content), 1)
        modernize(self)

    @property
    def view3d(self):
        return self.app.view3d

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        spec = self.app.spec
        d = self.trace_dialog
        if d is not None and d.isVisible() and (d.spec is not spec or spec.layer(d.uid) is None):
            d.close()                                   # another device was opened, or the layer was removed
        self.list.blockSignals(True)
        self.list.clear()
        if spec is None:
            self.list.blockSignals(False)
            self._show_details(None)
            return
        uids = {l.uid for l in spec.layers}
        self.view3d.hidden &= uids
        for layer in reversed(spec.layers):
            it = QtWidgets.QTreeWidgetItem(self.list, [layer.label, self._status(layer)])
            it.setData(0, Qt.ItemDataRole.UserRole, layer.uid)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(0, Qt.CheckState.Unchecked if layer.uid in self.view3d.hidden else Qt.CheckState.Checked)
            if not is_flake(self.app.config, layer):
                it.setForeground(1, QtGui.QBrush(self.list.palette().placeholderText().color()))
        self.list.blockSignals(False)
        if self.current not in uids:
            first = next((l.uid for l in spec.layers if is_flake(self.app.config, l) and not (l.image or {}).get("path")), None)
            self.current = first or next((l.uid for l in spec.layers if is_flake(self.app.config, l)), None)
        self._select_row(self.current)

    def _status(self, layer) -> str:
        if not is_flake(self.app.config, layer):
            return "—"
        img = layer.image or {}
        if not img.get("path"):
            return "needs image"
        how = (img.get("trace") or {}).get("how")
        if layer.outline and how:
            return STATUS_TEXT.get(how, "traced")
        return "not traced" if not layer.outline else "border set"

    def refresh_3d(self) -> None:
        self.app.refresh_structure()
        self.view3d.set_highlight(self.current)

    def _select_row(self, uid: str | None) -> None:
        for i in range(self.list.topLevelItemCount()):
            it = self.list.topLevelItem(i)
            if it.data(0, Qt.ItemDataRole.UserRole) == uid:
                self.list.setCurrentItem(it)
                break
        self._select(uid)

    def select(self, uid: str) -> None:
        self._select_row(uid)

    def _select(self, uid: str | None) -> None:
        self.current = uid
        self.view3d.set_highlight(uid)
        layer = self.app.spec.layer(uid) if (self.app.spec and uid) else None
        self._show_details(layer)

    def _show_details(self, layer) -> None:
        body = self.details.layout
        clear_layout(body)
        if layer is None:
            body.addWidget(label("No layer selected", "faint"))
            return
        body.addWidget(label(layer.label, "strong"))
        if not is_flake(self.app.config, layer):
            body.addWidget(label("Not a flake (substrate or metal): no image needed. Its shape comes from the design.", "hint", wrap=True))
            modernize(self.details)
            return
        img = layer.image or {}
        name = Path(img.get("path", "")).name
        body.addWidget(label((name + " · " + self._status(layer)) if name else "No image yet", "muted", wrap=True))
        upload = button("Upload image…" if not name else "Replace…", lambda: self.upload(layer.uid), "primary" if not name else None,
                        "Load this flake's optical image", "image")
        if not name:
            body.addLayout(buttons_row(upload))
        else:
            body.addLayout(buttons_row(upload, button("View", lambda: self.view(layer.uid), None, "Open the image in its own window"),
                                       button("Trace flake…", lambda: self.trace(layer.uid), "primary" if not layer.outline else None,
                                              "Open the tracing window for this flake")))
            if thickness.is_graphene(layer):
                body.addLayout(buttons_row(button("Find cut pieces…", lambda: self.find_cut_pieces(layer.uid), None,
                                                  "One monolayer cut into pieces (one per graphene layer): find each piece's "
                                                  "monolayer border — folds, thicker graphite and tears left out — and choose "
                                                  "the layer each goes to")))
            parts = (img.get("trace") or {}).get("parts")
            if parts:
                body.addWidget(label("Not monolayer: " + gl.parts_text(parts), "muted", wrap=True))
            if layer.outline:
                xs = [p[0] for p in layer.outline]
                ys = [p[1] for p in layer.outline]
                body.addWidget(label(f"Border: {len(layer.outline)} points · {max(xs) - min(xs):.1f} × {max(ys) - min(ys):.1f} µm (x × y)",
                                     "muted", wrap=True))
                row_btns = [button("Clear border", lambda: self.clear(layer.uid))]
                if thickness.is_graphene(layer):
                    row_btns.append(button("Check thickness", lambda: self.check_thickness(layer.uid), None,
                                           "Layer counts inside the border: monolayer, bilayer folds, thicker graphite, "
                                           "tears (contrast to the oxide, light corrected over the field)"))
                elif thickness.expected_material(layer):      # graphite / graphene or hBN: the colour model knows them
                    row_btns.append(button("Check thickness", lambda: self.check_thickness(layer.uid), None,
                                           "Thickness of this flake from its colour on the oxide, compared with its own "
                                           "material only (graphite / graphene in layers, hBN in nm; thin-film optics "
                                           "fitted to the lab's camera)"))
                body.addLayout(buttons_row(*row_btns))
                chk = img.get("thickness")
                if chk:
                    body.addWidget(label(f"Thickness ({chk.get('objective') or '?'} image, {chk.get('date', '')}): "
                                         f"{chk.get('summary', '')}", "muted", wrap=True))
                    t, n = thickness.thickness_value(chk)
                    if t is not None:
                        what = f"{n} layers" if n else f"{t:.0f} nm"
                        body.addLayout(buttons_row(button(f"Use {what} as the layer's thickness",
                                                          lambda: self.use_thickness(layer.uid), None,
                                                          "Write it into the layer (Stack tab), marked as measured")))
            scale = NumberField(img.get("um_per_px"), "µm/px", 88, 6)
            scale.valueEdited.connect(lambda v: self._image_param(layer.uid, "um_per_px", v))
            body.addLayout(row("Scale", scale, label("µm / px", "muted"), width=124))
            rot = NumberField(img.get("angle_deg", 0.0), "0", 88)
            rot.valueEdited.connect(lambda v: self._image_param(layer.uid, "angle_deg", v or 0.0))
            body.addLayout(row("Rotation", rot, label("°", "muted"), width=124))
            ref = NumberField(img.get("ref_angle_deg", 0.0), "0", 88)
            ref.setToolTip("Lattice direction measured from the image's long side (°, counter-clockwise)")
            ref.valueEdited.connect(lambda v: self._image_param(layer.uid, "ref_angle_deg", v or 0.0))
            self.ref_field = ref
            self.ref_help = help_button("Reference angle", REF_ANGLE_HELP)
            body.addLayout(row("Reference angle", ref, label("°", "muted"), self.ref_help, width=124))
            flip = CheckBox("Mirror (image taken from the other side)")
            flip.setChecked(img.get("mirror", False))
            flip.toggled.connect(lambda v: self._image_param(layer.uid, "mirror", bool(v)))
            body.addLayout(row("", flip, width=124))
        modernize(self.details)

    # ------------------------------------------------------------------ check boxes / visibility
    def _checked(self, it, col) -> None:
        if col != 0:
            return
        uid = it.data(0, Qt.ItemDataRole.UserRole)
        hidden = set(self.view3d.hidden)
        if it.checkState(0) == Qt.CheckState.Checked:
            hidden.discard(uid)
        else:
            hidden.add(uid)
        self.view3d.set_hidden(hidden)

    def sync_checks(self) -> None:
        self.list.blockSignals(True)
        for i in range(self.list.topLevelItemCount()):
            it = self.list.topLevelItem(i)
            uid = it.data(0, Qt.ItemDataRole.UserRole)
            it.setCheckState(0, Qt.CheckState.Unchecked if uid in self.view3d.hidden else Qt.CheckState.Checked)
        self.list.blockSignals(False)

    def show_all(self) -> None:
        self.view3d.set_hidden(set())
        self.sync_checks()

    def show_selected(self) -> None:
        uids = [it.data(0, Qt.ItemDataRole.UserRole) for it in self.list.selectedItems()] or ([self.current] if self.current else [])
        self.view3d.show_only(uids)
        self.sync_checks()

    def show_flakes(self) -> None:
        self.view3d.show_only([l.uid for l in self.app.spec.layers if is_flake(self.app.config, l)] if self.app.spec else [])
        self.sync_checks()

    # ------------------------------------------------------------------ images
    def _scale_for(self, width_px: int) -> float | None:
        obj = self.objective.currentData()
        if obj:
            s = self.app.config.um_per_px(obj, width_px)
            if s:
                return s
        return self.app._ask_scale(width_px)

    def upload(self, uid: str, path: str | None = None) -> bool:
        spec = self.app.spec
        layer = spec.layer(uid) if spec else None
        if layer is None:
            return False
        if path is None:
            path = open_file(self, f"Image of {layer.label}", "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)")
        if not path:
            return False
        try:
            arr = imaging.load_image(path)
        except Exception as exc:
            self.app.warn("Image", str(exc))
            return False
        scale = self._scale_for(arr.shape[1])
        if scale is None:
            return False
        dest = self.app.device_dir() / "images" / f"{uid}_{Path(path).name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(path).resolve() != dest.resolve():
            shutil.copy2(path, dest)
        h, w = arr.shape[:2]
        layer.image = {"path": str(dest), "um_per_px": scale, "angle_deg": 0.0, "x": -w * scale / 2, "y": h * scale / 2,
                       "opacity": 0.6, "visible": True, "mirror": False, "objective": self.objective.currentData() or None}
        layer.outline = None
        self.app.layer_images[uid] = arr
        self._ctx.pop(uid, None)
        self._skip[uid] = 0
        self.current = uid
        self.app.spec_changed("image")
        self.refresh()
        self.refresh_3d()
        if self.trace_dialog is not None and self.trace_dialog.uid == uid:
            self.trace_dialog.redraw(fit=True)
        self.app.status(f"{layer.label}: image loaded. Trace flake… or Trace all to find its border.")
        return True

    def upload_all(self) -> None:
        spec = self.app.spec
        if spec is None:
            return
        todo = [l for l in spec.layers if is_flake(self.app.config, l) and not (l.image or {}).get("path")]
        if not todo:
            self.app.status("Every flake has an image. Use Replace… on a flake to change one.")
            return
        for k, layer in enumerate(todo, 1):
            self._select_row(layer.uid)
            path = open_file(self, f"Image {k} of {len(todo)}: {layer.label} (Cancel stops)",
                             "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)")
            if not path:
                break
            self.upload(layer.uid, path)

    def view(self, uid: str) -> None:
        layer = self.app.spec.layer(uid)
        arr = self.app.layer_image(uid)
        if arr is None:
            self.app.status("No image for this flake yet")
            return
        from .viewer import ImageViewerDialog
        img = layer.image or {}
        dlg = ImageViewerDialog(arr, f"{layer.label} — {Path(img.get('path', '')).name}",
                                f"{arr.shape[1]} × {arr.shape[0]} px · {img.get('um_per_px', 0):.5g} µm/px", img.get("um_per_px"), self.app)
        self._viewers = [v for v in self._viewers if v.isVisible()] + [dlg]
        dlg.show()

    def trace(self, uid: str | None) -> None:
        """Open (or point) the tracing window at this flake; trace it at once if it has no border."""
        layer = self.app.spec.layer(uid) if (self.app.spec and uid) else None
        if layer is None or not is_flake(self.app.config, layer):
            return
        if self.app.layer_image(uid) is None:
            self.app.status(f"{layer.label}: upload an image first")
            return
        self._select_row(uid)
        if self.trace_dialog is None:
            self.trace_dialog = TraceDialog(self)
        self.trace_dialog.set_layer(uid)
        self.trace_dialog.show()
        self.trace_dialog.raise_()
        if not layer.outline:
            self.auto_trace(uid, mode=self.trace_dialog.mode.currentData())

    def trace_all(self) -> None:
        """Whole-flake trace of every flake with an image, without a click; hand-made borders stay."""
        spec = self.app.spec
        if spec is None:
            return
        done, kept, failed = [], [], []
        given: set = set()                       # graphene layers given a cut piece of another layer's image
        flakes = [l for l in spec.layers if is_flake(self.app.config, l) and (l.image or {}).get("path")]
        if not flakes:
            self.app.status("No flake has an image yet: Upload all… first.")
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for layer in flakes:
                if layer.uid in given:
                    continue
                if layer.outline and ((layer.image or {}).get("trace") or {}).get("how") in HAND_MADE:
                    kept.append(layer.label)
                    continue
                if self.app.layer_image(layer.uid) is None:
                    failed.append(f"{layer.label} (image file not found)")
                    continue
                if thickness.is_graphene(layer):
                    got = self._trace_graphene(layer.uid)
                    if got:
                        done += got
                        given |= {l.uid for l in spec.layers if l.label in got}
                        continue
                ok = self.auto_trace(layer.uid, mode="flake", refresh=False)
                (done if ok else failed).append(layer.label)
                QtWidgets.QApplication.processEvents()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.app.spec_changed("outline")
        self.app.refresh_layout_canvas()
        if self.app.stack_panel.current:
            self.app.stack_panel.refresh(self.app.stack_panel.current)
        self.refresh()
        self.refresh_3d()
        if self.trace_dialog is not None and self.trace_dialog.isVisible():
            self.trace_dialog.redraw()
        msg = f"Traced {len(done)} flake{'s' * (len(done) != 1)}"
        if kept:
            msg += f"; kept your border for {', '.join(kept)}"
        if failed:
            msg += f"; no flake found in {', '.join(failed)} (Trace flake… and click it)"
        self.app.status(msg + ". Check each in Trace flake…; Next candidate if a wrong flake was picked.")

    # ------------------------------------------------------------------ tracing
    def _context(self, uid: str):
        arr = self.app.layer_image(uid)
        if arr is None:
            return None, None
        got = self._ctx.get(uid)
        if got is None or got[0] is not arr:
            got = self._ctx[uid] = (arr, imaging.prepare_trace(arr))
        return got

    def _to_design(self, layer, poly_px) -> list[list[float]]:
        img = layer.image
        t = image_transform(img["um_per_px"], img.get("angle_deg", 0.0), img.get("x", 0.0), img.get("y", 0.0), img.get("mirror", False))
        return [[q.x(), q.y()] for q in (t.map(QtCore.QPointF(x, y)) for x, y in poly_px)]

    def _set_outline(self, layer, pts, how: str, mode: str | None = None, seed=None) -> None:
        img = layer.image or {}
        if how in ("auto", "click", "cut") and not img.get("placed"):
            # stack the flakes on the design origin until they are placed in the Flake layout tab
            if how == "cut":                     # a cut piece has the old border's points on one side only
                cx, cy = geo.centroid(pts)
            else:
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
            pts = [[x - cx, y - cy] for x, y in pts]
            img["x"] = img.get("x", 0.0) - cx
            img["y"] = img.get("y", 0.0) - cy
        layer.outline = pts
        img["trace"] = {"how": how, "mode": mode, "seed_px": [round(v, 1) for v in seed] if seed else None}
        layer.image = img

    def auto_trace(self, uid: str, mode: str = "flake", nxt: bool = False, refresh: bool = True) -> bool:
        layer = self.app.spec.layer(uid)
        arr, ctx = self._context(uid)
        if arr is None:
            return False
        faint = prefers_faint(self.app.config, layer)
        self._skip[uid] = self._skip.get(uid, 0) + 1 if nxt else 0
        if thickness.is_graphene(layer):
            # graphene (user, 2026-12-16): a monolayer is too faint for the colour tracer (it took a piece of glue at the
            # photo's edge) — its own monolayer piece of the image, Next candidate the next piece
            try:
                got = thickness.graphene_piece(self.app.spec, layer, arr, self.app.config, self._skip[uid])
            except (ValueError, MissingValues):
                got = None
            if got is not None:
                piece, k, n = got
                self._set_outline(layer, self._to_design(layer, piece.border), "auto", "monolayer")
                layer.image["trace"].update({"parts": piece.parts, "piece": k, "of": n})
                if refresh:
                    self._done(layer, f"{layer.label}: border = monolayer piece {k} of {n} of its image ({piece.text()})."
                               + (" Next candidate for another piece." if n > 1 else ""))
                return True
        try:
            poly, seed = imaging.auto_trace(arr, "faint" if faint else "any", mode, ctx, self._skip[uid])
        except ValueError as exc:
            if refresh:
                self.app.status(f"{layer.label}: {exc} — click the flake with the wand")
            return False
        self._set_outline(layer, self._to_design(layer, poly), "auto", mode, seed)
        if refresh:
            self._done(layer, f"{layer.label}: border traced automatically ({len(poly)} points)"
                       + (f", candidate {self._skip[uid] + 1}" if nxt else "") + ". Wrong flake? Next candidate, or click it with the wand.")
        return True

    def wand(self, uid: str, px: float, py: float, mode: str) -> bool:
        layer = self.app.spec.layer(uid) if self.app.spec else None
        if layer is None:
            return False
        arr, ctx = self._context(uid)
        try:
            poly = imaging.detect_flake(arr, (px, py), mode=mode, context=ctx)
        except ValueError as exc:
            self.app.status(str(exc))
            return False
        self._set_outline(layer, self._to_design(layer, poly), "click", mode, (px, py))
        self._done(layer, f"{layer.label}: border traced ({len(poly)} points). Drag the points to correct it.")
        return True

    def edited(self, uid: str, pts: list) -> None:
        layer = self.app.spec.layer(uid)
        if layer is not None:
            layer.outline = [list(p) for p in pts]
            if layer.image:
                layer.image.setdefault("trace", {})["how"] = "edited"
            self.app.spec_changed("outline")
            self.app.refresh_layout_canvas()
            self.refresh_3d()
            self._update_row(layer)

    def drawn(self, uid: str, pts: list) -> None:
        layer = self.app.spec.layer(uid) if self.app.spec else None
        if layer is None or not is_flake(self.app.config, layer):
            return
        layer.outline = [list(p) for p in pts]
        if layer.image is not None:
            layer.image["trace"] = {"how": "drawn"}
        self._done(layer, f"{layer.label}: border drawn ({len(pts)} points)")

    # ------------------------------------------------------------------ cut (one image, several flakes)
    def cut_pieces(self, uid: str, line: list) -> list:
        """The pieces of this flake's border cut along ``line`` (design µm), largest first."""
        layer = self.app.spec.layer(uid) if self.app.spec else None
        if layer is None or not layer.outline:
            return []
        return [[list(p) for p in piece] for piece in geo.split_polygon(layer.outline, line)]

    def cut_targets(self, uid: str) -> list:
        """Layers a piece can go to: this flake first, then flakes of the same material (nearest in the stack
        first: the other half of a twisted bilayer), then every other flake."""
        spec = self.app.spec
        flakes = [l for l in spec.layers if is_flake(self.app.config, l)]
        src = spec.layer(uid)
        idx = {l.uid: i for i, l in enumerate(spec.layers)}
        others = [l for l in flakes if l.uid != uid]
        others.sort(key=lambda l: (l.material != src.material, abs(idx[l.uid] - idx[uid])))
        return [src] + others

    def default_assignment(self, uid: str, n: int, by_stack: bool = False) -> list:
        if by_stack:            # pieces in order along the cut flake → the same-material layers bottom → top
            src = self.app.spec.layer(uid)
            same = [l.uid for l in self.app.spec.layers if is_flake(self.app.config, l) and l.material == src.material
                    and l.function == src.function]
            return [same[i] if i < len(same) else None for i in range(n)]
        targets = [l.uid for l in self.cut_targets(uid)]
        same = [t for t in targets[1:] if self.app.spec.layer(t).material == self.app.spec.layer(uid).material]
        order = [uid] + same
        return [order[i] if i < len(order) else None for i in range(n)]

    def distribute(self, uid: str, pieces: list, targets: list, quiet: bool = False) -> list[str]:
        """Piece i → layer ``targets[i]`` (None: dropped). Each layer given a piece gets this flake's image record
        (copied: same file, scale, turn, reference angle; it can then be moved on its own) and the piece as border.
        This flake keeps its image; with no piece it has no border. Returns the labels of the layers set."""
        spec = self.app.spec
        src = spec.layer(uid)
        chosen = [t for t in targets if t]
        if len(set(chosen)) != len(chosen):
            raise ValueError("Each layer can take one piece only")
        img = copy.deepcopy(src.image or {})            # as cut: the pieces are in this frame (before any re-centring)
        arr = self.app.layer_image(uid)
        done = []
        for piece, t in zip(pieces, targets):
            if not t:
                continue
            layer = spec.layer(t)
            if t != uid or not layer.image:
                new = copy.deepcopy(img)
                new.pop("trace", None)
                layer.image = new
                if arr is not None:
                    self.app.layer_images[t] = arr
                self._ctx.pop(t, None)
            self._set_outline(layer, piece, "cut")
            layer.image["trace"]["from"] = uid
            done.append(layer.label)
        if uid not in chosen:
            src.outline = None
            if src.image:
                src.image.pop("trace", None)
        self.app.spec_changed("outline")
        if self.app.stack_panel.current:
            self.app.stack_panel.refresh(self.app.stack_panel.current)
        self.app.refresh_layout_canvas()
        self.refresh()
        self.refresh_3d()
        if self.trace_dialog is not None and self.trace_dialog.isVisible():
            self.trace_dialog.redraw()
        if not quiet:
            self.app.status(f"{src.label}: cut into {len(pieces)} pieces → " + ", ".join(done)
                            + ". Each can now be moved on its own in Flake layout; the twist turns the upper one.")
        return done

    # ------------------------------------------------------------------ cut pieces of one monolayer (user, 2026-12-09)
    def _graphene_map(self, uid: str):
        """Layer counts of this layer's image (``graphene_layers``), asking for a missing setting; None when cancelled
        or not graphene (said)."""
        layer = self.app.spec.layer(uid)
        arr = self.app.layer_image(uid)
        if arr is None:
            self.app.warn("Graphene layers", f"{layer.label}: upload its image first.")
            return None
        key = (id(arr), (layer.image or {}).get("um_per_px"))
        got = self._lm.get(uid)
        if got is not None and got[0] == key:
            return got[1]
        for _ in range(3):
            try:
                lm = thickness.graphene_map(arr, (layer.image or {}).get("um_per_px"), self.app.config, self.app.spec)
                self._lm[uid] = (key, lm)
                return lm
            except MissingValues as exc:
                dlg = MissingValuesDialog(exc.items, self.app, "Values needed", "Counting graphene layers needs these values.")
                if not dlg.exec():
                    return None
                apply_answers(self.app.config, dlg.answers())
            except ValueError as exc:
                self.app.warn("Graphene layers", f"{layer.label}: {exc}.")
                return None
        return None

    def find_cut_pieces(self, uid: str, targets: list | None = None, parent=None) -> list[str] | None:
        """Trace flake › Find cut pieces: the monolayer pieces of this layer's image (one monolayer cut in pieces), each
        piece's border its monolayer part (``graphene_layers.find_pieces``); piece i → layer ``targets[i]`` (asked in
        :class:`CutDialog` when None: by default the pieces in order along the cut flake → this material's layers bottom →
        top). Each layer keeps its piece's folds / thicker parts (``trace["parts"]``, image px)."""
        layer = self.app.spec.layer(uid)
        lm = self._graphene_map(uid)
        if lm is None:
            return None
        cut, rest = gl.find_pieces(lm)
        if not cut:
            self.app.warn("Find cut pieces", f"{layer.label}: no monolayer piece of at least {gl.MIN_PIECE_UM2:g} µm² found in "
                          "its image.")
            return None
        pieces = [self._to_design(layer, p.border) for p in cut]
        if targets is None:
            td = self.trace_dialog if (self.trace_dialog is not None and self.trace_dialog.isVisible()
                                       and self.trace_dialog.uid == uid) else None
            if td is not None:
                for i, piece in enumerate(pieces):
                    td.canvas.set_polygon(f"cutpiece:{i}", piece, PIECE_COLOURS[i % len(PIECE_COLOURS)], False, 120, 0.30, 2.0)
            dlg = CutDialog(parent or td or self, self, uid, pieces, texts=[p.text() for p in cut], by_stack=True)
            ok = dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted
            if not ok:
                if td is not None:
                    td.redraw()
                return None
            targets = dlg.targets()
        done = self.distribute(uid, pieces, targets, quiet=True)
        spec = self.app.spec
        lines = []
        for k, (p, t) in enumerate(zip(cut, targets)):
            if not t:
                continue
            tr = spec.layer(t).image.setdefault("trace", {})
            tr.update({"mode": "monolayer", "parts": p.parts, "piece": k + 1, "of": len(cut)})
            lines.append(f"{spec.layer(t).label} ← piece {k + 1} ({p.text()})")
        self.app.spec_changed("outline")
        self.refresh()
        if self.current:
            self._show_details(spec.layer(self.current))
        if self.trace_dialog is not None and self.trace_dialog.isVisible():
            self.trace_dialog.redraw(fit=True)
        self.app.status(f"{layer.label}: {len(cut)} cut piece{'s' * (len(cut) != 1)} found, borders = their monolayer: "
                        + "; ".join(lines) + ". Pieces in order along the flake — Reverse in Find cut pieces… if the "
                        "other end is the bottom layer.")
        return done

    def _trace_graphene(self, uid: str) -> list[str] | None:
        """Trace all on a graphene layer: its image's monolayer pieces (several: given to this material's layers that
        have no border of their own, in order along the flake; one: this layer's border). None: not done (traced as
        any flake instead)."""
        layer = self.app.spec.layer(uid)
        arr = self.app.layer_image(uid)
        if arr is None:
            return None
        try:
            lm = thickness.graphene_map(arr, (layer.image or {}).get("um_per_px"), self.app.config, self.app.spec)
        except (ValueError, MissingValues):
            return None
        cut, _rest = gl.find_pieces(lm)
        if not cut:
            return None
        path = (layer.image or {}).get("path")
        free = lambda t: (t == uid or (not ((self.app.spec.layer(t).image or {}).get("trace") or {}).get("how") in HAND_MADE  # noqa: E731
                          and (self.app.spec.layer(t).image or {}).get("path") in (None, path)))
        targets = [t if (t and free(t)) else None for t in self.default_assignment(uid, len(cut), by_stack=True)]
        if len(cut) == 1 or not any(targets):
            p = max(cut, key=lambda q: q.area_um2)
            self._set_outline(layer, self._to_design(layer, p.border), "auto", "monolayer")
            layer.image["trace"]["parts"] = p.parts
            return [layer.label]
        if uid not in targets:            # this layer's image holds the pieces: it takes the first free one itself
            return None
        return self.find_cut_pieces(uid, targets)

    def clear(self, uid: str) -> None:
        layer = self.app.spec.layer(uid)
        layer.outline = None
        if layer.image:
            layer.image.pop("trace", None)
        self._done(layer, f"{layer.label}: border cleared")

    def _done(self, layer, message: str) -> None:
        self.app.spec_changed("outline")
        if self.app.stack_panel.current == layer.uid:
            self.app.stack_panel.refresh(layer.uid)
        self.app.refresh_layout_canvas()
        self._update_row(layer)
        if self.current == layer.uid:
            self._show_details(layer)
        self.refresh_3d()
        if self.trace_dialog is not None and self.trace_dialog.uid == layer.uid and self.trace_dialog.isVisible():
            self.trace_dialog.redraw()
        self.app.status(message)

    def _update_row(self, layer) -> None:
        for i in range(self.list.topLevelItemCount()):
            it = self.list.topLevelItem(i)
            if it.data(0, Qt.ItemDataRole.UserRole) == layer.uid:
                it.setText(1, self._status(layer))

    # ------------------------------------------------------------------ thickness
    def _outline_px(self, layer) -> list[tuple[float, float]]:
        inv, ok = self.app._image_qtransform(layer.image).inverted()
        if not ok:
            raise ValueError("The image transform cannot be inverted")
        return [(q.x(), q.y()) for q in (inv.map(QtCore.QPointF(x, y)) for x, y in layer.outline)]

    def check_thickness(self, uid: str) -> dict | None:
        """Check thickness (user, 2026-11-24): the flake's colour on the oxide → graphite layers / hBN nm (ustack.thickness)."""
        layer = self.app.spec.layer(uid)
        arr = self.app.layer_image(uid)
        if layer is None or arr is None or not layer.outline:
            self.app.warn("Check thickness", "Trace the flake first: its border tells which pixels are the flake.")
            return None
        for _ in range(3):
            try:
                if thickness.is_graphene(layer):
                    res = thickness.check_graphene(arr, self._outline_px(layer), layer.image.get("um_per_px"), self.app.config,
                                                   self.app.spec)
                else:
                    res = thickness.check_flake(arr, self._outline_px(layer), layer.image.get("um_per_px"), self.app.config,
                                                self.app.spec, thickness.expected_material(layer))
                break
            except MissingValues as exc:
                dlg = MissingValuesDialog(exc.items, self.app, "Values needed", "Check thickness needs these values (saved as presets).")
                if not dlg.exec():
                    return None
                apply_answers(self.app.config, dlg.answers())
            except ValueError as exc:
                self.app.warn("Check thickness", f"{layer.label}: {exc}")
                return None
        else:
            return None
        layer.image["thickness"] = res
        self.app.spec_changed("image")
        self.app.status(f"{layer.label}: {res['summary']}")
        self._show_details(layer)
        return res

    def use_thickness(self, uid: str) -> None:
        layer = self.app.spec.layer(uid)
        t, n = thickness.thickness_value((layer.image or {}).get("thickness"))
        if t is None:
            return
        note = "from its colour (Flake images › Check thickness)"
        layer.thickness_nm = Q(round(t, 1), "measured", note=note)
        if n and hasattr(layer, "layer_count"):
            layer.layer_count = Q(int(n), "measured", note=note)
        self.app.spec_changed("thickness")
        self.app.stack_panel.refresh(uid)
        self.app.status(f"{layer.label}: thickness {t:.1f} nm" + (f" ({n} layers)" if n else "") + " written (measured).")

    def _image_param(self, uid: str, key: str, value) -> None:
        self.app.set_image_param(uid, key, value)
        self.refresh_3d()
        if self.trace_dialog is not None and self.trace_dialog.uid == uid and self.trace_dialog.isVisible():
            self.trace_dialog.redraw()


class TraceDialog(Dialog):
    """One flake's image with its border, in its own window: auto trace / next candidate, the wand,
    drawing by hand, dragging points. Every change goes straight into the device."""

    def __init__(self, panel: FlakeImagesPanel):
        super().__init__(panel.app)
        self.panel = panel
        self.app = panel.app
        self.uid: str | None = None
        self.spec = None
        self.setModal(False)
        self.resize(1100, 820)
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(4)
        self.canvas = Canvas()
        self.canvas.rotate_handles = True                     # drag the round handle above the border to turn it
        self.canvas.scale_handles = True                      # square handles on its box: stretch / scale it
        self.canvas.trackpad_gestures = True                  # as on the EBL canvas: two-finger scroll moves, pinch zooms, twist turns
        self.canvas.empty_text = "No image for this flake"
        self.canvas.fit_on_resize = True
        self.tools = {}
        group = QtWidgets.QButtonGroup(self)
        for tool, icon, tip in (("pointer", "pointer", "Edit the border: click a point to select it (Shift-click adds more), drag to move the "
                                 "selected points, double-click an edge to add a point; drag elsewhere moves the view"),
                                ("addpoint", "addPoint", "Add a point: click on the border line (keep the button down to drag it into place)"),
                                ("select", "selectPoints", "Select points: drag a box over them (Shift adds to the selection); drag a selected "
                                 "point to move them all; Delete / Backspace or the trash button removes them"),
                                ("wand", "mask", "Trace by clicking the flake"),
                                ("draw", "annotate", "Draw the border: click its corners, double-click to close"),
                                ("cut", "scissors", "Cut the border in pieces (one image holding several flakes, e.g. both "
                                 "WSe2 halves of a twisted device): click along the cut, across the border, double-click "
                                 "or Enter to end; then choose the layer each piece goes to"),
                                ("measure", "measure", "Measure a length: click the start, then click the end (double-click or Esc clears)")):
            b = tool_strip_button(icon, tip, checkable=True)
            group.addButton(b)
            b.toggled.connect(lambda on, t=tool: on and self.canvas.set_tool(t))
            bar.addWidget(b)
            self.tools[tool] = b
        self.tools["pointer"].setChecked(True)
        self.trash = tool_strip_button("trash", "Delete the selected points (Delete / Backspace); the points on either side join up")
        self.trash.clicked.connect(self.canvas.delete_selected_vertices)
        self.trash.setEnabled(False)
        bar.addWidget(self.trash)
        bar.addSpacing(6)
        for icon, tip, fn in (("fit", "Fit", self.canvas.fit), ("zoomIn", "Zoom in", lambda: self.canvas.zoom_by(1.25)),
                              ("zoomOut", "Zoom out", lambda: self.canvas.zoom_by(0.8)),
                              ("reset", "View back to 0° (after a two-finger twist)", lambda: self.canvas.set_view_rotation(0.0))):
            b = tool_strip_button(icon, tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addSpacing(10)
        bar.addWidget(label("Trace", "muted"))
        self.mode = ComboBox()
        for k, v in imaging.TRACE_MODES.items():
            self.mode.addItem(v, k)
        self.mode.setToolTip("Whole flake: everything that is not substrate (all its thicknesses). This colour only: the clicked "
                             "region alone (a monolayer attached to a thick piece).")
        self.mode.setMinimumWidth(150)
        bar.addWidget(self.mode)
        bar.addWidget(button("Auto trace", lambda: self.uid and panel.auto_trace(self.uid, self.mode.currentData()), None,
                             "Find the flake and trace it (no click)"))
        bar.addWidget(button("Next candidate", lambda: self.uid and panel.auto_trace(self.uid, self.mode.currentData(), nxt=True), None,
                             "Another flake in the image, if the first guess is not the one"))
        bar.addWidget(button("Clear", lambda: self.uid and panel.clear(self.uid)))
        self.pieces_btn = button("Find cut pieces", lambda: self.uid and panel.find_cut_pieces(self.uid, parent=self), None,
                                 "One monolayer cut into pieces: find each piece's monolayer border (folds, thicker graphite "
                                 "and tears left out) and choose the graphene layer each goes to")
        bar.addWidget(self.pieces_btn)
        bar.addStretch(1)
        self.info = coord_label("x -00000.00 µm   y -00000.00 µm")
        bar.addWidget(self.info)
        self.body.addLayout(bar)
        self.body.addSpacing(4)
        self.body.addWidget(self.canvas, 1)
        foot = QtWidgets.QHBoxLayout()
        self.hint = label("", "hint", wrap=True)
        foot.addWidget(self.hint, 1)
        foot.addWidget(button("Previous flake", lambda: self._step(-1), None, "The flake below in the stack"))
        foot.addWidget(button("Next flake", lambda: self._step(1), None, "The flake above in the stack"))
        foot.addWidget(button("Close", self.close))
        self.body.addSpacing(4)
        self.body.addLayout(foot)
        self.canvas.wandClicked.connect(self._wand)
        self.canvas.polygonEdited.connect(lambda key, pts: panel.edited(key.split(":", 1)[1], pts))
        self.canvas.polygonDrawn.connect(self._drawn)
        self.canvas.cutDrawn.connect(self.cut)
        self.canvas.verticesSelected.connect(self._points_selected)
        self.canvas.message.connect(self.hint.setText)
        self.canvas.cursorMoved.connect(lambda x, y: self.info.setText(f"x {x:8.2f} µm   y {y:8.2f} µm"))
        modernize(self)

    def set_layer(self, uid: str) -> None:
        self.uid = uid
        self.spec = self.app.spec
        layer = self.app.spec.layer(uid)
        img = layer.image or {}
        cur = (img.get("trace") or {}).get("mode") or ("colour" if prefers_faint(self.app.config, layer) else "flake")
        self.mode.setCurrentIndex(self.mode.findData(cur))
        self.setWindowTitle(f"Trace flake — {layer.label}")
        self.pieces_btn.setVisible(thickness.is_graphene(layer))
        self.tools["pointer"].setChecked(True)
        self.redraw(fit=True)

    def redraw(self, fit: bool = False) -> None:
        c = self.canvas
        c.clear_all()
        layer = self.app.spec.layer(self.uid) if (self.app.spec and self.uid) else None
        if layer is None:
            return
        img = layer.image or {}
        arr = self.app.layer_image(layer.uid)
        if arr is not None and img.get("um_per_px"):
            c.set_image(layer.uid, arr, (img["um_per_px"], img.get("angle_deg", 0.0), img.get("x", 0.0), img.get("y", 0.0),
                                         img.get("mirror", False)), 1.0, 0)
            c.active_image = layer.uid
        if layer.outline:
            c.set_polygon(f"outline:{layer.uid}", layer.outline, layer_color(layer, self.app.config), True, 100, 0.12)
            c.set_active_polygon(f"outline:{layer.uid}")
        for k, part in enumerate((img.get("trace") or {}).get("parts") or []):     # not monolayer: shown, never the border
            if img.get("um_per_px") and len(part.get("px") or []) >= 3:
                col = "#d02020" if part.get("layers", 0) >= 2 else "#d08a00"
                c.set_polygon(f"part:{k}", gl.px_to_design(img, part["px"]), col, False, 95, 0.18, 1.0, True)
        siblings = self._siblings(layer)
        for other, pts in siblings:                     # the other pieces cut from this image, for reference
            c.set_polygon(f"piece:{other.uid}", pts, layer_color(other, self.app.config), False, 90, 0.05, 1.2, True)
        how = (img.get("trace") or {}).get("how")
        parts = (img.get("trace") or {}).get("parts")
        self.hint.setText((f"Border: {STATUS_TEXT.get(how, 'set')}. " if layer.outline else "No border yet. ")
                          + (f"Not monolayer (red: folds / thicker, orange: tears): {gl.parts_text(parts)}. " if parts else "")
                          + "Wrong flake? Next candidate, or pick the wand and click it. Drag points to correct the border; "
                          "add points on the border or box-select several to move or delete them."
                          + (" Dashed: " + ", ".join(o.label for o, _ in siblings) + " (cut from this image)." if siblings else
                             " One image with several flakes? Cut (scissors) splits the border between layers."))
        if fit:
            c.fit()
            QtCore.QTimer.singleShot(0, c.fit)

    def _siblings(self, layer) -> list:
        """Other flakes with a border cut from this same picture, mapped into this image's frame."""
        img = layer.image or {}
        if not img.get("path") or not img.get("um_per_px"):
            return []
        here = image_transform(img["um_per_px"], img.get("angle_deg", 0.0), img.get("x", 0.0), img.get("y", 0.0),
                               img.get("mirror", False))
        out = []
        for other in self.app.spec.layers:
            oi = other.image or {}
            if (other.uid == layer.uid or not other.outline or oi.get("path") != img.get("path")
                    or (oi.get("trace") or {}).get("how") != "cut" or not oi.get("um_per_px")):
                continue
            there, ok = image_transform(oi["um_per_px"], oi.get("angle_deg", 0.0), oi.get("x", 0.0), oi.get("y", 0.0),
                                        oi.get("mirror", False)).inverted()
            if not ok:
                continue
            m = there * here
            out.append((other, [[q.x(), q.y()] for q in (m.map(QtCore.QPointF(x, y)) for x, y in other.outline)]))
        return out

    def cut(self, line: list, targets: list | None = None) -> bool:
        """Cut the border along ``line`` (design µm); ``targets`` (layer uid or None per piece, largest piece first)
        skips the window."""
        self.tools["pointer"].setChecked(True)
        layer = self.app.spec.layer(self.uid) if (self.app.spec and self.uid) else None
        if layer is None:
            return False
        if not layer.outline:
            self.hint.setText("Trace the whole flake first (Auto trace or the wand), then cut its border.")
            return False
        pieces = self.panel.cut_pieces(self.uid, line)
        if len(pieces) < 2:
            self.hint.setText("That line does not cut the border in two: draw it across the flake, from one edge to the other.")
            return False
        if targets is None:
            for i, piece in enumerate(pieces):
                self.canvas.set_polygon(f"cutpiece:{i}", piece, PIECE_COLOURS[i % len(PIECE_COLOURS)], False, 120, 0.30, 2.0)
            dlg = CutDialog(self, self.panel, self.uid, pieces)
            ok = dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted
            targets = dlg.targets() if ok else None
            if not ok:
                self.redraw()
                return False
        try:
            self.panel.distribute(self.uid, pieces, targets)
        except ValueError as exc:
            self.app.warn("Cut", str(exc))
            self.redraw()
            return False
        self.redraw(fit=True)                            # the image was re-centred on this piece
        return True

    def _points_selected(self, n: int) -> None:
        self.trash.setEnabled(n > 0)
        self.trash.setToolTip(f"Delete the {n} selected point{'s' if n != 1 else ''} (Delete / Backspace)" if n else
                              "Delete the selected points (select them first)")

    def _wand(self, key: str, px: float, py: float) -> None:
        if self.panel.wand(key, px, py, self.mode.currentData()):
            self.tools["pointer"].setChecked(True)

    def _drawn(self, pts: list) -> None:
        if self.uid:
            self.panel.drawn(self.uid, pts)
            self.tools["pointer"].setChecked(True)

    def _step(self, d: int) -> None:
        spec = self.app.spec
        flakes = [l.uid for l in spec.layers if is_flake(self.app.config, l) and (l.image or {}).get("path")]
        if not flakes:
            return
        i = flakes.index(self.uid) if self.uid in flakes else -1
        self.panel.trace(flakes[(i + d) % len(flakes)])


class CutDialog(Dialog):
    """Trace flake › Cut: the layer each piece goes to (piece colours as drawn in the trace window)."""

    def __init__(self, parent, panel: FlakeImagesPanel, uid: str, pieces: list, texts: list | None = None,
                 by_stack: bool = False):
        super().__init__(parent)
        self.panel, self.uid, self.pieces = panel, uid, pieces
        spec = panel.app.spec
        src = spec.layer(uid)
        self.setWindowTitle(f"Cut — {src.label}")
        self.resize(640 if texts else 560, 200 + (46 if texts else 34) * len(pieces))
        self.body.addWidget(label(f"Where each piece goes", "cardTitle"))
        self.body.addWidget(label(("The monolayer was found in %d pieces, numbered in order along the cut flake; each border "
                                   "is the piece's monolayer part (folds, thicker graphite and tears left out). By default "
                                   "piece 1 goes to the lowest graphene layer — Reverse if the other end is the bottom one. "
                                   if by_stack else "The border was cut in %d pieces (coloured in the trace window). ")
                                  % len(pieces) + "Each layer given a piece uses this image too; it can then be moved and "
                                  "turned on its own in Flake layout (the twist of the upper device layer turns it).", "hint", wrap=True))
        targets = panel.cut_targets(uid)
        default = panel.default_assignment(uid, len(pieces), by_stack=by_stack)
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(8)
        self.combos = []
        for i, piece in enumerate(pieces):
            sw = QtWidgets.QLabel()
            sw.setFixedSize(14, 14)
            sw.setStyleSheet(f"background: {PIECE_COLOURS[i % len(PIECE_COLOURS)]}; border-radius: 2px;")
            grid.addWidget(sw, i, 0)
            grid.addWidget(label(f"Piece {i + 1} · " + (texts[i] if texts else f"{geo.poly_area(piece):.0f} µm²"),
                                 "fieldLabel", wrap=True), i, 1)
            combo = ComboBox()
            for l in targets:
                note = " (this flake)" if l.uid == uid else (" — has a border, replaced" if l.outline else "")
                combo.addItem(f"{l.label}{note}", l.uid)
            combo.addItem("Not used (drop it)", None)
            combo.setCurrentIndex(max(0, combo.findData(default[i])) if default[i] else combo.count() - 1)
            combo.currentIndexChanged.connect(self._check)
            grid.addWidget(combo, i, 2)
            self.combos.append(combo)
        grid.setColumnStretch(2, 1)
        self.body.addLayout(grid)
        self.problem = label("", "hint", wrap=True)
        self.body.addWidget(self.problem)
        self.body.addStretch(1)
        swap = button("Reverse", self._reverse, None, "The other end of the flake first") if len(pieces) >= 3 else \
            button("Swap", self._swap, None, "Exchange the layers of pieces 1 and 2")
        swap.setVisible(len(pieces) >= 2)
        self.ok = button("Cut", self._accept, "primary")
        self.ok.setDefault(True)
        self.body.addLayout(buttons_row(swap, button("Cancel", self.reject), self.ok))
        modernize(self)
        self._check()

    def targets(self) -> list:
        return [c.currentData() for c in self.combos]

    def _reverse(self) -> None:
        idx = [c.currentIndex() for c in self.combos][::-1]
        for c, i in zip(self.combos, idx):
            c.setCurrentIndex(i)

    def _swap(self) -> None:
        a, b = self.combos[0].currentIndex(), self.combos[1].currentIndex()
        self.combos[0].setCurrentIndex(b)
        self.combos[1].setCurrentIndex(a)

    def _check(self) -> None:
        chosen = [t for t in self.targets() if t]
        dup = len(set(chosen)) != len(chosen)
        self.problem.setText("Each layer can take one piece only." if dup else
                             ("Choose a layer for at least one piece." if not chosen else ""))
        self.ok.setEnabled(bool(chosen) and not dup)

    def _accept(self) -> None:
        spec = self.panel.app.spec
        replaced = [spec.layer(t).label for t in self.targets() if t and t != self.uid and spec.layer(t).outline]
        if replaced and not confirm(self, "Replace borders", "These layers already have a border (and maybe their own "
                                    "image); the cut replaces them:\n\n" + "\n".join(replaced), "Replace"):
            return
        self.accept()
