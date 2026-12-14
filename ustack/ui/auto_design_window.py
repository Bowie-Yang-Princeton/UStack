"""Flake layout › Auto design… (user, 2026-11-21): the traced flakes placed automatically (:mod:`ustack.autolayout`) —
how many finger pairs, which flakes may move, keep the twist angle, a thorough search; the run in the background
(progress, Abort); the best layouts found, each previewed with its fingers, contact gate and gate-contact places;
Apply moves the borders (and their images) in Flake layout, keeps the planned metal parts (shown in Flake layout, the
Structure tab and here when the window opens again) and closes the window (one undo step)."""

from __future__ import annotations

from .. import autolayout as al
from .. import ebl_flow as ef
from ..config import DESIGN_REQUIREMENTS, MissingValues, apply_answers
from ..scene3d import layer_color
from .canvas import Canvas
from .dialogs import MissingValuesDialog
from .style import Banner, BusyRing, CheckBox, Dialog, QtCore, QtWidgets, Splitter, button, label, scroll
from .widgets import CheckDelegate, PickTree, RuleLinks, clickable_rows, modernize, row

Qt = QtCore.Qt


class _Worker(QtCore.QThread):
    progressed = QtCore.pyqtSignal(str, float)
    finished_ok = QtCore.pyqtSignal(list)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, spec, config, flow, movable, keep_twist, thorough, pairs, fixed=None):
        super().__init__()
        self.args = (spec, config, flow, movable, keep_twist, thorough, pairs, fixed)
        self.stop = False

    def run(self):  # noqa: D401 - Qt API
        spec, config, flow, movable, keep_twist, thorough, pairs, fixed = self.args
        try:
            cands = al.auto_design(spec, config, flow, movable, keep_twist, thorough,
                                   progress=lambda t, f: self.progressed.emit(t, float(f)), cancelled=lambda: self.stop,
                                   pairs=pairs, fixed=fixed)
            self.finished_ok.emit(cands)
        except al.Cancelled:
            self.failed.emit("Cancelled.")
        except (ValueError, MissingValues) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:                        # a bug: say so rather than die silently in the thread
            self.failed.emit(f"Auto design stopped: {type(exc).__name__}: {exc}")


def _ignored_name(key: str) -> str:
    """How an ignored lab value / design requirement is named in the notes."""
    return f'"{DESIGN_REQUIREMENTS[key]}"' if key in DESIGN_REQUIREMENTS else key.partition(":")[2]


def _clear_layout(lay) -> None:
    """Empty a layout, deleting its widgets and those of the layouts nested in it."""
    while lay.count():
        it = lay.takeAt(0)
        w, sub = it.widget(), it.layout()
        if w is not None:
            w.setParent(None)
            w.deleteLater()
        elif sub is not None:
            _clear_layout(sub)
            sub.deleteLater()


class AutoDesignDialog(Dialog):
    def __init__(self, window):
        super().__init__(window)
        self.win, self.config = window, window.config
        self.spec = window.spec.copy()                  # the search works on a copy; Apply writes into the device
        self.flow = window.ebl_flow.flow if getattr(window, "ebl_flow", None) is not None else None
        self.worker: _Worker | None = None
        self._stopping: list[_Worker] = []              # aborted runs still unwinding (kept until their thread ends)
        self.cands: list[al.Candidate] = []
        self.setWindowTitle("Auto design — flake layout")
        self.resize(1180, 820)
        try:
            self.gr = al._gr(window.spec, self.config)       # graphene with metal gates (user, 2026-12-08)
        except Exception:                               # noqa: BLE001 - a stack the check cannot read: the finger-array text
            self.gr = False
        if self.gr:
            self.body.addWidget(label(
                "Graphene with metal gates and a 1D Hall bar: places the traced flakes (turn and shift only — shapes and sizes "
                "are never changed). The graphene layers are shifted (the twist kept) so their overlap, the twisted region, is "
                "as large as possible after the lab's stacking misalignment; the stack is dropped on the bottom gate where the "
                "Hall bar fitted by Stage 2's own fit has the most arms (the longest Hall bar and top gate first, then the "
                "largest twisted region); each hBN holds the window the board etch keeps. When a smaller misalignment margin "
                "than the lab's gives a longer Hall bar, only those layouts are listed, each labelled with the margin it needs.",
                "muted", wrap=True))
        else:
            self.body.addWidget(label(
                "Places the traced flakes (turn and shift only — shapes and sizes are never changed) so the stack meets the lab's "
                "rules and leaves room for the Stage 2 patterns: the device layers' overlap holds the finger pairs, the bottom hBN "
                "takes the fingers, the bottom gate lies under the channel, the middle hBN holds the contact gate, the top gate "
                "covers the device, and every electrode landing and gate contact stays free. The Hall bars and contact gate are "
                "generated by the Stage 2 generators to check each layout.", "muted", wrap=True))
        split = Splitter(Qt.Orientation.Horizontal)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 8, 0)
        self.pairs = QtWidgets.QSpinBox()
        self.pairs.setRange(0, 200)
        self.pairs.setSpecialValueText("—")
        hb = self.flow.steps.get("hall_bars") if self.flow is not None else None
        n0 = (hb.max_pairs or (int(hb.array["n"]) if hb.array else 0)) if hb is not None else 0
        if self.gr:
            be = self.flow.steps.get("board_etch") if self.flow is not None else None
            n0 = (be.max_pairs or 0) if be is not None else 0
        self.pairs.setValue(n0 or 0)
        if self.gr:
            self.pairs.setToolTip("Probe arms at most (empty: as many as the bond-pad leads take). The twisted region is made as "
                                  "large as possible first; the Hall bar then takes as many arms as fit, up to this.")
            lv.addLayout(row("Probe arms at most", self.pairs, width=160))
        else:
            self.pairs.setToolTip("How many finger pairs the twisted region must hold (the lab's designs: as on Stage 2's Hall bars). "
                                  "Among the layouts that hold them, the most compact device overlap is preferred.")
            lv.addLayout(row("Finger pairs", self.pairs, width=160))
        lv.addWidget(label("Flakes the design may move", "fieldLabel"))
        lv.addWidget(label("Ticked: placed by the auto design. Unticked: kept where it is in Flake layout (fix it by hand "
                           "first). Flakes already on the chip (Stage 2) are always kept. All unticked: nothing moves — a preliminary design "
                           "of the Hall bars, the contact gate and the gate contacts on the flakes as they are.", "hint", wrap=True))
        self.list = clickable_rows(PickTree(), boxes=False)
        self.list.setItemDelegate(CheckDelegate(self.list))
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(False)
        fixed = ef.layout_view(window.spec, self.flow).get("fixed", {}) if self.flow is not None else {}
        try:
            r = al.roles(window.spec, self.config)
            flakes = r.flakes
        except ValueError as exc:
            flakes = []
            self.body.addWidget(Banner(str(exc), "warn"))
        for layer in reversed(flakes):
            it = QtWidgets.QTreeWidgetItem(self.list, [layer.label + ("  · on the chip (Stage 2)" if layer.uid in fixed else
                                                                      ("  · not traced" if not layer.outline else ""))])
            it.setData(0, Qt.ItemDataRole.UserRole, layer.uid)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = layer.uid not in fixed and bool(layer.outline)
            it.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            if layer.uid in fixed:
                it.setToolTip(0, "On the chip already: its place comes from Stage 2 (kept)")
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
        self.list.setFixedHeight(min(300, 8 + 27 * max(self.list.topLevelItemCount(), 3)))
        lv.addWidget(self.list)
        lv.addLayout(row(None, button("Free all", lambda: self._tick_all(True), None, "Let the design place every flake not on the chip"),
                         button("Fix all", lambda: self._tick_all(False), None, "Keep every flake where it is (free the ones to place, or run as it is for the metal only)")))
        # metal already made — or kept from Stage 2 / the last auto design — stays as it is (user, 2026-11-22)
        self.made = al.made_patterns(window.spec, self.flow)
        self.keep_boxes = {}
        if self.made:
            lv.addWidget(label("Metal kept as it is", "fieldLabel"))
            for key in ("hall_bars", "contact_gate"):
                info = self.made.get(key)
                if info is None:
                    continue
                box = CheckBox(info["text"] + ("  · made (on the chip)" if info["made"] else ""))
                box.setChecked(bool(info["made"]))
                box.setToolTip("Kept as it is: the flakes are placed round it and it is not generated again. "
                               + ("Taken from Stage 2 (as found written when located)." if info["source"] == "stage2"
                                  else "Taken from the layout the auto design applied last."))
                box.toggled.connect(lambda _on: self._keep_changed())
                lv.addWidget(box)
                self.keep_boxes[key] = box
            self._keep_changed()
        self.twist = CheckBox("Keep the twist angle between the device layers")
        self.twist.setChecked(True)
        self.twist.setToolTip("The device layers lie as in their pictures, each turned by its twist (Stack tab, relative to the "
                              "device layer below); only their shift is chosen")
        lv.addWidget(self.twist)
        self.thorough = CheckBox("Thorough search (slower)")
        self.thorough.setToolTip("Keep more candidates at every stage")
        lv.addWidget(self.thorough)
        runrow = QtWidgets.QHBoxLayout()
        self.run_btn = button("Run auto design", self.run, "primary")
        self.cancel_btn = button("Abort", self.cancel, "danger", "Stop the auto design now (nothing is changed)")
        self.cancel_btn.setVisible(False)
        self.abort_btn = self.cancel_btn
        self.busy = BusyRing()
        runrow.addWidget(self.run_btn)
        runrow.addWidget(self.cancel_btn)
        runrow.addWidget(self.busy)
        runrow.addStretch(1)
        lv.addLayout(runrow)
        self.state = label("", "muted", wrap=True)
        lv.addWidget(self.state)
        self.state_links = RuleLinks(self.config)        # the lab values an error / note names: links to the Rules window
        lv.addWidget(self.state_links)
        self._link_label(self.state, self.state_links)
        # rules ignored for this session (user, 2026-11-24): the auto design runs without them; config/ is not changed
        if not hasattr(window, "auto_design_ignored"):
            window.auto_design_ignored = set()
        self.ignored: set = window.auto_design_ignored
        self.ignore_box = QtWidgets.QWidget()
        self.ignore_lay = QtWidgets.QVBoxLayout(self.ignore_box)
        self.ignore_lay.setContentsMargins(0, 4, 0, 4)
        self.ignore_lay.setSpacing(3)
        lv.addWidget(self.ignore_box)
        self._offered: list[str] = []
        self._refresh_ignore("")
        lv.addWidget(label("Layouts found", "fieldLabel"))
        self.results = clickable_rows(QtWidgets.QTreeWidget(), boxes=False)
        self.results.setHeaderHidden(True)
        self.results.setRootIsDecorated(False)
        self.results.currentItemChanged.connect(lambda *_: self.preview())
        self.results.setMinimumHeight(90)
        lv.addWidget(self.results, 1)
        self.detail = label("", "muted", wrap=True)
        lv.addWidget(self.detail)
        self.detail_links = RuleLinks(self.config)
        lv.addWidget(self.detail_links)
        self._link_label(self.detail, self.detail_links)
        area = scroll(left)                              # the left column scrolls when the window is short
        area.setMinimumWidth(340)
        split.addWidget(area)
        self.canvas = Canvas()
        self.canvas.empty_text = "Run the auto design to see a layout here"
        self.canvas.trackpad_gestures = True
        self.canvas.allow_twist = False
        split.addWidget(self.canvas)
        split.setSizes([520, 660])                       # the left column wide enough to read (user, 2026-12-10)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        self.body.addWidget(split, 1)
        foot = QtWidgets.QHBoxLayout()
        foot.addStretch(1)
        foot.addWidget(button("Close", self.close))
        self.apply_btn = button("Apply", self.apply, "primary", "Move the flakes in Flake layout to the chosen layout (Undo reverts)")
        self.apply_btn.setEnabled(False)
        foot.addWidget(self.apply_btn)
        self.body.addLayout(foot)
        modernize(self)
        self._show_current()
        # the layouts of the run applied last: listed again, the applied one chosen (user, 2026-11-22)
        saved, applied = al.saved_candidates(window.spec)
        if saved:
            self._list_candidates(saved, applied, applied)
            self.state.setText(self.state.text() + f"  The {len(saved)} layout(s) of that run are listed below.")

    def _tick_all(self, on: bool) -> None:
        for i in range(self.list.topLevelItemCount()):
            it = self.list.topLevelItem(i)
            if it.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                it.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _keep_changed(self) -> None:
        hb, cg = self.keep_boxes.get("hall_bars"), self.keep_boxes.get("contact_gate")
        if cg is not None and hb is not None:                 # the comb lies on the fingers: kept only with them
            if cg.isChecked() and not hb.isChecked():
                hb.setChecked(True)
            cg.setEnabled(hb.isChecked())
        keep_fingers = hb is not None and hb.isChecked()
        # a contact gate kept as it is is written on the middle hBN, over the device layers: those stay where they are
        try:
            holders = set(al.comb_holders(al.roles(self.win.spec, self.config)))
        except ValueError:
            holders = set()
        keep_comb = cg is not None and cg.isChecked() and cg.isEnabled()
        held = getattr(self, "_held", {})
        for i in range(self.list.topLevelItemCount()):
            it = self.list.topLevelItem(i)
            uid = it.data(0, Qt.ItemDataRole.UserRole)
            if uid not in holders:
                continue
            if keep_comb and uid not in held and it.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                held[uid] = it.checkState(0)
                it.setCheckState(0, Qt.CheckState.Unchecked)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                it.setToolTip(0, "Kept with the contact gate (it is written on the middle hBN, over the device layers)")
            elif not keep_comb and uid in held:
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(0, held.pop(uid))
                it.setToolTip(0, "")
        self._held = held
        self.pairs.setEnabled(not keep_fingers)
        if keep_fingers:
            self.pairs.setToolTip("The fingers are kept: their pair count is used")

    def _fixed(self) -> dict:
        out = {}
        for key, box in self.keep_boxes.items():
            if box.isChecked() and box.isEnabled():
                info = self.made[key]
                out[key] = info["array"] if key == "hall_bars" else {"polys": info["polys"], "reach": info["reach"]}
        return out

    @staticmethod
    def _link_label(lab, links) -> None:
        """Every text the label shows gets its rule links (user, 2026-11-22: an error links to the rule it is about)."""
        set_text = lab.setText

        def put(text: str) -> None:
            set_text(text)
            links.set_text(text)
        lab.setText = put

    # ------------------------------------------------------------------ rules ignored in this session
    def _refresh_ignore(self, text: str) -> None:
        """Offer to ignore the rules a failure (or a layout's rule errors) names, for this session only."""
        _clear_layout(self.ignore_lay)          # widgets inside nested rows too (a button left behind piled up, 2026-11-30)
        named = ([k for k in self.config.rule_refs(text) if self.config.ignorable(k)] + al.requirement_refs(text)) if text else []
        keys = list(dict.fromkeys(named + sorted(self.ignored)))
        self._offered = keys
        self.ignore_box.setVisible(bool(keys))
        if not keys:
            return
        self.ignore_lay.addWidget(label("Ignore Rules In This Session", "fieldLabel"))
        self.ignore_lay.addWidget(label("Ticked: the auto design runs as if the rule were not there, until UStack is closed: a "
                                        "requirement it states is dropped (e.g. the middle hBN round the TMD), a limit is "
                                        "not checked. A margin or clearance of a part that must sit on its insulator or off "
                                        "other metal (fingers on the bottom hBN, the contact gate on its hBN, electrodes off "
                                        "the flakes) becomes none — the part itself still has to be there, or the device "
                                        "would short. The Rules window and config/ are not changed.", "hint", wrap=True))
        for k in keys:
            kind, _, name = k.partition(":")
            if kind == "req":                   # a design requirement, not a lab value
                text = f"Ignore: {DESIGN_REQUIREMENTS[k]}"
            else:
                v = self.config.value(name) if kind == "rule" else self.config.preset(name)
                unit = (self.config.rules[name].unit if kind == "rule" else
                        (self.config.presets.get(name) or {}).get("unit", "")) or ""
                text = f"Ignore {name}" + (f"  (now {v:g} {unit})" if isinstance(v, (int, float)) else "")
            self.ignore_lay.addLayout(self._wrapped_check(text, k))
        again = QtWidgets.QHBoxLayout()
        again.setContentsMargins(0, 4, 0, 0)
        again.addWidget(button("Run again ignoring them", self.run, "primary",
                               "Run the auto design without the ticked rules (this session only)"))
        again.addStretch(1)
        self.ignore_lay.addLayout(again)

    def _wrapped_check(self, text: str, key: str) -> QtWidgets.QHBoxLayout:
        """A tick box whose text wraps (a long rule name or requirement never widens the column; user, 2026-12-10)."""
        box = CheckBox("")
        box.setProperty("caption", text)
        box.setAccessibleName(text)
        box.setChecked(key in self.ignored)
        box.toggled.connect(lambda on, k=key: (self.ignored.add(k) if on else self.ignored.discard(k)))
        lab = label(text, None, wrap=True)
        lab.setProperty("no_copy", True)                 # a click on the text ticks the box
        lab.setCursor(Qt.CursorShape.PointingHandCursor)
        lab.mousePressEvent = lambda _e, b=box: b.toggle()
        lay = QtWidgets.QHBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(box, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(lab, 1)
        return lay

    def _run_config(self):
        """The configuration this run uses: the lab's, or a session copy without the ignored rules."""
        ign = [k for k in self.ignored if self.config.ignorable(k)]
        return self.config.session_copy(ign) if ign else self.config

    # ------------------------------------------------------------------ run
    def _movable(self) -> set:
        out = set()
        for i in range(self.list.topLevelItemCount()):
            it = self.list.topLevelItem(i)
            if it.checkState(0) == Qt.CheckState.Checked:
                out.add(it.data(0, Qt.ItemDataRole.UserRole))
        return out

    def run(self) -> None:
        for _ in range(3):                              # the lab values it needs, asked all at once
            try:
                items = al.required_values(self.spec, self.config)
            except ValueError as exc:
                self.state.setText(str(exc))
                return
            if not items:
                break
            dlg = MissingValuesDialog(items, self, "Values needed", "The auto design needs these lab values (saved to config/).")
            if not dlg.exec():
                return
            apply_answers(self.config, dlg.answers())
        self.results.clear()
        self.cands = []
        self.apply_btn.setEnabled(False)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.busy.set_busy(True)
        self.state.setText("Starting …")
        self._ran_ignoring = sorted(k for k in self.ignored if self.config.ignorable(k))
        self.worker = _Worker(self.spec.copy(), self._run_config(), self.flow, self._movable(), self.twist.isChecked(),
                              self.thorough.isChecked(), self.pairs.value() or None, self._fixed())
        self.worker.progressed.connect(lambda t, f: self.state.setText(f"{min(100, max(0, int(100 * f)))} % · {t}"))
        self.worker.finished_ok.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def cancel(self) -> None:
        """Abort (user, 2026-11-21): the window is free at once; the run stops within a moment in the background
        (``ustack.cancel``: the search and the generators check the request in their inner loops) and its result,
        if any, is dropped."""
        w = self.worker
        if w is None:
            return
        w.stop = True
        for sig in (w.progressed, w.finished_ok, w.failed):
            try:
                sig.disconnect()
            except TypeError:
                pass
        self._stopping.append(w)
        w.finished.connect(lambda w=w: self._stopping.remove(w) if w in self._stopping else None)
        self.worker = None
        self._stopped()
        self.state.setText("Aborted — nothing was changed.")

    def _stopped(self) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.busy.set_busy(False)

    def _failed(self, text: str) -> None:
        self._stopped()
        ign = getattr(self, "_ran_ignoring", [])
        self.state.setText(text + (f"  (Run with these rules ignored: {', '.join(_ignored_name(k) for k in ign)}.)" if ign else ""))
        self._refresh_ignore(text)

    def _list_candidates(self, cands: list, current: int = 0, applied: int | None = None) -> None:
        self.cands = cands
        self.results.clear()
        applied = current if applied is None and getattr(self, "_from_saved", False) else applied
        for k, c in enumerate(cands, 1):
            it = QtWidgets.QTreeWidgetItem(self.results, [f"{k}. {c.summary()}" + ("  · applied" if applied == k - 1 else "")])
            it.setData(0, Qt.ItemDataRole.UserRole, k - 1)
        if cands:
            self.results.setCurrentItem(self.results.topLevelItem(min(max(current, 0), len(cands) - 1)))
            self.apply_btn.setEnabled(True)

    def _done(self, cands: list) -> None:
        self._stopped()
        ign = getattr(self, "_ran_ignoring", [])
        if ign:                                          # say it on every layout of this run
            note = ("Designed with these rules ignored (this session only, not changed in config/): "
                    + ", ".join(_ignored_name(k) for k in ign) + ".")
            for c in cands:
                c.notes.insert(0, note)
        self._list_candidates(cands)
        self.state.setText(f"{len(cands)} layout(s) found." if cands else "No layout found.")

    # ------------------------------------------------------------------ preview / apply
    def _current(self) -> al.Candidate | None:
        it = self.results.currentItem()
        return self.cands[it.data(0, Qt.ItemDataRole.UserRole)] if it is not None and self.cands else None

    def _show_current(self) -> None:
        """Before a run: the flakes where they are now, with the metal parts of the layout applied last (user, 2026-11-21:
        the planned positions stay visible when the window is opened again) — Stage 2's own patterns where it has
        generated them."""
        c = self.canvas
        c.clear_all()
        for z, layer in enumerate(self.spec.layers):
            if layer.outline:
                c.set_polygon(f"now:{layer.uid}", layer.outline, layer_color(layer, self.config), False, 100 + z, 0.10)
        plan = ef.auto_plan(self.spec)
        if plan is not None:
            sources: dict = {}
            pats = ef.layout_patterns(self.spec, self.flow, None, sources) if self.flow is not None else {}
            for uid, polys in pats.items():
                layer = self.spec.layer(uid)
                if layer is not None:
                    c.add_overlay_polys(polys, layer_color(layer, self.config), 0.5, z=150 + self.spec.layers.index(layer),
                                        width=0.6, dash=sources.get(uid) == "plan")
            if self.flow is None:
                c.add_overlay_polys(ef.auto_plan_polys(plan, "hall_bar_contacts"), "#c0a060", 0.5, z=150, width=0.6, dash=True)
                c.add_overlay_polys(ef.auto_plan_polys(plan, "contact_gate"), "#8a8f99", 0.5, z=151, width=0.6, dash=True)
            self.state.setText(f"Applied layout: {plan.get('summary', '')}. Its planned metal parts are shown (dashed) until "
                               "Stage 2 generates those patterns. Run again for new layouts.")
            self.detail.setText("  ".join(plan.get("notes") or []))
        c.fit()

    def preview(self) -> None:
        cand = self._current()
        if cand is None:
            return
        c = self.canvas
        c.clear_all()
        for z, layer in enumerate(self.spec.layers):
            poly = cand.outlines.get(layer.uid)
            if poly:
                c.set_polygon(f"cand:{layer.uid}", poly, layer_color(layer, self.config), False, 100 + z, 0.12)
        metal = getattr(cand, "metal", None) or {}
        if metal:                                       # graphene metal-gate layout: the gate, the kept window
            c.add_overlay_polys(metal.get("bottom_gate", []), "#b8860b", 0.12, z=140, width=0.8)
            c.add_overlay_polys(metal.get("kept", []), "#2e8b57", 0.0, z=149, width=0.8, dash=True)
        if cand.fingers:
            c.add_overlay_polys(cand.fingers, "#c0a060", 0.5, z=150, width=0.6)
        if cand.comb:
            c.add_overlay_polys(cand.comb, "#8a8f99", 0.5, z=151, width=0.6)
        for key, poly in cand.zones.items():
            c.add_overlay_polys([poly], "#202020", 0.15, z=152, width=1.2)
        c.fit()
        moved = ", ".join(self.spec.layer(u).label for u in cand.poses if self.spec.layer(u) is not None)
        self._refresh_ignore("  ".join(cand.errors or []))
        self.detail.setText("  ".join(cand.notes) + (f"\nMoves: {moved}." if moved else "")
                            + ("\nRule errors: " + "; ".join(cand.errors[:4]) if cand.errors else "")
                            + ("\nFinger electrodes without a clear landing: " + ", ".join(cand.blocked) if cand.blocked else "")
                            + ("\nDrawn: bottom gate (gold, filled), top gate (grey), arms (gold), the window the board etch "
                               "keeps (green, dashed)." if metal else ""))

    def apply(self) -> None:
        cand = self._current()
        if cand is None:
            return
        moved = al.apply_candidate(self.win.spec, cand, self.cands)
        self.win.layout_auto_applied(moved, cand)
        self.accept()                                   # user, 2026-11-21: Apply closes the window

    def closeEvent(self, e):  # noqa: N802 - Qt API
        if self.worker is not None and self.worker.isRunning():
            self.cancel()
        for w in list(self._stopping):
            w.wait(10000)
        super().closeEvent(e)
