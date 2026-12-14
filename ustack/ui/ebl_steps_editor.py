"""The EBL steps of a template or a device, in process order (user, 2026-11-23): add a step, drop one, move it earlier or
later, or take what the stack needs (:func:`ustack.ebl_steps.default_steps`). Every metal part of the stack needs a step
that writes it; the editor says which have none.

:class:`EBLStepsEditor` is a widget (Library › Edit template and New device › Edit Template, on the template's copy);
:class:`EBLStepsDialog` wraps it for Stage 2 › Edit steps… on the open device."""

from __future__ import annotations

from .. import ebl_steps as es
from .style import Banner, Card, ComboBox, Dialog, IconButton, QtCore, QtWidgets, Signal, button, label
from .widgets import buttons_row, clickable_rows, modernize

Qt = QtCore.Qt


class EBLStepsEditor(QtWidgets.QWidget):
    """The steps of ``spec`` (written to ``spec.ebl_steps`` on every change when ``write`` is set)."""

    changed = Signal()

    def __init__(self, spec, config, steps: list[str] | None = None, write: bool = True, parent=None):
        super().__init__(parent)
        self.spec, self.config, self.write = spec, config, write
        self._steps = list(steps if steps is not None else es.steps_of(spec, config))
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(label("EBL Steps", "cardTitle"))
        lay.addWidget(label("In process order. Stage 2 shows these steps, each with its own card; every metal part of the "
                            "stack needs the step that writes it.", "hint", wrap=True))
        self.list = clickable_rows(QtWidgets.QListWidget(), boxes=False)
        self.list.setMinimumHeight(110)
        self.list.setMaximumHeight(170)
        lay.addWidget(self.list)
        up = IconButton("arrowUp", "Move the selected step earlier in the process", size=26, icon_size=16)
        down = IconButton("arrowDown", "Move the selected step later in the process", size=26, icon_size=16)
        up.clicked.connect(lambda: self.move(-1))
        down.clicked.connect(lambda: self.move(1))
        trash = IconButton("trash", "Drop the selected step", size=26, icon_size=16)
        trash.clicked.connect(self.drop)
        lay.addLayout(buttons_row(up, down, trash, button("From the stack", self.from_stack, None,
                                                           "The steps this stack needs: one per metal part at its place in "
                                                           "the stack, the etch after the last flake for etched contacts, the "
                                                           "electrodes last")))
        self.add_combo = ComboBox()
        self.add_combo.setMinimumWidth(200)
        lay.addLayout(buttons_row(self.add_combo, button("Add step", self.add, None, "Add this step after the selected one "
                                                         "(at the end when none is selected)")))
        self.banner = Banner("", "warn")
        lay.addWidget(self.banner)
        self.refresh()

    # ------------------------------------------------------------------ state
    def steps(self) -> list[str]:
        return list(self._steps)

    def set_steps(self, steps: list[str]) -> None:
        self._steps = [k for k in steps if k in es.STEPS]
        self._commit()

    def _commit(self) -> None:
        if self.write:
            self.spec.ebl_steps = list(self._steps)
        self.refresh()
        self.changed.emit()

    def refresh(self) -> None:
        cur = self.list.currentRow()
        self.list.clear()
        for n, k in enumerate(self._steps, 1):
            kind = es.STEPS[k]
            it = QtWidgets.QListWidgetItem(f"{n}. {kind.name}" + ("" if k in es.GENERATED else "  (drawn by hand)"))
            it.setData(Qt.ItemDataRole.UserRole, k)
            it.setToolTip(kind.blurb)
            self.list.addItem(it)
        if 0 <= cur < self.list.count():
            self.list.setCurrentRow(cur)
        self.add_combo.clear()
        for k, kind in es.STEPS.items():
            if k not in self._steps:
                self.add_combo.addItem(kind.name, k)
        loose = es.unassigned_metal(self.spec, self._steps, self.config)
        self.banner.setText("No step writes " + ", ".join(l.label for l in loose) + ": add its step." if loose else "")
        self.banner.setVisible(bool(loose))

    # ------------------------------------------------------------------ edits
    def _selected(self) -> int:
        return self.list.currentRow()

    def move(self, delta: int) -> None:
        i = self._selected()
        j = i + delta
        if 0 <= i < len(self._steps) and 0 <= j < len(self._steps):
            self._steps[i], self._steps[j] = self._steps[j], self._steps[i]
            self._commit()
            self.list.setCurrentRow(j)

    def drop(self) -> None:
        i = self._selected()
        if 0 <= i < len(self._steps):
            self._steps.pop(i)
            self._commit()

    def add(self, key: str | None = None) -> None:
        key = key or self.add_combo.currentData()
        if key not in es.STEPS or key in self._steps:
            return
        i = self._selected()
        at = i + 1 if 0 <= i < len(self._steps) else len(self._steps)
        self._steps.insert(at, key)
        self._commit()
        self.list.setCurrentRow(at)

    def from_stack(self) -> None:
        self._steps = es.default_steps(self.spec, self.config)
        self._commit()


class EBLStepsDialog(Dialog):
    """Stage 2 › Edit steps…: the open device's steps (OK applies them; a dropped step keeps its data)."""

    def __init__(self, spec, config, steps: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("EBL steps")
        card = Card("EBL Steps Of This Device", "Add, drop or reorder the steps. A dropped step keeps its images and "
                                                "pattern: adding it again brings them back.")
        self.editor = EBLStepsEditor(spec, config, steps, write=False)
        card.layout.addWidget(self.editor)
        self.body.addWidget(card)
        ok = button("Apply", self.accept, "primary", "Use these steps in Stage 2")
        self.body.addLayout(buttons_row(button("Cancel", self.reject), ok))
        modernize(self)
        self.resize(460, 440)

    def steps(self) -> list[str]:
        return self.editor.steps()
