"""Copy any message in UStack (user, 2026-12-10: "you should be able to copy error messages and stuff").

One application-wide event filter (``install``):

- every wrapped label (messages, notes, hints, banners, the auto design's state and reasons, the Configure problems window)
  and the text of every message box becomes selectable with the mouse: drag over it, ⌘C / Ctrl+C, or right-click › Copy /
  Select All (Qt's own menu); links in a label keep working;
- every list, tree and table (issue lists, the Check window's rule list, the step list, …) copies its selected rows with
  ⌘C / Ctrl+C, cells of a row separated by tabs, and offers right-click › Copy / Copy all where the view has no menu of its
  own.

Short one-line labels (field names, titles, buttons' captions) are left alone: they sit in rows that react to clicks."""

from __future__ import annotations

from .style import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt
QEvent = QtCore.QEvent
_MSGBOX_LABELS = ("qt_msgbox_label", "qt_msgbox_informativelabel")


def _selectable(lab: QtWidgets.QLabel) -> None:
    flags = lab.textInteractionFlags()
    want = Qt.TextInteractionFlag.TextSelectableByMouse
    if (flags & want) != want:
        lab.setTextInteractionFlags(flags | want)


def _wants_select(lab: QtWidgets.QLabel) -> bool:
    if lab.property("no_copy"):
        return False
    return (lab.wordWrap() or lab.property("banner") is not None or lab.objectName() in _MSGBOX_LABELS)


def view_text(view: QtWidgets.QAbstractItemView, everything: bool = False) -> str:
    """The selected rows (or every row) of ``view`` as text: one line per row, its shown columns separated by tabs."""
    model = view.model()
    if model is None:
        return ""
    if everything:
        idx = []

        def walk(parent):
            for r in range(model.rowCount(parent)):
                for c in range(model.columnCount(parent)):
                    idx.append(model.index(r, c, parent))
                first = model.index(r, 0, parent)
                if model.hasChildren(first):
                    walk(first)
        walk(QtCore.QModelIndex())
    else:
        idx = list(view.selectionModel().selectedIndexes()) if view.selectionModel() is not None else []
        if not idx and view.currentIndex().isValid():
            idx = [view.currentIndex()]
    header = view.horizontalHeader() if isinstance(view, QtWidgets.QTableView) else (
        view.header() if isinstance(view, QtWidgets.QTreeView) else None)
    rows: dict[tuple, dict[int, str]] = {}
    order: list[tuple] = []
    for i in idx:
        if header is not None and header.isSectionHidden(i.column()):
            continue
        key = (_path(i),)
        if key not in rows:
            rows[key] = {}
            order.append(key)
        text = i.data(Qt.ItemDataRole.DisplayRole)
        if text not in (None, ""):
            rows[key][i.column()] = str(text)
    order.sort(key=lambda k: k[0])
    return "\n".join("\t".join(v for _c, v in sorted(rows[k].items())) for k in order if rows[k])


def _path(index: QtCore.QModelIndex) -> tuple:
    out = []
    while index.isValid():
        out.append(index.row())
        index = index.parent()
    return tuple(reversed(out))


def copy_view(view: QtWidgets.QAbstractItemView, everything: bool = False) -> str:
    text = view_text(view, everything)
    if text:
        QtWidgets.QApplication.clipboard().setText(text)
    return text


class _CopyFilter(QtCore.QObject):
    def eventFilter(self, obj, ev):  # noqa: N802 (Qt name)
        t = ev.type()
        if t in (QEvent.Type.Show, QEvent.Type.Polish) and isinstance(obj, QtWidgets.QLabel):
            if _wants_select(obj):
                _selectable(obj)
        elif t == QEvent.Type.KeyPress and isinstance(obj, QtWidgets.QAbstractItemView):
            if ev.matches(QtGui.QKeySequence.StandardKey.Copy) and not obj.state() == \
                    QtWidgets.QAbstractItemView.State.EditingState:
                if copy_view(obj):
                    return True
        elif t == QEvent.Type.ContextMenu:
            view = obj.parent() if isinstance(obj.parent(), QtWidgets.QAbstractItemView) else None
            if view is not None and obj is view.viewport() and \
                    view.contextMenuPolicy() == Qt.ContextMenuPolicy.DefaultContextMenu:
                menu = QtWidgets.QMenu(view)
                one = menu.addAction("Copy")
                one.setEnabled(bool(view_text(view)))
                menu.addAction("Copy all")
                got = menu.exec(ev.globalPos())
                if got is not None:
                    copy_view(view, everything=got is not one)
                return True
        return False


def install(app: QtWidgets.QApplication) -> None:
    """Once per application."""
    if getattr(app, "_ustack_copy", None) is None:
        app._ustack_copy = _CopyFilter(app)
        app.installEventFilter(app._ustack_copy)
