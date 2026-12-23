"""Structure source panel shared by the periodic input generators.

Builds a :class:`cell_model.Cell` from the molecule currently open in MoleditPy
(its recorded ``moleditpy_cell`` when it carries one, otherwise wrapped in a
vacuum box), from a CIF file, from an open CIF Viewer panel, or from lattice
parameters typed in by hand — optionally expanded to a supercell.

A recorded cell supplies the molecule source as it stands: the atoms are
placed at (cartesian − origin) folded into the recorded lattice, so the
molecule is never stretched, and the summary says the cell came from the
molecule. A record that is not periodic in every direction is deliberately
not consumed — the generators treat a cell as fully periodic, so honouring a
slab record would silently change the physics — and the molecule falls back
to the vacuum box.

SHARED FILE.  A byte-identical copy lives in the Gaussian Input Generator Pro
and the VASP / Quantum ESPRESSO / CP2K input generators, which build their
dialogs on it; the GROMACS and OpenMM generators vendor a copy too but call
only :func:`find_cif_viewer_widget`. All modules share the repository
version. Update the canonical repository, then materialize each pinned copy.
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import replace
from html import escape
from types import SimpleNamespace

SHARED_MODULE_NAME = "periodic-structure-panel"
SHARED_MODULE_VERSION = "1.6.1"

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import cell_preview
from .cell_model import (
    CELL_PROPERTY,
    Cell,
    cell_from_viewer_structure,
    formula,
    make_supercell,
    manual_cell,
    molecule_cell_from_property,
    molecule_to_cell,
    parse_cif_file,
    primitive_cell,
)

SOURCE_MOLECULE = "Current molecule (vacuum box)"
SOURCE_CIF = "CIF file"
SOURCE_VIEWER = "CIF Viewer panel (currently loaded)"
SOURCE_MANUAL = "Manual cell (typed in)"
SOURCES = (SOURCE_MOLECULE, SOURCE_CIF, SOURCE_VIEWER, SOURCE_MANUAL)

#: ``Cell.source`` of the cells made from the open molecule.
MOLECULE_CELLS = ("molecule", "manual", "molecule_cell")

#: How far (A) a coordinate must move to count as an edit.  RDKit's binary form
#: rounds to single precision, so undo and project files move atoms slightly.
MOVED_TOLERANCE = 1e-4

#: What the summary says when the 3D view held a changed supercell or reduced cell.
UNUSED_EDIT = (
    "The change made to the supercell or reduced cell in the 3D view is not used. "
    "Edit the molecule before expanding or reducing it."
)
ADOPTED_EDIT = (
    "The supercell or reduced cell in the 3D view was changed after it was drawn, so it "
    "is now used as the structure. Check the supercell setting."
)

#: Suffixes accepted by drag and drop.  mmCIF uses .mmcif or .cif alike.
CIF_SUFFIXES = (".cif", ".mmcif")

#: Main-window attribute holding the CIF Viewer's public API (version 1).
CIF_VIEWER_ATTR = "moleditpy_cif_viewer"


def find_cif_viewer_widget(main_window):
    """An object whose ``structure`` is the CIF Viewer's structure, or None.

    CIF Viewer 2.1.0 and later publish ``mw.moleditpy_cif_viewer``.  Older
    releases have no API: their dock is found through the plugin manager's
    window registry, falling back to a widget scan.
    """
    if main_window is None:
        return None

    hub = getattr(main_window, CIF_VIEWER_ATTR, None)
    version = getattr(hub, "api_version", None)
    if type(version) is int and version >= 1:
        # CIF Viewer 2.1.0+: its public API.  None means no structure is shown.
        try:
            structure = hub.structure()
        except Exception as exc:  # pragma: no cover - other plugin's failure
            logging.debug("CIF Viewer API structure() failed: %s", exc)
            return None
        return None if structure is None else SimpleNamespace(structure=structure)

    def _holder(window):
        if window is None:
            return None
        if getattr(window, "structure", None) is not None:
            return window
        inner = window.widget() if hasattr(window, "widget") else None
        if inner is not None and hasattr(inner, "structure"):
            return inner
        return None

    try:
        registry = getattr(getattr(main_window, "plugin_manager", None), "plugin_windows", None)
        if isinstance(registry, dict):
            for plugin_name, windows in registry.items():
                if not isinstance(windows, dict):
                    continue
                for window_id, window in windows.items():
                    key = f"{plugin_name} {window_id}".lower()
                    if "cif" not in key or "viewer" not in key:
                        continue
                    holder = _holder(window)
                    if holder is not None:
                        return holder
    except Exception as exc:  # pragma: no cover - host internals guard
        logging.debug("CIF Viewer lookup via the plugin manager failed: %s", exc)

    try:
        for child in main_window.findChildren(QWidget):
            if type(child).__name__ == "CifViewerWidget" and hasattr(child, "structure"):
                return child
    except Exception as exc:  # pragma: no cover - host internals guard
        logging.debug("CIF Viewer widget scan failed: %s", exc)
    return None


def dropped_cif_path(mime) -> str:
    """Local path of the first .cif in a drag, or "" when there is none."""
    if mime is None or not mime.hasUrls():
        return ""
    for url in mime.urls():
        path = url.toLocalFile()
        if path and os.path.splitext(path)[1].lower() in CIF_SUFFIXES:
            return path
    return ""


def accept_drop_as_copy(event) -> bool:
    """Accept a file drag as a copy. False, and refused, if the source cannot copy.

    Never acceptProposedAction(): Shift during a drag from Explorer proposes a
    move, and accepting one tells Explorer the file now lives here, so it removes
    the original. A dropped file is only ever read.
    """
    if not event.possibleActions() & Qt.DropAction.CopyAction:
        event.ignore()
        return False
    event.setDropAction(Qt.DropAction.CopyAction)
    event.accept()
    return True


def _atom_symbols(mol) -> list:
    """Element and label of every atom."""
    return [
        (atom.GetSymbol(),
         atom.GetProp("custom_symbol") if atom.HasProp("custom_symbol") else "")
        for atom in (mol.GetAtomWithIdx(index) for index in range(mol.GetNumAtoms()))
    ]


def _chemistry(mol) -> tuple:
    """Charges, radicals and bonds, as far as the molecule can tell them."""
    try:
        atoms = [mol.GetAtomWithIdx(index) for index in range(mol.GetNumAtoms())]
        return (
            [(atom.GetFormalCharge(), atom.GetNumRadicalElectrons()) for atom in atoms],
            [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), str(bond.GetBondType()))
             for bond in mol.GetBonds()],
        )
    except (AttributeError, TypeError):
        return ()


def _cell_record(mol) -> str:
    """The ``moleditpy_cell`` text, which other tools write on the open molecule."""
    return mol.GetProp(CELL_PROPERTY) if mol.HasProp(CELL_PROPERTY) else ""


class StructurePanel(QWidget):
    """Source selector + cell builder.  Emits ``changed`` on every edit."""

    changed = Signal()
    previewed = Signal()

    def __init__(self, get_molecule=None, get_cif_viewer=None, parent=None, context=None):
        super().__init__(parent)
        self.get_molecule = get_molecule
        self.get_cif_viewer = get_cif_viewer
        self.context = context
        self._last_error = ""
        self._source_molecule_snapshot = None
        # The snapshot came from a crystal this panel drew, not from the user.
        self._snapshot_from_crystal = False
        # Tells this panel's previews from another generator's or project's.
        self._preview_token = uuid.uuid4().hex
        self._handed_over = None
        self._edit_note = ""
        self._cif_cache = None
        self._preview_actors = []
        self._auto_previewed_key = None
        self.setAcceptDrops(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        source_box = QGroupBox("Structure source")
        source_form = QFormLayout(source_box)
        self.source_combo = QComboBox()
        self.source_combo.addItems(list(SOURCES))
        source_form.addRow("Source:", self.source_combo)

        self.mol_widget = QWidget()
        mol_form = QFormLayout(self.mol_widget)
        mol_form.setContentsMargins(0, 0, 0, 0)
        self.padding_spin = QDoubleSpinBox()
        self.padding_spin.setRange(0.0, 50.0)
        self.padding_spin.setSingleStep(0.5)
        self.padding_spin.setValue(6.0)
        self.padding_spin.setSuffix(" A")
        mol_form.addRow("Vacuum padding:", self.padding_spin)
        self.cubic_check = QCheckBox("Force a cubic box")
        mol_form.addRow("", self.cubic_check)
        self.per_axis_check = QCheckBox("Vacuum per axis (slab: pad c only)")
        mol_form.addRow("", self.per_axis_check)
        self.axis_widget = QWidget()
        axis_layout = QHBoxLayout(self.axis_widget)
        axis_layout.setContentsMargins(0, 0, 0, 0)
        self.axis_padding_spins = []
        for axis in "abc":
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 50.0)
            spin.setSingleStep(0.5)
            spin.setValue(6.0)
            spin.setSuffix(" A")
            spin.setMinimumWidth(88)
            axis_layout.addWidget(QLabel(f"{axis}:"))
            axis_layout.addWidget(spin)
            self.axis_padding_spins.append(spin)
        mol_form.addRow("", self.axis_widget)
        source_form.addRow(self.mol_widget)

        self.cif_widget = QWidget()
        cif_layout = QVBoxLayout(self.cif_widget)
        cif_layout.setContentsMargins(0, 0, 0, 0)
        path_row = QHBoxLayout()
        self.cif_edit = QLineEdit()
        self.cif_edit.setPlaceholderText("Path to a .cif file")
        self.load_button = QPushButton("Load CIF...")
        self.load_button.clicked.connect(self._browse_cif)
        path_row.addWidget(self.cif_edit, 1)
        path_row.addWidget(self.load_button)
        self.cif_reload_button = QPushButton("Reload")
        self.cif_reload_button.setToolTip("Read the CIF file again.")
        self.cif_reload_button.clicked.connect(self._reload_cif)
        path_row.addWidget(self.cif_reload_button)
        cif_layout.addLayout(path_row)
        source_form.addRow(self.cif_widget)

        self.expand_check = QCheckBox("Expand the asymmetric unit with the symmetry operations")
        self.expand_check.setChecked(True)
        source_form.addRow("", self.expand_check)

        self.primitive_check = QCheckBox("Reduce to the primitive cell")
        self.primitive_check.setToolTip(
            "Detects the translational symmetry of the structure and drops the repeats: "
            "a face-centred cell of 4 atoms becomes 1.\n"
            "The physics is unchanged and the code still finds the point group, but the "
            "run is far cheaper.\n"
            "Only translations are used, so this is not a full symmetry analysis."
        )
        source_form.addRow("", self.primitive_check)

        self.viewer_widget = QWidget()
        viewer_layout = QHBoxLayout(self.viewer_widget)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        self.viewer_label = QLabel("Uses the structure currently open in the CIF Viewer panel.")
        self.viewer_label.setWordWrap(True)
        self.reload_button = QPushButton("Reload")
        self.reload_button.clicked.connect(self._emit_changed)
        viewer_layout.addWidget(self.viewer_label, 1)
        viewer_layout.addWidget(self.reload_button)
        source_form.addRow(self.viewer_widget)

        self.manual_widget = QWidget()
        manual_layout = QGridLayout(self.manual_widget)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        self.manual_length_spins = []
        for column, axis in enumerate("abc"):
            spin = QDoubleSpinBox()
            spin.setRange(0.1, 1000.0)
            spin.setDecimals(5)
            spin.setSingleStep(0.1)
            spin.setValue(10.0)
            spin.setSuffix(" A")
            spin.setMinimumWidth(104)
            manual_layout.setColumnStretch(column * 2 + 1, 1)
            manual_layout.addWidget(QLabel(f"{axis}:"), 0, column * 2)
            manual_layout.addWidget(spin, 0, column * 2 + 1)
            self.manual_length_spins.append(spin)
        self.manual_angle_spins = []
        for column, angle in enumerate(("alpha", "beta", "gamma")):
            spin = QDoubleSpinBox()
            spin.setRange(1.0, 179.0)
            spin.setDecimals(3)
            spin.setSingleStep(1.0)
            spin.setValue(90.0)
            spin.setSuffix(" deg")
            spin.setMinimumWidth(104)
            manual_layout.addWidget(QLabel(f"{angle}:"), 1, column * 2)
            manual_layout.addWidget(spin, 1, column * 2 + 1)
            self.manual_angle_spins.append(spin)
        manual_note = QLabel("The open molecule is placed in this cell at its current positions.")
        manual_note.setWordWrap(True)
        manual_layout.addWidget(manual_note, 2, 0, 1, 6)
        source_form.addRow(self.manual_widget)

        layout.addWidget(source_box)

        super_box = QGroupBox("Supercell")
        super_layout = QGridLayout(super_box)
        self.repeat_spins = []
        for column, axis in enumerate("abc"):
            spin = QSpinBox()
            spin.setRange(1, 20)
            spin.setValue(1)
            spin.setMinimumWidth(72)
            super_layout.setColumnStretch(column * 2 + 1, 1)
            super_layout.addWidget(QLabel(f"{axis}:"), 0, column * 2)
            super_layout.addWidget(spin, 0, column * 2 + 1)
            self.repeat_spins.append(spin)
        layout.addWidget(super_box)

        preview_row = QWidget()
        preview_layout = QHBoxLayout(preview_row)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_button = QPushButton("Show in 3D view")
        self.preview_button.setToolTip(
            "Draw this cell in MoleditPy's own 3D view, with the unit-cell box."
        )
        self.preview_button.clicked.connect(self.preview_in_3d)
        self.clear_preview_button = QPushButton("Clear box")
        self.clear_preview_button.setToolTip("Remove the cell box from the 3D view.")
        self.clear_preview_button.clicked.connect(self.clear_3d_preview)
        self.bonds_check = QCheckBox("Bonds")
        self.bonds_check.setTristate(True)
        self.bonds_check.setCheckState(Qt.CheckState.PartiallyChecked)
        self.bonds_check.setToolTip(
            "Draw bonds inferred from covalent radii.\n"
            "Off by default: a periodic cell is cut at its faces, so every bond "
            "crossing a face is missing its partner and simply will not be drawn."
        )
        self.auto_preview_check = QCheckBox("Show automatically when a CIF is loaded")
        self.auto_preview_check.setChecked(True)
        self.auto_preview_check.setToolTip(
            "Draw the structure as soon as a CIF file (or the CIF Viewer panel) is read.\n"
            "Only a new structure triggers it, not every settings change."
        )
        preview_layout.addWidget(self.preview_button)
        preview_layout.addWidget(self.clear_preview_button)
        preview_layout.addWidget(self.bonds_check)
        preview_layout.addWidget(self.auto_preview_check)
        preview_layout.addStretch(1)
        layout.addWidget(preview_row)

        self.summary_label = QLabel("No structure yet.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        self.padding_spin.valueChanged.connect(self._emit_changed)
        self.cubic_check.toggled.connect(self._emit_changed)
        self.per_axis_check.toggled.connect(self._on_padding_mode_changed)
        for spin in self.axis_padding_spins:
            spin.valueChanged.connect(self._emit_changed)
        self.cif_edit.textChanged.connect(self._emit_changed)
        for spin in self.manual_length_spins + self.manual_angle_spins:
            spin.valueChanged.connect(self._emit_changed)
        self.expand_check.toggled.connect(self._emit_changed)
        self.primitive_check.toggled.connect(self._emit_changed)
        # Not toggled: "automatic" counts as checked, so the first click would
        # say nothing.
        self.bonds_check.stateChanged.connect(self._emit_changed)
        # Stepping a repeat spin through intermediate values must not rebuild
        # the cell at every step (a slow rebuild even makes Qt step the spin
        # again).  editingFinished alone is not enough either: on macOS a click
        # on Save takes no focus, so the edit was never committed.  So it is
        # committed when the edit ends, or after a short pause.
        self._repeat_timer = QTimer(self)
        self._repeat_timer.setSingleShot(True)
        self._repeat_timer.setInterval(300)
        self._repeat_timer.timeout.connect(self._emit_changed)
        for spin in self.repeat_spins:
            spin.valueChanged.connect(self._on_repeat_stepped)
            spin.editingFinished.connect(self._commit_repeats)

        self._on_source_changed(self.source_combo.currentText())
        self._on_padding_mode_changed(False)

    # -- state ------------------------------------------------------------

    def read_settings(self) -> dict:
        return {
            "structure_source": self.source_combo.currentText(),
            "padding": self.padding_spin.value(),
            "per_axis_padding": self.per_axis_check.isChecked(),
            "padding_axes": [spin.value() for spin in self.axis_padding_spins],
            "cubic_box": self.cubic_check.isChecked(),
            "cif_path": self.cif_edit.text(),
            "manual_lengths": [spin.value() for spin in self.manual_length_spins],
            "manual_angles": [spin.value() for spin in self.manual_angle_spins],
            "expand_symmetry": self.expand_check.isChecked(),
            "primitive_cell": self.primitive_check.isChecked(),
            "auto_preview_3d": self.auto_preview_check.isChecked(),
            "preview_bonds": self.bond_choice(),
            "supercell": [spin.value() for spin in self.repeat_spins],
        }

    def apply_settings(self, settings: dict) -> None:
        source = settings.get("structure_source")
        if source in SOURCES:
            self.source_combo.setCurrentText(source)
        self.padding_spin.setValue(float(settings.get("padding", 6.0)))
        self.per_axis_check.setChecked(bool(settings.get("per_axis_padding", False)))
        for spin, value in zip(self.axis_padding_spins, settings.get("padding_axes") or [6.0, 6.0, 6.0]):
            spin.setValue(float(value))
        self.cubic_check.setChecked(bool(settings.get("cubic_box", False)))
        self.cif_edit.setText(str(settings.get("cif_path", "") or ""))
        for spin, value in zip(self.manual_length_spins, settings.get("manual_lengths") or [10.0, 10.0, 10.0]):
            spin.setValue(float(value))
        for spin, value in zip(self.manual_angle_spins, settings.get("manual_angles") or [90.0, 90.0, 90.0]):
            spin.setValue(float(value))
        self.expand_check.setChecked(bool(settings.get("expand_symmetry", True)))
        self.primitive_check.setChecked(bool(settings.get("primitive_cell", False)))
        self.auto_preview_check.setChecked(bool(settings.get("auto_preview_3d", True)))
        choice = settings.get("preview_bonds", None)
        self.bonds_check.setCheckState(
            Qt.CheckState.PartiallyChecked if choice is None
            else (Qt.CheckState.Checked if choice else Qt.CheckState.Unchecked)
        )
        repeats = settings.get("supercell") or [1, 1, 1]
        for spin, value in zip(self.repeat_spins, repeats):
            spin.setValue(max(1, int(value)))
        # Restoring settings is not an edit to commit later.
        self._repeat_timer.stop()

    # -- cell -------------------------------------------------------------

    def build_cell(self) -> Cell:
        """Build the cell for the current settings.  Raises ValueError on failure."""
        cell = self._unreduced_cell()
        if self.primitive_check.isChecked():
            # Reduce first: a supercell of the primitive cell is what the user
            # asked for, and reducing afterwards would just undo it.
            cell = primitive_cell(cell)
        return make_supercell(cell, [spin.value() for spin in self.repeat_spins])

    def _unreduced_cell(self) -> Cell:
        """The cell of the chosen source, before reduction and repeats."""
        self._edit_note = ""
        source = self.source_combo.currentText()
        if source == SOURCE_VIEWER:
            dock = self.get_cif_viewer() if self.get_cif_viewer is not None else None
            if dock is None:
                raise ValueError(
                    "The CIF Viewer panel is not open. Open it from View > CIF Viewer "
                    "Panel, or choose the CIF file source."
                )
            cell = cell_from_viewer_structure(
                getattr(dock, "structure", None),
                expand_asymmetric=self.expand_check.isChecked(),
            )
        elif source == SOURCE_CIF:
            path = self.cif_edit.text().strip()
            if not path:
                raise ValueError("Choose a CIF file first.")
            if not os.path.isfile(path):
                raise ValueError(f"CIF file not found:\n{path}")
            cell = self._read_cif(path)
        elif source == SOURCE_MANUAL:
            mol = self._source_molecule()
            if mol is None:
                raise ValueError("No molecule is loaded in MoleditPy.")
            cell = manual_cell(mol, self.manual_lengths(), self.manual_angles())
        else:
            mol = self._source_molecule()
            if mol is None:
                raise ValueError("No molecule is loaded in MoleditPy.")
            # A cell recorded on the molecule itself (by the Cell Editor, an
            # analyzer or the MD suite) is the user's actual cell; the vacuum
            # box is only for molecules that carry none.
            cell = molecule_cell_from_property(mol)
            if cell is None:
                cell = molecule_to_cell(
                    mol,
                    padding=self.padding(),
                    cubic=self.cubic_check.isChecked() and not self.per_axis_check.isChecked(),
                )
        return cell

    def _read_cif(self, path: str) -> Cell:
        """The cell in a CIF, read again only when the file or the toggle changed."""
        stat = os.stat(path)
        expand = self.expand_check.isChecked()
        key = (path, stat.st_mtime_ns, stat.st_size, expand)
        if self._cif_cache is None or self._cif_cache[0] != key:
            self._cif_cache = (key, parse_cif_file(path, expand=expand))
        cell = self._cif_cache[1]
        # Fresh arrays every time: a caller changing its cell must not change
        # the next one.
        return replace(
            cell,
            lattice=cell.lattice.copy(),
            atoms=tuple(replace(atom, fract=atom.fract.copy(), cart=atom.cart.copy())
                        for atom in cell.atoms),
        )

    def refresh_summary(self, cell=None, error: str = "") -> None:
        if error:
            self.summary_label.setText(f"<b>{escape(error)}</b>")
            return
        if cell is None:
            self.summary_label.setText("No structure yet.")
            return
        # Every dialog calls this after a successful build, which makes it the
        # one place that sees a new structure arrive.
        self.auto_preview(cell)

        if cell.source == "cif_viewer":
            self.viewer_label.setText(f"Copied from the CIF Viewer panel: <b>{cell.name}</b>")
        a, b, c = cell.lengths
        alpha, beta, gamma = cell.angles
        recorded = (
            "Using the cell recorded on the molecule itself.<br>"
            if cell.source == "molecule_cell" else ""
        )
        self.summary_label.setText(
            f"{recorded}{len(cell.atoms)} atoms — {formula(cell)}<br>"
            f"a={a:.4f} b={b:.4f} c={c:.4f} A, "
            f"alpha={alpha:.2f} beta={beta:.2f} gamma={gamma:.2f} deg, "
            f"V={cell.volume:.2f} A<sup>3</sup>"
            + (
                f"<br><b>{self._edit_note}</b>"
                if self._edit_note and cell.source in MOLECULE_CELLS else ""
            )
        )

    # -- drag and drop ----------------------------------------------------

    def source_template(self, cell):
        """The molecule this cell was boxed from, when the atoms still line up.

        Handing it back to the preview keeps the double bonds, aromaticity and
        charges the user drew; a rebuilt molecule would show single bonds only.
        """
        if cell is None or cell.source not in MOLECULE_CELLS or self.get_molecule is None:
            return None
        try:
            molecule = self._source_molecule()
        except Exception as exc:  # pragma: no cover - host API guard
            logging.debug("Could not read the molecule for the preview: %s", exc)
            return None
        if molecule is None:
            return None
        try:
            indices = [atom.source_index for atom in cell.atoms]
            if not all(isinstance(index, int) and 0 <= index < molecule.GetNumAtoms()
                       for index in indices) or len(set(indices)) != len(indices):
                return None
        except AttributeError:
            return None
        return molecule

    def bond_choice(self):
        """True/False when the user has decided, None to leave it automatic."""
        state = self.bonds_check.checkState()
        if state == Qt.CheckState.PartiallyChecked:
            return None
        return state == Qt.CheckState.Checked

    def load_cif_path(self, path: str) -> None:
        """Point the panel at a CIF, switching the source over to match.

        Dropping a file is a request to use it, so leaving the source on
        "current molecule" would silently ignore the drop.  The same path again
        reads the file again: it may have been rewritten since.
        """
        self._cif_cache = None
        self._auto_previewed_key = None
        # One signal, once both are set: the old path must not be read first.
        self.cif_edit.blockSignals(True)
        self.cif_edit.setText(str(path))
        self.cif_edit.blockSignals(False)
        if self.source_combo.currentText() == SOURCE_CIF:
            self._emit_changed()
        else:
            self.source_combo.setCurrentText(SOURCE_CIF)

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Drops land on this panel only, not on the whole dialog."""
        if dropped_cif_path(event.mimeData()):
            accept_drop_as_copy(event)
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt naming
        path = dropped_cif_path(event.mimeData())
        if not path:
            event.ignore()
            return
        if accept_drop_as_copy(event):
            self.load_cif_path(path)

    # -- 3D preview -------------------------------------------------------

    def preview_in_3d(self) -> None:
        """Draw the current cell, box included, in MoleditPy's 3D view.

        The view is only brought to the front for a crystal.  A molecule in a
        vacuum box is the one being edited, so the 2D editor is left in place
        even when the button is pressed deliberately.
        """
        try:
            cell = self.build_cell()
            template = self.source_template(cell)
            self._show(cell, template)
        except (ValueError, OSError, AttributeError, ImportError, RuntimeError) as exc:
            QMessageBox.warning(self, "3D preview", str(exc))
            return
        self._auto_previewed_key = None
        if self._cuts_molecule(cell, template):
            # Asked for, so the next settings change leaves it on screen.
            self._auto_previewed_key = self._preview_key(cell)
        self.previewed.emit()

    def _show(self, cell, template) -> None:
        """Hand the cell to the host, marked as this panel's, and remember it."""
        # Read for a crystal too: the preview is about to replace the user's
        # molecule in the app, and this is the last chance to remember it.
        source = self._source_molecule()
        if cell.source not in MOLECULE_CELLS:
            source = None
        try:
            self._preview_actors = cell_preview.show_cell(
                self.context, cell, self._preview_actors,
                show_bonds=self.bond_choice(), template=template,
                mark=self._preview_token, source=source,
            )
        finally:
            # Also when drawing failed: the host may hold the molecule already.
            self._remember_handover(cell, source)

    def _cuts_molecule(self, cell, template) -> bool:
        """True when the cell holds only part of the open molecule."""
        return (template is not None and cell.ghosts_dropped + len(cell.atoms)
                < template.GetNumAtoms())

    def _preview_key(self, cell) -> tuple:
        return (cell.name, cell.source,
                tuple(float(v) for row in cell.lattice for v in row),
                tuple((atom.element, atom.occupancy, tuple(float(v) for v in atom.cart))
                      for atom in cell.atoms),
                self.bond_choice())

    def auto_preview(self, cell) -> None:
        """Show a newly loaded crystal without being asked.

        Fires only when the structure itself changes, so tweaking a k-mesh or a
        supercell does not redraw the 3D view on every keystroke.  Failures stay
        silent: this was not something the user clicked.
        """
        if cell is None or not self.auto_preview_check.isChecked():
            return
        if self._is_expanded():
            # A supercell expansion is drawn only on request ("Show in 3D
            # view"). Auto-drawing it would hand the expanded molecule to
            # the host as its current molecule on every repeat edit.
            return
        # A molecule wrapped in a vacuum box is shown too: its boundary is
        # exactly what the padding settings are there to control.
        key = self._preview_key(cell)
        if key == self._auto_previewed_key:
            return
        try:
            template = self.source_template(cell)
            if self._cuts_molecule(cell, template):
                # Reducing the open molecule's cell must not remove its atoms
                # from the app: keep them all and draw the smaller box.
                self._show(self._unreduced_cell(), template)
                self._preview_actors = cell_preview.draw_cell_box(
                    self.context, cell, self._preview_actors)
            else:
                self._show(cell, template)
            self._auto_previewed_key = key
        except (ValueError, OSError, AttributeError, ImportError, RuntimeError) as exc:
            logging.debug("Automatic 3D preview skipped: %s", exc)

    def clear_3d_preview(self) -> None:
        """Remove the cell box.  Safe to call when nothing was drawn."""
        self._auto_previewed_key = None
        self._preview_actors = cell_preview.clear_cell_box(
            self.context, self._preview_actors
        )

    # -- internals --------------------------------------------------------

    def _is_preview_molecule(self, mol) -> bool:
        if mol is None:
            return False
        try:
            return bool(mol.HasProp(cell_preview.PREVIEW_MOLECULE_PROP))
        except Exception:
            return False

    def source_molecule(self):
        """The molecule the molecule and manual sources build from, or None.

        Not always the host's current molecule, which may be a preview: read
        charges and the like from this one.
        """
        return self._source_molecule()

    def forget_source_molecule(self) -> None:
        """Drop the remembered molecule: the document was closed or replaced."""
        self._source_molecule_snapshot = None
        self._snapshot_from_crystal = False
        self._handed_over = None
        self._edit_note = ""
        self._auto_previewed_key = None

    def _source_molecule(self):
        """The molecule to build a cell from, for the molecule/manual sources.

        The 3D preview hands the host a molecule built from the cell by
        assigning ``context.current_molecule`` -- for a supercell that is the
        *expanded* structure.  Building the next cell from it would multiply
        an already-expanded cell again on every edit (3 atoms at 2x2x2 grew
        24 -> 192 -> 1536 -> ... that way).  Preview molecules are marked, with
        this panel's token when it drew them.  In order:

        - no molecule: there is no source, and nothing is remembered;
        - an unmarked molecule is the user's own, and is remembered;
        - this panel's preview, as it was handed over: the remembered molecule;
        - a preview carrying the molecule it was expanded or reduced from: that
          molecule, also in a new dialog, another generator or a reloaded
          project (:func:`cell_preview.store_source_molecule` says why it wins
          over the cell recorded on the preview), unless the drawn atoms were
          changed while no dialog followed them: then those atoms;
        - this panel's preview, changed since (atoms moved in the 3D view, a
          plugin's optimizer, another recorded cell): the changed molecule is
          the new source;
        - any other preview is taken as it stands, with its recorded cell.
        """
        self._edit_note = ""
        if self.get_molecule is None:
            return self._source_molecule_snapshot
        try:
            mol = self.get_molecule()
        except Exception:
            return self._source_molecule_snapshot
        if mol is None:
            self.forget_source_molecule()
            return None
        if self._is_preview_molecule(mol):
            shown = self._handed_over if self._is_own_preview(mol) else None
            edited = shown is not None and not self._as_handed_over(mol, shown)
            if shown is not None and not edited and self._source_molecule_snapshot is not None:
                return self._source_molecule_snapshot
            stored = cell_preview.stored_source_molecule(mol)
            if stored is not None and shown is None and cell_preview.drawn_atoms_changed(mol):
                # Changed while no dialog followed it. Going back to the stored
                # molecule would draw over the user's work.
                self._edit_note = ADOPTED_EDIT
            elif stored is not None:
                # What was changed is a supercell, and there is no way back from
                # it to the molecule, so say that the change is not used.
                self._edit_note = UNUSED_EDIT if edited and shown.partial else ""
                self._source_molecule_snapshot = stored
                self._snapshot_from_crystal = False
                return stored
            if edited:
                # A supercell without its stored source is an earlier preview,
                # brought back by undo.
                partial = shown.partial and not shown.stored
                if not (partial or (shown.expanded and self._is_expanded())):
                    return self._adopt_edited(mol, shown)
                if self._source_molecule_snapshot is not None:
                    self._edit_note = UNUSED_EDIT
                    return self._source_molecule_snapshot
            self._snapshot_from_crystal = shown is not None and shown.crystal
        else:
            self._snapshot_from_crystal = False
        self._source_molecule_snapshot = mol
        return mol

    def _is_own_preview(self, mol) -> bool:
        try:
            return mol.GetProp(cell_preview.PREVIEW_MOLECULE_PROP) == self._preview_token
        except Exception:
            return False

    def _is_expanded(self) -> bool:
        return any(spin.value() > 1 for spin in self.repeat_spins)

    def _remember_handover(self, cell, source) -> None:
        """Note what the host now holds, to tell an edited preview from our own."""
        try:
            mol = getattr(self.context, "current_molecule", None)
            if mol is None or not self._is_own_preview(mol):
                return
            crystal = cell.source not in MOLECULE_CELLS
            self._handed_over = SimpleNamespace(
                crystal=crystal,
                expanded=crystal and self._is_expanded(),
                # A supercell or a reduced cell of the user's molecule.
                partial=not crystal and not cell_preview.holds_whole_molecule(cell, source),
                stored=bool(mol.HasProp(cell_preview.PREVIEW_SOURCE_PROP)),
            )
            self._note_state(mol, self._handed_over)
        except Exception as exc:  # pragma: no cover - host molecule guard
            logging.debug("Could not remember the preview molecule: %s", exc)
            self._handed_over = None
            return
        if crystal and self._snapshot_from_crystal:
            # The next crystal replaces the last one, not the user's molecule.
            self._source_molecule_snapshot = None
            self._snapshot_from_crystal = False

    @staticmethod
    def _note_state(mol, shown) -> None:
        shown.symbols = _atom_symbols(mol)
        shown.positions = cell_preview.conformer_positions(mol)
        shown.chemistry = _chemistry(mol)
        shown.record = _cell_record(mol)

    @staticmethod
    def _as_handed_over(mol, shown) -> bool:
        """True while the host's preview still is what this panel gave it."""
        try:
            if _atom_symbols(mol) != shown.symbols or _cell_record(mol) != shown.record:
                return False
            moved = np.abs(cell_preview.conformer_positions(mol) - shown.positions)
            if moved.size and not moved.max() <= MOVED_TOLERANCE:
                return False
            # A crystal has no chemistry of its own, and the host may add some
            # (radicals, when it sanitises the bare atoms).
            return shown.crystal or shown.partial or _chemistry(mol) == shown.chemistry
        except Exception as exc:
            logging.debug("Could not compare the preview molecule: %s", exc)
            return True

    def _adopt_edited(self, mol, shown):
        """Take the changed preview as the new source molecule."""
        try:
            source = cell_preview.clean_molecule_copy(mol)
            self._note_state(mol, shown)
            shown.partial = False
        except Exception as exc:  # pragma: no cover - host molecule guard
            logging.debug("Could not copy the changed preview: %s", exc)
            return mol
        self._source_molecule_snapshot = source
        self._snapshot_from_crystal = shown.crystal
        return source

    def manual_lengths(self):
        return tuple(spin.value() for spin in self.manual_length_spins)

    def manual_angles(self):
        return tuple(spin.value() for spin in self.manual_angle_spins)

    def padding(self):
        """Scalar padding, or one value per axis when per-axis mode is on."""
        if self.per_axis_check.isChecked():
            return [spin.value() for spin in self.axis_padding_spins]
        return self.padding_spin.value()

    def _on_padding_mode_changed(self, checked) -> None:
        per_axis = self.per_axis_check.isChecked()
        self.axis_widget.setVisible(per_axis)
        self.padding_spin.setEnabled(not per_axis)
        # A cubic box and per-axis vacuum are contradictory requests.
        self.cubic_check.setEnabled(not per_axis)
        self._emit_changed()

    def _on_source_changed(self, text: str) -> None:
        self.mol_widget.setVisible(text == SOURCE_MOLECULE)
        self.cif_widget.setVisible(text == SOURCE_CIF)
        self.viewer_widget.setVisible(text == SOURCE_VIEWER)
        self.manual_widget.setVisible(text == SOURCE_MANUAL)
        # The asymmetric-unit toggle drives both crystal sources.
        self.expand_check.setVisible(text in (SOURCE_CIF, SOURCE_VIEWER))
        self._emit_changed()

    def _browse_cif(self) -> None:  # pragma: no cover - file dialog
        path, _ = QFileDialog.getOpenFileName(
            self, "Open CIF", self.cif_edit.text(), "CIF files (*.cif);;All files (*)"
        )
        if path:
            self.load_cif_path(path)

    def _reload_cif(self, *_args) -> None:
        self.load_cif_path(self.cif_edit.text())

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt naming
        # A closed dialog must not draw into the app a moment later.
        if not self.window().isVisible():
            self._repeat_timer.stop()
        super().hideEvent(event)

    def _on_repeat_stepped(self, *_args) -> None:
        self._repeat_timer.start()

    def _commit_repeats(self) -> None:
        self._repeat_timer.stop()
        self._emit_changed()

    def _emit_changed(self, *_args) -> None:
        self.changed.emit()
