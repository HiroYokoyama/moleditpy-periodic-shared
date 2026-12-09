import json
import os
import sys
import types
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import Qt  # noqa: E402

from periodic_shared import cell_model as cm  # noqa: E402
from periodic_shared import structure_panel as sp  # noqa: E402

from test_cell_model import CUBIC_CIF, _FakeMol  # noqa: E402


# -- shared module identity ------------------------------------------------


@pytest.mark.parametrize(
    "module,name,version",
    [
        (cm, "periodic-cell-model", "1.4.1"),
        (sp, "periodic-structure-panel", "1.4.1"),
        (__import__("periodic_shared.elements", fromlist=["x"]), "periodic-elements", "1.4.1"),
    ],
)
def test_shared_module_identity(module, name, version):
    """A shared file copied from another plugin must match the pinned version."""
    assert module.SHARED_MODULE_NAME == name
    assert module.SHARED_MODULE_VERSION == version


# -- CIF Viewer interop ----------------------------------------------------


def _viewer_structure(is_asymmetric=False, atoms=None):
    lattice = cm.cell_vectors((4.0, 4.0, 4.0), (90.0, 90.0, 90.0))
    if atoms is None:
        atoms = [
            types.SimpleNamespace(
                label="Na1", element="Na", fract=np.array([0.0, 0.0, 0.0]), occupancy=1.0
            ),
            types.SimpleNamespace(
                label="Cl1", element="Cl", fract=np.array([0.5, 0.5, 0.5]), occupancy=1.0
            ),
        ]
    return types.SimpleNamespace(
        name="NaCl",
        cell_lengths=(4.0, 4.0, 4.0),
        cell_angles=(90.0, 90.0, 90.0),
        lattice=lattice,
        atoms=atoms,
        space_group="F m -3 m",
        is_asymmetric_unit_only=is_asymmetric,
    )


def test_cell_from_viewer_structure():
    cell = cm.cell_from_viewer_structure(_viewer_structure())
    assert cell.source == "cif_viewer"
    assert cell.name == "NaCl"
    assert [atom.element for atom in cell.atoms] == ["Na", "Cl"]
    assert cell.lengths == (4.0, 4.0, 4.0)
    assert np.allclose(cell.atoms[1].cart, [2.0, 2.0, 2.0])


def test_cell_from_viewer_structure_derives_missing_parameters():
    structure = _viewer_structure()
    structure.cell_lengths = None
    structure.cell_angles = None
    cell = cm.cell_from_viewer_structure(structure)
    assert cell.lengths == pytest.approx((4.0, 4.0, 4.0))
    assert cell.angles == pytest.approx((90.0, 90.0, 90.0))


def test_cell_from_viewer_structure_wraps_positions():
    atoms = [types.SimpleNamespace(label="H1", element="H", fract=np.array([1.25, -0.5, 0.0]))]
    cell = cm.cell_from_viewer_structure(_viewer_structure(atoms=atoms))
    assert np.allclose(cell.atoms[0].fract, [0.25, 0.5, 0.0])


def test_cell_from_viewer_structure_rejects_empty():
    with pytest.raises(ValueError):
        cm.cell_from_viewer_structure(None)
    with pytest.raises(ValueError, match="no atoms"):
        cm.cell_from_viewer_structure(_viewer_structure(atoms=[]))


def test_cell_from_viewer_structure_rejects_bad_lattice():
    structure = _viewer_structure()
    structure.lattice = np.zeros((2, 2))
    with pytest.raises(ValueError, match="lattice"):
        cm.cell_from_viewer_structure(structure)


def test_cell_from_viewer_asymmetric_needs_spacegroup_expansion(monkeypatch):
    monkeypatch.setattr(cm, "_spacegroup_operations", lambda symbol: [])
    with pytest.raises(ValueError, match="asymmetric unit"):
        cm.cell_from_viewer_structure(_viewer_structure(is_asymmetric=True))


def test_cell_from_viewer_asymmetric_expands_when_ops_available(monkeypatch):
    ops = [cm.parse_symmetry_operation(op) for op in ("x, y, z", "x+1/2, y+1/2, z+1/2")]
    monkeypatch.setattr(cm, "_spacegroup_operations", lambda symbol: ops)
    cell = cm.cell_from_viewer_structure(_viewer_structure(is_asymmetric=True))
    assert len(cell.atoms) == 4


def test_cell_from_viewer_asymmetric_can_be_taken_as_is():
    cell = cm.cell_from_viewer_structure(
        _viewer_structure(is_asymmetric=True), expand_asymmetric=False
    )
    assert len(cell.atoms) == 2


# -- viewer lookup ---------------------------------------------------------


class _FakeDock:
    def __init__(self, inner):
        self._inner = inner

    def widget(self):
        return self._inner


def test_find_cif_viewer_widget_via_plugin_manager():
    panel = types.SimpleNamespace(structure=_viewer_structure())
    main_window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(
            plugin_windows={"CIF Viewer": {"cif_viewer_panel": _FakeDock(panel)}}
        )
    )
    assert sp.find_cif_viewer_widget(main_window) is panel


def test_find_cif_viewer_widget_accepts_direct_holder():
    panel = types.SimpleNamespace(structure=_viewer_structure())
    main_window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(
            plugin_windows={"CIF Viewer": {"cif_viewer_panel": panel}}
        )
    )
    assert sp.find_cif_viewer_widget(main_window) is panel


def test_find_cif_viewer_widget_ignores_other_plugins():
    other = types.SimpleNamespace(structure=_viewer_structure())
    main_window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(
            plugin_windows={"Cube Viewer": {"cube_panel": other}}
        ),
        findChildren=lambda _cls: [],
    )
    assert sp.find_cif_viewer_widget(main_window) is None


def test_find_cif_viewer_widget_handles_missing_host():
    assert sp.find_cif_viewer_widget(None) is None


# -- panel behaviour (real Qt) --------------------------------------------


@pytest.fixture
def panel(qapp, tmp_path):
    cif = tmp_path / "cubic.cif"
    cif.write_text(CUBIC_CIF, encoding="utf-8")
    mol = _FakeMol(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    viewer = types.SimpleNamespace(structure=_viewer_structure())
    widget = sp.StructurePanel(get_molecule=lambda: mol, get_cif_viewer=lambda: viewer)
    widget._cif_path = str(cif)
    yield widget
    widget.deleteLater()


def test_panel_defaults_to_molecule_source(panel):
    cell = panel.build_cell()
    assert cell.source == "molecule"
    assert len(cell.atoms) == 3


def test_panel_molecule_padding_changes_box(panel):
    panel.padding_spin.setValue(10.0)
    assert panel.build_cell().lengths[1] > 20.0


def test_panel_cif_source(panel):
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(panel._cif_path)
    cell = panel.build_cell()
    assert cell.source == "cif"
    assert len(cell.atoms) == 2


def test_panel_cif_source_requires_path(panel):
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText("")
    with pytest.raises(ValueError, match="Choose a CIF file"):
        panel.build_cell()


def test_panel_cif_source_reports_missing_file(panel, tmp_path):
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(str(tmp_path / "nope.cif"))
    with pytest.raises(ValueError, match="not found"):
        panel.build_cell()


def test_panel_viewer_source(panel):
    panel.source_combo.setCurrentText(sp.SOURCE_VIEWER)
    cell = panel.build_cell()
    assert cell.source == "cif_viewer"
    assert len(cell.atoms) == 2


def test_panel_viewer_source_without_panel(qapp):
    widget = sp.StructurePanel(get_molecule=lambda: None, get_cif_viewer=lambda: None)
    widget.source_combo.setCurrentText(sp.SOURCE_VIEWER)
    with pytest.raises(ValueError, match="not open"):
        widget.build_cell()
    widget.deleteLater()


def test_panel_requires_a_molecule(qapp):
    widget = sp.StructurePanel(get_molecule=lambda: None)
    with pytest.raises(ValueError, match="No molecule"):
        widget.build_cell()
    widget.deleteLater()


def test_panel_manual_source(panel):
    panel.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    for spin, value in zip(panel.manual_length_spins, (5.0, 6.0, 7.0)):
        spin.setValue(value)
    for spin, value in zip(panel.manual_angle_spins, (80.0, 100.0, 110.0)):
        spin.setValue(value)
    cell = panel.build_cell()
    assert cell.source == "manual"
    assert cell.lengths == (5.0, 6.0, 7.0)
    assert cell.angles == (80.0, 100.0, 110.0)
    assert len(cell.atoms) == 3
    assert panel.manual_widget.isVisibleTo(panel) or not panel.manual_widget.isHidden()
    assert panel.mol_widget.isHidden()
    assert panel.cif_widget.isHidden()


def test_panel_manual_source_requires_a_molecule(qapp):
    widget = sp.StructurePanel(get_molecule=lambda: None)
    widget.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    with pytest.raises(ValueError, match="No molecule"):
        widget.build_cell()
    widget.deleteLater()


def test_panel_manual_source_rejects_an_impossible_lattice(panel):
    panel.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    for spin in panel.manual_angle_spins:
        spin.setValue(170.0)
    with pytest.raises(ValueError):
        panel.build_cell()


def test_panel_manual_settings_round_trip(panel, qapp):
    panel.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    for spin, value in zip(panel.manual_length_spins, (4.5, 5.5, 6.5)):
        spin.setValue(value)
    for spin, value in zip(panel.manual_angle_spins, (75.0, 95.0, 105.0)):
        spin.setValue(value)
    settings = panel.read_settings()
    assert settings["manual_lengths"] == [4.5, 5.5, 6.5]
    assert settings["manual_angles"] == [75.0, 95.0, 105.0]
    other = sp.StructurePanel(get_molecule=lambda: None)
    other.apply_settings(settings)
    assert other.source_combo.currentText() == sp.SOURCE_MANUAL
    assert other.manual_lengths() == (4.5, 5.5, 6.5)
    assert other.manual_angles() == (75.0, 95.0, 105.0)
    other.deleteLater()


def test_panel_applies_supercell(panel):
    panel.repeat_spins[0].setValue(2)
    panel.repeat_spins[2].setValue(3)
    assert len(panel.build_cell().atoms) == 3 * 6


def test_panel_visibility_follows_source(panel):
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    assert panel.cif_widget.isVisibleTo(panel)
    assert not panel.mol_widget.isVisibleTo(panel)
    assert panel.expand_check.isVisibleTo(panel)

    panel.source_combo.setCurrentText(sp.SOURCE_VIEWER)
    assert panel.viewer_widget.isVisibleTo(panel)
    assert not panel.cif_widget.isVisibleTo(panel)

    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    assert panel.mol_widget.isVisibleTo(panel)
    assert not panel.expand_check.isVisibleTo(panel)


def test_panel_settings_roundtrip(panel):
    settings = {
        "structure_source": sp.SOURCE_CIF,
        "padding": 8.5,
        "per_axis_padding": True,
        "padding_axes": [1.0, 2.0, 12.0],
        "cubic_box": True,
        "cif_path": panel._cif_path,
        "manual_lengths": [10.0, 10.0, 10.0],
        "manual_angles": [90.0, 90.0, 90.0],
        "expand_symmetry": False,
        "primitive_cell": True,
        "auto_preview_3d": False,
        "preview_bonds": True,
        "supercell": [2, 3, 4],
    }
    panel.apply_settings(settings)
    assert panel.read_settings() == settings


def test_panel_settings_ignore_unknown_source(panel):
    panel.apply_settings({"structure_source": "nonsense"})
    assert panel.source_combo.currentText() in sp.SOURCES


def test_panel_emits_changed_on_edit(panel):
    seen = []
    panel.changed.connect(lambda: seen.append(1))
    panel.padding_spin.setValue(7.5)
    assert seen


def test_panel_summary_reports_cell_and_errors(panel):
    panel.refresh_summary(panel.build_cell())
    assert "atoms" in panel.summary_label.text()
    panel.refresh_summary(error="boom")
    assert "boom" in panel.summary_label.text()
    panel.refresh_summary(None)
    assert "No structure" in panel.summary_label.text()


def test_panel_summary_labels_viewer_source(panel):
    panel.source_combo.setCurrentText(sp.SOURCE_VIEWER)
    panel.refresh_summary(panel.build_cell())
    assert "CIF Viewer" in panel.viewer_label.text()


def _recorded_mol(pbc=(True, True, True), payload=None):
    if payload is None:
        payload = json.dumps({
            "lattice": [[6.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 8.0]],
            "origin": [0.0, 0.0, 0.0],
            "pbc": list(pbc),
        })
    return _FakeMol(
        ["O", "H", "H"], [[1, 1, 1], [1.96, 1, 1], [0.76, 1.9, 1]],
        props={cm.CELL_PROPERTY: payload},
    )


def test_panel_molecule_source_honours_a_recorded_cell(qapp):
    mol = _recorded_mol()
    widget = sp.StructurePanel(get_molecule=lambda: mol)
    cell = widget.build_cell()
    assert cell.source == "molecule_cell"
    assert cell.lengths == pytest.approx((6.0, 7.0, 8.0))
    assert len(cell.atoms) == 3
    widget.refresh_summary(cell)
    assert "recorded on the molecule" in widget.summary_label.text()
    assert widget.source_template(cell) is mol
    widget.deleteLater()


def test_panel_molecule_source_falls_back_for_partial_pbc(qapp):
    widget = sp.StructurePanel(get_molecule=lambda: _recorded_mol(pbc=(True, True, False)))
    cell = widget.build_cell()
    assert cell.source == "molecule"
    widget.deleteLater()


def test_panel_molecule_source_falls_back_for_a_malformed_record(qapp):
    widget = sp.StructurePanel(get_molecule=lambda: _recorded_mol(payload="{broken"))
    cell = widget.build_cell()
    assert cell.source == "molecule"
    widget.deleteLater()


# -- automatic 3D preview ---------------------------------------------------


class _RecordingPlotter:
    def __init__(self):
        self.lines = []

    def add_lines(self, points, color=None, width=None, name=None):
        self.lines.append(name)

    def add_point_labels(self, *args, **kwargs):
        pass

    def remove_actor(self, name):
        pass

    def render(self):
        pass


class _RecordingContext:
    def __init__(self):
        self.plotter = _RecordingPlotter()
        self.current_molecule = None
        self.shown = 0
        self.entered = 0

    def get_main_window(self):
        return None

    def enter_3d_viewer_mode(self):
        self.entered += 1

    def reset_3d_camera(self):
        self.shown += 1


@pytest.fixture
def preview_panel(qapp, tmp_path):
    path = tmp_path / "auto.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    context = _RecordingContext()
    panel = sp.StructurePanel(context=context)
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(str(path))
    yield panel, context
    panel.deleteLater()


def test_a_loaded_cif_is_shown_without_being_asked(preview_panel):
    pytest.importorskip("rdkit")
    panel, context = preview_panel
    panel.refresh_summary(panel.build_cell())
    assert context.current_molecule is not None
    assert context.shown == 1


def test_the_same_structure_is_not_redrawn(preview_panel):
    """Changing a k-mesh must not repaint the 3D view on every keystroke."""
    pytest.importorskip("rdkit")
    panel, context = preview_panel
    for _ in range(3):
        panel.refresh_summary(panel.build_cell())
    assert context.shown == 1


def test_a_changed_structure_is_redrawn(preview_panel):
    pytest.importorskip("rdkit")
    panel, context = preview_panel
    panel.refresh_summary(panel.build_cell())
    panel.primitive_check.setChecked(True)
    panel.refresh_summary(panel.build_cell())
    assert context.shown == 2


def test_a_supercell_expansion_is_not_auto_previewed(preview_panel):
    """A supercell is drawn only on request: auto-drawing it would hand the
    expanded molecule to the host as its current molecule on every edit."""
    pytest.importorskip("rdkit")
    panel, context = preview_panel
    panel.refresh_summary(panel.build_cell())
    assert context.shown == 1
    panel.repeat_spins[0].setValue(2)
    panel.refresh_summary(panel.build_cell())
    assert context.shown == 1


def test_auto_preview_can_be_switched_off(preview_panel):
    panel, context = preview_panel
    panel.auto_preview_check.setChecked(False)
    panel.refresh_summary(panel.build_cell())
    assert context.current_molecule is None


def test_a_molecule_box_is_auto_previewed_with_its_boundary(qapp):
    """The vacuum box is exactly what the padding settings control, so show it."""
    pytest.importorskip("rdkit")
    context = _RecordingContext()
    panel = sp.StructurePanel(get_molecule=lambda: _FakeMol(["H"], [[0.0, 0.0, 0.0]]), context=context)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    panel.refresh_summary(panel.build_cell())
    assert context.current_molecule is not None
    assert len(context.plotter.lines) == 12
    panel.deleteLater()


def test_changing_the_padding_redraws_the_molecule_box(qapp):
    pytest.importorskip("rdkit")
    context = _RecordingContext()
    panel = sp.StructurePanel(get_molecule=lambda: _FakeMol(["H"], [[0.0, 0.0, 0.0]]), context=context)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    panel.refresh_summary(panel.build_cell())
    panel.padding_spin.setValue(9.0)
    panel.refresh_summary(panel.build_cell())
    assert context.shown == 2
    panel.deleteLater()


def test_bonds_are_automatic_by_default(qapp):
    """A whole molecule gets bonds; the same atoms as a crystal do not."""
    pytest.importorskip("rdkit")
    from PySide6.QtCore import Qt

    context = _RecordingContext()
    panel = sp.StructurePanel(get_molecule=lambda: _FakeMol(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]), context=context)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    assert panel.bond_choice() is None
    panel.refresh_summary(panel.build_cell())
    assert context.current_molecule.GetNumBonds() == 2

    panel.bonds_check.setCheckState(Qt.CheckState.Unchecked)
    assert panel.bond_choice() is False
    panel.refresh_summary(panel.build_cell())
    assert context.current_molecule.GetNumBonds() == 0
    panel.deleteLater()


def test_auto_preview_stays_silent_when_the_viewer_is_missing(preview_panel):
    """It was not something the user clicked, so it must not pop a dialog."""
    panel, _ = preview_panel
    panel.context = None
    panel.refresh_summary(panel.build_cell())


def test_auto_preview_tracks_coordinates_and_lattice(preview_panel, monkeypatch):
    panel, _ = preview_panel
    calls = []
    monkeypatch.setattr(sp.cell_preview, "show_cell", lambda *a, **k: calls.append(a[1]) or [])
    cell = panel.build_cell()
    panel.auto_preview(cell)
    changed = replace(cell, atoms=(replace(cell.atoms[0], cart=cell.atoms[0].cart + .1),) + cell.atoms[1:])
    panel.auto_preview(changed)
    lattice = changed.lattice.copy()
    lattice[1, 0] += .1
    panel.auto_preview(replace(changed, lattice=lattice))
    assert len(calls) == 3


def test_failed_auto_preview_can_retry_and_clear_allows_redraw(preview_panel, monkeypatch):
    panel, _ = preview_panel
    calls = []

    def show(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("viewer not ready")
        return []

    monkeypatch.setattr(sp.cell_preview, "show_cell", show)
    cell = panel.build_cell()
    panel.auto_preview(cell)
    panel.auto_preview(cell)
    panel.auto_preview(cell)
    assert len(calls) == 2
    panel.clear_3d_preview()
    panel.auto_preview(cell)
    assert len(calls) == 3


def test_per_axis_padding_ignores_disabled_cubic_choice(panel):
    panel.cubic_check.setChecked(True)
    panel.per_axis_check.setChecked(True)
    for spin, value in zip(panel.axis_padding_spins, [2, 3, 4]):
        spin.setValue(value)
    assert len(set(panel.build_cell().lengths)) > 1


# -- drag and drop ----------------------------------------------------------


class _FakeUrl:
    def __init__(self, path):
        self._path = path

    def toLocalFile(self):
        return self._path


class _FakeMime:
    def __init__(self, paths):
        self._urls = [_FakeUrl(p) for p in paths]

    def hasUrls(self):
        return bool(self._urls)

    def urls(self):
        return self._urls


class _FakeDropEvent:
    def __init__(self, mime):
        self._mime = mime
        self.accepted = False
        self.ignored = False

    def mimeData(self):
        return self._mime

    def possibleActions(self):
        return Qt.DropAction.CopyAction | Qt.DropAction.MoveAction

    def setDropAction(self, action):
        self.action = action

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True


def test_dropped_cif_path_picks_the_cif():
    assert sp.dropped_cif_path(_FakeMime(["/tmp/a.txt", "/tmp/b.CIF"])) == "/tmp/b.CIF"
    assert sp.dropped_cif_path(_FakeMime(["/tmp/c.mmcif"])) == "/tmp/c.mmcif"


def test_dropped_cif_path_ignores_everything_else():
    assert sp.dropped_cif_path(_FakeMime(["/tmp/a.xyz"])) == ""
    assert sp.dropped_cif_path(_FakeMime([])) == ""
    assert sp.dropped_cif_path(None) == ""


def test_dropping_a_cif_switches_the_source_over(panel, tmp_path):
    """Leaving the source on 'current molecule' would ignore the drop."""
    path = tmp_path / "dropped.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    event = _FakeDropEvent(_FakeMime([str(path)]))
    panel.dropEvent(event)
    assert event.accepted
    assert panel.source_combo.currentText() == sp.SOURCE_CIF
    assert panel.cif_edit.text() == str(path)


def test_a_drag_without_a_cif_is_refused(panel):
    event = _FakeDropEvent(_FakeMime(["/tmp/notes.txt"]))
    panel.dragEnterEvent(event)
    assert event.ignored and not event.accepted
    panel.dropEvent(event)
    assert not event.accepted


def test_a_drag_carrying_a_cif_is_accepted(panel):
    event = _FakeDropEvent(_FakeMime(["/tmp/x.cif"]))
    panel.dragEnterEvent(event)
    assert event.accepted


def test_the_panel_accepts_drops(panel):
    assert panel.acceptDrops()


# -- remaining panel paths --------------------------------------------------


def test_the_panel_reduces_to_the_primitive_cell_when_asked(panel, tmp_path):
    path = tmp_path / "bcc.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(str(path))
    assert len(panel.build_cell().atoms) == 2
    panel.primitive_check.setChecked(True)
    assert len(panel.build_cell().atoms) == 1


def test_per_axis_padding_is_used_when_switched_on(panel):
    panel.per_axis_check.setChecked(True)
    for spin, value in zip(panel.axis_padding_spins, (1.0, 2.0, 3.0)):
        spin.setValue(value)
    assert panel.padding() == [1.0, 2.0, 3.0]


def test_preview_button_reports_a_failure(panel, monkeypatch):
    """A click that cannot draw must say why rather than do nothing."""
    from PySide6.QtWidgets import QMessageBox

    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(a))
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText("")
    panel.preview_in_3d()
    assert seen


def test_preview_button_draws_and_signals(panel, tmp_path, qapp):
    pytest.importorskip("rdkit")
    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    context = _RecordingContext()
    panel.context = context
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(str(path))
    seen = []
    panel.previewed.connect(lambda: seen.append(1))
    panel.preview_in_3d()
    assert seen and context.current_molecule is not None


def test_clearing_the_preview_removes_the_box(panel, tmp_path):
    pytest.importorskip("rdkit")
    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    context = _RecordingContext()
    panel.context = context
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(str(path))
    panel.preview_in_3d()
    panel.clear_3d_preview()
    assert panel._preview_actors == []


def test_a_drag_move_over_the_panel_follows_the_same_rule(panel):
    event = _FakeDropEvent(_FakeMime(["/tmp/x.cif"]))
    panel.dragMoveEvent(event)
    assert event.accepted


# -- CIF Viewer lookup ------------------------------------------------------


def test_lookup_returns_none_without_a_window():
    assert sp.find_cif_viewer_widget(None) is None


def test_lookup_finds_the_panel_through_the_plugin_manager(qapp):
    panel_widget = types.SimpleNamespace(structure=object())
    window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(
            plugin_windows={"CIF Viewer": {"cif_viewer_panel": panel_widget}}
        ),
        findChildren=lambda _type: [],
    )
    assert sp.find_cif_viewer_widget(window) is panel_widget


def test_lookup_unwraps_a_dock_widget(qapp):
    inner = types.SimpleNamespace(structure=object())
    dock = types.SimpleNamespace(structure=None, widget=lambda: inner)
    window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(plugin_windows={"CIF Viewer": {"p": dock}}),
        findChildren=lambda _type: [],
    )
    assert sp.find_cif_viewer_widget(window) is inner


def test_lookup_ignores_other_plugins(qapp):
    window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(
            plugin_windows={"Other": {"p": types.SimpleNamespace(structure=object())}}
        ),
        findChildren=lambda _type: [],
    )
    assert sp.find_cif_viewer_widget(window) is None


def test_lookup_survives_a_hostile_registry(qapp):
    window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(plugin_windows="not a dict"),
        findChildren=lambda _type: [],
    )
    assert sp.find_cif_viewer_widget(window) is None
    window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(plugin_windows={"CIF Viewer": "not a dict"}),
        findChildren=lambda _type: [],
    )
    assert sp.find_cif_viewer_widget(window) is None


def test_lookup_falls_back_to_a_widget_scan(qapp):
    from PySide6.QtWidgets import QWidget

    host = QWidget()

    class CifViewerWidget(QWidget):
        structure = object()

    child = CifViewerWidget(host)
    host.plugin_manager = None
    assert sp.find_cif_viewer_widget(host) is child
    host.deleteLater()


def test_lookup_skips_a_window_that_holds_no_structure(qapp):
    """A registered window without a .structure is not the CIF Viewer panel."""
    bare = types.SimpleNamespace(structure=None, widget=lambda: None)
    window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(plugin_windows={"CIF Viewer": {"p": bare}}),
        findChildren=lambda _type: [],
    )
    assert sp.find_cif_viewer_widget(window) is None


def test_lookup_skips_a_none_window(qapp):
    window = types.SimpleNamespace(
        plugin_manager=types.SimpleNamespace(plugin_windows={"CIF Viewer": {"p": None}}),
        findChildren=lambda _type: [],
    )
    assert sp.find_cif_viewer_widget(window) is None


def test_the_button_never_switches_the_view_for_a_molecule(qapp):
    """The molecule on screen is the one being edited; leave the 2D editor be."""
    pytest.importorskip("rdkit")
    context = _RecordingContext()
    panel = sp.StructurePanel(get_molecule=lambda: _FakeMol(["H"], [[0.0, 0.0, 0.0]]), context=context)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    panel.preview_in_3d()
    assert context.entered == 0
    assert context.current_molecule is not None
    panel.deleteLater()


def test_the_button_switches_the_view_for_a_crystal(qapp, tmp_path):
    pytest.importorskip("rdkit")
    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    context = _RecordingContext()
    panel = sp.StructurePanel(context=context)
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(str(path))
    panel.preview_in_3d()
    assert context.entered == 1
    panel.deleteLater()


def test_the_panel_hands_the_drawn_molecule_back_as_a_template(qapp):
    """Previewing the user's molecule must not replace it with a rebuilt one."""
    mol = _FakeMol(["O", "H"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
    panel = sp.StructurePanel(get_molecule=lambda: mol)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    cell = panel.build_cell()
    assert panel.source_template(cell) is mol
    panel.deleteLater()


def test_no_template_for_a_crystal(qapp, tmp_path):
    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    panel = sp.StructurePanel()
    panel.source_combo.setCurrentText(sp.SOURCE_CIF)
    panel.cif_edit.setText(str(path))
    assert panel.source_template(panel.build_cell()) is None
    panel.deleteLater()


def test_no_template_when_the_supercell_changed_the_atom_count(qapp):
    mol = _FakeMol(["O", "H"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
    panel = sp.StructurePanel(get_molecule=lambda: mol)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    panel.repeat_spins[0].setValue(2)
    assert panel.source_template(panel.build_cell()) is None
    panel.deleteLater()


def test_no_template_without_a_molecule_getter(qapp):
    panel = sp.StructurePanel()
    assert panel.source_template(None) is None
    panel.deleteLater()


COPY_OR_MOVE = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction


def _shift_event(kind, path, actions=COPY_OR_MOVE):
    """A real Qt event with Shift held, the way Explorer asks for a move."""
    from PySide6.QtCore import QMimeData, QPoint, QPointF, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    left, shift = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
    if kind == "drop":
        event = QDropEvent(QPointF(1, 1), actions, mime, left, shift)
    elif kind == "move":
        event = QDragMoveEvent(QPoint(1, 1), actions, mime, left, shift)
    else:
        event = QDragEnterEvent(QPoint(1, 1), actions, mime, left, shift)
    # The event does not own its mime data, which has to outlive it.
    event.keepalive = mime
    return event


def test_a_shift_drag_really_does_propose_a_move(tmp_path):
    # Without this the tests below would pass for the wrong reason.
    assert _shift_event("drop", tmp_path / "x.cif").proposedAction() == Qt.DropAction.MoveAction


def test_a_shift_drag_is_shown_as_a_copy(panel, tmp_path):
    for kind, handler in (("enter", panel.dragEnterEvent), ("move", panel.dragMoveEvent)):
        event = _shift_event(kind, tmp_path / "x.cif")
        handler(event)
        assert event.isAccepted()
        assert event.dropAction() == Qt.DropAction.CopyAction


def test_a_shift_drop_is_a_copy_not_a_move(panel, tmp_path):
    path = tmp_path / "x.cif"
    event = _shift_event("drop", path)
    panel.dropEvent(event)
    assert event.isAccepted()
    assert event.dropAction() == Qt.DropAction.CopyAction
    assert panel.cif_edit.text() == path.as_posix()


def test_a_source_that_can_only_move_is_refused(panel, tmp_path):
    event = _shift_event("drop", tmp_path / "x.cif", actions=Qt.DropAction.MoveAction)
    panel.dropEvent(event)
    assert not event.isAccepted()
    assert panel.cif_edit.text() == ""


class _CifViewerApi:
    api_version = 1

    def __init__(self, structure):
        self._structure = structure

    def structure(self):
        return self._structure


def test_find_cif_viewer_widget_prefers_the_public_api():
    structure = _viewer_structure()
    stale = types.SimpleNamespace(structure=_viewer_structure())
    main_window = types.SimpleNamespace(
        moleditpy_cif_viewer=_CifViewerApi(structure),
        plugin_manager=types.SimpleNamespace(
            plugin_windows={"CIF Viewer": {"cif_viewer_panel": stale}}
        ),
    )
    holder = sp.find_cif_viewer_widget(main_window)
    assert holder.structure is structure


def test_find_cif_viewer_widget_api_without_a_structure_is_none():
    main_window = types.SimpleNamespace(moleditpy_cif_viewer=_CifViewerApi(None))
    assert sp.find_cif_viewer_widget(main_window) is None


@pytest.mark.parametrize("version", [None, "1", 1.0, True, object()])
def test_find_cif_viewer_widget_ignores_a_non_integer_api_version(version):
    panel = types.SimpleNamespace(structure=_viewer_structure())
    api = types.SimpleNamespace(api_version=version, structure=lambda: None)
    main_window = types.SimpleNamespace(
        moleditpy_cif_viewer=api,
        plugin_manager=types.SimpleNamespace(
            plugin_windows={"CIF Viewer": {"cif_viewer_panel": panel}}
        ),
    )
    assert sp.find_cif_viewer_widget(main_window) is panel
