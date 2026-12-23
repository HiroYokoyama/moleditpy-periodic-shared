"""The 3D preview hands the host a copy of the user's molecule.

These tests follow that copy: what the user does to it, what the next generator
reads from it, and what a project file makes of it.
"""

import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from periodic_shared import cell_model as cm  # noqa: E402
from periodic_shared import cell_preview as cp  # noqa: E402
from periodic_shared import structure_panel as sp  # noqa: E402

from test_cell_model import CUBIC_CIF  # noqa: E402

WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
CO2 = (["C", "O", "O"], [[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]])
FCC = (["Al"] * 4, [[0.0, 0.0, 0.0], [0.0, 2.025, 2.025], [2.025, 0.0, 2.025], [2.025, 2.025, 0.0]])


class _Plotter:
    def __init__(self):
        self.lines = {}

    def add_lines(self, points, color=None, width=None, name=None):
        self.lines[name] = np.asarray(points)

    def add_point_labels(self, *args, **kwargs):
        pass

    def remove_actor(self, name):
        self.lines.pop(name, None)

    def render(self):
        pass


class _Host:
    """The plugin context as the panel uses it: one current molecule, one plotter."""

    def __init__(self, molecule=None):
        self.plotter = _Plotter()
        self.drawn = 0
        self._molecule = molecule

    @property
    def current_molecule(self):
        return self._molecule

    @current_molecule.setter
    def current_molecule(self, molecule):
        self._molecule = molecule
        self.drawn += 1

    def get_main_window(self):
        return None

    def box_lengths(self):
        """Lengths of the a, b and c edges drawn in the 3D view."""
        edges = [self.plotter.lines[f"{cp.ACTOR_PREFIX}_line_{index}"] for index in range(3)]
        return [float(np.linalg.norm(end - start)) for start, end in edges]


def _molecule(symbols, coords, bonds=(), props=None):
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Geometry import Point3D

    editable = Chem.RWMol()
    for symbol in symbols:
        editable.AddAtom(Chem.Atom(0 if symbol == "*" else symbol))
    for left, right in bonds:
        editable.AddBond(left, right, Chem.BondType.SINGLE)
    molecule = editable.GetMol()
    molecule.AddConformer(Chem.Conformer(len(symbols)), assignId=True)
    for index, xyz in enumerate(coords):
        molecule.GetConformer().SetAtomPosition(index, Point3D(*[float(v) for v in xyz]))
    molecule.UpdatePropertyCache(strict=False)
    for name, value in (props or {}).items():
        molecule.SetProp(name, value)
    return molecule


def _water():
    return _molecule(*WATER, bonds=[(0, 1), (0, 2)])


def _record(lengths, origin=(0.0, 0.0, 0.0), pbc=(True, True, True)):
    return json.dumps({"version": 1, "lattice": np.diag(lengths).tolist(),
                       "origin": list(origin), "pbc": list(pbc)})


def _aluminium():
    return _molecule(*FCC, props={cm.CELL_PROPERTY: _record((4.05,) * 3)})


def _positions(molecule):
    return cp.conformer_positions(molecule)


def _distance(molecule, left=0, right=1):
    positions = _positions(molecule)
    return float(np.linalg.norm(positions[left] - positions[right]))


def _cell_distance(cell, left=0, right=1):
    return float(np.linalg.norm(cell.atoms[left].cart - cell.atoms[right].cart))


def _move(molecule, index, xyz):
    from rdkit.Geometry import Point3D

    molecule.GetConformer().SetAtomPosition(index, Point3D(*[float(v) for v in xyz]))


def _stretch(host, length):
    """Set the first O-H length in the app, in place, as the host's dialogs do."""
    x, y, z = _positions(host.current_molecule)[0]
    _move(host.current_molecule, 1, (x + length, y, z))


def _through_a_project(molecule):
    """The molecule as undo and project files bring it back."""
    from rdkit import Chem

    options = Chem.PropertyPickleOptions
    return Chem.Mol(molecule.ToBinary(
        options.MolProps | options.AtomProps | options.BondProps | options.PrivateProps))


@pytest.fixture
def open_panel(qapp, monkeypatch):
    panels = []

    def fail(*args, **_kwargs):
        # A real message box would wait for a click for ever.
        pytest.fail(f"The panel reported: {args[-1]}")

    monkeypatch.setattr(sp.QMessageBox, "warning", fail)

    def make(host):
        panel = sp.StructurePanel(get_molecule=lambda: host.current_molecule, context=host)
        panels.append(panel)
        return panel

    yield make
    for panel in panels:
        panel.deleteLater()


def _refresh(panel):
    """What every dialog does when a setting changes."""
    cell = panel.build_cell()
    panel.refresh_summary(cell)
    return cell


# -- the preview molecule ---------------------------------------------------


def test_a_whole_molecule_keeps_its_ghosts_and_its_numbering():
    """A selection numbers the atoms of the host's molecule, so must the cell."""
    molecule = _molecule(["*", "O", "H"], [[0, 0, 1], [0, 0, 0], [0.96, 0, 0]], bonds=[(1, 2)])
    cell = cm.molecule_to_cell(molecule)
    shown = cp.build_molecule(cell, template=molecule)
    assert [atom.GetSymbol() for atom in shown.GetAtoms()] == ["*", "O", "H"]
    positions = _positions(shown)
    for atom in cell.atoms:
        assert positions[atom.source_index] == pytest.approx(atom.cart)
    # The ghost moved with the molecule.
    assert positions[0] - positions[1] == pytest.approx([0.0, 0.0, 1.0])


def test_only_the_active_conformer_moves():
    Chem = pytest.importorskip("rdkit.Chem")
    molecule = _water()
    molecule.AddConformer(Chem.Conformer(3), assignId=True)
    _move(molecule, 1, (0.96, 0.0, 0.0))
    shown = cp.build_molecule(cm.molecule_to_cell(molecule), template=molecule)
    first, second = shown.GetConformers()
    assert first.GetAtomPosition(0).x > 1.0
    assert [second.GetAtomPosition(index).x for index in range(3)] == [0.0, 0.0, 0.0]


def test_a_typed_in_cell_does_not_tear_the_molecule():
    """The third atom lies at x < 0: the file folds it, the app must not."""
    molecule = _water()
    cell = cm.manual_cell(molecule, (10.0,) * 3, (90.0,) * 3)
    assert cell.atoms[2].cart[0] == pytest.approx(9.76)
    shown = cp.build_molecule(cell, template=molecule)
    assert _positions(shown) == pytest.approx(np.array(WATER[1]))


def test_a_recorded_cell_is_drawn_from_its_origin():
    molecule = _molecule(*WATER, props={cm.CELL_PROPERTY: _record((8.0,) * 3, origin=(-1.0, -2.0, 0.0))})
    cell = cm.molecule_cell_from_property(molecule)
    shown = cp.build_molecule(cell, template=molecule)
    assert _positions(shown) == pytest.approx(np.array(WATER[1]) + [1.0, 2.0, 0.0])
    again = cm.molecule_cell_from_property(shown)
    for before, after in zip(cell.atoms, again.atoms):
        assert after.cart == pytest.approx(before.cart)


def test_a_vacuum_box_is_not_recorded_but_other_properties_stay():
    molecule = _water()
    molecule.SetProp("name", "water")
    shown = cp.build_molecule(cm.molecule_to_cell(molecule), template=molecule)
    assert not shown.HasProp(cm.CELL_PROPERTY)
    assert shown.GetProp("name") == "water"


def test_a_slab_record_moves_with_the_boxed_molecule():
    molecule = _molecule(*WATER, props={
        cm.CELL_PROPERTY: _record((5.0, 5.0, 20.0), pbc=(True, True, False))})
    cell = cm.molecule_to_cell(molecule, padding=3.0)
    shown = cp.build_molecule(cell, template=molecule)
    lattice, origin, pbc = cm.cell_from_property(shown)
    assert np.diag(lattice).tolist() == [5.0, 5.0, 20.0] and pbc == (True, True, False)
    assert _positions(shown) - origin == pytest.approx(np.array(WATER[1]))


@pytest.mark.parametrize("source", ["cif", "cif_viewer", "slab"])
def test_a_crystal_preview_carries_its_cell(source):
    pytest.importorskip("rdkit")
    lattice = cm.cell_vectors((4.0, 5.0, 6.0), (80.0, 95.0, 110.0))
    fract = np.array([0.25, 0.5, 0.75])
    atoms = (cm.CellAtom("Fe1", "Fe", fract, fract @ lattice, 1.0),)
    shown = cp.build_molecule(
        cm.Cell("x", (4.0, 5.0, 6.0), (80.0, 95.0, 110.0), lattice, atoms, source=source))
    cell = cm.molecule_cell_from_property(shown)
    assert np.allclose(cell.lattice, lattice)
    assert np.allclose(cell.atoms[0].fract, fract)


def test_the_source_molecule_survives_on_a_supercell_preview():
    pytest.importorskip("rdkit")
    molecule = _molecule(*WATER, bonds=[(0, 1), (0, 2)], props={"name": "water"})
    cell = cm.make_supercell(cm.molecule_to_cell(molecule), [2, 1, 1])
    host = _Host(molecule)
    cp.show_cell(host, cell, source=molecule)
    source = cp.stored_source_molecule(_through_a_project(host.current_molecule))
    assert source.GetNumAtoms() == 3 and source.GetNumBonds() == 2
    assert source.GetProp("name") == "water"
    assert _positions(source) == pytest.approx(np.array(WATER[1]))
    assert not source.HasProp(cp.PREVIEW_MOLECULE_PROP)


def test_a_whole_molecule_needs_no_stored_source():
    molecule = _water()
    host = _Host(molecule)
    cp.show_cell(host, cm.molecule_to_cell(molecule), source=molecule)
    assert cp.stored_source_molecule(host.current_molecule) is None


def test_a_damaged_stored_source_is_ignored():
    molecule = _water()
    molecule.SetProp(cp.PREVIEW_SOURCE_PROP, "bm90IGEgbW9sZWN1bGU=")
    assert cp.stored_source_molecule(molecule) is None
    assert cp.store_source_molecule(molecule, object()) is False


def test_a_reduced_preview_loses_the_link_to_the_2d_editor():
    """Its atoms are renumbered, so a selection would land on the wrong ones."""
    molecule = _aluminium()
    for index in range(4):
        molecule.GetAtomWithIdx(index).SetIntProp("_original_atom_id", index)
    cell = cm.primitive_cell(cm.molecule_cell_from_property(molecule))
    shown = cp.build_molecule(cell, template=molecule)
    assert shown.GetNumAtoms() == 1
    assert not shown.GetAtomWithIdx(0).HasProp("_original_atom_id")
    assert molecule.GetAtomWithIdx(0).HasProp("_original_atom_id")


# -- edits made in the app while the dialog is open --------------------------


def test_an_edit_in_the_app_reaches_the_cell_and_stays(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    _stretch(host, 1.20)
    assert _cell_distance(_refresh(panel)) == pytest.approx(1.20)
    panel.padding_spin.setValue(8.0)
    assert _cell_distance(_refresh(panel)) == pytest.approx(1.20)
    assert _distance(host.current_molecule) == pytest.approx(1.20)
    assert host.current_molecule.GetNumBonds() == 2


def test_an_edit_taken_back_without_a_redraw_is_followed(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    before = _through_a_project(host.current_molecule)
    panel.auto_preview_check.setChecked(False)
    _stretch(host, 1.20)
    assert _cell_distance(_refresh(panel)) == pytest.approx(1.20)
    host.current_molecule = before  # undo
    assert _cell_distance(_refresh(panel)) == pytest.approx(0.96, abs=1e-5)


def test_rounding_in_an_undo_state_is_not_an_edit(open_panel):
    molecule = _water()
    host = _Host(molecule)
    panel = open_panel(host)
    _refresh(panel)
    host.current_molecule = _through_a_project(host.current_molecule)
    assert panel.source_molecule() is molecule


def test_a_removed_atom_is_followed(open_panel):
    Chem = pytest.importorskip("rdkit.Chem")
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    editable = Chem.RWMol(host.current_molecule)
    editable.RemoveAtom(2)
    host.current_molecule = editable.GetMol()
    assert len(_refresh(panel).atoms) == 2


def test_the_edited_molecule_carries_no_marks(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    _stretch(host, 1.20)
    source = panel.source_molecule()
    assert not source.HasProp(cp.PREVIEW_MOLECULE_PROP)
    assert panel.source_molecule() is source


def test_an_edit_in_a_typed_in_cell_leaves_the_vacuum_box_available(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    panel.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    _refresh(panel)
    _stretch(host, 1.20)
    assert _cell_distance(_refresh(panel)) == pytest.approx(1.20)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    cell = _refresh(panel)
    assert cell.source == "molecule"
    assert _cell_distance(cell) == pytest.approx(1.20)


def test_an_edit_in_a_typed_in_cell_keeps_the_recorded_one(open_panel):
    host = _Host(_molecule(*WATER, props={cm.CELL_PROPERTY: _record((8.0,) * 3)}))
    panel = open_panel(host)
    panel.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    _refresh(panel)
    _stretch(host, 1.20)
    _refresh(panel)
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    cell = _refresh(panel)
    assert cell.source == "molecule_cell"
    assert cell.lengths == pytest.approx((8.0,) * 3)


# -- another document --------------------------------------------------------


def test_a_closed_document_leaves_no_molecule_behind(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    host.current_molecule = None
    with pytest.raises(ValueError, match="No molecule"):
        panel.build_cell()
    assert panel.source_molecule() is None
    assert panel._source_molecule_snapshot is None


def test_a_previewed_molecule_of_another_project_takes_over(open_panel):
    """Project B was saved after its own preview, so its molecule is marked."""
    other = _Host(_molecule(*CO2))
    _refresh(open_panel(other))
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    host.current_molecule = _through_a_project(other.current_molecule)
    assert [atom.element for atom in _refresh(panel).atoms] == ["C", "O", "O"]
    panel.padding_spin.setValue(8.0)
    _refresh(panel)
    assert [atom.GetSymbol() for atom in host.current_molecule.GetAtoms()] == ["C", "O", "O"]


def test_a_preview_of_an_older_version_takes_over(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    host.current_molecule = _molecule(*CO2, props={cp.PREVIEW_MOLECULE_PROP: "1"})
    assert [atom.element for atom in _refresh(panel).atoms] == ["C", "O", "O"]


def test_the_source_molecule_can_be_forgotten(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    panel.forget_source_molecule()
    assert panel._source_molecule_snapshot is None
    # The preview is still in the app, and is now taken as it stands.
    assert panel.source_molecule() is host.current_molecule


# -- the next generator ------------------------------------------------------


def test_a_recorded_crystal_is_still_one_for_the_next_dialog(open_panel):
    host = _Host(_aluminium())
    assert _refresh(open_panel(host)).lengths == pytest.approx((4.05,) * 3)
    host.current_molecule = _through_a_project(host.current_molecule)
    cell = _refresh(open_panel(host))
    assert cell.source == "molecule_cell"
    assert cell.lengths == pytest.approx((4.05,) * 3)


def test_a_cif_shown_by_one_generator_is_a_crystal_for_the_next(open_panel, tmp_path):
    pytest.importorskip("rdkit")
    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    host = _Host()
    first = open_panel(host)
    first.load_cif_path(str(path))
    expected = _refresh(first)
    cell = _refresh(open_panel(host))
    assert cell.source == "molecule_cell"
    assert len(cell.atoms) == 2
    assert np.allclose(cell.lattice, expected.lattice)


@pytest.mark.parametrize("saved", [False, True])
def test_a_shown_supercell_is_not_multiplied_again(open_panel, saved):
    host = _Host(_water())
    first = open_panel(host)
    for spin in first.repeat_spins:
        spin.setValue(2)
    first.preview_in_3d()
    assert host.current_molecule.GetNumAtoms() == 24
    if saved:
        host.current_molecule = _through_a_project(host.current_molecule)
    second = open_panel(host)
    for spin in second.repeat_spins:
        spin.setValue(2)
    for _ in range(2):
        assert len(_refresh(second).atoms) == 24
        second.preview_in_3d()
    third = open_panel(host)
    cell = _refresh(third)
    assert len(cell.atoms) == 3
    assert cell.lengths[2] == pytest.approx(12.0)


def test_a_shown_primitive_cell_leads_back_to_the_whole_molecule(open_panel):
    host = _Host(_aluminium())
    first = open_panel(host)
    first.primitive_check.setChecked(True)
    first.preview_in_3d()
    assert host.current_molecule.GetNumAtoms() == 1
    # Asked for, so it stays when another setting changes.
    _refresh(first)
    assert host.current_molecule.GetNumAtoms() == 1
    cell = _refresh(open_panel(host))
    assert len(cell.atoms) == 4
    assert cell.lengths == pytest.approx((4.05,) * 3)


def test_a_change_to_a_shown_supercell_is_reported_as_unused(open_panel):
    host = _Host(_water())
    panel = open_panel(host)
    panel.repeat_spins[0].setValue(2)
    panel.preview_in_3d()
    _refresh(panel)
    assert "is not used" not in panel.summary_label.text()
    _stretch(host, 1.20)
    cell = _refresh(panel)
    assert len(cell.atoms) == 6
    assert _cell_distance(cell) == pytest.approx(0.96)
    assert "is not used" in panel.summary_label.text()


def test_the_users_molecule_is_remembered_before_a_crystal_replaces_it(open_panel, tmp_path):
    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    molecule = _water()
    host = _Host(molecule)
    panel = open_panel(host)
    panel.load_cif_path(str(path))
    _refresh(panel)
    assert host.current_molecule.GetNumAtoms() == 2
    panel.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    assert panel.source_molecule() is molecule


def test_reducing_the_open_molecule_keeps_its_atoms_in_the_app(open_panel):
    host = _Host(_aluminium())
    panel = open_panel(host)
    _refresh(panel)
    assert host.box_lengths() == pytest.approx([4.05] * 3)
    panel.primitive_check.setChecked(True)
    cell = _refresh(panel)
    assert len(cell.atoms) == 1
    assert host.current_molecule.GetNumAtoms() == 4
    assert host.box_lengths() == pytest.approx(list(cell.lengths))
    drawn = host.drawn
    _refresh(panel)
    assert host.drawn == drawn


def test_a_selected_atom_is_the_same_atom_in_the_cell(open_panel):
    """The writers compare the host's selection with source_index."""
    host = _Host(_molecule(["*", "O", "H"], [[0, 0, 1], [0, 0, 0], [0.96, 0, 0]]))
    cell = _refresh(open_panel(host))
    symbols = [atom.GetSymbol() for atom in host.current_molecule.GetAtoms()]
    assert symbols.index("O") == 1
    assert [atom.element for atom in cell.atoms if atom.source_index == 1] == ["O"]


# -- signals -----------------------------------------------------------------


def _count_changes(panel):
    seen = []
    panel.changed.connect(lambda: seen.append(1))
    return seen


def _wait(qapp, seen, seconds=5.0):
    end = time.monotonic() + seconds
    while not seen and time.monotonic() < end:
        qapp.processEvents()


def test_a_stepped_repeat_is_committed_without_leaving_the_box(qapp, open_panel):
    """On macOS a click on Save takes no focus, so editingFinished never comes."""
    panel = open_panel(_Host())
    seen = _count_changes(panel)
    panel.repeat_spins[0].setValue(2)
    panel.repeat_spins[0].setValue(3)
    assert not seen
    _wait(qapp, seen)
    assert len(seen) == 1


def test_leaving_a_repeat_box_commits_once(open_panel):
    panel = open_panel(_Host())
    seen = _count_changes(panel)
    panel.repeat_spins[0].setValue(2)
    panel.repeat_spins[0].editingFinished.emit()
    assert len(seen) == 1
    assert not panel._repeat_timer.isActive()


def test_restored_repeats_are_not_an_edit(open_panel):
    panel = open_panel(_Host())
    panel.apply_settings({"supercell": [2, 2, 2]})
    assert not panel._repeat_timer.isActive()


def test_the_first_click_on_bonds_is_reported(open_panel):
    from PySide6.QtCore import Qt

    panel = open_panel(_Host())
    seen = _count_changes(panel)
    panel.bonds_check.setCheckState(Qt.CheckState.Checked)
    assert len(seen) == 1
    assert panel.read_settings()["preview_bonds"] is True


def test_typed_lattice_parameters_keep_their_digits(open_panel):
    panel = open_panel(_Host())
    panel.manual_length_spins[0].setValue(5.4309)
    panel.manual_angle_spins[0].setValue(89.125)
    assert panel.manual_lengths()[0] == pytest.approx(5.4309)
    assert panel.manual_angles()[0] == pytest.approx(89.125)


# -- the CIF file source -----------------------------------------------------


@pytest.fixture
def cif_panel(open_panel, tmp_path):
    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    panel = open_panel(_Host())
    panel.load_cif_path(str(path))
    return panel, path


def test_the_same_cif_again_is_reported(cif_panel):
    panel, path = cif_panel
    seen = _count_changes(panel)
    panel.load_cif_path(str(path))
    assert len(seen) == 1
    panel._reload_cif()
    assert len(seen) == 2


def test_a_dropped_cif_is_reported_once(open_panel, tmp_path):
    panel = open_panel(_Host())
    seen = _count_changes(panel)
    panel.load_cif_path(str(tmp_path / "x.cif"))
    assert len(seen) == 1


def test_a_cif_is_read_once_until_it_changes(cif_panel, monkeypatch):
    panel, path = cif_panel
    reads = []
    real = sp.parse_cif_file
    monkeypatch.setattr(sp, "parse_cif_file", lambda *a, **k: reads.append(1) or real(*a, **k))
    for _ in range(3):
        assert len(panel.build_cell().atoms) == 2
    assert len(reads) == 1
    panel.expand_check.setChecked(False)
    assert len(panel.build_cell().atoms) == 1
    assert len(reads) == 2
    path.write_text(CUBIC_CIF + "Fe2 Fe 0.1 0.2 0.3\n", encoding="utf-8")
    assert len(panel.build_cell().atoms) == 2
    assert len(reads) == 3
    panel._reload_cif()
    panel.build_cell()
    assert len(reads) == 4


def test_changing_a_cell_does_not_change_the_next_one(cif_panel):
    panel, _path = cif_panel
    first = panel.build_cell()
    first.lattice[0, 0] = 99.0
    first.atoms[1].cart[0] = 99.0
    second = panel.build_cell()
    assert second.lattice[0, 0] != 99.0
    assert second.atoms[1].cart[0] != 99.0
