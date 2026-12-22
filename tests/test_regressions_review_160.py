"""Cases found while reviewing the 1.6.0 changes: files that stopped loading and
previews that several tools change in turn."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from periodic_shared import cell_model as cm  # noqa: E402
from periodic_shared import cell_preview as cp  # noqa: E402
from periodic_shared import structure_panel as sp  # noqa: E402

from test_cell_model import CUBIC_CIF  # noqa: E402
from test_regressions_panel_160 import (  # noqa: E402,F401
    WATER,
    _aluminium,
    _cell_distance,
    _distance,
    _Host,
    _molecule,
    _positions,
    _record,
    _refresh,
    _stretch,
    _through_a_project,
    _water,
    open_panel,
)

HEAD = """data_NiO
_cell_length_a 4.2
_cell_length_b 4.2
_cell_length_c 4.2
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
"""
OPERATIONS = ("x,y,z", "x,y+1/2,z+1/2", "x+1/2,y,z+1/2", "x+1/2,y+1/2,z")
SYMMETRY = "loop_\n_symmetry_equiv_pos_as_xyz\n" + "".join(f"'{op}'\n" for op in OPERATIONS)
ATOM_TAGS = """loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
"""
ATOMS = ATOM_TAGS + "Ni1 Ni 0 0 0\nO1 O 0.5 0.5 0.5\n"


def _elements(text):
    return sorted(cm.parse_cif(text).elements)


NIO = ["Ni"] * 4 + ["O"] * 4

# -- CIF files that loaded before ---------------------------------------------


@pytest.mark.parametrize("tail", [
    "\x1a", "\x1a\n", "\0\0\0", "-----\n", "=====END\n", "END.\n", "EOF\n", "End of file\n",
    "</pre></body></html>\n", "</pre>\n</body></html>\n", "global_\n", "save_\n",
])
def test_text_after_the_last_atom_is_not_an_atom(tail):
    assert _elements(HEAD + SYMMETRY + ATOMS + tail) == NIO


@pytest.mark.parametrize("tail", ["O2 O 0.5\n", "O2\n", "O\n", "C1 C ? ?\n"])
def test_a_truncated_atom_row_still_stops_the_read(tail):
    with pytest.raises(ValueError, match="atom loop"):
        cm.parse_cif(HEAD + SYMMETRY + ATOMS + tail)


@pytest.mark.parametrize("number", ["{}", "{}.", "({})", "{})", "{}:"])
def test_numbered_operations_under_a_single_header(number):
    rows = "".join(f"{number.format(i)} {op}\n" for i, op in enumerate(OPERATIONS, 1))
    text = HEAD + "loop_\n_symmetry_equiv_pos_as_xyz\n" + rows + ATOMS
    assert _elements(text) == NIO


def test_a_faulty_block_without_a_cell_does_not_hide_the_structure():
    other = "data_notes\n" + ATOM_TAGS + "Ni1 Ni 0 0\n"
    assert _elements(other + HEAD + SYMMETRY + ATOMS) == NIO
    with pytest.raises(ValueError, match="atom loop"):
        cm.parse_cif(HEAD + ATOM_TAGS + "Ni1 Ni 0 0\n" + HEAD + SYMMETRY + ATOMS)


def test_a_dummy_site_holds_no_atom():
    """A ring centroid Cg1 of type "?" would be read as carbon from its label."""
    tags = ATOM_TAGS + "_atom_site_calc_flag\n"
    text = HEAD + tags + "Ni1 Ni 0 0 0 d\nCg1 ? 0.3 0.3 0.3 dum\nH1 H ? ? ? dum\n"
    assert _elements(text) == ["Ni"]


def test_space_group_number_zero_declares_nothing():
    cell = cm.parse_cif(HEAD + "_symmetry_Int_Tables_number 0\n" + ATOMS)
    assert cell.space_group is None and not cell.incomplete
    assert cm.structure_warnings(cell) == []


# -- a typed-in cell ----------------------------------------------------------


def test_a_typed_in_cell_is_not_recorded(open_panel):  # noqa: F811
    host = _Host(_water())
    first = open_panel(host)
    first.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    assert _refresh(first).lengths == pytest.approx((10.0,) * 3)
    assert not host.current_molecule.HasProp(cm.CELL_PROPERTY)
    cell = _refresh(open_panel(host))
    assert cell.source == "molecule"
    assert cell.lengths == pytest.approx((13.2, 12.93, 12.0))


def test_a_typed_in_cell_leaves_the_recorded_one_alone(open_panel):  # noqa: F811
    record = _record((8.0,) * 3, origin=(-1.0, 0.0, 0.0))
    host = _Host(_molecule(*WATER, props={cm.CELL_PROPERTY: record}))
    first = open_panel(host)
    first.source_combo.setCurrentText(sp.SOURCE_MANUAL)
    _refresh(first)
    assert host.current_molecule.GetProp(cm.CELL_PROPERTY) == record
    assert _refresh(open_panel(host)).lengths == pytest.approx((8.0,) * 3)


def test_atoms_left_over_from_a_typed_in_cell_carry_no_foreign_record():
    molecule = _aluminium()
    cell = cm.primitive_cell(cm.manual_cell(molecule, (4.05,) * 3, (90.0,) * 3))
    shown = cp.build_molecule(cell, template=molecule)
    assert shown.GetNumAtoms() == 1
    assert not shown.HasProp(cm.CELL_PROPERTY)


# -- previews changed by others ------------------------------------------------


def test_a_cell_recorded_by_another_tool_is_followed(open_panel):  # noqa: F811
    """The Cell Editor writes the record on the open molecule, atoms untouched."""
    host = _Host(_aluminium())
    panel = open_panel(host)
    _refresh(panel)
    host.current_molecule.SetProp(cm.CELL_PROPERTY, _record((4.2,) * 3))
    assert _refresh(panel).lengths == pytest.approx((4.2,) * 3)
    host.current_molecule.ClearProp(cm.CELL_PROPERTY)
    assert _refresh(panel).source == "molecule"


def test_a_supercell_changed_after_the_dialog_was_closed_is_kept(open_panel):  # noqa: F811
    host = _Host(_aluminium())
    first = open_panel(host)
    first.repeat_spins[0].setValue(2)
    first.preview_in_3d()
    x, y, z = _positions(host.current_molecule)[0]
    from rdkit.Geometry import Point3D

    host.current_molecule.GetConformer().SetAtomPosition(0, Point3D(float(x), float(y), z + 0.3))
    host.current_molecule = _through_a_project(host.current_molecule)
    panel = open_panel(host)
    cell = panel.build_cell()
    assert len(cell.atoms) == 8
    assert cell.lengths == pytest.approx((8.1, 4.05, 4.05))
    assert cell.atoms[0].cart[2] == pytest.approx(0.3, abs=1e-4)
    panel.refresh_summary(cell)
    assert "used as the structure" in panel.summary_label.text()
    assert host.current_molecule.GetNumAtoms() == 8
    # Drawn by this dialog now, so there is nothing left to say.
    assert len(_refresh(panel).atoms) == 8
    assert "used as the structure" not in panel.summary_label.text()


def test_undoing_a_supercell_preview_is_followed(open_panel):  # noqa: F811
    host = _Host(_water())
    panel = open_panel(host)
    _refresh(panel)
    _stretch(host, 1.20)
    before = _through_a_project(host.current_molecule)
    _stretch(host, 1.10)
    _refresh(panel)
    panel.repeat_spins[0].setValue(2)
    panel.preview_in_3d()
    host.current_molecule = before
    cell = _refresh(panel)
    assert len(cell.atoms) == 6
    assert _cell_distance(cell) == pytest.approx(1.20, abs=1e-4)
    assert "is not used" not in panel.summary_label.text()


def test_two_dialogs_taking_turns_agree_and_settle(open_panel, tmp_path):  # noqa: F811
    host = _Host(_water())
    first, second = open_panel(host), open_panel(host)
    second.padding_spin.setValue(8.0)
    for panel in (first, second, first, second):
        _refresh(panel)
    _stretch(host, 1.20)
    for panel in (first, second, first, second):
        assert _cell_distance(_refresh(panel)) == pytest.approx(1.20)
    assert _distance(host.current_molecule) == pytest.approx(1.20)
    drawn = host.drawn
    for _ in range(3):
        _refresh(second)
    assert host.drawn == drawn

    path = tmp_path / "x.cif"
    path.write_text(CUBIC_CIF, encoding="utf-8")
    first.load_cif_path(str(path))
    _refresh(first)
    crystal = _refresh(second)  # the second dialog sees what the app shows
    assert crystal.source == "molecule_cell" and len(crystal.atoms) == 2
    first.source_combo.setCurrentText(sp.SOURCE_MOLECULE)
    assert np.isfinite(_refresh(first).lattice).all()


# -- the pause after a stepped repeat ------------------------------------------


def test_a_closed_dialog_commits_no_repeat(qapp, open_panel):  # noqa: F811
    panel = open_panel(_Host())
    panel.show()
    qapp.processEvents()
    panel.repeat_spins[0].setValue(2)
    panel._repeat_timer.start()
    panel.hide()
    assert not panel._repeat_timer.isActive()
