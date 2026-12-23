"""The 3D preview talks to the host, so the host is faked and its calls recorded."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from periodic_shared import cell_model as cm  # noqa: E402
from periodic_shared import cell_preview as cp  # noqa: E402


def test_shared_module_identity():
    assert cp.SHARED_MODULE_NAME == "periodic-cell-preview"
    assert cp.SHARED_MODULE_VERSION == "1.6.1"


class FakePlotter:
    def __init__(self, fail_on=()):
        self.lines = []
        self.labels = []
        self.removed = []
        self.renders = 0
        self._fail_on = set(fail_on)

    def add_lines(self, points, color=None, width=None, name=None):
        if "add_lines" in self._fail_on:
            raise RuntimeError("no render window")
        self.lines.append((np.asarray(points), color, width, name))

    def add_point_labels(self, points, labels, **kwargs):
        self.labels.append((list(points), list(labels), kwargs.get("name")))

    def remove_actor(self, name):
        self.removed.append(name)

    def render(self):
        self.renders += 1


class FakeContext:
    def __init__(self, plotter=None):
        self.plotter = plotter
        self.current_molecule = None

    def get_main_window(self):
        return None


@pytest.fixture
def cell():
    return cm.cell_from_molecule(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        padding=4.0,
    )


# -- geometry ---------------------------------------------------------------


def test_cell_corners_span_the_parallelepiped():
    lattice = cm.cell_vectors((2.0, 3.0, 4.0), (90.0, 90.0, 90.0))
    corners = cp.cell_corners(lattice)
    assert len(corners) == 8
    assert np.allclose(corners[0], [0, 0, 0])
    assert np.allclose(corners[7], [2.0, 3.0, 4.0])


def test_cell_segments_describe_all_twelve_edges():
    lattice = cm.cell_vectors((2.0, 3.0, 4.0), (90.0, 90.0, 90.0))
    segments = cp.cell_segments(lattice)
    assert len(segments) == 12
    assert [label for *_, label in segments][:3] == ["a", "b", "c"]
    # every edge must be a lattice vector long
    lengths = sorted(round(float(np.linalg.norm(end - start)), 6) for start, end, _, _ in segments)
    assert lengths == sorted([2.0] * 4 + [3.0] * 4 + [4.0] * 4)


def test_cell_segments_follow_a_triclinic_lattice():
    lattice = cm.cell_vectors((4.0, 5.0, 6.0), (80.0, 100.0, 110.0))
    start, end, _, label = cp.cell_segments(lattice)[1]
    assert label == "b"
    assert np.allclose(end - start, lattice[1])


# -- drawing ----------------------------------------------------------------


def test_draw_cell_box_adds_edges_and_axis_labels(cell):
    plotter = FakePlotter()
    names = cp.draw_cell_box(FakeContext(plotter), cell)
    assert len(plotter.lines) == 12
    assert len(plotter.labels) == 3
    assert len(names) == 15
    assert all(name.startswith(cp.ACTOR_PREFIX) for name in names)
    assert plotter.renders == 1


def test_drawing_again_removes_the_previous_box(cell):
    plotter = FakePlotter()
    context = FakeContext(plotter)
    names = cp.draw_cell_box(context, cell)
    cp.draw_cell_box(context, cell, names)
    assert plotter.removed == names


def test_clear_cell_box_removes_every_actor(cell):
    plotter = FakePlotter()
    context = FakeContext(plotter)
    names = cp.draw_cell_box(context, cell)
    assert cp.clear_cell_box(context, names) == []
    assert plotter.removed == names


def test_drawing_survives_a_plotter_that_refuses(cell):
    """A closed render window must warn, not crash the dialog."""
    plotter = FakePlotter(fail_on=["add_lines"])
    assert cp.draw_cell_box(FakeContext(plotter), cell) == []


def test_nothing_is_drawn_without_a_plotter(cell):
    assert cp.draw_cell_box(FakeContext(None), cell) == []


def test_clearing_without_a_plotter_is_safe():
    assert cp.clear_cell_box(FakeContext(None), ["a", "b"]) == []


# -- molecule ---------------------------------------------------------------


def test_build_molecule_places_every_atom(cell):
    pytest.importorskip("rdkit")
    molecule = cp.build_molecule(cell)
    assert molecule.GetNumAtoms() == len(cell.atoms)
    conformer = molecule.GetConformer()
    for index, atom in enumerate(cell.atoms):
        position = conformer.GetAtomPosition(index)
        assert (position.x, position.y, position.z) == pytest.approx(tuple(atom.cart))


def test_build_molecule_keeps_the_elements(cell):
    pytest.importorskip("rdkit")
    molecule = cp.build_molecule(cell)
    assert [a.GetSymbol() for a in molecule.GetAtoms()] == [a.element for a in cell.atoms]


def test_build_molecule_survives_a_placeholder_element():
    pytest.importorskip("rdkit")
    lattice = cm.cell_vectors((5.0, 5.0, 5.0), (90.0, 90.0, 90.0))
    atoms = (cm.CellAtom("Q1", "Q", np.zeros(3), np.zeros(3), 1.0),)
    cell = cm.Cell("x", (5.0,) * 3, (90.0,) * 3, lattice, atoms)
    assert cp.build_molecule(cell).GetNumAtoms() == 1


def test_show_cell_hands_the_molecule_to_the_host(cell):
    pytest.importorskip("rdkit")
    plotter = FakePlotter()
    context = FakeContext(plotter)
    cp.show_cell(context, cell)
    assert context.current_molecule is not None
    assert context.current_molecule.GetNumAtoms() == len(cell.atoms)
    assert len(plotter.lines) == 12


def test_show_cell_rejects_an_empty_cell():
    lattice = cm.cell_vectors((5.0, 5.0, 5.0), (90.0, 90.0, 90.0))
    empty = cm.Cell("x", (5.0,) * 3, (90.0,) * 3, lattice, ())
    with pytest.raises(ValueError, match="no structure"):
        cp.show_cell(FakeContext(FakePlotter()), empty)


def test_show_cell_reports_a_missing_viewer(cell):
    """Silently drawing nothing is indistinguishable from a broken feature."""
    pytest.importorskip("rdkit")

    class Bare:
        pass

    with pytest.raises(ValueError, match="3D view is not available"):
        cp.show_cell(None, cell, main_window=Bare())
    with pytest.raises(ValueError, match="3D view is not available"):
        cp.show_cell(FakeContext(None), cell)


# -- the molecule must survive the host's renderer ---------------------------


def test_the_molecule_answers_the_calls_the_host_renderer_makes(cell):
    """An unsanitised molecule blanked the 3D view.

    view_3d_logic clears the plotter before it draws, then calls GetRingInfo()
    (for aromatic circles) and GetTotalNumHs() (for labels).  Both raise a
    Pre-condition Violation on a molecule that was never sanitised, so the draw
    died half-way and left an empty viewer.
    """
    pytest.importorskip("rdkit")
    molecule = cp.build_molecule(cell)
    assert molecule.GetRingInfo().NumRings() == 0
    for atom in molecule.GetAtoms():
        assert atom.GetTotalNumHs() == 0


def test_a_crystal_site_gains_no_implicit_hydrogens():
    """A bare oxygen must not be drawn or labelled as if it were water."""
    pytest.importorskip("rdkit")
    lattice = cm.cell_vectors((5.0, 5.0, 5.0), (90.0, 90.0, 90.0))
    atoms = (cm.CellAtom("O1", "O", np.zeros(3), np.zeros(3), 1.0),)
    molecule = cp.build_molecule(cm.Cell("x", (5.0,) * 3, (90.0,) * 3, lattice, atoms))
    assert molecule.GetAtomWithIdx(0).GetTotalNumHs() == 0
    assert molecule.GetAtomWithIdx(0).GetNoImplicit()


def test_show_cell_refits_the_camera(cell):
    """The host restores the old camera, so a big cell would land off-screen."""
    pytest.importorskip("rdkit")

    class CountingContext(FakeContext):
        def __init__(self, plotter):
            super().__init__(plotter)
            self.resets = 0

        def reset_3d_camera(self):
            self.resets += 1

    context = CountingContext(FakePlotter())
    cp.show_cell(context, cell)
    assert context.resets == 1


def test_show_cell_works_without_the_camera_helper(cell):
    """Older hosts have no reset_3d_camera; the preview must still work."""
    pytest.importorskip("rdkit")
    context = FakeContext(FakePlotter())
    assert len(cp.show_cell(context, cell)) == 15


# -- switching the app to the 3D view ---------------------------------------


class _SwitchingContext(FakeContext):
    def __init__(self, plotter):
        super().__init__(plotter)
        self.entered = 0

    def enter_3d_viewer_mode(self):
        self.entered += 1


def test_show_cell_brings_the_3d_view_to_the_front_for_a_crystal(cell):
    """Drawing into a hidden 3D view looks like nothing happened."""
    pytest.importorskip("rdkit")
    crystal = cm.Cell(cell.name, cell.lengths, cell.angles, cell.lattice, cell.atoms, source="cif")
    context = _SwitchingContext(FakePlotter())
    cp.show_cell(context, crystal)
    assert context.entered == 1


def test_a_molecule_preview_leaves_the_2d_editor_alone(cell):
    """The molecule on screen is the one being edited; do not yank the view."""
    pytest.importorskip("rdkit")
    context = _SwitchingContext(FakePlotter())
    cp.show_cell(context, cell)
    assert context.entered == 0


def test_switching_to_3d_can_be_declined(cell):
    pytest.importorskip("rdkit")
    context = _SwitchingContext(FakePlotter())
    cp.show_cell(context, cell, enter_3d=False)
    assert context.entered == 0


def test_show_cell_works_on_a_host_without_the_switch(cell):
    """Older hosts have no enter_3d_viewer_mode; the preview must still work."""
    pytest.importorskip("rdkit")
    assert len(cp.show_cell(FakeContext(FakePlotter()), cell)) == 15


# -- bond inference ---------------------------------------------------------


def test_a_molecule_gets_its_bonds_without_being_asked(cell):
    """An isolated molecule is whole, so its bonds are all real."""
    pytest.importorskip("rdkit")
    context = FakeContext(FakePlotter())
    cp.show_cell(context, cell)
    assert cell.source == "molecule"
    assert context.current_molecule.GetNumBonds() == 2


def test_a_crystal_gets_no_bonds_unless_asked(cell):
    """A cell cut at its faces would draw bonds missing their partner."""
    pytest.importorskip("rdkit")
    crystal = cm.Cell(cell.name, cell.lengths, cell.angles, cell.lattice, cell.atoms, source="cif")
    context = FakeContext(FakePlotter())
    cp.show_cell(context, crystal)
    assert context.current_molecule.GetNumBonds() == 0


def test_bonds_can_be_forced_off_for_a_molecule(cell):
    pytest.importorskip("rdkit")
    context = FakeContext(FakePlotter())
    cp.show_cell(context, cell, show_bonds=False)
    assert context.current_molecule.GetNumBonds() == 0


def test_the_defaults_follow_the_source(cell):
    crystal = cm.Cell(cell.name, cell.lengths, cell.angles, cell.lattice, cell.atoms, source="cif")
    assert cp.bonds_by_default(cell) and not cp.bonds_by_default(crystal)
    assert cp.enters_3d_by_default(crystal) and not cp.enters_3d_by_default(cell)


def test_bonds_are_drawn_when_asked_for(cell):
    pytest.importorskip("rdkit")
    context = FakeContext(FakePlotter())
    cp.show_cell(context, cell, show_bonds=True)
    assert context.current_molecule.GetNumBonds() == 2  # water


def test_infer_bonds_uses_covalent_radii(cell):
    assert sorted(cp.infer_bonds(cell)) == [(0, 1), (0, 2)]


def test_infer_bonds_ignores_atoms_that_are_merely_near():
    """Two oxygens 3 A apart are not bonded however close they look."""
    lattice = cm.cell_vectors((12.0, 12.0, 12.0), (90.0, 90.0, 90.0))
    far = cm.cell_from_molecule(["O", "O"], [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], padding=5.0)
    assert cp.infer_bonds(far) == []


def test_infer_bonds_survives_a_heavy_element_pair():
    """The CIF Viewer's old 2.45 A cap unbonded Pb-I at 3.17 A."""
    cell = cm.cell_from_molecule(["Pb", "I"], [[0.0, 0.0, 0.0], [3.17, 0.0, 0.0]], padding=5.0)
    assert cp.infer_bonds(cell) == [(0, 1)]


def test_infer_bonds_drops_overlapping_sites():
    """A duplicated site would otherwise 'bond' to itself."""
    lattice = cm.cell_vectors((8.0, 8.0, 8.0), (90.0, 90.0, 90.0))
    atoms = (
        cm.CellAtom("C1", "C", np.zeros(3), np.zeros(3), 1.0),
        cm.CellAtom("C2", "C", np.zeros(3), np.array([0.05, 0.0, 0.0]), 1.0),
    )
    cell = cm.Cell("x", (8.0,) * 3, (90.0,) * 3, lattice, atoms)
    assert cp.infer_bonds(cell) == []


def test_infer_bonds_skips_a_very_large_cell():
    lattice = cm.cell_vectors((200.0, 200.0, 200.0), (90.0, 90.0, 90.0))
    atoms = tuple(
        cm.CellAtom(f"C{i}", "C", np.zeros(3), np.array([i * 1.5, 0.0, 0.0]), 1.0)
        for i in range(2100)
    )
    cell = cm.Cell("big", (200.0,) * 3, (90.0,) * 3, lattice, atoms)
    assert cp.infer_bonds(cell) == []


def test_build_molecule_accepts_explicit_bonds(cell):
    pytest.importorskip("rdkit")
    molecule = cp.build_molecule(cell, [(0, 1)])
    assert molecule.GetNumBonds() == 1


# -- reaching the plotter through the main window ---------------------------


def test_the_plotter_is_found_on_the_main_window(cell):
    """Older hosts expose the plotter on the window rather than the context."""
    plotter = FakePlotter()

    class Window:
        pass

    window = Window()
    window.plotter = plotter
    assert cp.draw_cell_box(None, cell, main_window=window)


def test_the_plotter_is_found_through_the_view_manager(cell):
    plotter = FakePlotter()

    class Window:
        def __init__(self):
            self.view_3d_manager = type("M", (), {"plotter": plotter})()

    assert cp.draw_cell_box(None, cell, main_window=Window())


def test_show_cell_falls_back_to_draw_molecule_3d(cell):
    """A host with no current_molecule setter still gets the structure."""
    pytest.importorskip("rdkit")
    plotter = FakePlotter()
    drawn = []

    class Window:
        def __init__(self):
            self.plotter = plotter

        def draw_molecule_3d(self, mol):
            drawn.append(mol)

    class BareContext:
        def get_main_window(self):
            return None

    cp.show_cell(BareContext(), cell, main_window=Window())
    assert drawn and drawn[0].GetNumAtoms() == len(cell.atoms)


def test_show_cell_asks_the_context_for_the_window(cell):
    """A context with no plotter but a main window must still be usable."""
    pytest.importorskip("rdkit")
    plotter = FakePlotter()
    drawn = []

    class Window:
        def __init__(self):
            self.plotter = plotter

        def draw_molecule_3d(self, mol):
            drawn.append(mol)

    window = Window()

    class WindowOnlyContext:
        def get_main_window(self):
            return window

    cp.show_cell(WindowOnlyContext(), cell)
    assert drawn


# -- keeping what the user drew ---------------------------------------------


def _drawn_molecule():
    """Ethene: a double bond that a rebuilt molecule would lose."""
    Chem = pytest.importorskip("rdkit.Chem")
    molecule = Chem.AddHs(Chem.MolFromSmiles("C=C"))
    from rdkit.Chem import AllChem

    AllChem.EmbedMolecule(molecule, randomSeed=1)
    return molecule


def test_boxing_a_molecule_keeps_its_double_bond():
    """Previewing must not quietly downgrade the structure being edited."""
    Chem = pytest.importorskip("rdkit.Chem")
    drawn = _drawn_molecule()
    conformer = drawn.GetConformer()
    coords = [list(conformer.GetAtomPosition(i)) for i in range(drawn.GetNumAtoms())]
    boxed = cm.cell_from_molecule(
        [a.GetSymbol() for a in drawn.GetAtoms()], coords, padding=5.0
    )
    shown = cp.build_molecule(boxed, template=drawn)
    orders = sorted(str(b.GetBondType()) for b in shown.GetBonds())
    assert "DOUBLE" in orders
    assert shown.GetNumBonds() == drawn.GetNumBonds()


def test_the_template_positions_follow_the_box():
    pytest.importorskip("rdkit")
    drawn = _drawn_molecule()
    conformer = drawn.GetConformer()
    coords = [list(conformer.GetAtomPosition(i)) for i in range(drawn.GetNumAtoms())]
    boxed = cm.cell_from_molecule(
        [a.GetSymbol() for a in drawn.GetAtoms()], coords, padding=5.0
    )
    shown = cp.build_molecule(boxed, template=drawn)
    moved = shown.GetConformer()
    for index, atom in enumerate(boxed.atoms):
        position = moved.GetAtomPosition(index)
        assert (position.x, position.y, position.z) == pytest.approx(tuple(atom.cart))


def test_a_template_with_the_wrong_atom_count_is_ignored(cell):
    """A supercell has more atoms than the molecule it came from."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    wrong = Chem.MolFromSmiles("C")
    assert cp.build_molecule(cell, template=wrong).GetNumAtoms() == len(cell.atoms)


def test_a_template_that_cannot_be_copied_is_ignored(cell):
    pytest.importorskip("rdkit")

    class Hostile:
        def GetNumAtoms(self):
            raise RuntimeError("gone")

    assert cp.build_molecule(cell, template=Hostile()).GetNumAtoms() == len(cell.atoms)


def _seen_by_the_next_reader(cell):
    from rdkit import Chem

    return cm.molecule_cell_from_property(Chem.Mol(cp.build_molecule(cell)))


def _crystal(atoms=(("Na1", "Na", 1.0), ("Cl1", "Cl", 1.0)), **values):
    lattice = np.eye(3) * 5.64
    sites = tuple(
        cm.CellAtom(label=label, element=element, fract=np.full(3, index / 2),
                    cart=np.full(3, index / 2) @ lattice, occupancy=occupancy)
        for index, (label, element, occupancy) in enumerate(atoms)
    )
    return cm.Cell(name="x", lengths=(5.64,) * 3, angles=(90.0,) * 3, lattice=lattice,
                   atoms=sites, **values)


@pytest.mark.parametrize("operations, words", [(1, "no symmetry operations"),
                                               (0, "expansion is switched off")])
def test_the_next_reader_knows_the_crystal_is_incomplete(operations, words):
    pytest.importorskip("rdkit")
    cell = _seen_by_the_next_reader(
        _crystal(space_group="F m -3 m", symmetry_operations=operations, incomplete=True))
    assert cell.incomplete
    assert any(words in message for message in cm.structure_warnings(cell))
    again = _seen_by_the_next_reader(cell)
    assert again.incomplete and again.symmetry_operations == operations


def test_the_next_reader_knows_partial_sites_vacancies_and_deuterium():
    pytest.importorskip("rdkit")
    first = _crystal((("Fe1", "Fe", 0.5), ("D1", "H", 1.0)), vacancies_dropped=2)
    cell = _seen_by_the_next_reader(first)
    assert [atom.occupancy for atom in cell.atoms] == [0.5, 1.0]
    assert cell.vacancies_dropped == 2
    assert cm.structure_warnings(cell) == cm.structure_warnings(first)


def test_a_complete_crystal_carries_no_notes():
    pytest.importorskip("rdkit")
    cell = _seen_by_the_next_reader(_crystal(space_group="P 1"))
    assert cm.structure_warnings(cell) == []
    assert not cell.incomplete and cell.symmetry_operations == 1


def test_odd_notes_in_a_record_are_ignored():
    Chem = pytest.importorskip("rdkit.Chem")
    import json

    mol = Chem.Mol(cp.build_molecule(_crystal()))
    payload = json.loads(mol.GetProp(cm.CELL_PROPERTY))
    payload.update(incomplete="yes", vacancies="many", expansion_off=1)
    mol.SetProp(cm.CELL_PROPERTY, json.dumps(payload))
    cell = cm.molecule_cell_from_property(mol)
    assert (cell.incomplete, cell.vacancies_dropped, cell.symmetry_operations) == (False, 0, 1)
