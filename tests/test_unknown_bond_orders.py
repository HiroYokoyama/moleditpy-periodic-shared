"""The host must know when a preview has no bond orders."""

from types import SimpleNamespace

import pytest

from periodic_shared import cell_model as cm
from periodic_shared import cell_preview as cp

Chem = pytest.importorskip("rdkit.Chem")
from rdkit.Chem import AllChem  # noqa: E402


class Context:
    def __init__(self, molecule=None, flag=False):
        self.current_molecule = molecule
        self.window = SimpleNamespace(is_xyz_derived=flag)
        self.plotter = SimpleNamespace(
            actors={},
            add_mesh=lambda *a, **k: None,
            add_point_labels=lambda *a, **k: None,
            remove_actor=lambda *a, **k: None,
            render=lambda: None,
        )
        self.flag_on_entry = None
        self.buttons = []

    def get_main_window(self):
        return self.window

    def set_3d_features_enabled(self, enabled):
        self.buttons.append((enabled, self.window.is_xyz_derived))

    def enter_3d_viewer_mode(self):
        self.flag_on_entry = self.window.is_xyz_derived


@pytest.fixture
def ethene():
    mol = Chem.AddHs(Chem.MolFromSmiles("C=C"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    return mol


@pytest.fixture
def cell(ethene):
    symbols = [atom.GetSymbol() for atom in ethene.GetAtoms()]
    return cm.cell_from_molecule(
        symbols, ethene.GetConformer().GetPositions().tolist(), padding=4.0
    )


def test_a_cell_built_from_its_atoms_is_marked_before_the_3d_mode(cell):
    context = Context()
    cp.show_cell(context, cell, enter_3d=True)
    assert context.flag_on_entry is True
    assert context.current_molecule.GetIntProp("_xyz_skip_checks") == 1


def test_a_molecule_with_its_own_bonds_is_not_marked(cell, ethene):
    context = Context(ethene)
    cp.show_cell(context, cell, template=ethene)
    assert context.window.is_xyz_derived is False
    assert any(b.GetBondTypeAsDouble() == 2 for b in context.current_molecule.GetBonds())
    assert not context.current_molecule.HasProp("_xyz_skip_checks")


def test_the_mark_goes_with_the_preview_that_set_it(cell, ethene):
    context = Context(ethene)
    cp.show_cell(context, cell)
    assert context.window.is_xyz_derived is True
    cp.show_cell(context, cell, template=ethene)
    assert context.window.is_xyz_derived is False
    cp.show_cell(context, cell, template=ethene)
    assert context.buttons == [(True, True), (True, False)]  # only on a change


def test_a_flag_set_by_another_reader_stays(cell, ethene):
    """The result analyzers set the host's flag without marking the molecule."""
    context = Context(ethene, flag=True)
    cp.show_cell(context, cell, template=ethene)
    assert context.window.is_xyz_derived is True
