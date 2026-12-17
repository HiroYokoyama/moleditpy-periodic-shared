"""
tests_reference/test_against_pymatgen.py

The structure a CIF is read into, expanded and reduced to, checked against an
independent implementation: pymatgen and spglib. A structure that changes on
the way into an input file is the worst thing these modules can do, and it
gives a plausible input with no error.

Two sources:

- the real CIFs of pymatgen's test files (ICSD, COD and hand-written ones
  with their quirks), from a pinned commit of HiroYokoyama/pymatgen-core,
  found through PYMATGEN_CIF_DIR or a sibling ``pymatgen-core`` checkout;
- a crystal in each of the 230 space groups, written by pymatgen as an
  asymmetric unit with its symmetry operations.

CI runs this in its own job (``reference`` in .github/workflows/tests.yml).
Locally it skips without pymatgen or the CIFs.
"""

import glob
import os
import random
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("pymatgen.core")
pytest.importorskip("spglib")

from pymatgen.analysis.structure_matcher import (
    FrameworkComparator,
    StructureMatcher,
)
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifParser, CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from periodic_shared import cell_model as cm

_HERE = os.path.dirname(os.path.abspath(__file__))
CIF_DIR = os.environ.get("PYMATGEN_CIF_DIR") or os.path.join(
    _HERE, "..", "..", "pymatgen-core", "test-files", "cif"
)
CIFS = sorted(glob.glob(os.path.join(CIF_DIR, "*.cif")))

MATCH = {
    "ltol": 0.02,
    "stol": 0.05,
    "angle_tol": 0.5,
    "scale": False,
    "attempt_supercell": False,
}

#: Files where pymatgen is not the reference, and why.
NOT_COMPARABLE = {
    # pymatgen refuses the file (occupancies above 1).
    "bad_occu.cif": "pymatgen reads no structure",
    # pymatgen reads the ammonium site NH4 as nihonium (Nh).
    "PF_sd_1002871.cif": "pymatgen misreads NH4",
}


def to_pymatgen(cell):
    return Structure(
        Lattice(np.asarray(cell.lattice, dtype=float)),
        [atom.element for atom in cell.atoms],
        [atom.fract for atom in cell.atoms],
    )


def worst_mapping(cell, primitive):
    """Largest distance (A) between a site and its image in the other cell, both ways."""
    worst = 0.0
    for source, target in ((primitive, cell), (cell, primitive)):
        lattice = np.asarray(target.lattice, dtype=float)
        inverse = np.linalg.inv(lattice)
        for atom in source.atoms:
            fract = np.asarray(atom.cart, dtype=float) @ inverse
            worst = max(
                worst,
                min(
                    cm.minimum_image_distance(fract, other.fract, lattice)
                    for other in target.atoms
                    if other.element == atom.element
                ),
            )
    return worst


def parse_reference(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CifParser(path).parse_structures(primitive=False)[0]


@pytest.mark.skipif(
    not CIFS, reason="pymatgen test CIFs not found (set PYMATGEN_CIF_DIR)"
)
@pytest.mark.parametrize("path", CIFS, ids=os.path.basename)
def test_real_cif(path):
    name = os.path.basename(path)
    cell = cm.parse_cif_file(path)

    if name == "bad_occu.cif":
        assert any("partially occupied" in w for w in cm.structure_warnings(cell))
        return
    reference = parse_reference(path)
    if name == "PF_sd_1002871.cif":
        matcher = StructureMatcher(
            primitive_cell=False, comparator=FrameworkComparator(), **MATCH
        )
        assert len(cell.atoms) == len(reference)
        assert matcher.fit(to_pymatgen(cell), reference)
        return

    if not reference.is_ordered:
        # A disordered site is written as every occupant, so the count differs
        # from pymatgen's one mixed site (or, as '0.8Nb + 0.2Zr', is no
        # element at all); it must be flagged, never silent.
        warnings_given = cm.structure_warnings(cell)
        assert any(
            "partially occupied" in w or "Not chemical elements" in w
            for w in warnings_given
        ), warnings_given
        return

    mine = to_pymatgen(cell)
    assert len(mine) == len(reference)
    assert StructureMatcher(primitive_cell=False, **MATCH).fit(mine, reference)

    primitive = cm.primitive_cell(cell)
    assert len(primitive.atoms) == len(reference.get_primitive_structure(tolerance=0.1))
    assert worst_mapping(cell, primitive) < 1e-3


def _lattice(rng, number):
    a, b, c = 5 + rng.random(), 6 + rng.random(), 7 + rng.random()
    if number <= 2:
        return Lattice.from_parameters(
            a,
            b,
            c,
            80 + 5 * rng.random(),
            95 + 5 * rng.random(),
            100 + 5 * rng.random(),
        )
    if number <= 15:
        return Lattice.from_parameters(a, b, c, 90, 100 + 10 * rng.random(), 90)
    if number <= 74:
        return Lattice.orthorhombic(a, b, c)
    if number <= 142:
        return Lattice.tetragonal(a, c)
    if number <= 194:
        return Lattice.hexagonal(a, c)
    return Lattice.cubic(a + 2)


def _crystals(number, tries=60, wanted=2):
    """Up to ``wanted`` crystals whose symmetry is exactly this space group.

    Random sites in a high-symmetry group land close to their images, so the
    lattice is scaled up until no two atoms are nearer than 1.6 A rather than
    the crystal being thrown away; and a crystal that spglib places in another
    (higher) group is skipped, so each test really covers its own group.
    """
    rng = random.Random(number)
    found = []
    for trial in range(tries):
        species = ["Si", "O", "Mg"][: 1 + trial % 3]
        coords = [[rng.random(), rng.random(), rng.random()] for _ in species]
        lattice = _lattice(rng, number)
        try:
            structure = Structure.from_spacegroup(
                number, lattice, species, coords, tol=0.01
            )
        except ValueError:  # coordinates that break the group's site multiplicity
            continue
        if not 2 <= len(structure) <= 380:
            continue
        distances = structure.distance_matrix
        np.fill_diagonal(distances, 99.0)
        nearest = float(distances.min())
        if nearest < 0.05:
            continue
        if nearest < 1.6:
            structure.scale_lattice(structure.volume * (1.6 / nearest) ** 3)
        try:
            if (
                SpacegroupAnalyzer(structure, symprec=0.01).get_space_group_number()
                != number
            ):
                continue
            text = str(CifWriter(structure, symprec=0.01))
        except ValueError:  # spglib could not settle the symmetry
            continue
        found.append(text)
        if len(found) == wanted:
            break
    return found


def test_every_space_group_is_generated():
    """The per-group tests below pass vacuously for a group with no crystal."""
    missing = [number for number in range(1, 231) if not _crystals(number, wanted=1)]
    assert not missing, missing


@pytest.mark.parametrize("number", range(1, 231))
def test_space_group(number):
    crystals = _crystals(number)
    assert crystals, f"no crystal generated in space group {number}"
    for text in crystals:
        # The writer may settle on a higher-symmetry cell than the one it was
        # given, so the reference is pymatgen's own reading of the same text.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            structure = CifParser.from_str(text).parse_structures(primitive=False)[0]
        cell = cm.parse_cif(text)
        mine = to_pymatgen(cell)
        assert len(mine) == len(structure)
        assert StructureMatcher(primitive_cell=False, **MATCH).fit(mine, structure)

        primitive = cm.primitive_cell(cell)
        expected = len(SpacegroupAnalyzer(structure, symprec=0.01).find_primitive())
        assert len(primitive.atoms) == expected
        assert worst_mapping(cell, primitive) < 1e-3
