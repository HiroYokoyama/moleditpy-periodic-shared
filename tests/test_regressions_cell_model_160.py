"""Regressions fixed in 1.6.0: CIF symmetry, lost warnings, primitive reduction."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from periodic_shared import cell_model as cm
from periodic_shared import elements

F_OPS = ("x,y,z", "x,y+1/2,z+1/2", "x+1/2,y,z+1/2", "x+1/2,y+1/2,z")
FRACT = ("label", "type_symbol", "fract_x", "fract_y", "fract_z")
NO_TYPE = ("label", "fract_x", "fract_y", "fract_z")


def _cif(sites, ops=(), extra="", a=4.0, b=None, c=None, columns=FRACT):
    text = (
        f"data_t\n_cell_length_a {a}\n_cell_length_b {b or a}\n_cell_length_c {c or a}\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n" + extra
    )
    if ops:
        text += "loop_\n_symmetry_equiv_pos_as_xyz\n" + "".join(f"'{op}'\n" for op in ops)
    text += "loop_\n" + "".join(f"_atom_site_{name}\n" for name in columns)
    return text + "\n".join(sites) + "\n"


def _count(cell):
    return {element: len(indices) for element, indices in cm.group_by_species(cell)}


def _cell(fract, lattice, element="C", **more):
    lattice = np.asarray(lattice, dtype=float)
    names = [element] * len(fract) if isinstance(element, str) else element
    atoms = tuple(
        cm.CellAtom(f"{e}{i}", e, np.asarray(f, float), np.asarray(f, float) @ lattice)
        for i, (e, f) in enumerate(zip(names, fract))
    )
    lengths, angles = cm.lattice_parameters(lattice)
    return cm.Cell("t", lengths, angles, lattice, atoms, **more)


def _asymmetric_warning(cell):
    return [text for text in cm.structure_warnings(cell) if "asymmetric unit" in text]


# -- magnetic CIF -----------------------------------------------------------

MAGNETIC = """_space_group_magn{dot}name_BNS "C_Pmma"
loop_
_space_group_symop_magn_operation.id
_space_group_symop_magn_operation{dot}xyz
1 x,y,z,+1
2 -x,-y,-z,+1
3 x,y,z,-1
loop_
_space_group_symop_magn_centering.id
_space_group_symop_magn_centering{dot}xyz
1 x,y,z,+1
2 x,y+1/2,z+1/2,-1
3 x+1/2,y,z+1/2,-1
4 x+1/2,y+1/2,z,+1
"""


@pytest.mark.parametrize("dot", [".", "_"])
def test_a_magnetic_cif_is_expanded(dot):
    """Only the asymmetric unit was read, without a warning."""
    text = _cif(["Ni1 Ni 0 0 0", "O1 O .5 0 0"], extra=MAGNETIC.format(dot=dot))
    cell = cm.parse_cif(text)
    assert _count(cell) == {"Ni": 4, "O": 4}
    # Operations that differ only in time reversal move no other atom.
    assert cell.symmetry_operations == 8
    assert cm.structure_warnings(cell) == []


def test_a_magnetic_group_without_operations_is_reported():
    cell = cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], extra="_space_group_magn.number_BNS 62.448\n"))
    assert cell.incomplete and "62.448" in _asymmetric_warning(cell)[0]
    p1 = cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], extra="_space_group_magn.number_BNS 1.1\n"))
    assert not p1.incomplete


# -- the asymmetric-unit warning --------------------------------------------


@pytest.mark.parametrize(
    "tag",
    [
        "_symmetry_space_group_name_H-M 'Not a group'",
        "_space_group_name_H-M_full 'Not a group'",
        "_space_group.name_H-M_alt 'Not a group'",
        "_symmetry.space_group_name_H-M 'Not a group'",
        "_symmetry_space_group_name_Hall '-F 4 2 3'",
        "_space_group.name_Hall '-F 4 2 3'",
        "_symmetry_Int_Tables_number 225",
        "_space_group_IT_number 225",
    ],
)
def test_every_way_to_name_a_space_group_is_noticed(tag):
    cell = cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], extra=tag + "\n"))
    assert cell.incomplete
    assert _asymmetric_warning(cell)


@pytest.mark.parametrize(
    "tag", ["_symmetry_Int_Tables_number 1", "_symmetry_space_group_name_Hall 'P 1'", ""]
)
def test_p1_is_complete(tag):
    cell = cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], extra=tag + "\n"))
    assert not cell.incomplete and cm.structure_warnings(cell) == []


def test_the_symbol_is_handed_to_the_pymatgen_fallback(monkeypatch):
    asked = []

    def operations(symbol):
        asked.append(symbol)
        return [cm.parse_symmetry_operation(op) for op in F_OPS] if symbol else []

    monkeypatch.setattr(cm, "_spacegroup_operations", operations)
    site = ["Ni1 Ni 0 0 0"]
    full = cm.parse_cif(_cif(site, extra="_space_group_name_H-M_full 'F m -3 m'\n"))
    assert _count(full) == {"Ni": 4} and not full.incomplete
    # A number does not say which setting the coordinates are in.
    number = cm.parse_cif(_cif(site, extra="_space_group_IT_number 225\n"))
    assert number.incomplete
    assert asked == ["F m -3 m", None]


def test_the_warning_survives_a_supercell_and_a_reduction():
    """The supercell has no space group, and with it went the warning."""
    tag = "_symmetry_space_group_name_H-M 'Not a group'\n"
    cell = cm.parse_cif(_cif(["Si1 Si 0 0 0", "Si2 Si .25 .25 .25"], extra=tag))
    bigger = cm.make_supercell(cell, [2, 2, 2])
    assert bigger.space_group is None
    assert _asymmetric_warning(bigger)
    assert _asymmetric_warning(cm.primitive_cell(bigger))
    assert _asymmetric_warning(cm.cell_with_lattice(cell, cell.lengths, cell.angles))


def test_the_warning_survives_switched_off_expansion():
    tag = "_symmetry_space_group_name_H-M 'F m -3 m'\n"
    cell = cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], F_OPS, tag), expand=False)
    assert "switched off" in _asymmetric_warning(cm.make_supercell(cell, [2, 1, 1]))[0]
    unnamed = cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], F_OPS), expand=False)
    assert unnamed.incomplete


def test_the_warning_survives_a_written_cif():
    """A slab or supercell saved as a P1 CIF hid the missing atoms from the reader."""
    tag = "_symmetry_space_group_name_H-M 'Not a group'\n"
    cell = cm.parse_cif(_cif(["Si1 Si 0 0 0"], extra=tag))
    text = cm.write_cif(cell)
    assert "# WARNING" in text
    assert _asymmetric_warning(cm.parse_cif(text))
    complete = cm.write_cif(cm.parse_cif(_cif(["Si1 Si 0 0 0"], F_OPS, tag)))
    assert "#" not in complete and not cm.parse_cif(complete).incomplete


def test_cells_built_without_the_new_fields_are_complete():
    cell = _cell([[0, 0, 0]], np.eye(3) * 4, space_group="F m -3 m", source="cif")
    assert not cell.incomplete and cm.structure_warnings(cell) == []


def _viewer(atoms, **more):
    return SimpleNamespace(
        name="v", lattice=np.eye(3) * 5.43, cell_lengths=(5.43,) * 3, cell_angles=(90.0,) * 3,
        space_group="F d -3 m", atoms=atoms, **more
    )


def test_a_complete_viewer_cell_gives_no_warning():
    atoms = [SimpleNamespace(label="Si", element="Si", fract=np.array(f), occupancy=1.0)
             for f in ([0, 0, 0], [0.25, 0.25, 0.25])]
    cell = cm.cell_from_viewer_structure(_viewer(atoms, is_asymmetric_unit_only=False))
    assert cm.structure_warnings(cell) == []
    unexpanded = cm.cell_from_viewer_structure(
        _viewer(atoms, is_asymmetric_unit_only=True), expand_asymmetric=False
    )
    assert _asymmetric_warning(unexpanded)


def test_a_mixed_viewer_site_keeps_every_element():
    """Only the main element of Fe0.6Ni0.4 used to arrive."""
    atom = SimpleNamespace(label="M1", element="Fe", fract=np.zeros(3), occupancy=0.6,
                           species=(("Fe", 0.6), ("Ni", 0.4)))
    cell = cm.cell_from_viewer_structure(_viewer([atom], is_asymmetric_unit_only=False))
    assert [(a.element, a.occupancy) for a in cell.atoms] == [("Fe", 0.6), ("Ni", 0.4)]
    assert np.allclose(cell.atoms[0].fract, cell.atoms[1].fract)


# -- reading the text -------------------------------------------------------


@pytest.mark.parametrize("row", ["1/2+x,1/2+y,z.", "x,y", "x,y,y", "2x,y,z", "x,y,z+1/0"])
def test_an_unreadable_operation_stops_the_read(row):
    """The others were applied and the crystal came out with atoms missing."""
    with pytest.raises(ValueError, match="symmetry operation") as caught:
        cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], F_OPS[:3] + (row,)))
    assert row in str(caught.value)


def test_an_unreadable_operation_does_not_matter_when_none_is_applied():
    cell = cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], F_OPS[:3] + ("nonsense",)), expand=False)
    assert len(cell.atoms) == 1


def test_an_unfilled_symmetry_row_is_no_operation():
    assert len(cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], ("?",))).atoms) == 1


def test_unquoted_operations_with_blanks():
    spaced = _cif(["Ni1 Ni 0 0 0"], F_OPS).replace("'", "").replace(",", ", ")
    assert "x, y+1/2, z+1/2" in spaced
    assert len(cm.parse_cif(spaced).atoms) == 4
    rows = "".join(f"{i} {op}\n" for i, op in enumerate(F_OPS, 1)).replace(",", ", ")
    loop = "loop_\n_space_group_symop_id\n_space_group_symop_operation_xyz\n"
    assert len(cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], extra=loop + rows)).atoms) == 4
    # Numbered rows under the one header were read before, and still are.
    loop = "loop_\n_symmetry_equiv_pos_as_xyz\n"
    assert len(cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], extra=loop + rows)).atoms) == 4


def test_two_quoted_operations_on_one_line():
    loop = "loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z' 'x+1/2, y+1/2, z+1/2'\n"
    assert len(cm.parse_cif(_cif(["Fe1 Fe 0 0 0"], extra=loop)).atoms) == 2


def test_a_loop_and_its_tag_on_one_line():
    text = _cif(["Ni1 Ni 0 0 0"], F_OPS).replace("loop_\n_symmetry", "loop_ _symmetry")
    assert len(cm.parse_cif(text).atoms) == 4
    text = text.replace("_atom_site_label\n_atom_site_type", "_atom_site_label _atom_site_type")
    assert len(cm.parse_cif(text).atoms) == 4


@pytest.mark.parametrize("last", ["O1 O .5 .5", "O1 O .5 .5 .5 1.0"])
def test_an_atom_row_of_the_wrong_length_stops_the_read(last):
    with pytest.raises(ValueError, match=last):
        cm.parse_cif(_cif(["Ni1 Ni 0 0 0", last, "O2 O .2 .2 .2"]))


def test_a_truncated_loop_of_other_data_does_not_matter():
    extra = "loop_\n_publ_author_name\n_publ_author_address\n'A. One'\n"
    assert len(cm.parse_cif(_cif(["Ni1 Ni 0 0 0"], extra=extra)).atoms) == 1


def test_a_missing_type_symbol_falls_back_to_the_label():
    assert cm.parse_cif(_cif(["Ni1 ? 0 0 0", "O1 . .5 .5 .5"])).elements == ("Ni", "O")


# -- files ------------------------------------------------------------------


def test_a_latin_1_file_is_read(tmp_path):
    path = tmp_path / "old.cif"
    text = "_publ_author_name 'M\u00fcller, A.'\n# 5 \u00b0\n" + _cif(["Ni1 Ni 0 0 0"])
    path.write_bytes(text.encode("latin-1") + b"# and so on\x85 end\n")
    assert len(cm.parse_cif_file(str(path)).atoms) == 1


def test_a_byte_order_mark_is_no_part_of_the_first_line(tmp_path):
    path = tmp_path / "bom.cif"
    path.write_bytes(b"\xef\xbb\xbf" + _cif(["Ni1 Ni 0 0 0"]).encode("utf-8"))
    assert cm.parse_cif_file(str(path)).name == "t"


def test_dotted_tags_are_read():
    text = _cif(["Ni1 Ni 0 0 0"], F_OPS)
    for old, new in (("_cell_", "_cell."), ("_atom_site_", "_atom_site."),
                     ("_symmetry_equiv_pos", "_symmetry_equiv.pos")):
        text = text.replace(old, new)
    assert len(cm.parse_cif(text).atoms) == 4


def test_a_macromolecular_cif_is_refused_with_the_reason():
    columns = ("label", "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z")
    text = _cif(["1 C 0 0 0"], columns=columns)
    assert len(cm.parse_cif(text).atoms) == 1  # the older Cartesian tags stay readable
    with pytest.raises(ValueError, match="Cartesian"):
        cm.parse_cif(text.replace("_atom_site_", "_atom_site.").replace("_cell_", "_cell."))


# -- elements ---------------------------------------------------------------


@pytest.mark.parametrize(
    "label, formula, element",
    [
        ("HO1", "'Ca H2 O2'", "H"), ("HO1", "'Ho2 O3'", "Ho"), ("HO1", "", "Ho"),
        ("CD1", "'C2 H6 O'", "C"), ("CD1", "'Cd S'", "Cd"), ("OS1", "'O3 S'", "O"),
        ("FE1", "'Fe2 O3'", "Fe"), ("FE1", "'FE2 O3'", "Fe"), ("CO1", "'C O Co'", "Co"),
        ("HD1", "'D2 O'", "H"), ("NA1", "'Cl Na'", "Na"),
    ],
)
def test_the_formula_decides_an_ambiguous_label(label, formula, element):
    extra = f"_chemical_formula_sum {formula}\n" if formula else ""
    cell = cm.parse_cif(_cif([f"{label} 0 0 0"], extra=extra, columns=NO_TYPE))
    assert cell.elements == (element,)


def test_a_type_symbol_wins_over_the_formula():
    text = _cif(["HO1 Ho 0 0 0"], extra="_chemical_formula_sum 'H2 O'\n")
    assert cm.parse_cif(text).elements == ("Ho",)


def test_a_vacancy_holds_no_atom():
    """Vac1 was read as vanadium."""
    cell = cm.parse_cif(_cif(["Fe1 0 0 0", "Vac1 .5 .5 .5"], columns=NO_TYPE))
    assert cell.elements == ("Fe",) and cell.vacancies_dropped == 1
    assert any("vacanc" in text for text in cm.structure_warnings(cell))
    assert cm.parse_cif(_cif(["Fe1 Fe 0 0 0", "X1 Va .5 .5 .5"])).elements == ("Fe",)


def test_a_va_label_is_checked_against_the_formula():
    sites = ["Fe1 0 0 0", "Va1 .5 .5 .5"]

    def read(formula):
        extra = f"_chemical_formula_sum '{formula}'\n" if formula else ""
        return cm.parse_cif(_cif(sites, extra=extra, columns=NO_TYPE)).elements

    assert read("Fe V") == ("Fe", "V")
    assert read("Fe0.9") == ("Fe",)
    with pytest.raises(ValueError, match="Va1"):
        read("")
    assert cm.parse_cif(_cif(["Va1 V 0 0 0"])).elements == ("V",)


def test_deuterium_is_hydrogen_and_is_reported():
    cell = cm.parse_cif(_cif(["O1 O 0 0 0", "D1 D .25 0 0", "H2 D .5 0 0", "H3 2H .75 0 0"]))
    assert _count(cell) == {"O": 1, "H": 3}
    messages = cm.structure_warnings(cm.make_supercell(cell, [2, 1, 1]))
    assert any(text.startswith("6 deuterium") for text in messages)
    plain = cm.parse_cif(_cif(["H1 H 0 0 0"]))
    assert cm.structure_warnings(plain) == []


@pytest.mark.parametrize("symbol, element", [("Dy", "Dy"), ("D", "H"), ("2H", "H"), ("T1", "T")])
def test_symbols_beside_deuterium(symbol, element):
    assert cm.normalize_element(symbol) == element


def test_isotope_masses():
    assert elements.atomic_mass("D") == pytest.approx(2.014)
    assert elements.atomic_mass("T") == pytest.approx(3.016)
    assert "D" not in elements.SYMBOLS and not elements.is_known("D")


# -- primitive reduction ----------------------------------------------------


def _strontium_titanate(u):
    """I4/mcm: the oxygen octahedra turned about c, away from u = 1/4."""
    fract = [("Sr", (0, 0.5, 0.25)), ("Sr", (0.5, 0, 0.25)),
             ("Ti", (0, 0, 0)), ("Ti", (0, 0, 0.5)), ("O", (0, 0, 0.25)), ("O", (0, 0, 0.75))]
    fract += [("Sr", (0, 0.5, 0.75)), ("Sr", (0.5, 0, 0.75)),
              ("Ti", (0.5, 0.5, 0.5)), ("Ti", (0.5, 0.5, 0)),
              ("O", (0.5, 0.5, 0.75)), ("O", (0.5, 0.5, 0.25))]
    base = [(u, u + 0.5, 0), (-u, 0.5 - u, 0), (0.5 - u, u, 0), (u + 0.5, -u, 0)]
    fract += [("O", f) for f in base] + [("O", tuple(np.add(f, 0.5))) for f in base]
    lattice = np.diag([5.507, 5.507, 7.796])
    atoms = tuple(cm.CellAtom(e, e, cm.wrap_fractional(f), cm.wrap_fractional(f) @ lattice)
                  for e, f in fract)
    return cm.Cell("STO", (5.507, 5.507, 7.796), (90.0,) * 3, lattice, atoms)


def test_reduction_keeps_the_octahedral_tilt():
    """At 0.1 A the 77 K structure collapsed to the 5-atom cubic one."""
    assert len(cm.primitive_cell(_strontium_titanate(0.25)).atoms) == 5
    assert len(cm.primitive_cell(_strontium_titanate(0.244)).atoms) == 10


def test_reduction_keeps_a_displacement_of_a_twentieth_of_an_angstrom():
    lattice = np.diag([8.0, 4.0, 4.0])
    kinds = ["Cs", "Cs", "Cl", "Cl"]
    for shift, left in ((0.0, 2), (0.05, 4)):
        fract = [(0, 0, 0), (0.5, 0, 0), (0.25, 0.5, 0.5), (0.75, 0.5, 0.5 + shift / 4)]
        assert len(cm.primitive_cell(_cell(fract, lattice, kinds)).atoms) == left


def test_reduction_accepts_coordinates_rounded_to_four_decimals():
    thirds = [(0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)]
    sites = [(0.1234, 0.0567, 0.2345), (0, 0, 0)]
    fract = [np.round(np.mod(np.add(s, t), 1), 4) for s in sites for t in thirds]
    cell = _cell(fract, cm.cell_vectors((15, 15, 30), (90, 90, 120)))
    primitive = cm.primitive_cell(cell)
    assert len(primitive.atoms) == 2
    assert cell.volume / primitive.volume == pytest.approx(3.0, rel=1e-9)


def test_a_near_translation_does_not_block_the_reduction():
    """b/2 is exact. a/4 is 0.015 A off, but a/2 is 0.03 A off, so the ones
    within the tolerance form no group, and the cell was left unreduced."""
    offsets = (0, 0.015, 0.03, 0.015)
    fract = [(i / 4, half, 0) for i in range(4) for half in (0, 0.5)]
    fract += [(i / 4, half, 0.4 + z / 8) for i, z in enumerate(offsets) for half in (0, 0.5)]
    cell = _cell(fract, np.diag([12.0, 6.0, 8.0]), ["Cs"] * 8 + ["Cl"] * 8)
    assert len(cm.translation_symmetries(cell)) == 5
    reduced = cm.primitive_cell(cell)
    assert len(reduced.atoms) == 8
    assert sorted(reduced.lengths) == pytest.approx([3.0, 8.0, 12.0])


def test_close_sites_are_each_given_their_own_image():
    """Both atoms of a 0.01 A pair lie within reach of either image."""
    fract = [(0, 0, 0), (0, 0, 0.0025), (0.5, 0, 0), (0.5, 0, 0.0025)]
    cell = _cell(fract, np.diag([8.0, 4.0, 4.0]))
    assert any(np.allclose(t, [0.5, 0, 0]) for t in cm.translation_symmetries(cell))
    assert len(cm.translation_symmetries(_cell(fract[:3], np.diag([8.0, 4.0, 4.0])))) == 0


def test_the_vacuum_stays_along_c():
    """A surface cell longer than c got its vacuum along a."""
    fract = [(i / 2, j / 6, 0.4 + 0.12 * k + 0.01 * (j == 0))
             for i in range(2) for j in range(6) for k in range(2)]
    for lattice in (np.diag([5.1, 18.0, 15.0]), np.array([[5.1, 0, 0], [0, 18, 0], [2, 7, 15.0]])):
        cell = _cell(fract, lattice)
        reduced = cm.primitive_cell(cell)
        assert len(reduced.atoms) == 12
        assert np.allclose(reduced.lattice[2], lattice[2])
        assert np.linalg.det(reduced.lattice) > 0
        assert cm.vacuum_gap(reduced) == pytest.approx(cm.vacuum_gap(cell))
        assert cm.looks_like_slab(reduced)


def test_a_repeated_slab_is_reduced_along_c_too():
    cell = _cell([(0, 0, 0.1), (0, 0, 0.6)], np.diag([18.0, 17.0, 22.0]))
    reduced = cm.primitive_cell(cell)
    assert reduced.lengths[2] == pytest.approx(11.0)
    assert np.linalg.det(reduced.lattice) > 0


# -- contacts and speed -----------------------------------------------------


def test_contacts_are_found_in_a_large_cell():
    """Above 500 atoms the check was left out without a word."""
    pair = _cell([(0, 0, 0), (0.05, 0, 0)], np.eye(3) * 4)
    contacts = cm.close_contacts(cm.make_supercell(pair, [7, 7, 7]))
    assert len(contacts) == 343
    assert contacts[0][2] == pytest.approx(0.2)
    assert cm.close_contacts(pair, limit=1) == []


@pytest.mark.parametrize("skew", [0, 7])
def test_contacts_match_every_pair_measured(skew):
    rng = np.random.default_rng(7)
    for size in (1.0, 3.0, 9.0):
        lattice = size * (np.eye(3) + rng.uniform(-0.3, 0.3, (3, 3)))
        lattice[1] += skew * lattice[0]
        cell = _cell(rng.uniform(-1, 2, (30, 3)), lattice)
        for tolerance in (0.4, 0.9):
            expected = {}
            for i in range(30):
                for j in range(i + 1, 30):
                    distance = cm.minimum_image_distance(
                        cell.atoms[i].fract, cell.atoms[j].fract, lattice
                    )
                    if distance < tolerance:
                        expected[i, j] = distance
            found = {(i, j): d for i, j, d in cm.close_contacts(cell, tolerance)}
            assert found.keys() == expected.keys()
            assert all(found[key] == pytest.approx(expected[key]) for key in expected)


def test_large_cells_do_not_freeze_the_dialog():
    """These took 24 s, 10 s and (unchecked above 500 atoms) minutes."""
    aluminium = cm.parse_cif(_cif(["Al1 Al 0 0 0"], F_OPS, a=4.05))
    signs = [(sx, sy, sz) for sx in ("", "-") for sy in ("", "-") for sz in ("", "-")]
    orders = ("xyz", "yzx", "zxy", "yxz", "xzy", "zyx")
    operations = [
        cm.parse_symmetry_operation(",".join(s + v + t for s, v, t in zip(sign, order, shift)))
        for sign in signs for order in orders
        for shift in (("", "", ""), ("", "+1/2", "+1/2"), ("+1/2", "", "+1/2"), ("+1/2", "+1/2", ""))
    ]
    lattice = np.eye(3) * 40.0
    sites = _cell(np.random.default_rng(0).random((20, 3)), lattice).atoms

    start = time.perf_counter()
    assert len(cm.primitive_cell(cm.make_supercell(aluminium, [3, 3, 3])).atoms) == 1
    assert len(cm.apply_symmetry(sites, lattice, operations)) == 20 * 192
    big = cm.make_supercell(aluminium, [10, 10, 10])
    assert cm.close_contacts(big) == []
    # About 0.3 s in all; the margin is for a slow CI machine.
    assert time.perf_counter() - start < 8.0
