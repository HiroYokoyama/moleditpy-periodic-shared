"""Periodic cell model: CIF parsing, lattice math, supercells and molecule boxing.

The CIF reader, lattice construction and symmetry de-duplication are derived from
the MoleditPy CIF Viewer plugin (``cif_viewer/parser.py``).  Two deliberate
differences: symmetry operations are parsed from the CIF's own
``_symmetry_equiv_pos_as_xyz`` loop so pymatgen stays optional, and the
crystallographic metadata the viewer carries for display is dropped.

SHARED FILE.  A byte-identical copy lives in every plugin repository that
vendors this module — nine repositories vendor the shared modules, in
different subsets. All modules share the repository version. Update them in
the canonical repository, then materialize them from each plugin's pinned
submodule.
"""

from __future__ import annotations

SHARED_MODULE_NAME = "periodic-cell-model"
SHARED_MODULE_VERSION = "1.6.1"

from dataclasses import dataclass, replace
from collections import Counter
from functools import lru_cache
import itertools
import json
import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

try:  # the two shared files always ship together
    from .elements import SYMBOLS as _ELEMENT_SYMBOLS
except ImportError:  # pragma: no cover - keeps this module usable standalone
    _ELEMENT_SYMBOLS = ()
_KNOWN_ELEMENTS = frozenset(_ELEMENT_SYMBOLS)

# Two symmetry images closer than this (Angstrom) are the same site.
_DUPLICATE_TOL_SQ = 0.0025


_UNCERTAINTY_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)(?:\(\d+\))?$"
)

_DEUTERIUM_LABEL = re.compile(r"D(?![a-z])")

_FRACT_KEYS = (
    "_atom_site.fract_x",
    "_atom_site.fract_y",
    "_atom_site.fract_z",
)
_CART_KEYS = (
    "_atom_site.cartn_x",
    "_atom_site.cartn_y",
    "_atom_site.cartn_z",
)
# Tags are compared in the form _normalize_tag gives them, so the dotted
# (DDLm, mmCIF) spelling of each one below is recognised as well.
_SYMOP_KEYS = (
    "_symmetry_equiv_pos_as_xyz",
    "_space_group_symop_operation_xyz",
)
# A magnetic CIF lists its symmetry here instead: the operations and, apart
# from them, the centring translations of the magnetic cell.
_MAGNETIC_OPERATION_KEY = "_space_group_symop_magn_operation_xyz"
_MAGNETIC_CENTERING_KEY = "_space_group_symop_magn_centering_xyz"
_ALL_SYMOP_KEYS = _SYMOP_KEYS + (_MAGNETIC_OPERATION_KEY, _MAGNETIC_CENTERING_KEY)

_HM_KEYS = (
    "_space_group_name_h-m_alt",
    "_symmetry_space_group_name_h-m",
    "_space_group_symmetry_space_group_name_h-m",
    "_space_group_name_h-m_full",
)
_HALL_KEYS = ("_space_group_name_hall", "_symmetry_space_group_name_hall")
_MAGNETIC_GROUP_KEYS = (
    "_space_group_magn_name_bns",
    "_space_group_magn_number_bns",
    "_space_group_magn_name_og",
    "_space_group_magn_number_og",
)
_IT_NUMBER_KEYS = ("_space_group_it_number", "_symmetry_int_tables_number")

#: Written by :func:`write_cif` into the P1 text of an incomplete cell. The
#: reader looks for it, as nothing else in a P1 file says that atoms are missing.
_INCOMPLETE_NOTE = "# WARNING: only the asymmetric unit of the crystal; atoms are missing"


@dataclass(frozen=True)
class CellAtom:
    label: str
    element: str
    fract: np.ndarray
    cart: np.ndarray
    occupancy: Optional[float] = None
    #: Index of the MoleditPy atom this site came from, for a cell boxed from
    #: the open molecule.  Selections number atoms in the molecule, and the
    #: two numberings part ways once ghost atoms are left out or the cell is
    #: repeated, so anything mapping a selection onto the cell goes by this.
    source_index: Optional[int] = None


@dataclass(frozen=True)
class Cell:
    name: str
    lengths: Tuple[float, float, float]
    angles: Tuple[float, float, float]
    lattice: np.ndarray
    atoms: Tuple[CellAtom, ...]
    space_group: Optional[str] = None
    source: str = "cif"
    #: Symmetry operations applied to reach this cell; 0 means expansion was
    #: skipped, 1 means none were found.  Anything above 1 came from the CIF.
    symmetry_operations: int = 1
    #: Ghost and dummy atoms (Bq, H:, *) left out when a molecule was boxed.
    ghosts_dropped: int = 0
    #: Vacancy sites (Vac) of the CIF, which hold no atom.
    vacancies_dropped: int = 0
    #: Only the asymmetric unit was read although the file declares a space
    #: group.  Kept apart from ``space_group``, which a supercell or a slab
    #: loses, so that the warning survives them.
    incomplete: bool = False

    @property
    def volume(self) -> float:
        return abs(float(np.linalg.det(self.lattice)))

    @property
    def elements(self) -> Tuple[str, ...]:
        return tuple(atom.element for atom in self.atoms)


# --------------------------------------------------------------------------
# lattice math
# --------------------------------------------------------------------------


def cell_vectors(lengths: Sequence[float], angles_deg: Sequence[float]) -> np.ndarray:
    """Standard crystallographic setting: a along x, b in the xy plane."""
    a_len, b_len, c_len = (float(value) for value in lengths)
    alpha, beta, gamma = [math.radians(float(angle)) for angle in angles_deg]

    if not all(math.isfinite(value) for value in (a_len, b_len, c_len, alpha, beta, gamma)):
        raise ValueError("Invalid cell: lengths and angles must be finite.")
    if not all(0 < angle < math.pi for angle in (alpha, beta, gamma)):
        raise ValueError("Invalid cell: angles must be between 0 and 180 degrees.")
    if min(a_len, b_len, c_len) <= 0.0:
        raise ValueError("Invalid cell: lengths must be positive.")

    sin_gamma = math.sin(gamma)
    if abs(sin_gamma) < 1e-8:
        raise ValueError("Invalid cell: gamma angle makes the cell singular.")

    a_vec = np.array([a_len, 0.0, 0.0], dtype=float)
    b_vec = np.array([b_len * math.cos(gamma), b_len * sin_gamma, 0.0])

    c_x = c_len * math.cos(beta)
    c_y = c_len * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / sin_gamma
    c_z_sq = c_len * c_len - c_x * c_x - c_y * c_y
    if c_z_sq < -1e-6:
        raise ValueError("Invalid cell: angles and lengths are inconsistent.")
    c_vec = np.array([c_x, c_y, math.sqrt(max(c_z_sq, 0.0))])
    return np.vstack([a_vec, b_vec, c_vec])


def lattice_parameters(
    lattice: np.ndarray,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Inverse of :func:`cell_vectors` — (a, b, c), (alpha, beta, gamma in deg)."""
    rows = np.asarray(lattice, dtype=float)
    lengths = tuple(float(np.linalg.norm(row)) for row in rows)
    if min(lengths) <= 0.0:
        raise ValueError("Invalid lattice: a cell vector has zero length.")

    def _angle(i: int, j: int) -> float:
        cosine = float(np.dot(rows[i], rows[j]) / (lengths[i] * lengths[j]))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    return lengths, (_angle(1, 2), _angle(0, 2), _angle(0, 1))


def fractional_to_cartesian(fract: Sequence[float], lattice: np.ndarray) -> np.ndarray:
    return np.asarray(fract, dtype=float) @ np.asarray(lattice, dtype=float)


def cartesian_to_fractional(cart: Sequence[float], lattice: np.ndarray) -> np.ndarray:
    return np.asarray(cart, dtype=float) @ np.linalg.inv(np.asarray(lattice, dtype=float))


def wrap_fractional(fract: Sequence[float]) -> np.ndarray:
    """Fold into [0, 1); values within 1e-9 of 1.0 wrap to 0.0, not 0.999…"""
    values = np.asarray(fract, dtype=float) % 1.0
    values[np.abs(values - 1.0) < 1e-9] = 0.0
    return values


# --------------------------------------------------------------------------
# symmetry
# --------------------------------------------------------------------------


def _split_terms(text: str) -> List[Tuple[float, str]]:
    terms: List[Tuple[float, str]] = []
    sign = 1.0
    current = ""
    for char in text.replace(" ", ""):
        if char in "+-":
            if current:
                terms.append((sign, current))
                current = ""
            sign = 1.0 if char == "+" else -1.0
            continue
        current += char
    if current:
        terms.append((sign, current))
    return terms


def parse_symmetry_operation(text: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse an ``x, -y, z+1/2`` style symmetry string into (rotation, translation)."""
    parts = [part for part in str(text).strip().strip("'\"").split(",")]
    if len(parts) != 3:
        raise ValueError(f"Symmetry operation needs three components: {text!r}")

    rotation = np.zeros((3, 3), dtype=float)
    translation = np.zeros(3, dtype=float)

    for row, component in enumerate(parts):
        component = component.strip().lower()
        if not component:
            raise ValueError(f"Empty component in symmetry operation {text!r}")
        for sign, body in _split_terms(component):
            variable = None
            for index, name in enumerate("xyz"):
                if name in body:
                    variable = index
                    body = body.replace(name, "")
                    break
            body = body.replace("*", "").strip()
            if body in ("", "+", "-"):
                magnitude = 1.0
            elif "/" in body:
                numerator, _, denominator = body.partition("/")
                magnitude = float(numerator) / float(denominator)
            else:
                magnitude = float(body)
            value = sign * magnitude
            if variable is None:
                translation[row] += value
            else:
                rotation[row, variable] += value

    return rotation, translation


def _operations_from_loop(loops, keys) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The operations of the first loop that lists any under one of ``keys``."""
    for headers, rows in loops:
        header = next((name for name in headers if name in keys), None)
        if header is None:
            continue
        operations = []
        for row in rows:
            text = str(row[header]).strip()
            if text in ("?", ".", ""):  # an unfilled template row
                continue
            # The fourth component of a magnetic operation is time reversal;
            # it does not move an atom.
            parts = text.strip("'\"").split(",")
            magnetic = header not in _SYMOP_KEYS and len(parts) == 4
            try:
                rotation, translation = parse_symmetry_operation(
                    ",".join(parts[:3]) if magnetic else text
                )
                if (
                    np.abs(rotation - np.round(rotation)).max() > 1e-6
                    or abs(abs(np.linalg.det(rotation)) - 1.0) > 1e-6
                ):
                    raise ValueError("not a symmetry operation of a lattice")
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(
                    f"CIF symmetry operation {text!r} cannot be read. Leaving it out "
                    "would lose atoms of the crystal; correct it in the file."
                ) from exc
            operations.append((rotation, translation))
        if operations:
            return operations
    return []


def _magnetic_operations(loops) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Every centring x operation of a magnetic CIF, each once."""
    operations = _operations_from_loop(loops, (_MAGNETIC_OPERATION_KEY,))
    centerings = _operations_from_loop(loops, (_MAGNETIC_CENTERING_KEY,))
    if not operations and not centerings:
        return []
    identity = [(np.eye(3), np.zeros(3))]
    combined: List[Tuple[np.ndarray, np.ndarray]] = []
    for turn, shift in centerings or identity:
        for rotation, translation in operations or identity:
            product = (turn @ rotation, wrap_fractional(turn @ translation + shift))
            # Two operations that differ only in time reversal are the same here.
            if not any(
                np.array_equal(product[0], other)
                and np.abs((product[1] - moved + 0.5) % 1.0 - 0.5).max() < 1e-3
                for other, moved in combined
            ):
                combined.append(product)
    return combined


def _symmetry_operations_from_loops(loops) -> List[Tuple[np.ndarray, np.ndarray]]:
    # The magnetic loops go first: they are the ones that belong to the cell
    # and the sites of a magnetic CIF.
    return _magnetic_operations(loops) or _operations_from_loop(loops, _SYMOP_KEYS)


def _is_p1(symbol: Optional[str]) -> bool:
    """True for P1, also as a Hall symbol, an IT number or a magnetic group."""
    text = re.sub(r"[\s_']", "", str(symbol or "")).upper()
    return text in ("P1", "P111", "P11", "PS1", "1") or bool(
        re.fullmatch(r"1\.\d+(\.\d+)?", text)
    )


def _spacegroup_operations(symbol: Optional[str]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Optional pymatgen fallback for CIFs that omit the symop loop."""
    if not symbol:
        return []
    try:
        from pymatgen.symmetry.groups import SpaceGroup

        return [
            (np.asarray(op.rotation_matrix, dtype=float),
             np.asarray(op.translation_vector, dtype=float))
            for op in SpaceGroup(symbol).symmetry_ops
        ]
    except Exception:  # pragma: no cover - depends on optional pymatgen
        return []


def apply_symmetry(
    atoms: Sequence[CellAtom],
    lattice: np.ndarray,
    operations: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> List[CellAtom]:
    """Expand an asymmetric unit to the full unit cell.

    De-duplication is scoped per source atom so that a shared site holding two
    different elements keeps both (the CIF Viewer lost mixed Fe/Co sites to a
    global seen-list).
    """
    if not operations:
        operations = [(np.eye(3), np.zeros(3))]

    lattice = np.asarray(lattice, dtype=float)
    rotations = np.array([rotation for rotation, _ in operations], dtype=float)
    translations = np.array([translation for _, translation in operations], dtype=float)

    expanded: List[CellAtom] = []
    for atom in atoms:
        images = wrap_fractional(rotations @ np.asarray(atom.fract, dtype=float) + translations)
        for index in _first_of_each(images, lattice, math.sqrt(_DUPLICATE_TOL_SQ)):
            fract = images[index].copy()
            expanded.append(
                CellAtom(
                    label=atom.label,
                    element=atom.element,
                    fract=fract,
                    cart=fractional_to_cartesian(fract, lattice),
                    occupancy=atom.occupancy,
                )
            )
    return expanded


# --------------------------------------------------------------------------
# CIF reading
# --------------------------------------------------------------------------


def normalize_element(value: str) -> str:
    """Element symbol from a CIF type symbol or a site label.

    ``Fe2+`` gives Fe and ``O1`` gives O.  A two-letter head that is not an
    element falls back to its first letter, so a water oxygen labelled ``OW1``
    reads as O rather than as the non-existent element "Ow".
    """
    text = str(value).strip()
    # Water written as one site ("Wat", "WAT1") is its oxygen; the two-letter
    # fallback below would otherwise read it as tungsten.
    if re.match(r"(?i)wat(?![a-z])", text):
        return "O"
    # Deuterium is hydrogen to an electronic-structure code (same potential,
    # another mass). A bare "T" is not read as tritium: it is the usual name
    # of a tetrahedral site.
    if re.match(r"(?i)(?:d|2h)(?![a-z])", text):
        return "H"
    match = re.match(r"([A-Za-z]{1,2})", text)
    if not match:
        return "X"
    raw = match.group(1)
    symbol = raw[0].upper() + raw[1:].lower()
    if len(symbol) == 2 and _KNOWN_ELEMENTS and symbol not in _KNOWN_ELEMENTS:
        if symbol[0] in _KNOWN_ELEMENTS:
            return symbol[0]
    return symbol


def _formula_elements(tags: Dict[str, str]) -> frozenset:
    """Elements of _chemical_formula_sum; empty when it cannot be trusted."""
    found = set()
    for token in str(tags.get("_chemical_formula_sum", "")).strip().strip("'\"").split():
        match = re.fullmatch(r"([A-Z][a-z]?)[\d.]*", token)
        symbol = match.group(1) if match else ""
        if not match or not (symbol == "D" or is_element(symbol)):
            return frozenset()
        found.add("H" if symbol == "D" else symbol)
    return frozenset(found)


def _element_from_label(label: str, formula_elements: frozenset) -> str:
    """Element of a site that has no type symbol.

    ``HO1`` can be holmium or a hydroxyl hydrogen and ``CD1`` cadmium or a
    carbon; the formula of the compound, when the file gives it, decides.
    """
    symbol = normalize_element(label)
    if symbol not in formula_elements and len(symbol) == 2 and symbol[0] in formula_elements:
        return symbol[0]
    return symbol


def _is_vacancy(symbol: Optional[str], label: str, formula_elements: frozenset) -> bool:
    """True for a site written as a vacancy (``Vac1``, type ``Va``)."""
    if re.match(r"(?i)vac(ancy|ant)?(?![a-z])", symbol or label):
        return True
    if symbol:
        return re.match(r"(?i)va(?![a-z])", symbol) is not None
    if not re.match(r"(?i)va(?![a-z])", label) or "V" in formula_elements:
        return False
    if not formula_elements:
        raise ValueError(
            f"CIF site {label} can be a vacancy or vanadium. Add _atom_site_type_symbol "
            "to the file, or remove the site if it is a vacancy."
        )
    return True


def is_element(symbol: str) -> bool:
    """False for a placeholder the CIF invented (``X``, ``Zz``, a disorder tag)."""
    if not _KNOWN_ELEMENTS:  # pragma: no cover - only without elements.py
        return True
    return str(symbol).strip() in _KNOWN_ELEMENTS


def parse_cif_number(value: str) -> float:
    cleaned = str(value).strip().strip("'\"")
    if cleaned in {"?", "."}:
        raise ValueError("Missing numeric CIF value.")
    match = _UNCERTAINTY_RE.match(cleaned)
    if match:
        return float(match.group(1))
    return float(cleaned)


def _cif_tokens(line: str) -> Tuple[List[str], int]:
    """Split a CIF line into values; also return where a comment starts.

    In CIF a quote only opens a string at the start of a value and only closes
    it when whitespace (or the end of the line) follows.  An apostrophe inside
    a value is an ordinary character, which is how nucleotide and sugar labels
    such as C1' and O5'' are written; a shell-style lexer reads it as an
    unterminated string and rejects the whole file.
    """
    tokens: List[str] = []
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        if char.isspace():
            index += 1
            continue
        if char == "#":
            return tokens, index
        if char in "'\"":
            end = index + 1
            while end < length:
                if line[end] == char and (end + 1 == length or line[end + 1].isspace()):
                    break
                end += 1
            if end < length:
                tokens.append(line[index + 1 : end])
                index = end + 1
                continue
            # No closing quote: CIF 1.1 treats the rest as a bare value.
        end = index
        while end < length and not line[end].isspace():
            end += 1
        tokens.append(line[index:end])
        index = end
    return tokens, length


def _strip_comment(line: str) -> str:
    return line[: _cif_tokens(line)[1]]


def _split_cif_line(line: str) -> List[str]:
    return _cif_tokens(line)[0]


def _normalize_tag(tag: str) -> str:
    # DDLm and mmCIF names differ from the older ones only by the dot after the
    # category (_cell.length_a, _space_group.name_H-M_alt).
    lowered = tag.lower().replace(".", "_")
    if lowered.startswith("_atom_site_"):
        return "_atom_site." + lowered[len("_atom_site_") :]
    return lowered


def _logical_lines(text: str) -> Iterable[str]:
    in_text_field = False
    value_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if in_text_field:
            if line.startswith(";"):
                yield "\n".join(value_lines).strip()
                in_text_field = False
                value_lines = []
            else:
                value_lines.append(line)
            continue

        stripped = _strip_comment(line).strip()
        if not stripped:
            continue
        if line.startswith(";"):
            in_text_field = True
            value_lines = [line[1:]] if line[1:].strip() else []
            continue
        yield stripped


def _symop_values(tokens: List[str], headers: List[str]) -> List[str]:
    """Values of one line of a symmetry loop, an unquoted ``x, y, z`` as one value.

    Without quotes the blanks after the commas split the operation into pieces.
    Only a loop whose last column is the operation can be put right, which is
    how they are written.
    """
    before = len(headers) - 1
    if not headers or headers[-1] not in _ALL_SYMOP_KEYS or len(tokens) <= before:
        return tokens
    values = tokens[before :: before + 1]
    if len(tokens) % (before + 1) == 0 and all(
        value.count(",") >= 2 or value in ("?", ".") for value in values
    ):
        return tokens
    rest = tokens[before:]
    # Rows numbered (1, "1." or "(1)") although there is no column for it.
    if before == 0 and re.fullmatch(r"\(?\d+[.):]*", rest[0]):
        rest = rest[1:]
    return tokens[:before] + [" ".join(rest)] if rest else tokens


def _is_trailing_text(tokens: List[str]) -> bool:
    """True for what an old editor, a mail or a web page left after the last row.

    An end-of-file character, a ruler, ``EOF`` or a closing HTML tag holds
    neither a digit nor an element symbol, as a truncated atom row does.
    """
    return not any(
        re.search(r"\d", token) or token in ("?", ".") or token in _KNOWN_ELEMENTS
        for token in tokens
    )


def read_cif_tokens(text: str):
    lines = list(_logical_lines(text))
    tags: Dict[str, str] = {}
    loops = []
    data_name = ""
    index = 0

    while index < len(lines):
        line = lines[index]
        lower = line.lower()
        if lower.startswith("data_"):
            data_name = line[5:].strip() or data_name
            index += 1
            continue
        if lower.split()[:1] == ["loop_"]:
            # Tags, and even values, may follow loop_ on the same line.
            pending = _split_cif_line(line)[1:]
            index += 1
            headers = []
            while True:
                while pending and pending[0].startswith("_"):
                    headers.append(_normalize_tag(pending.pop(0)))
                if pending or index >= len(lines) or not lines[index].startswith("_"):
                    break
                pending = _split_cif_line(lines[index])
                index += 1

            values = _symop_values(pending, headers)
            broken = line  # the first line after the last complete row
            while index < len(lines):
                current = lines[index]
                current_lower = current.lower()
                if (
                    current_lower.split()[:1] == ["loop_"]
                    or current.startswith("_")
                    or current_lower.startswith("data_")
                    or current_lower in ("stop_", "end")  # not CIF, but written
                ):
                    break
                if headers and len(values) % len(headers) == 0:
                    broken = current
                values.extend(_symop_values(_split_cif_line(current), headers))
                index += 1

            rows = []
            if headers:
                width = len(headers)
                rest = len(values) % width
                if rest and _is_trailing_text(values[-rest:]):
                    values = values[:-rest]
                    rest = 0
                coordinates = any(key in headers for key in _FRACT_KEYS + _CART_KEYS)
                if rest and (coordinates or any(key in headers for key in _ALL_SYMOP_KEYS)):
                    # Dropping the incomplete row would drop an atom or a
                    # symmetry operation without a word.
                    raise ValueError(
                        f"The {'atom' if coordinates else 'symmetry'} loop of the CIF has "
                        f"{len(values)} values, which do not fill rows of {width} columns. "
                        f"A value is missing or too many, at or after the line {broken!r}."
                    )
                for start in range(0, len(values) - rest, width):
                    rows.append(dict(zip(headers, values[start : start + width])))
            loops.append((headers, rows))
            if len(rows) == 1:
                # A loop_ around single-valued tags (written in error by some
                # programs) still carries their values.
                for key, value in rows[0].items():
                    tags.setdefault(key, value)
            continue
        if line.startswith("_"):
            tokens = _split_cif_line(line)
            if len(tokens) >= 2:
                tags[_normalize_tag(tokens[0])] = tokens[1]
            elif len(tokens) == 1 and index + 1 < len(lines):
                tags[_normalize_tag(tokens[0])] = lines[index + 1]
                index += 1
        index += 1

    return tags, loops, data_name


def _required_float(tags: Dict[str, str], key: str) -> float:
    try:
        return parse_cif_number(tags[key])
    except KeyError as exc:
        raise ValueError(f"CIF is missing required tag {key}.") from exc


def _find_atom_loop(loops):
    """The loop holding atom coordinates.

    Matching any ``_atom_site.`` header is not enough: the anisotropic
    displacement loop (``_atom_site_aniso_*``) shares the prefix, and a CIF
    that lists it first would lose every atom.
    """
    fallback = None
    for headers, rows in loops:
        if any(header in _FRACT_KEYS or header in _CART_KEYS for header in headers):
            return rows
        if fallback is None and any(
            header.startswith("_atom_site.") and not header.startswith("_atom_site.aniso")
            for header in headers
        ):
            fallback = rows
    return fallback or []


def _data_blocks(text: str) -> List[str]:
    """The file split at each ``data_`` line (one entry for a single block)."""
    blocks: List[List[str]] = [[]]
    for line in text.splitlines():
        if line.strip().lower().startswith("data_") and any(
            part.strip() for part in blocks[-1]
        ):
            blocks.append([])
        blocks[-1].append(line)
    return ["\n".join(block) for block in blocks]


def _structure_block(text: str) -> str:
    """The first data block that carries both a cell and atom coordinates.

    Tags from every block used to land in one dictionary, so a file holding
    two structures was read with the second structure's cell and the first
    structure's atoms, silently.
    """
    blocks = _data_blocks(text)
    if len(blocks) == 1:
        return text
    for block in blocks:
        try:
            tags, loops, _ = read_cif_tokens(block)
        except ValueError:
            if re.search(r"(?im)^\s*_cell[._]length_a\b", block):
                raise
            continue  # a block without a cell is not the structure
        if "_cell_length_a" in tags and _find_atom_loop(loops):
            return block
    return text


def _coordinate(value: str) -> float:
    """A site coordinate; ICSD exports write 0 as "." (and 1.0 as "1.")."""
    if str(value).strip().strip("'\"") == ".":
        return 0.0
    return parse_cif_number(value)


def _atoms_from_loop(
    rows, lattice: np.ndarray, formula_elements: frozenset = frozenset()
) -> Tuple[List[CellAtom], int]:
    """The sites of the atom loop, and how many vacancy sites were left out."""
    atoms: List[CellAtom] = []
    unknown: List[str] = []
    vacancies = 0
    for row in rows:
        label = row.get("_atom_site.label") or row.get("_atom_site.id") or "Atom"
        symbol = str(row.get("_atom_site.type_symbol") or "").strip()
        if symbol in ("?", "."):
            symbol = ""
        if str(row.get("_atom_site.calc_flag") or "").lower() == "dum":
            continue  # a ring centroid or the like; its coordinates mean nothing
        if _is_vacancy(symbol, str(label), formula_elements):
            vacancies += 1
            continue
        element = (
            normalize_element(symbol) if symbol else _element_from_label(label, formula_elements)
        )
        if re.match(r"(?i)d|2h", symbol) and element == "H" and not _DEUTERIUM_LABEL.match(label):
            label = f"D_{label}"  # the label is what remembers the isotope

        # A coordinate of "." is 0 in an ICSD export, where trailing zeros
        # are dropped. Dropping those rows silently lost every atom at the
        # origin or on a mirror plane (KMnF3 read as a lone K). A site with no
        # coordinates ("?") stops the read instead: leaving it out would write
        # a different crystal without a word.
        try:
            if all(key in row for key in _FRACT_KEYS):
                fract = np.array(
                    [_coordinate(row[key]) for key in _FRACT_KEYS], dtype=float
                )
                cart = fractional_to_cartesian(fract, lattice)
            elif all(key in row for key in _CART_KEYS):
                cart = np.array(
                    [_coordinate(row[key]) for key in _CART_KEYS], dtype=float
                )
                fract = cartesian_to_fractional(cart, lattice)
            else:
                continue
        except ValueError:
            unknown.append(str(label))
            continue

        occupancy = None
        if "_atom_site.occupancy" in row:
            try:
                occupancy = parse_cif_number(row["_atom_site.occupancy"])
            except ValueError:
                occupancy = None

        atoms.append(CellAtom(str(label), element, fract, cart, occupancy))
    if unknown:
        raise ValueError(
            "CIF site(s) without readable coordinates: " + ", ".join(unknown)
            + ". Leaving them out would change the crystal; fix or remove them in the file."
        )
    return atoms, vacancies


def _first_tag(tags: Dict[str, str], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        if key in tags:
            cleaned = str(tags[key]).strip().strip("'\"")
            if cleaned not in {".", "?", ""}:
                return cleaned
    return None


def parse_cif(text: str, name: str = "CIF", expand: bool = True) -> Cell:
    """Read a CIF into a :class:`Cell`, expanding the asymmetric unit by default.

    A file with several data blocks is read from the first block that holds a
    whole structure.
    """
    block = _structure_block(text)
    tags, loops, data_name = read_cif_tokens(block)
    rows = _find_atom_loop(loops)
    if rows and _FRACT_KEYS[0] not in rows[0] and re.search(
        r"(?im)(?:^|\s)_atom_site\.cartn_x(?:\s|$)", block
    ):
        raise ValueError(
            "This is a macromolecular CIF (mmCIF) with Cartesian coordinates. Only "
            "CIFs with fractional coordinates (_atom_site_fract_x) can be read."
        )

    lengths = (
        _required_float(tags, "_cell_length_a"),
        _required_float(tags, "_cell_length_b"),
        _required_float(tags, "_cell_length_c"),
    )
    angles = (
        _required_float(tags, "_cell_angle_alpha"),
        _required_float(tags, "_cell_angle_beta"),
        _required_float(tags, "_cell_angle_gamma"),
    )
    lattice = cell_vectors(lengths, angles)

    atoms, vacancies = _atoms_from_loop(rows, lattice, _formula_elements(tags))
    if not atoms:
        raise ValueError("CIF does not contain readable atom positions.")

    symbol = _first_tag(tags, _HM_KEYS)
    magnetic_group = _first_tag(tags, _MAGNETIC_GROUP_KEYS)
    space_group = symbol or _first_tag(tags, _HALL_KEYS) or magnetic_group
    if space_group is None:
        number = _first_tag(tags, _IT_NUMBER_KEYS)
        if number not in (None, "0"):  # 0 stands for "not known"
            space_group = "P 1" if _is_p1(number) else f"No. {number}"
    declared = any(
        name is not None and not _is_p1(name) for name in (space_group, magnetic_group)
    )

    applied = 0
    if expand:
        operations = _symmetry_operations_from_loops(loops)
        if not operations:
            operations = _spacegroup_operations(symbol)
        applied = max(1, len(operations))
        incomplete = declared and applied == 1
        atoms = apply_symmetry(atoms, lattice, operations)
    else:
        # apply_symmetry folds into [0, 1) on the way; do the same here so the
        # cell is a proper periodic cell either way.
        atoms = [
            CellAtom(
                label=atom.label,
                element=atom.element,
                fract=wrap_fractional(atom.fract),
                cart=fractional_to_cartesian(wrap_fractional(atom.fract), lattice),
                occupancy=atom.occupancy,
            )
            for atom in atoms
        ]
        try:
            listed = len(_symmetry_operations_from_loops(loops))
        except ValueError:  # an unreadable row does not matter when none is applied
            listed = 2
        incomplete = declared or (space_group is None and listed > 1)

    return Cell(
        name=data_name or name,
        lengths=lengths,
        angles=angles,
        lattice=lattice,
        atoms=tuple(atoms),
        space_group=space_group,
        source="cif",
        symmetry_operations=applied,
        vacancies_dropped=vacancies,
        incomplete=incomplete or _INCOMPLETE_NOTE in block,
    )


def parse_cif_file(path: str, expand: bool = True) -> Cell:
    with open(path, "rb") as handle:
        data = handle.read()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Older files hold an author name or a degree sign in Latin-1. 0x85, an
        # ellipsis on Windows, would otherwise count as a line break.
        text = data.decode("latin-1").replace("\x85", " ")
    return parse_cif(text, name=path, expand=expand)


# --------------------------------------------------------------------------
# construction / transformation
# --------------------------------------------------------------------------


def make_supercell(cell: Cell, repeats: Sequence[int]) -> Cell:
    if len(repeats) != 3 or any(
        not math.isfinite(float(value)) or float(value) < 1 or int(value) != float(value)
        for value in repeats
    ):
        raise ValueError("Supercell repeats must be three positive integers.")
    counts = [int(value) for value in repeats]
    if math.prod(counts) * len(cell.atoms) > 100_000:
        raise ValueError("Supercell exceeds the 100,000 atom limit; reduce the repeats.")
    if counts == [1, 1, 1]:
        return cell

    lattice = np.asarray(cell.lattice, dtype=float) * np.array(counts, dtype=float)[:, None]
    scale = np.array(counts, dtype=float)

    atoms: List[CellAtom] = []
    for ia in range(counts[0]):
        for ib in range(counts[1]):
            for ic in range(counts[2]):
                offset = np.array([ia, ib, ic], dtype=float)
                for atom in cell.atoms:
                    fract = (np.asarray(atom.fract, dtype=float) + offset) / scale
                    atoms.append(
                        replace(
                            atom,
                            fract=fract,
                            cart=fractional_to_cartesian(fract, lattice),
                        )
                    )

    lengths, angles = lattice_parameters(lattice)
    suffix = "x".join(str(count) for count in counts)
    return replace(
        cell,
        name=f"{cell.name}_{suffix}",
        lengths=lengths,
        angles=angles,
        lattice=lattice,
        atoms=tuple(atoms),
        space_group=None if any(count > 1 for count in counts) else cell.space_group,
    )


def cell_from_molecule(
    elements: Sequence[str],
    coords: Sequence[Sequence[float]],
    padding: Union[float, Sequence[float]] = 6.0,
    cubic: bool = False,
    name: str = "molecule",
    labels: Optional[Sequence[str]] = None,
    source_indices: Optional[Sequence[int]] = None,
    ghosts_dropped: int = 0,
) -> Cell:
    """Wrap a non-periodic molecule in an orthorhombic box with vacuum padding.

    ``padding`` is a single value or one per axis — per-axis padding is how a
    slab is set up (vacuum along c only).
    """
    positions = np.asarray(coords, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0:
        raise ValueError("Molecule coordinates must be a non-empty (N, 3) array.")
    if len(elements) != len(positions):
        raise ValueError("Element and coordinate counts differ.")
    if not np.isfinite(positions).all():
        raise ValueError("Molecule coordinates must be finite.")
    if any(values is not None and len(values) != len(positions)
           for values in (labels, source_indices)):
        raise ValueError("Site metadata and coordinate counts differ.")

    pads = np.full(3, float(padding), dtype=float) if np.isscalar(padding) else np.asarray(padding, dtype=float)
    if pads.shape != (3,):
        raise ValueError("padding must be a number or three numbers.")
    if not np.isfinite(pads).all():
        raise ValueError("padding must be finite.")
    pads = np.maximum(pads, 0.0)
    extent = positions.max(axis=0) - positions.min(axis=0)
    lengths = extent + 2.0 * pads
    # A single atom (or a planar/linear molecule) would give a zero-width axis.
    lengths = np.maximum(lengths, 1.0)
    if cubic:
        lengths = np.full(3, float(lengths.max()))

    lattice = np.diag(lengths)
    origin = positions.min(axis=0) - (lengths - extent) / 2.0
    shifted = positions - origin

    atoms = tuple(
        CellAtom(
            label=str(labels[index]) if labels is not None else f"{elements[index]}{index + 1}",
            element=normalize_element(elements[index]),
            fract=shifted[index] / lengths,
            cart=shifted[index].copy(),
            occupancy=1.0,
            source_index=int(source_indices[index]) if source_indices is not None else index,
        )
        for index in range(len(positions))
    )

    return Cell(
        name=name,
        lengths=tuple(float(value) for value in lengths),
        angles=(90.0, 90.0, 90.0),
        lattice=lattice,
        atoms=atoms,
        space_group="P 1",
        source="molecule",
        ghosts_dropped=int(ghosts_dropped),
    )


def cell_with_lattice(cell: Cell, lengths: Sequence[float], angles: Sequence[float]) -> Cell:
    """Re-cast a cell onto a user-supplied lattice, keeping fractional positions."""
    lattice = cell_vectors(lengths, angles)
    atoms = tuple(
        replace(
            atom,
            fract=np.asarray(atom.fract, dtype=float),
            cart=fractional_to_cartesian(atom.fract, lattice),
        )
        for atom in cell.atoms
    )
    return replace(
        cell,
        lengths=tuple(float(value) for value in lengths),
        angles=tuple(float(value) for value in angles),
        lattice=lattice,
        atoms=atoms,
    )


def group_by_species(cell: Cell) -> List[Tuple[str, List[int]]]:
    """Atom indices grouped by element, in first-appearance order (POSCAR needs this)."""
    order: List[str] = []
    groups: Dict[str, List[int]] = {}
    for index, atom in enumerate(cell.atoms):
        if atom.element not in groups:
            groups[atom.element] = []
            order.append(atom.element)
        groups[atom.element].append(index)
    return [(element, groups[element]) for element in order]


def sorted_by_species(cell: Cell) -> Tuple[List[CellAtom], List[Tuple[str, int]]]:
    """Atoms reordered so each element is contiguous, plus (element, count) pairs."""
    atoms: List[CellAtom] = []
    counts: List[Tuple[str, int]] = []
    for element, indices in group_by_species(cell):
        atoms.extend(cell.atoms[index] for index in indices)
        counts.append((element, len(indices)))
    return atoms, counts


def formula(cell: Cell) -> str:
    return " ".join(
        f"{element}{count}" if count > 1 else element
        for element, count in sorted_by_species(cell)[1]
    )


def reciprocal_lengths(lattice) -> Tuple[float, float, float]:
    """|b_i| in Å⁻¹ for the reciprocal lattice, without the 2π factor.

    ``1 / |b_i|`` is the interplanar spacing d_i.  Only for an orthogonal cell
    does that equal the cell length a_i.
    """
    matrix = np.asarray(lattice, dtype=float)
    if abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ValueError("Invalid lattice: the cell has no volume.")
    reciprocal = np.linalg.inv(matrix).T
    return tuple(float(np.linalg.norm(row)) for row in reciprocal)  # type: ignore[return-value]


def kpoint_mesh_from_density(
    cell: Cell, density: float, minimum: int = 1
) -> Tuple[int, int, int]:
    """Mesh with a k-point spacing no coarser than ``density`` (in Å⁻¹).

    n_i = ceil(|b_i| / density) over the reciprocal lattice vectors (2π is not
    applied).  Using the direct cell lengths instead would under-sample every
    non-orthogonal cell — a hexagonal a = b, γ = 120° lattice has
    |b_1| = 1 / (a sin 120°), i.e. 15% larger than 1/a.
    """
    density = max(1e-6, float(density))
    try:
        lengths = reciprocal_lengths(cell.lattice)
    except (ValueError, np.linalg.LinAlgError):  # pragma: no cover - degenerate cell
        lengths = tuple(1.0 / max(1e-6, float(value)) for value in cell.lengths)
    return tuple(  # type: ignore[return-value]
        max(int(minimum), int(math.ceil(value / density - 1e-9))) for value in lengths
    )


def is_ghost_symbol(symbol: str) -> bool:
    """True for a ghost-atom label: Bq, El-Bq, or ORCA's El: form."""
    text = str(symbol or "").strip()
    upper = text.upper()
    return upper == "BQ" or upper.endswith("-BQ") or text.endswith(":")


def _is_ghost_or_dummy(atom) -> bool:
    if atom.HasProp("custom_symbol") and is_ghost_symbol(atom.GetProp("custom_symbol")):
        return True
    try:
        return int(atom.GetAtomicNum()) == 0
    except (AttributeError, TypeError, ValueError):
        return False


def _molecule_sites(mol):
    """(labels, elements, coords, source indices, ghosts dropped) for a molecule.

    Ghost and dummy atoms are left out.  A plane-wave or Gaussian-plane-wave
    code has no ghost atom: kept, a NICS "Bq" probe was read as boron (its
    first letter) and an ORCA "H:" ghost as a real hydrogen, silently turning
    a probe into an atom in the written input.
    """
    if mol is None:
        raise ValueError("No molecule is loaded.")
    conformer = mol.GetConformer()
    labels: List[str] = []
    elements: List[str] = []
    coords: List[List[float]] = []
    indices: List[int] = []
    dropped = 0
    for index in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(index)
        if _is_ghost_or_dummy(atom):
            dropped += 1
            continue
        symbol = (
            atom.GetProp("custom_symbol")
            if atom.HasProp("custom_symbol")
            else atom.GetSymbol()
        )
        position = conformer.GetAtomPosition(index)
        labels.append(f"{symbol}{index + 1}")
        elements.append(normalize_element(symbol))
        coords.append([float(position.x), float(position.y), float(position.z)])
        indices.append(index)
    if not coords:
        if dropped:
            raise ValueError("The molecule holds only ghost or dummy atoms.")
        raise ValueError("The molecule has no atoms.")
    return labels, elements, coords, indices, dropped


def molecule_arrays(mol):
    """Extract (labels, elements, coords) from an RDKit-like molecule.

    Duck-typed on purpose: the XYZ Editor's ``custom_symbol`` property wins over
    the element symbol, and no rdkit import is needed here.  Ghost and dummy
    atoms are left out (see :func:`_molecule_sites`).
    """
    labels, elements, coords, _, _ = _molecule_sites(mol)
    return labels, elements, coords


def molecule_to_cell(
    mol,
    padding: Union[float, Sequence[float]] = 6.0,
    cubic: bool = False,
    name: str = "molecule",
) -> Cell:
    labels, elements, coords, indices, dropped = _molecule_sites(mol)
    return cell_from_molecule(
        elements,
        coords,
        padding=padding,
        cubic=cubic,
        name=name,
        labels=labels,
        source_indices=indices,
        ghosts_dropped=dropped,
    )


def manual_cell(
    mol,
    lengths: Sequence[float],
    angles: Sequence[float],
    name: str = "manual",
) -> Cell:
    """Place the open molecule in a cell whose lattice the user typed in.

    Cartesian positions are kept as they stand and folded into the cell, so
    the molecule itself is never stretched — only its periodic images move.
    """
    labels, elements, coords, indices, dropped = _molecule_sites(mol)
    lattice = cell_vectors(lengths, angles)
    fract = wrap_fractional(
        cartesian_to_fractional(np.asarray(coords, dtype=float), lattice)
    )
    atoms = tuple(
        CellAtom(
            label=labels[index],
            element=normalize_element(elements[index]),
            fract=fract[index],
            cart=fractional_to_cartesian(fract[index], lattice),
            occupancy=1.0,
            source_index=int(indices[index]),
        )
        for index in range(len(fract))
    )
    return Cell(
        name=name,
        lengths=tuple(float(value) for value in lengths),
        angles=tuple(float(value) for value in angles),
        lattice=lattice,
        atoms=atoms,
        space_group="P 1",
        source="manual",
        ghosts_dropped=int(dropped),
    )


#: Molecule string property other MoleditPy tools use to record the cell a
#: molecule belongs to (the MD suite, the result analyzers, the Cell Editor).
CELL_PROPERTY = "moleditpy_cell"

#: Format version of that record.  A record without ``version`` is version 1;
#: a reader refuses any other version rather than guess at its meaning.
CELL_RECORD_VERSION = 1


def cell_record_version_ok(payload) -> bool:
    """True when a ``moleditpy_cell`` record is a version this module reads."""
    version = payload.get("version", CELL_RECORD_VERSION)
    return type(version) is int and version == CELL_RECORD_VERSION


#: What the CIF says about a site, kept on the atoms of a previewed crystal.
OCCUPANCY_PROPERTY = "moleditpy_occupancy"
SITE_LABEL_PROPERTY = "moleditpy_site_label"


def cell_record_notes(cell: Cell) -> dict:
    """The optional record keys for what a reader could not tell from the atoms."""
    notes = {}
    if cell.incomplete:
        notes["incomplete"] = True
        if cell.symmetry_operations == 0:
            notes["expansion_off"] = True
    if cell.vacancies_dropped:
        notes["vacancies"] = int(cell.vacancies_dropped)
    return notes


def _recorded_site(atom, label, element):
    """(label, occupancy) of an atom, as far as a preview noted them on it."""
    occupancy = 1.0
    try:
        if atom.HasProp(OCCUPANCY_PROPERTY):
            value = float(atom.GetProp(OCCUPANCY_PROPERTY))
            occupancy = value if 0.0 < value < 1.0 else 1.0
        if element == "H" and atom.HasProp(SITE_LABEL_PROPERTY):
            label = atom.GetProp(SITE_LABEL_PROPERTY)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        pass
    return label, occupancy


def cell_from_property(mol):
    """The ``moleditpy_cell`` record on a molecule, or None.

    The record is a JSON object: ``lattice`` holds the three cell vectors in
    Angstrom as rows, ``origin`` is the corner the cell starts from and
    ``pbc`` flags the periodic directions.  Returns ``(lattice, origin,
    pbc)``, with the origin defaulting to zero when the record omits it, or
    None when the property is absent or fails validation — an untrustworthy
    record must not silently replace the vacuum box.
    """
    if mol is None:
        return None
    try:
        if not mol.HasProp(CELL_PROPERTY):
            return None
        payload = json.loads(mol.GetProp(CELL_PROPERTY))
    except (AttributeError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or not cell_record_version_ok(payload):
        return None
    try:
        lattice = np.asarray(payload["lattice"], dtype=float)
        origin = np.asarray(payload.get("origin", [0.0, 0.0, 0.0]), dtype=float)
        flags = payload["pbc"]
    except (KeyError, TypeError, ValueError):
        return None
    if lattice.shape != (3, 3) or origin.shape != (3,):
        return None
    if not (np.isfinite(lattice).all() and np.isfinite(origin).all()):
        return None
    if abs(float(np.linalg.det(lattice))) < 1e-8:
        return None
    if (
        not isinstance(flags, (list, tuple))
        or len(flags) != 3
        or not all(isinstance(flag, bool) for flag in flags)
    ):
        return None
    return lattice, origin, tuple(bool(flag) for flag in flags)


def is_deuterium(atom: CellAtom) -> bool:
    """True for a hydrogen whose label says D."""
    return atom.element == "H" and bool(_DEUTERIUM_LABEL.match(str(atom.label)))


def molecule_cell_from_property(mol, name: str = "molecule") -> Optional[Cell]:
    """The cell recorded on the molecule itself, or None when there is none.

    The atoms are placed at (cartesian - origin) folded into the recorded
    lattice, the placement :func:`manual_cell` uses for a typed-in lattice,
    so the molecule itself is never stretched — only its periodic images
    move.  Only a fully periodic record is consumed: the input generators
    treat a cell as periodic in every direction, so honouring a slab record
    (partial ``pbc``) would silently change the physics.
    """
    record = cell_from_property(mol)
    if record is None:
        return None
    lattice, origin, pbc = record
    if not all(pbc):
        return None
    labels, elements, coords, indices, dropped = _molecule_sites(mol)
    fract = wrap_fractional(
        cartesian_to_fractional(np.asarray(coords, dtype=float) - origin, lattice)
    )
    sites = [
        _recorded_site(mol.GetAtomWithIdx(int(source)), label, normalize_element(element))
        for source, label, element in zip(indices, labels, elements)
    ]
    # cell_from_property has validated it.
    payload = json.loads(mol.GetProp(CELL_PROPERTY))
    vacancies = payload.get("vacancies", 0)
    atoms = tuple(
        CellAtom(
            label=sites[index][0],
            element=normalize_element(elements[index]),
            fract=fract[index],
            cart=fractional_to_cartesian(fract[index], lattice),
            occupancy=sites[index][1],
            source_index=int(indices[index]),
        )
        for index in range(len(fract))
    )
    lengths, angles = lattice_parameters(lattice)
    return Cell(
        name=name,
        lengths=lengths,
        angles=angles,
        lattice=lattice,
        atoms=atoms,
        space_group="P 1",
        source="molecule_cell",
        symmetry_operations=0 if payload.get("expansion_off") is True else 1,
        ghosts_dropped=int(dropped),
        vacancies_dropped=vacancies if type(vacancies) is int and vacancies > 0 else 0,
        incomplete=payload.get("incomplete") is True,
    )


def molecule_charge_and_multiplicity(mol) -> Tuple[int, int]:
    """Net formal charge and spin multiplicity of an RDKit-like molecule.

    Multiplicity is 2S+1 from the radical electron count, so a closed shell gives
    1 and a doublet radical 2.  Duck-typed like :func:`molecule_arrays`.
    """
    if mol is None:
        raise ValueError("No molecule is loaded.")
    charge = 0
    radicals = 0
    for index in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(index)
        try:
            charge += int(atom.GetFormalCharge())
        except (AttributeError, TypeError, ValueError):
            pass
        try:
            radicals += int(atom.GetNumRadicalElectrons())
        except (AttributeError, TypeError, ValueError):
            pass
    return charge, radicals + 1


def cell_from_viewer_structure(structure, expand_asymmetric: bool = True) -> Cell:
    """Convert a CIF Viewer ``CifStructure`` into a :class:`Cell`.

    Duck-typed so the CIF Viewer plugin never has to be importable.  A panel
    holding only the asymmetric unit needs the space group to be expanded, which
    is pymatgen's job here — the viewer does not keep the raw symop strings.
    """
    if structure is None:
        raise ValueError("The CIF Viewer panel has no structure loaded.")

    lattice = np.asarray(getattr(structure, "lattice", None), dtype=float)
    if lattice.shape != (3, 3):
        raise ValueError("The CIF Viewer structure has no usable lattice.")

    lengths = tuple(float(v) for v in getattr(structure, "cell_lengths", ()) or ())
    angles = tuple(float(v) for v in getattr(structure, "cell_angles", ()) or ())
    if len(lengths) != 3 or len(angles) != 3:
        lengths, angles = lattice_parameters(lattice)

    atoms: List[CellAtom] = []
    for atom in getattr(structure, "atoms", ()) or ():
        fract = wrap_fractional(np.asarray(atom.fract, dtype=float))
        # ``element`` names only the main occupant of a mixed site; the viewer
        # lists all of them, as (element, occupancy), in ``species``.
        species = tuple(getattr(atom, "species", None) or ()) or (
            (getattr(atom, "element", "X"), getattr(atom, "occupancy", None)),
        )
        for element, occupancy in species:
            atoms.append(
                CellAtom(
                    label=str(getattr(atom, "label", "") or "Atom"),
                    element=normalize_element(element),
                    fract=fract,
                    cart=fractional_to_cartesian(fract, lattice),
                    occupancy=occupancy,
                )
            )
    if not atoms:
        raise ValueError("The CIF Viewer structure contains no atoms.")

    space_group = getattr(structure, "space_group", None)
    asymmetric = bool(getattr(structure, "is_asymmetric_unit_only", False))
    applied = 0 if asymmetric else 1
    if expand_asymmetric and asymmetric:
        operations = _spacegroup_operations(space_group)
        if not operations:
            raise ValueError(
                "The CIF Viewer panel holds only the asymmetric unit and the space "
                "group could not be expanded (pymatgen is required).\n"
                "Load the .cif file directly instead."
            )
        applied = len(operations)
        atoms = apply_symmetry(atoms, lattice, operations)

    return Cell(
        name=str(getattr(structure, "name", "cif_viewer") or "cif_viewer"),
        lengths=lengths,
        angles=angles,
        lattice=lattice,
        atoms=tuple(atoms),
        space_group=space_group,
        source="cif_viewer",
        symmetry_operations=applied,
        incomplete=applied == 0 and not _is_p1(space_group),
    )


def write_cif(cell: Cell, name: Optional[str] = None) -> str:
    """Serialise a cell as P1 CIF text (no external writer needed)."""
    name = (name or cell.name or "cell").strip().replace(" ", "_") or "cell"
    a, b, c = cell.lengths
    alpha, beta, gamma = cell.angles
    lines = [
        f"data_{name}",
        "_symmetry_space_group_name_H-M   'P 1'",
        "_symmetry_Int_Tables_number      1",
        f"_cell_length_a    {a:.8f}",
        f"_cell_length_b    {b:.8f}",
        f"_cell_length_c    {c:.8f}",
        f"_cell_angle_alpha {alpha:.6f}",
        f"_cell_angle_beta  {beta:.6f}",
        f"_cell_angle_gamma {gamma:.6f}",
        f"_cell_volume      {cell.volume:.6f}",
        "loop_",
        "_symmetry_equiv_pos_as_xyz",
        "  'x, y, z'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
    ]
    if cell.incomplete:
        lines.insert(1, _INCOMPLETE_NOTE)
    counters: Dict[str, int] = {}
    for atom in cell.atoms:
        counters[atom.element] = counters.get(atom.element, 0) + 1
        label = f"{atom.element}{counters[atom.element]}"
        fract = wrap_fractional(atom.fract)
        occupancy = 1.0 if atom.occupancy is None else float(atom.occupancy)
        lines.append(
            f"  {label:<6} {atom.element:<3} "
            f"{fract[0]:.8f} {fract[1]:.8f} {fract[2]:.8f} {occupancy:.4f}"
        )
    return "\n".join(lines) + "\n"




def vacuum_gap(cell: Cell) -> float:
    """Empty space along c, in Angstrom, between an atom and its periodic image.

    Measured along the surface normal, so it is meaningful for a tilted c axis.
    """
    lattice = np.asarray(cell.lattice, dtype=float)
    normal = np.cross(lattice[0], lattice[1])
    norm = np.linalg.norm(normal)
    if norm < 1e-12 or not cell.atoms:
        return 0.0
    normal = normal / norm

    spacing = abs(float(np.dot(lattice[2], normal)))
    if spacing < 1e-12:
        return 0.0
    # Heights are periodic in the spacing, so the vacuum is the widest empty
    # stretch around that circle.  Taking max - min instead read a slab that
    # straddles c = 0 (atoms at 0.95 and 0.05) as filling the whole cell.
    heights = np.sort(
        np.mod(
            [float(np.dot(np.asarray(atom.cart, dtype=float), normal)) for atom in cell.atoms],
            spacing,
        )
    )
    gaps = np.diff(heights)
    wrap = spacing - float(heights[-1] - heights[0])
    return max(0.0, float(max(gaps.max() if len(gaps) else 0.0, wrap)))


#: Largest distance (Angstrom) between an atom and its image that still counts
#: as a translation of the crystal.  Room for coordinates rounded to four
#: decimals, but less than a real distortion: 0.1 took the tilt of the oxygen
#: octahedra out of SrTiO3 (atoms 0.09 A off) and any displacement of 0.05 A.
_TRANSLATION_TOL = 0.02


def translation_symmetries(
    cell: Cell, tolerance: float = _TRANSLATION_TOL, limit: int = 400
) -> List[np.ndarray]:
    """Fractional translations that map the structure onto itself.

    For a centred lattice these come out as the centring vectors (½,½,½ for I,
    the three face vectors for F).  Detecting them from the atoms rather than
    from the space-group symbol means a non-standard setting, a CIF with no
    symbol at all, and a structure handed over by the CIF Viewer all work the
    same way.
    """
    return [_snap_fraction(shift) for shift, _ in _translations(cell, tolerance, limit)]


def _translations(
    cell: Cell, tolerance: float, limit: int = 400
) -> List[Tuple[np.ndarray, float]]:
    """(translation, largest distance of an atom from its image) pairs."""
    atoms = cell.atoms
    count = len(atoms)
    if count < 2 or count > int(limit):
        return []

    lattice = np.asarray(cell.lattice, dtype=float)
    fract = np.array([atom.fract for atom in atoms], dtype=float)
    species: Dict[tuple, List[int]] = {}
    for index, atom in enumerate(atoms):
        species.setdefault((atom.element, atom.occupancy), []).append(index)
    # The rarest species settles most candidates with the fewest distances.
    groups = [fract[members] for members in sorted(species.values(), key=len)]

    def largest_error(shift: np.ndarray) -> Optional[float]:
        """None unless the shift carries every atom onto one of its own kind."""
        worst = 0.0
        for sites in groups:
            rows, columns = _neighbour_pairs(sites + shift, sites, lattice, tolerance)
            squared = np.full((len(sites), len(sites)), np.inf)
            squared[rows, columns] = _image_squared(
                sites[rows] + shift - sites[columns], lattice, tolerance
            )
            near = squared < tolerance * tolerance
            if not near.any(axis=1).all():
                return None
            # Every site must have a distinct image: presence alone loses
            # repeated sites and can turn an unequal population into a false
            # translation.
            images = _distinct_images(near)
            if images is None:
                return None
            worst = max(worst, float(squared[np.arange(len(sites)), images].max()))
        return math.sqrt(worst)

    # A translation must carry atom 0 onto some atom of the same element, so
    # only those differences can possibly work.
    found: List[Tuple[np.ndarray, float]] = []
    for index in species[(atoms[0].element, atoms[0].occupancy)][1:]:
        shift = wrap_fractional(fract[index] - fract[0])
        if _image_squared(shift, lattice, tolerance) < tolerance * tolerance:
            continue  # so short that every atom would be its own image
        if any(np.abs(shift - previous).max() <= 1e-4 for previous, _ in found):
            continue
        error = largest_error(shift)
        if error is not None:
            found.append((shift, error))
    return found


def _distinct_images(near: np.ndarray) -> Optional[np.ndarray]:
    """One column per row of a match table, no column twice; None if impossible."""
    images = near.argmax(axis=1)
    if len(np.unique(images)) == len(images):
        return images

    owners: Dict[int, int] = {}

    def assign(row, visited):
        for column in np.nonzero(near[row])[0]:
            if column in visited:
                continue
            visited.add(column)
            if column not in owners or assign(owners[column], visited):
                owners[column] = row
                return True
        return False

    if not all(assign(row, set()) for row in range(len(near))):
        return None
    for column, row in owners.items():
        images[row] = column
    return images


def _snap_fraction(shift: np.ndarray, tolerance: float = 1e-3) -> np.ndarray:
    """A lattice translation with each component put on the nearest n/12 or n/24.

    Centring vectors are such fractions; a CIF that rounds coordinates (2/3
    written as 0.666667) gives a cell volume that misses an exact divisor of
    the original by a few parts per million, and the reduction was refused.
    """
    snapped = np.array(shift, dtype=float)
    for index, value in enumerate(snapped):
        for denominator in (12, 24):
            nearest = round(value * denominator) / denominator
            if abs(nearest - value) < tolerance:
                snapped[index] = nearest % 1.0
                break
    return snapped


def _translation_group(
    translations: List[Tuple[np.ndarray, float]], lattice: np.ndarray, tolerance: float
) -> Optional[np.ndarray]:
    """The translations as whole multiples of 1/m, or None if they form no group.

    The m - 1 translations of a crystal and the zero vector make a group of m
    members, and m times any of them is a lattice vector.  So the exact
    fractions are known however the coordinates were rounded, and whether the
    set is complete can be tested in whole numbers.
    """
    order = len(translations) + 1
    shifts = np.array([shift for shift, _ in translations], dtype=float)
    whole = np.rint(shifts * order)
    if np.linalg.norm((shifts - whole / order) @ lattice, axis=1).max() > tolerance:
        return None
    whole = whole.astype(np.int64) % order
    weights = np.array([order * order, order, 1])
    members = np.unique(np.append(whole @ weights, 0))
    if len(members) != order:
        return None
    sums = (whole[:, None, :] + whole[None, :, :]) % order
    if not np.isin(sums @ weights, members).all():
        return None
    return whole


def primitive_transformation(
    cell: Cell, tolerance: float = _TRANSLATION_TOL
) -> Optional[np.ndarray]:
    """Fractional basis (rows) of the primitive lattice, or None if already primitive.

    Built by picking the first triple, from the translations plus the unit
    vectors, whose volume is that of the primitive cell.
    """
    lattice = np.asarray(cell.lattice, dtype=float)
    translations = _translations(cell, tolerance)
    whole = None
    while translations:
        whole = _translation_group(translations, lattice, tolerance)
        if whole is not None:
            break
        # A near-translation (an atom 0.015 A off a centring position) passes
        # the tolerance beside the true ones, and the set no longer forms a
        # group. The true centring fits better, so drop the worst and look again.
        limit = max(error for _, error in translations) - 1e-4
        translations = [item for item in translations if item[1] < limit]
    if whole is None:
        return None

    order = len(whole) + 1
    candidates = np.vstack([whole, order * np.eye(3, dtype=np.int64)])
    for first in range(len(candidates) - 2):
        # Whole numbers: the determinant is order**3 times the volume, and the
        # primitive cell has the volume 1/order.
        normals = np.cross(candidates[first], candidates[first + 1 :])
        volumes = np.abs(normals @ candidates[first + 1 :].T)
        hits = np.argwhere(np.triu(volumes == order * order, k=1))
        if len(hits):
            second, third = hits[0] + first + 1
            best = candidates[[first, second, third]] / float(order)
            if np.linalg.det(best) < 0:
                best = best[[1, 0, 2]]
            return best
    return None  # pragma: no cover - a group always holds a basis


def lll_reduce(lattice) -> Tuple[np.ndarray, np.ndarray]:
    """LLL-reduce a 3x3 lattice; returns (reduced lattice, integer transformation).

    A primitive basis picked for having the right volume can be badly skewed,
    which wastes FFT grid and distorts the k-point spacing.  Reduction picks a
    short, near-orthogonal basis spanning the same lattice.
    """
    basis = np.asarray(lattice, dtype=float).copy()
    transformation = np.eye(3)

    def gram_schmidt(rows):
        orthogonal = np.zeros_like(rows)
        mu = np.zeros((3, 3))
        for index in range(3):
            orthogonal[index] = rows[index]
            for other in range(index):
                norm = float(orthogonal[other] @ orthogonal[other])
                mu[index, other] = (rows[index] @ orthogonal[other]) / norm if norm > 1e-30 else 0.0
                orthogonal[index] = orthogonal[index] - mu[index, other] * orthogonal[other]
        return orthogonal, mu

    index = 1
    guard = 0
    while index < 3 and guard < 1000:
        guard += 1
        orthogonal, mu = gram_schmidt(basis)
        for other in range(index - 1, -1, -1):
            factor = round(mu[index, other])
            if factor:
                basis[index] -= factor * basis[other]
                transformation[index] -= factor * transformation[other]
                orthogonal, mu = gram_schmidt(basis)
        left = float(orthogonal[index] @ orthogonal[index])
        right = (0.75 - mu[index, index - 1] ** 2) * float(
            orthogonal[index - 1] @ orthogonal[index - 1]
        )
        if left >= right:
            index += 1
        else:
            basis[[index - 1, index]] = basis[[index, index - 1]]
            transformation[[index - 1, index]] = transformation[[index, index - 1]]
            index = max(index - 1, 1)

    if np.linalg.det(basis) < 0:
        basis = basis[[1, 0, 2]]
        transformation = transformation[[1, 0, 2]]

    # Flipping a vector's sign spans the same lattice but changes the reported
    # angles; prefer the all-acute setting so fcc comes out as the familiar
    # 60/60/60 cell rather than an equivalent 60/120/120 one.
    best = (basis, transformation, -1)
    for signs in itertools.product((1, -1), repeat=3):
        signed = basis * np.array(signs, dtype=float)[:, None]
        if np.linalg.det(signed) <= 0:
            continue
        acute = sum(
            1
            for i, j in ((0, 1), (0, 2), (1, 2))
            if float(signed[i] @ signed[j]) > 1e-9
        )
        if acute > best[2]:
            best = (signed, transformation * np.array(signs)[:, None], acute)
    basis, transformation = best[0], best[1]
    return basis, np.rint(transformation).astype(int)


def _reduce_in_plane(lattice: np.ndarray) -> np.ndarray:
    """Shortest a and b in the a-b plane; c is kept as it stands."""
    normal = np.cross(lattice[0], lattice[1])
    height = float(np.abs(lattice).max()) * 10.0
    rows, _ = lll_reduce(
        np.vstack([lattice[:2], height * normal / np.linalg.norm(normal)])
    )
    reduced = np.vstack([rows[:2], lattice[2]])
    return reduced if np.linalg.det(reduced) > 0 else reduced[[1, 0, 2]]


def _reduce_slab(lattice: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Reduced basis of a slab with the vacuum still along c.

    Reducing all three vectors orders them by length, which put the vacuum
    along a when the surface cell was longer than c; k_c = 1 and a dipole
    correction along c then acted on the wrong axis.
    """
    in_plane = np.abs(lattice @ normal) < 1e-6 * np.linalg.norm(lattice, axis=1)
    if list(in_plane) == [True, True, False]:
        return _reduce_in_plane(lattice)
    lattice, _ = lll_reduce(lattice)
    in_plane = np.abs(lattice @ normal) < 1e-6 * np.linalg.norm(lattice, axis=1)
    if in_plane.sum() == 2:
        last = int(np.argmin(in_plane))
        lattice = lattice[[(last + 1) % 3, (last + 2) % 3, last]]
    return lattice


def primitive_cell(
    cell: Cell, tolerance: float = _TRANSLATION_TOL, reduce_basis: bool = True
) -> Cell:
    """Reduce a centred (or repeated) cell to its primitive one.

    Returns the cell unchanged when it is already primitive.  Only translational
    symmetry is used, so this reduces centred lattices and exact supercells; it
    is not a full spglib-style symmetry analysis.
    """
    matrix = primitive_transformation(cell, tolerance=tolerance)
    if matrix is None:
        return cell

    original_lattice = np.asarray(cell.lattice, dtype=float)
    lattice = matrix @ original_lattice
    if reduce_basis:
        if looks_like_slab(cell):
            normal = np.cross(original_lattice[0], original_lattice[1])
            lattice = _reduce_slab(lattice, normal / np.linalg.norm(normal))
        else:
            lattice, _ = lll_reduce(lattice)

    inverse = np.linalg.inv(lattice)
    fract = np.array(
        [wrap_fractional(np.asarray(atom.cart, dtype=float) @ inverse) for atom in cell.atoms]
    )
    species: Dict[tuple, List[int]] = {}
    for index, atom in enumerate(cell.atoms):
        species.setdefault((atom.element, atom.occupancy), []).append(index)
    # Twice the tolerance: an atom and its image may be off by that much from
    # the exact fraction the translation was set to.
    indices = sorted(
        members[index]
        for members in species.values()
        for index in _first_of_each(fract[members], lattice, 2.0 * tolerance)
    )
    kept = [
        replace(
            cell.atoms[index],
            fract=fract[index],
            cart=fractional_to_cartesian(fract[index], lattice),
        )
        for index in indices
    ]

    expected = len(cell.atoms) * abs(float(np.linalg.det(matrix)))
    if abs(len(kept) - expected) > 1e-6:
        # The reduction did not divide the structure evenly, so it was not a
        # true translational symmetry — keep the cell we were given.
        return cell
    factor = abs(float(np.linalg.det(matrix)))
    original = Counter((atom.element, atom.occupancy) for atom in cell.atoms)
    reduced = Counter((atom.element, atom.occupancy) for atom in kept)
    if any(abs(reduced[key] - number * factor) > 1e-6 for key, number in original.items()):
        return cell

    lengths, angles = lattice_parameters(lattice)
    return replace(
        cell, lengths=lengths, angles=angles, lattice=lattice, atoms=tuple(kept)
    )


@lru_cache(maxsize=128)
def _image_basis(entries):
    lattice = np.asarray(entries, dtype=float).reshape(3, 3)
    if not np.isfinite(lattice).all() or np.linalg.matrix_rank(lattice) != 3:
        raise ValueError("Minimum-image distances require a finite, nonsingular lattice.")
    # Reducing the basis keeps the exact integer search small for skew cells.
    reduced, _ = lll_reduce(lattice)
    _, triangular = np.linalg.qr(reduced.T)
    return reduced, np.linalg.inv(reduced), triangular


def _minimum_image_squared(delta, lattice, basis):
    reduced, inverse, triangular = basis
    fraction = (delta @ lattice) @ inverse
    fraction -= np.round(fraction)
    target = triangular @ fraction
    offset = fraction @ reduced
    best = float(offset @ offset)
    integers = np.zeros(3)

    def search(level, partial):
        nonlocal best
        if level < 0:
            best = min(best, partial)
            return
        remaining = best - partial
        if remaining <= 0:
            return
        residual = target[level] - triangular[level, level + 1:] @ integers[level + 1:]
        center = residual / triangular[level, level]
        radius = math.sqrt(remaining) / abs(triangular[level, level])
        for integer in range(math.ceil(center - radius), math.floor(center + radius) + 1):
            integers[level] = integer
            error = residual - triangular[level, level] * integer
            search(level - 1, partial + error * error)

    search(2, 0.0)
    return best


def _image_squared(delta: np.ndarray, lattice, cutoff: float) -> np.ndarray:
    """Squared minimum-image length of many fractional differences at once.

    Exact below ``cutoff``; above it a value may belong to an image that is not
    the nearest one, but is never below the cutoff by mistake.
    """
    lattice = np.asarray(lattice, dtype=float)
    basis = _image_basis(tuple(lattice.flat))
    reduced, inverse, _ = basis
    if 2.0 * cutoff * np.linalg.norm(inverse, axis=0).max() < 1.0:
        # A vector shorter than half the spacing of the lattice planes has all
        # its fractions below 1/2, so rounding finds it.
        fraction = (delta @ lattice) @ inverse
        offset = (fraction - np.round(fraction)) @ reduced
        return np.einsum("...i,...i->...", offset, offset)
    flat = delta.reshape(-1, 3)
    squared = np.array([_minimum_image_squared(row, lattice, basis) for row in flat])
    return squared.reshape(delta.shape[:-1])


def _first_of_each(fract: np.ndarray, lattice, cutoff: float) -> List[int]:
    """Indices of the sites left when each one near an earlier kept one is dropped."""
    near = _image_squared(fract[:, None, :] - fract[None, :, :], lattice, cutoff) < cutoff**2
    kept: List[int] = []
    covered = np.zeros(len(fract), dtype=bool)
    for index in range(len(fract)):
        if not covered[index]:
            kept.append(index)
            covered |= near[index]
    return kept


def minimum_image_distance(fract_a, fract_b, lattice) -> float:
    """Shortest distance across all periodic images, including unreduced cells."""
    delta = np.asarray(fract_a, dtype=float) - np.asarray(fract_b, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("Fractional sites must contain three finite coordinates.")
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3):
        raise ValueError("The lattice must be a 3 by 3 matrix.")
    basis = _image_basis(tuple(lattice.flat))
    return math.sqrt(_minimum_image_squared(delta, lattice, basis))


def _neighbour_pairs(first: np.ndarray, second: np.ndarray, lattice: np.ndarray, cutoff: float):
    """Pairs (i of ``first``, j of ``second``) that can lie within ``cutoff``.

    Found from a grid over the cell: each bin is at least ``cutoff`` wide, so
    both sites of such a pair are in the same or in touching bins.
    """
    _, inverse, _ = _image_basis(tuple(lattice.flat))
    widths = np.linalg.norm(inverse, axis=0) * cutoff
    bins = np.clip((1.0 / widths).astype(np.int64), 1, 1000)
    weights = np.array([bins[1] * bins[2], bins[2], 1])

    def bin_of(fract):
        folded = (fract @ lattice) @ inverse % 1.0
        return np.minimum((folded * bins).astype(np.int64), bins - 1)

    code = bin_of(second) @ weights
    order = np.argsort(code, kind="stable")
    ordered = code[order]
    position = bin_of(first)

    rows, columns = [], []
    steps = [(0,) if n == 1 else (0, 1) if n == 2 else (-1, 0, 1) for n in bins]
    for step in itertools.product(*steps):
        target = ((position + step) % bins) @ weights
        start = np.searchsorted(ordered, target, side="left")
        length = np.searchsorted(ordered, target, side="right") - start
        if not length.any():
            continue
        rows.append(np.repeat(np.arange(len(first)), length))
        offsets = np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length)
        columns.append(order[np.repeat(start, length) + offsets])
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(rows), np.concatenate(columns)


def close_contacts(
    cell: Cell, tolerance: float = 0.6, limit: Optional[int] = None
) -> List[Tuple[int, int, float]]:
    """(i, j, distance) for atom pairs closer than ``tolerance`` Angstrom.

    Overlapping sites mean a doubly-expanded CIF or a disordered site written as
    several partial atoms.  A cell of more than ``limit`` atoms is skipped when
    a limit is given.
    """
    atoms = cell.atoms
    count = len(atoms)
    if count < 2 or (limit is not None and count > int(limit)):
        return []

    lattice = np.asarray(cell.lattice, dtype=float)
    fract = np.array([atom.fract for atom in atoms], dtype=float)
    rows, columns = _neighbour_pairs(fract, fract, lattice, float(tolerance))
    once = rows < columns
    rows, columns = rows[once], columns[once]
    squared = _image_squared(fract[rows] - fract[columns], lattice, float(tolerance))

    contacts = [
        (int(rows[index]), int(columns[index]), float(math.sqrt(squared[index])))
        for index in np.nonzero(squared < float(tolerance) ** 2)[0]
    ]
    contacts.sort(key=lambda item: (item[2], item[0], item[1]))
    return contacts


def partial_occupancy_sites(
    cell: Cell, tolerance: float = 0.02
) -> List[Tuple[str, str, float]]:
    """(label, element, occupancy) for sites that are not fully occupied."""
    sites = []
    for atom in cell.atoms:
        if atom.occupancy is None:
            continue
        occupancy = float(atom.occupancy)
        if abs(occupancy - 1.0) > float(tolerance):
            sites.append((atom.label, atom.element, occupancy))
    return sites


def structure_warnings(cell: Cell) -> List[str]:
    """Problems in the structure itself, shared by every input generator.

    These are faults no amount of correct DFT settings can rescue: a cell the
    code will reject outright, or one that silently is not the structure the
    user thinks they loaded.
    """
    messages: List[str] = []

    lattice = np.asarray(cell.lattice, dtype=float)
    determinant = float(np.linalg.det(lattice))
    if abs(determinant) < 1e-8:
        messages.append(
            "The three lattice vectors are coplanar, so the cell has no volume."
        )
    elif determinant < 0.0:
        messages.append(
            "The lattice vectors are left-handed (the cell volume comes out negative). "
            "Swap two of the axes — plane-wave codes reject this."
        )

    if cell.incomplete:
        # A supercell or a slab of it no longer carries the name.
        known = bool(cell.space_group) and not _is_p1(cell.space_group)
        group = f"space group {cell.space_group}" if known else "a space group"
        if cell.symmetry_operations == 0:
            messages.append(
                f"Symmetry expansion is switched off and the CIF is of {group}, so only "
                "the asymmetric unit will be written — that is not the full cell."
            )
        else:
            messages.append(
                f"The CIF declares {group} but lists no symmetry operations, so only the "
                "asymmetric unit could be read. Use a CIF that carries "
                "_symmetry_equiv_pos_as_xyz, or install pymatgen so that a "
                "Hermann-Mauguin space group name can be expanded."
            )

    partial = partial_occupancy_sites(cell)
    if partial:
        shown = ", ".join(f"{label} ({occupancy:g})" for label, _, occupancy in partial[:4])
        more = f", and {len(partial) - 4} more" if len(partial) > 4 else ""
        messages.append(
            f"{len(partial)} site(s) are partially occupied: {shown}{more}. Plane-wave "
            "codes place whole atoms, so this cell is written as if every site were "
            "full — build an ordered approximant instead."
        )

    contacts = close_contacts(cell)
    if contacts:
        first, second, distance = contacts[0]
        messages.append(
            f"{len(contacts)} pair(s) of atoms lie closer than 0.6 A, the closest being "
            f"{cell.atoms[first].label} and {cell.atoms[second].label} at {distance:.3f} A. "
            "That is usually a disordered CIF or a cell that was expanded twice."
        )

    deuterium = sum(1 for atom in cell.atoms if is_deuterium(atom))
    if deuterium:
        messages.append(
            f"{deuterium} deuterium atom(s) are written as H, with the mass of ordinary "
            "hydrogen. Energies, forces and structures do not depend on it; for molecular "
            "dynamics or phonons set the mass (2.014) in the input yourself."
        )

    if cell.vacancies_dropped:
        messages.append(
            f"{cell.vacancies_dropped} site(s) of the CIF are vacancies (Va, Vac), which "
            "hold no atom, and were left out."
        )

    if cell.ghosts_dropped:
        messages.append(
            f"{cell.ghosts_dropped} ghost or dummy atom(s) (Bq, H:, *) in the molecule were "
            "left out: this code has no ghost atoms, and writing them would add real atoms."
        )

    unknown = sorted({atom.element for atom in cell.atoms if not is_element(atom.element)})
    if unknown:
        messages.append(
            "Not chemical elements: " + ", ".join(unknown) +
            " — check the CIF's _atom_site_type_symbol column."
        )

    return messages


def looks_like_slab(cell: Cell, minimum_vacuum: float = 5.0) -> bool:
    """True for a cell with a real vacuum layer along c.

    A slab arriving as a plain CIF carries no marker, so it is recognised by its
    geometry rather than by ``cell.source``.
    """
    if cell.source == "slab":
        return True
    if cell.source == "molecule":
        return False
    return vacuum_gap(cell) >= float(minimum_vacuum)
