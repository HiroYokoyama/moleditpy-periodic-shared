"""Show a :class:`cell_model.Cell` in MoleditPy's own 3D viewer, with a cell box.

Follows the CIF Viewer plugin's approach (``cif_viewer/viewer.py``): the atoms
go in by assigning ``context.current_molecule`` so the host keeps ownership and
style switches still redraw, and the box is drawn straight onto the host's
PyVista plotter as named line actors that can be removed again.

RDKit and PyVista are imported only inside the functions.  Both are supplied by
the host, so importing this module needs nothing beyond numpy and the plugin
keeps ``PLUGIN_DEPENDENCIES = ["numpy"]``.

SHARED FILE.  A byte-identical copy lives in every plugin repository that
vendors this module — nine repositories vendor the shared modules, in
different subsets. All modules share the repository version. Update them in
the canonical repository, then materialize them from each plugin's pinned
submodule.
"""

from __future__ import annotations

SHARED_MODULE_NAME = "periodic-cell-preview"
SHARED_MODULE_VERSION = "1.6.3"

import base64
import json
import logging
from typing import List, Optional, Sequence

import numpy as np

from .cell_model import (
    CELL_PROPERTY,
    CELL_RECORD_VERSION,
    OCCUPANCY_PROPERTY,
    SITE_LABEL_PROPERTY,
    cell_from_property,
    cell_record_notes,
    is_deuterium,
)
from .elements import bond_cutoff

#: Actor names are namespaced so clearing never touches another plugin's overlay.
ACTOR_PREFIX = "periodic_cell_preview"

#: RDKit property set on every molecule built here. ``show_cell`` hands the
#: molecule to the host as its current molecule, so a consumer building a
#: cell from "the current molecule" must be able to tell a preview copy --
#: possibly a supercell expansion -- from the user's real molecule.
#: Its value names the panel that drew the preview, or "1" when nobody did.
PREVIEW_MOLECULE_PROP = "_moleditpy_periodic_preview"

#: The host's own mark of a molecule whose bonds come from the distances alone.
UNKNOWN_BONDS_PROP = "_xyz_skip_checks"

#: The molecule a supercell or a reduced cell was made from, as base64 of
#: RDKit's binary form.  A string property, because the host pickles private
#: properties into undo states and project files.
PREVIEW_SOURCE_PROP = "_moleditpy_periodic_source"

#: The atoms such a preview was drawn with, to tell whether they were changed
#: before another dialog reads it: element symbols, "|", base64 of float32 x, y, z.
PREVIEW_DRAWN_PROP = "_moleditpy_periodic_drawn"

_PRIVATE_PROPS = (PREVIEW_MOLECULE_PROP, PREVIEW_SOURCE_PROP, PREVIEW_DRAWN_PROP)


def _share_bond_knowledge(context, main_window, molecule) -> bool:
    """Tell the host whether the bond orders of ``molecule`` are unknown.

    The host then offers no 3D optimization, as for an XYZ file read without them.
    A molecule without the mark only takes back what a marked one before it set.
    Returns whether the host's flag changed.
    """
    window = main_window
    if window is None and hasattr(context, "get_main_window"):
        window = context.get_main_window()
    if window is None:
        return False
    known = getattr(window, "is_xyz_derived", False)
    unknown = molecule.HasProp(UNKNOWN_BONDS_PROP)
    if not unknown:
        before = getattr(context, "current_molecule", None)
        if before is None or not before.HasProp(UNKNOWN_BONDS_PROP):
            return False
    window.is_xyz_derived = bool(unknown)
    return known != window.is_xyz_derived


def _mark_preview_molecule(molecule, mark: str = "1"):
    try:
        molecule.SetProp(PREVIEW_MOLECULE_PROP, str(mark))
    except Exception as exc:  # pragma: no cover - host molecule guard
        logging.debug("Could not mark the preview molecule: %s", exc)
    return molecule


def clean_molecule_copy(molecule):
    """A copy of ``molecule`` without the preview's private marks."""
    from rdkit import Chem

    copy = Chem.Mol(molecule)
    for name in _PRIVATE_PROPS:
        if copy.HasProp(name):
            copy.ClearProp(name)
    return copy


def holds_whole_molecule(cell, molecule) -> bool:
    """True when every atom of ``molecule`` is in the cell exactly once.

    Ghost atoms, which a cell leaves out, do not count.  False for a supercell
    and for a cell reduced to fewer atoms.
    """
    try:
        indices = [atom.source_index for atom in cell.atoms]
        return (None not in indices and len(set(indices)) == len(indices)
                and len(indices) + int(cell.ghosts_dropped) == molecule.GetNumAtoms())
    except (AttributeError, TypeError, ValueError):
        return False


def store_source_molecule(preview, source) -> bool:
    """Keep the molecule a supercell or a reduced cell was made from on its preview.

    A preview can carry two answers to "which structure is this?": the recorded
    ``moleditpy_cell``, which describes the atoms as drawn, and the molecule
    stored here.  The stored molecule wins (see
    ``StructurePanel._source_molecule``).  The repeats and the reduction are
    settings of the generator that applies them, so a generator reading the
    drawn atoms would apply its own a second time.  The record is what every
    other reader uses, and what a generator uses when nothing is stored: a
    preview of a whole molecule, of a CIF, or of a slab.  A supercell of a CIF
    therefore reaches the next generator as drawn.

    False when RDKit cannot do it; the preview then works as it did without.
    """
    try:
        from rdkit import Chem

        options = Chem.PropertyPickleOptions
        flags = int(options.AllProps) | int(getattr(options, "CoordsAsDouble", 0))
        data = clean_molecule_copy(source).ToBinary(flags)
        preview.SetProp(PREVIEW_SOURCE_PROP, base64.b64encode(data).decode("ascii"))
        positions = conformer_positions(preview).astype("<f4").tobytes()
        preview.SetProp(PREVIEW_DRAWN_PROP, _symbols_text(preview) + "|"
                        + base64.b64encode(positions).decode("ascii"))
    except Exception as exc:
        logging.debug("Could not store the source molecule on the preview: %s", exc)
        return False
    return True


def stored_source_molecule(preview):
    """The molecule :func:`store_source_molecule` kept on a preview, or None."""
    try:
        if not preview.HasProp(PREVIEW_SOURCE_PROP):
            return None
        from rdkit import Chem

        source = Chem.Mol(base64.b64decode(preview.GetProp(PREVIEW_SOURCE_PROP)))
        return source if source.GetNumAtoms() and source.GetNumConformers() else None
    except Exception as exc:
        logging.debug("Could not read the source molecule of the preview: %s", exc)
        return None


def _symbols_text(molecule) -> str:
    return " ".join(molecule.GetAtomWithIdx(index).GetSymbol()
                    for index in range(molecule.GetNumAtoms()))


def drawn_atoms_changed(preview, tolerance: float = 1e-3) -> bool:
    """True when a preview with a stored source is no longer as it was drawn.

    The stored molecule then is not what the user sees and worked on.
    """
    try:
        if not preview.HasProp(PREVIEW_DRAWN_PROP):
            return False
        symbols, _, data = preview.GetProp(PREVIEW_DRAWN_PROP).partition("|")
        if symbols != _symbols_text(preview):
            return True
        drawn = np.frombuffer(base64.b64decode(data), dtype="<f4").reshape(-1, 3)
        moved = np.abs(conformer_positions(preview) - drawn)
        return bool(moved.size and not moved.max() <= tolerance)
    except Exception as exc:
        logging.debug("Could not compare the preview with its drawing: %s", exc)
        return False


def _record_cell(molecule, cell, shift=None) -> None:
    """Note a periodic cell on its preview, so the next reader finds the real one.

    A molecule boxed in vacuum or placed in a typed-in cell gets no record: the
    box is a setting of the generator, and the next one must offer its own.  A
    record the molecule already carried stays, moved with the atoms by
    ``shift``, unless the atoms are no longer that molecule (``shift`` is None).
    """
    try:
        if cell.source not in ("molecule", "manual"):
            molecule.SetProp(CELL_PROPERTY, json.dumps({
                "version": CELL_RECORD_VERSION,
                "lattice": [[float(value) for value in row] for row in cell.lattice],
                "origin": [0.0, 0.0, 0.0],
                "pbc": [True, True, True],
                **cell_record_notes(cell),
            }))
        elif shift is None:
            if molecule.HasProp(CELL_PROPERTY):
                molecule.ClearProp(CELL_PROPERTY)
        elif np.any(shift):
            record = cell_from_property(molecule)
            if record is not None:
                payload = json.loads(molecule.GetProp(CELL_PROPERTY))
                payload["origin"] = [float(value) for value in record[1] + shift]
                molecule.SetProp(CELL_PROPERTY, json.dumps(payload))
    except Exception as exc:  # pragma: no cover - host molecule guard
        logging.debug("Could not record the cell on the preview: %s", exc)


def _positions_in_cell(cell, template, indices):
    """(positions, shift) to draw a whole molecule at: moved as one body.

    A cell folds its atoms into the box, which tears a molecule that crosses a
    face.  The folding belongs in the written file; the host's molecule is the
    user's own, so it keeps its shape.  ``shift`` is None when the cell is not
    this molecule moved rigidly, and the cell's own positions are used.
    """
    cart = np.array([atom.cart for atom in cell.atoms], dtype=float)
    if not template.GetNumConformers():
        placed = np.zeros((template.GetNumAtoms(), 3))
        placed[indices] = cart
        return placed, None
    given = conformer_positions(template)
    if cell.source == "manual":
        shift = np.zeros(3)
    elif cell.source == "molecule_cell":
        record = cell_from_property(template)
        shift = np.zeros(3) if record is None else -record[1]
    else:
        shift = cart[0] - given[indices[0]]
    placed = given + shift
    delta = cart - placed[indices]
    if cell.source in ("manual", "molecule_cell"):
        images = np.rint(delta @ np.linalg.inv(cell.lattice))
        delta = delta - images @ np.asarray(cell.lattice, dtype=float)
    if np.abs(delta).max() > 1e-3:
        placed[indices] = cart
        return placed, None
    return placed, shift


def conformer_positions(molecule) -> np.ndarray:
    """(N, 3) positions of the active conformer."""
    conformer = molecule.GetConformer()
    if hasattr(conformer, "GetPositions"):
        return np.array(conformer.GetPositions(), dtype=float).reshape(-1, 3)
    points = (conformer.GetAtomPosition(index) for index in range(molecule.GetNumAtoms()))
    return np.array([(point.x, point.y, point.z) for point in points], dtype=float).reshape(-1, 3)


def _copy_molecule_props(source, target) -> None:
    """Carry the molecule's own properties over; RenumberAtoms drops them."""
    for name in source.GetPropNames(True, False):
        try:
            target.SetProp(name, source.GetProp(name))
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            logging.debug("Could not carry the property %s over: %s", name, exc)


AXIS_COLORS = ("#ff4444", "#44dd44", "#4488ff")
EDGE_COLOR = "#cccccc"

# The 12 edges of a parallelepiped: three axes from the origin, then the rest.
_EDGE_INDICES = (
    (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7),
)


def cell_corners(lattice) -> np.ndarray:
    """The 8 corners of the cell, origin first."""
    rows = np.asarray(lattice, dtype=float)
    origin = np.zeros(3)
    return np.array(
        [
            origin,
            origin + rows[0],
            origin + rows[1],
            origin + rows[2],
            origin + rows[0] + rows[1],
            origin + rows[0] + rows[2],
            origin + rows[1] + rows[2],
            origin + rows[0] + rows[1] + rows[2],
        ]
    )


def cell_segments(lattice):
    """(start, end, colour, label) for every edge; the three axes are labelled."""
    corners = cell_corners(lattice)
    segments = [
        (corners[0], corners[1], AXIS_COLORS[0], "a"),
        (corners[0], corners[2], AXIS_COLORS[1], "b"),
        (corners[0], corners[3], AXIS_COLORS[2], "c"),
    ]
    segments.extend(
        (corners[start], corners[end], EDGE_COLOR, "") for start, end in _EDGE_INDICES
    )
    return segments


def infer_bonds(cell, tolerance: float = 0.45, limit: int = 2000):
    """(i, j) pairs closer than the sum of their covalent radii + ``tolerance``.

    Distance-based on purpose.  RDKit's own perception works from valences and
    routinely fails on a periodic cell, whose contents are cut at the faces and
    so full of atoms with a fraction of their neighbours.  Bonds are not
    followed across the boundary either, for the same reason: the partner is in
    the next image, not in this list.  Matches the rule the CIF Viewer uses.
    """
    atoms = cell.atoms
    count = len(atoms)
    if count < 2 or count > int(limit):
        return []

    positions = np.array([atom.cart for atom in atoms], dtype=float)
    elements = [atom.element for atom in atoms]
    radii = np.array([bond_cutoff(element, element, 0.0) / 2.0 for element in elements])

    rows, columns = np.triu_indices(count, k=1)
    delta = positions[rows] - positions[columns]
    squared = np.einsum("ij,ij->i", delta, delta)
    cutoff = radii[rows] + radii[columns] + float(tolerance)
    # The 0.25 A floor drops overlapping images that would otherwise "bond".
    hits = np.nonzero((squared <= cutoff * cutoff) & (squared >= 0.0625))[0]
    return [(int(rows[index]), int(columns[index])) for index in hits]


def enters_3d_by_default(cell) -> bool:
    """False for a molecule in a vacuum box, which the user is probably editing."""
    return getattr(cell, "source", "") != "molecule"


def bonds_by_default(cell) -> bool:
    """True for a molecule boxed in vacuum, False for a periodic structure.

    An isolated molecule is complete, so drawing its bonds is simply right; a
    crystal or slab is cut at its faces, where bonds lose their partner.
    """
    return getattr(cell, "source", "") == "molecule"


def build_molecule(cell, bonds: Optional[Sequence] = None, template=None):
    """An RDKit molecule holding the cell's atoms at their Cartesian positions.

    Bonds are optional: a periodic cell is cut at its faces, so every bond
    crossing a face is missing its partner, and the host draws bond-less atoms
    as spheres — a fair picture of a crystal.

    ``template`` is the molecule the cell was built from, when there is one.
    Boxing a molecule only moves it, so the original is reused with its
    coordinates replaced; rebuilding it from scratch would hand the viewer
    single bonds and lose the double bonds, aromaticity and charges the user
    drew. A cell holding the whole molecule keeps its atom numbering and its
    ghost atoms, so an atom selected in the host is the same atom here. A cell
    reduced to fewer atoms keeps only those. A mismatched or repeated mapping
    is ignored.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    atoms = list(cell.atoms)

    if template is not None:
        try:
            indices = [atom.source_index for atom in atoms]
            if all(index is None for index in indices) and template.GetNumAtoms() == len(atoms):
                indices = list(range(len(atoms)))
            valid = (all(isinstance(index, int) and 0 <= index < template.GetNumAtoms()
                         for index in indices) and len(set(indices)) == len(indices))
            if valid and all(template.GetAtomWithIdx(index).GetSymbol() == atom.element
                             for index, atom in zip(indices, atoms)):
                if indices == sorted(indices) and holds_whole_molecule(cell, template):
                    moved = Chem.Mol(template)
                    positions, shift = _positions_in_cell(cell, template, indices)
                else:
                    editable = Chem.RWMol(template)
                    for index in reversed(range(template.GetNumAtoms())):
                        if index not in indices:
                            editable.RemoveAtom(index)
                    moved = Chem.RenumberAtoms(editable.GetMol(),
                                              [sorted(indices).index(index) for index in indices])
                    _copy_molecule_props(template, moved)
                    positions, shift = [atom.cart for atom in atoms], None
                    if len(atoms) < template.GetNumAtoms():
                        # The atoms are renumbered, so the link to the 2D
                        # editor would map a selection onto the wrong ones.
                        for atom in moved.GetAtoms():
                            if atom.HasProp("_original_atom_id"):
                                atom.ClearProp("_original_atom_id")
                for name in (PREVIEW_SOURCE_PROP, PREVIEW_DRAWN_PROP):
                    if moved.HasProp(name):
                        moved.ClearProp(name)
                if not moved.GetNumConformers():
                    moved.AddConformer(Chem.Conformer(moved.GetNumAtoms()))
                # Only the active conformer is this cell; the others stay.
                conformer = moved.GetConformer()
                for index, position in enumerate(positions):
                    x, y, z = (float(value) for value in position)
                    conformer.SetAtomPosition(index, Point3D(x, y, z))
                moved.UpdatePropertyCache(strict=False)
                Chem.FastFindRings(moved)
                _record_cell(moved, cell, shift)
                return _mark_preview_molecule(moved)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            # TypeError covers Boost.Python.ArgumentError: a host may hand over
            # something molecule-shaped that RDKit will not copy.
            logging.debug("Could not reuse the source molecule: %s", exc)
    editable = Chem.RWMol()
    for atom in atoms:
        try:
            drawn = Chem.Atom(str(atom.element))
        except RuntimeError:
            # A placeholder element the CIF invented; show it as a dummy atom.
            drawn = Chem.Atom(0)
        if atom.occupancy is not None and atom.occupancy < 1.0:
            drawn.SetProp(OCCUPANCY_PROPERTY, repr(float(atom.occupancy)))
        if is_deuterium(atom):
            drawn.SetProp(SITE_LABEL_PROPERTY, str(atom.label))
        editable.AddAtom(drawn)

    for left, right in bonds or ():
        editable.AddBond(int(left), int(right), Chem.BondType.SINGLE)

    molecule = editable.GetMol()

    # The host's renderer calls GetRingInfo() and GetTotalNumHs(), and both
    # raise a Pre-condition Violation on a molecule that was never sanitised —
    # after the plotter has already been cleared, so the 3D view ends up empty.
    # Full sanitisation is wrong here (a crystal is full of valences RDKit would
    # reject), so initialise just the two caches the renderer needs.
    for atom in molecule.GetAtoms():
        # A crystal site carries no implicit hydrogens; without this a bare
        # oxygen would be drawn and labelled as if it were water.
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
    molecule.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(molecule)

    conformer = Chem.Conformer(len(atoms))
    for index, atom in enumerate(atoms):
        x, y, z = (float(value) for value in atom.cart)
        conformer.SetAtomPosition(index, Point3D(x, y, z))
    molecule.AddConformer(conformer, assignId=True)
    molecule.SetIntProp(UNKNOWN_BONDS_PROP, 1)
    _record_cell(molecule, cell)
    return _mark_preview_molecule(molecule)


def _plotter(context, main_window=None):
    """The host's PyVista plotter, or None when the 3D view is unavailable."""
    if context is not None:
        plotter = getattr(context, "plotter", None)
        if plotter is not None:
            return plotter
        if main_window is None and hasattr(context, "get_main_window"):
            try:
                main_window = context.get_main_window()
            except Exception as exc:  # pragma: no cover - host API guard
                logging.debug("Could not reach the main window: %s", exc)
    if main_window is None:
        return None
    if hasattr(main_window, "plotter"):
        return main_window.plotter
    manager = getattr(main_window, "view_3d_manager", None)
    return getattr(manager, "plotter", None)


def clear_cell_box(context, actor_names: Sequence[str], main_window=None) -> List[str]:
    """Remove previously drawn box actors; returns the new (empty) name list."""
    if not actor_names:
        return []
    plotter = _plotter(context, main_window)
    if plotter is not None:
        for name in actor_names:
            try:
                plotter.remove_actor(name)
            except Exception as exc:  # pragma: no cover - host API guard
                logging.debug("Could not remove the actor %s: %s", name, exc)
        try:
            plotter.render()
        except Exception as exc:  # pragma: no cover - host API guard
            logging.debug("Could not render after clearing: %s", exc)
    return []


def draw_cell_box(
    context,
    cell,
    actor_names: Sequence[str] = (),
    main_window=None,
    width: int = 3,
    show_labels: bool = True,
) -> List[str]:
    """Draw the cell box; returns the actor names to hand back when clearing."""
    names = clear_cell_box(context, actor_names, main_window)
    plotter = _plotter(context, main_window)
    if plotter is None or cell is None:
        return names

    for index, (start, end, color, label) in enumerate(cell_segments(cell.lattice)):
        name = f"{ACTOR_PREFIX}_line_{index}"
        try:
            plotter.add_lines(
                np.array([start, end]),
                color=color,
                width=width if label else max(1, width - 2),
                name=name,
            )
        except Exception as exc:  # pragma: no cover - host API guard
            logging.debug("Could not draw the cell edge %s: %s", name, exc)
            continue
        names.append(name)

        if label and show_labels:
            label_name = f"{ACTOR_PREFIX}_label_{label}"
            try:
                plotter.add_point_labels(
                    [end],
                    [label],
                    point_size=0,
                    font_size=14,
                    text_color=color,
                    bold=True,
                    always_visible=True,
                    shape=None,
                    shape_opacity=0.0,
                    name=label_name,
                )
            except Exception as exc:  # pragma: no cover - host API guard
                logging.debug("Could not draw the axis label %s: %s", label_name, exc)
                continue
            names.append(label_name)

    try:
        plotter.render()
    except Exception as exc:  # pragma: no cover - host API guard
        logging.debug("Could not render the cell box: %s", exc)
    return names


def show_cell(
    context,
    cell,
    actor_names: Sequence[str] = (),
    main_window=None,
    enter_3d: Optional[bool] = None,
    show_bonds: Optional[bool] = None,
    template=None,
    mark: str = "1",
    source=None,
) -> List[str]:
    """Put the cell in the host's 3D view: atoms first, then the box.

    ``enter_3d`` brings the 3D view to the front, which is what makes the
    preview visible when the app is sitting in the 2D editor.  Left automatic it
    does that for a crystal but not for a molecule boxed in vacuum: that
    molecule is the one being edited, and yanking the user out of the 2D editor
    mid-edit is not a fair trade for a preview they did not ask for.

    ``show_bonds`` defaults to :func:`bonds_by_default`: a molecule in a vacuum
    box is whole, so its bonds are all real, while a crystal is cut at its faces
    and every bond crossing one would be missing its partner.

    ``mark`` lets a caller recognise its own preview later.  ``source`` is the
    molecule the cell was made from; it is stored on the preview of a supercell
    or a reduced cell (see :func:`store_source_molecule`).

    Raises ValueError if the cell cannot be shown, so the caller can report it.
    """
    if cell is None or not cell.atoms:
        raise ValueError("There is no structure to preview.")
    if _plotter(context, main_window) is None:
        # Without this the atoms are handed over, no box is drawn, and nothing
        # is said — which looks exactly like the feature being broken.
        raise ValueError(
            "MoleditPy's 3D view is not available, so there is nowhere to draw the "
            "cell. Switch to the 3D viewer and try again."
        )

    wanted = bonds_by_default(cell) if show_bonds is None else bool(show_bonds)
    molecule = build_molecule(
        cell, infer_bonds(cell) if wanted else None, template=template
    )
    _mark_preview_molecule(molecule, mark)
    if source is not None and not holds_whole_molecule(cell, source):
        store_source_molecule(molecule, source)
    if context is not None and hasattr(context, "current_molecule"):
        # Assigning current_molecule (rather than calling draw_molecule_3d)
        # keeps the host's own record in step, so later style changes redraw
        # this structure instead of the previous one.
        changed = _share_bond_knowledge(context, main_window, molecule)
        context.current_molecule = molecule
        if changed and hasattr(context, "set_3d_features_enabled"):
            # The host reads the flag only when it sets its buttons.
            context.set_3d_features_enabled(True)
    else:
        window = main_window
        if window is None and context is not None and hasattr(context, "get_main_window"):
            window = context.get_main_window()
        if window is None or not hasattr(window, "draw_molecule_3d"):
            raise ValueError("MoleditPy's 3D view is not available.")
        window.draw_molecule_3d(molecule)

    names = draw_cell_box(context, cell, actor_names, main_window)

    # Drawing into the 3D view is pointless while the app is showing the 2D
    # editor, so bring that view to the front.
    enter = enters_3d_by_default(cell) if enter_3d is None else bool(enter_3d)
    if enter and context is not None and hasattr(context, "enter_3d_viewer_mode"):
        try:
            context.enter_3d_viewer_mode()
        except Exception as exc:  # pragma: no cover - host API guard
            logging.debug("Could not switch to the 3D viewer: %s", exc)

    # The host restores the previous camera after a redraw, so a cell much
    # larger than whatever was on screen before would sit outside the view.
    if context is not None and hasattr(context, "reset_3d_camera"):
        try:
            context.reset_3d_camera()
        except Exception as exc:  # pragma: no cover - host API guard
            logging.debug("Could not reset the camera: %s", exc)
    return names
