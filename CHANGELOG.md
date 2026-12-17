# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

Since 1.0.0, one version number covers all four shared modules
(`cell_model`, `elements`, `cell_preview`, `structure_panel`); before that,
each module carried its own version. These modules are vendored into the
consuming plugins, so a change here takes effect in each plugin only when
that plugin advances its pin to the new version.

Bugs that produced wrong results without any visible error are marked
**Wrong results**, with the versions they affected and what to redo.

## 1.5.0 — 2026-12-18

### Wrong results

These changed the crystal read from a CIF without any error. Affects every
earlier version; reread the CIF and regenerate any input written from one of
these files.

- **ICSD "." coordinates.** ICSD exports write 0 as `.` (`F1 F1- 3 d .5 . .`).
  Those sites were dropped as unreadable, so every atom at the origin or on a
  coordinate plane vanished: KMnF3 read as a lone K. A `.` coordinate is now
  0.
- **Water labels.** A site labelled `Wat` (water written as one site, as in
  some mineral CIFs) was read as tungsten through the two-letter fallback. It
  is now oxygen.

### Changed

- A site whose coordinates cannot be read (`?`) now stops the read with the
  site's label instead of being skipped. Leaving it out wrote a different
  crystal with no warning.

### Fixed

- A cell tag wrapped in a one-row `loop_` (as some programs write
  `_cell_angle_alpha`) is read instead of being reported missing.
- Primitive reduction of a rhombohedral cell whose CIF rounds 2/3 to
  0.666667: the centring translations are snapped to n/12 or n/24, so the
  cell volume divides exactly and the reduction is no longer refused.
- Primitive reduction when an atom lies about 0.05 A from a centring
  position: that near-translation passed the 0.1 A tolerance beside the real
  ones, the set formed no lattice, and the cell was left unreduced. The search
  now repeats at 0.01 A.

### Tests

- `tests_reference/` compares the CIF reader and the primitive reduction with
  pymatgen and spglib: pymatgen's 58 test CIFs, fetched in CI from a pinned
  commit rather than committed, and a generated crystal in each of the 230
  space groups. It runs as its own CI job and skips locally without pymatgen.

## 1.4.1 — 2026-12-09

- The CIF Viewer lookup accepts only an integer `api_version`. A main window
  whose attribute held something else, such as a test double, used to raise
  `TypeError` instead of falling back to the old window scan.

## 1.4.0 — 2026-12-09

- `moleditpy_cell` records have a format version. Writers put `"version": 1` in
  the record. `cell_from_property` reads a record without a version as version 1,
  as every record written before is, and refuses any other version rather than
  misread a later format. The format and its rules are in the README.
- The CIF Viewer lookup (`find_cif_viewer_widget`) uses the CIF Viewer's public
  API, `mw.moleditpy_cif_viewer` (CIF Viewer 2.1.0 and later), first. It falls
  back to the old window scan for older viewers.

## 1.3.0 — 2026-11-30

- cell_model: new `cell_from_property` and `molecule_cell_from_property`. A valid, fully periodic `moleditpy_cell` record stored on the open molecule is now read back, so the cell a molecule was built with can be recovered instead of guessed.
- structure_panel: the "Current molecule" source now honours that recorded cell — the atoms are placed at their Cartesian positions minus the recorded origin, folded into the cell — instead of always building a vacuum box around the molecule. Records with partial periodicity and malformed records are deliberately not consumed and still fall back to the vacuum box.
- Documentation brought up to date across the repository and the module docstrings: the nine vendoring plugins and their differing file sets, and the recorded-cell molecule source, are now described as they are.

## 1.2.1 — 2026-11-30

- **Wrong results, 1.2.0: a supercell expansion could be multiplied again on the next build.** Preview molecules built by cell_preview were not distinguished from real molecules, so when one replaced the panel's molecule, building a supercell from it expanded the already-expanded system (a 2×2×2 expansion of water went 24 → 192 → 1,536 atoms on successive builds). Preview molecules are now marked with a `_moleditpy_periodic_preview` property, the panel builds from the last real molecule it saw, and the automatic preview no longer fires for a supercell expansion (a supercell is previewed deliberately, via Show in 3D view). Redo supercells built with 1.2.0.
- structure_panel: the repeat spin boxes in the manual-cell and supercell rows no longer clip their suffixes, and they now report a value when editing finishes instead of on every intermediate step.

## 1.2.0 — 2026-11-30

- structure_panel: a fourth cell source, "Manual cell (typed in)". The lattice parameters (a, b, c, α, β, γ) are typed in by hand, backed by cell_model's new `manual_cell`: the open molecule is placed in the typed cell at its current Cartesian positions, folded in, so the molecule itself is never stretched. The cell goes through the same build path as every other source, and the typed values persist in the panel settings.

## 1.1.1 — 2026-11-05

- structure_panel: a CIF dropped onto the panel is now always taken as a copy, never as a move. Before, a drag from Windows Explorer with Shift held proposed a move, the panel accepted the proposed action, and Explorer could delete the original file even though the panel only reads it. A source that can only be moved is refused before its path is used.

## 1.1.0 — 2026-10-19

- The Qt modules (structure_panel, cell_preview) migrated from PyQt6 to PySide6, following MoleditPy 5. The panel tests now use the PySide6-Essentials package.
- The shared modules were relicensed under LGPL-3.0-or-later.

## 1.0.0 — 2026-10-12

- First unified release: one repository version (in `VERSION`, `periodic_shared.__version__` and every module's `SHARED_MODULE_VERSION`) and one release archive for all four modules, replacing the per-module versions below.
- **Wrong results, cell_model 0.7.0–0.8.0: minimum images were wrong for skew cells.** The minimum-image convention used for periodic distances and displacements could pick an image that was not the nearest one in a strongly skewed (e.g. triclinic) cell. Corrected; recheck distances and displacements measured in skew cells with the earlier versions.
- **Wrong results, cell_model 0.7.0–0.8.0: disordered sites could be lost from a primitive cell.** `primitive_cell` did not preserve disordered sites, so the reduced cell could come back with atoms missing. Disordered sites are now preserved, and the translations used when building supercells must be bijective, so no atom can be duplicated or dropped by a repeated translation.
- cell_model: box inputs are validated, and supercell sizes are bounded (`make_supercell` refuses to build more than 100,000 atoms) instead of exhausting memory.
- cell_preview: bonding is preserved in the preview after ghost atoms are filtered out, instead of bonds silently disappearing from the preview molecule.

## cell_model 0.8.0 — 2026-09-24

- **Wrong results, 0.7.0: a multi-block CIF mixed its blocks.** The cell was taken from the last data block and the atoms from the first, so a multi-block file produced a structure that matched neither block. One data block is now read consistently.
- **Wrong results, 0.7.0: ghost and dummy atoms were counted as real atoms when a molecule was boxed.** A `Bq` ghost was read as boron and an `H:` ghost as a real hydrogen, so the boxed system gained atoms that were never in the file. Ghost and dummy sites are now left out; the number skipped is reported, and every remaining site keeps the MoleditPy index it came from (`CellAtom.source_index`).
- **Wrong results, 0.7.0: the wrong CIF loop could be read as the atom list.** The first `_atom_site_*` loop was used even when it was an anisotropy loop, which lost every atom; the loop that holds the coordinates is now picked. Primed atom labels such as `C1'` and `O5''` are tokenised the CIF way, so they no longer abort the parse.
- cell_model: `vacuum_gap` now measures the widest empty stretch around the periodic direction, so a slab straddling c = 0 is recognised as a slab.
- The shared-module integrity check hashes content with line endings normalised, so it no longer fails on Windows checkouts (where git rewrites line endings) for files nobody touched.

## cell_model 0.7.0, elements 0.2.0, cell_preview 0.6.0, structure_panel 0.12.0 — 2026-08-06

- The four modules were gathered from the plugins that share them into this single repository, each keeping the version it had reached: cell_model 0.7.0 (cells, lattice parameters, supercells, primitive cells, CIF reading), elements 0.2.0 (element data), cell_preview 0.6.0 (preview molecules and cell drawing) and structure_panel 0.12.0 (the StructurePanel cell-source widget). Their tests live here with them, and the modules are copied into each consuming plugin from this one source.
