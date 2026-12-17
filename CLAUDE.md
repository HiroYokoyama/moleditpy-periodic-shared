# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this is

`moleditpy-periodic-shared` — the canonical copy of the modules the periodic
MoleditPy plugins share, and the only place the modules' tests live.

Nothing imports this package at runtime. A plugin is installed as a
self-contained folder and cannot import from another plugin. Each plugin vendors
these files via a `_periodic_shared` **git submodule** that points at a specific
commit of this repository. At test and build time, `scripts/materialize_shared.py`
inside each plugin copies the submodule's files into the package directory; which
files a plugin takes is declared in its own `scripts/materialize-config.json`.

Eleven plugin repositories vendor the modules: the Gaussian Input Generator Pro
and the VASP, Quantum ESPRESSO and CP2K input generators take all four files and
build on the structure panel; the Slab Builder, the MD System Builder and the
Quantum ESPRESSO and VASP result analyzers (cell box and supercell) take
`cell_model.py`, `elements.py` and `cell_preview.py`; the LAMMPS input generator
takes only `cell_model.py` and `elements.py`; the GROMACS and OpenMM generators
vendor all four but call only the panel's CIF Viewer lookup.

## The workflow, in order

1. Edit the module in `periodic_shared/` and its test in `tests/`.
2. `python -m pytest tests/ -v` — everything here must stay green and near 100%.
3. Use one repository version (currently **1.5.0**). Keep `VERSION`,
   `periodic_shared.__version__`, and every file's `SHARED_MODULE_VERSION`
   identical, including modules whose implementation did not change.
4. Commit under the repository's configured git identity, with an attribution
   trailer (see "Commit attribution" below). Push main, and wait for CI to pass.
   Then push an annotated tag for the version, e.g.
   `git tag -a v1.5.0 -m "Periodic Shared 1.5.0"`. Pushing the tag runs the
   release workflow, which verifies the version and publishes
   `periodic-shared-v<version>.zip` as a GitHub release. The release contains
   all shared modules together; do not create per-module tags.
5. In each plugin repository that takes the update, advance the submodule pointer:

```bash
cd _periodic_shared
git pull origin main     # or checkout the specific tag
cd ..
git add _periodic_shared
git commit -m "chore: pull latest moleditpy-periodic-shared"
python scripts/materialize_shared.py   # refresh local copies
python -m pytest tests/ -v             # verify the plugin still passes
git push origin main
```

6. Roll the release out to the dependent plugins. A plugin advances its pin
   when it next takes an update — plugins may legitimately lag a shared
   release, and the Gaussian input generator usually leads. When a plugin
   takes the pin, bump its version (a pin-only update is a patch bump; a minor
   bump when the update adds a feature to the plugin), run
   its tests, commit with an attribution trailer naming the model used,
   push main, wait for CI, then push its `v<version>` tag. Update the local
   plugin registry using its scripts or automated workflow, never by hand.

**Never edit a vendored copy inside a plugin.** The materialized files are
listed in each plugin's `.gitignore` and are overwritten on every
`materialize_shared.py` run — edits there are silently lost.

## Modules

| File | `SHARED_MODULE_NAME` | Vendored into |
|---|---|---|
| `cell_model.py` | `periodic-cell-model` | all eleven plugins |
| `elements.py` | `periodic-elements` | all eleven plugins |
| `cell_preview.py` | `periodic-cell-preview` | all but the LAMMPS generator |
| `structure_panel.py` | `periodic-structure-panel` | the four input generators that build on it; also vendored by the GROMACS and OpenMM generators, which call only `find_cif_viewer_widget` |

`cell_model` imports `elements` for the element table and covalent radii, so
those two always travel together. `cell_preview` imports RDKit and drives the
host's PyVista plotter, and `structure_panel` imports PySide6 — all inside
functions where possible, so a plugin's declared dependencies stay honest.

The Slab Builder, the MD System Builder and the Quantum ESPRESSO and VASP
result analyzers have their own dialogs and do not use `structure_panel.py`; their `materialize-config.json` lists only the first
three files.

## Testing

```bash
python -m pytest tests/ -v
python -m pytest tests/ --cov=periodic_shared --cov-report=term-missing
```

`tests_reference/` checks the CIF reader and the primitive reduction against
pymatgen and spglib: pymatgen's test CIFs plus a crystal in each of the 230
space groups. CI runs it as the `reference` job, fetching the CIFs from a pinned
commit of `HiroYokoyama/pymatgen-core`; never commit those CIFs. Locally it
skips without pymatgen, and finds the CIFs through `PYMATGEN_CIF_DIR` or a
sibling `pymatgen-core` checkout:

```bash
python -m pytest tests_reference/ -p no:warnings
```

Real PySide6 and RDKit, offscreen via `QT_QPA_PLATFORM`. RDKit-dependent tests use
`pytest.importorskip("rdkit")` so the suite still runs without it.

## Conventions

- Files are written with `newline="\n"`.
- pymatgen is optional and imported inside a `try` (space-group expansion for
  CIFs that carry no symmetry-operation loop). Do not add hard dependencies:
  everything here must work on numpy alone plus what the host supplies.
- Comments explain why, not what, and only where the reason is not obvious.

## Commit attribution

End every commit message with an `Assisted-by:` or `Co-Authored-By:` trailer
that names the model which did the work, with its version, for example
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` or
`Assisted-by: <model name and version>`. Name the model actually in use: never
copy a model name from an earlier commit or from an example.
