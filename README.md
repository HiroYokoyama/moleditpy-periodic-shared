# MoleditPy periodic shared modules

The single source of truth for the code the periodic MoleditPy plugins
have in common:

| Module | `SHARED_MODULE_NAME` | Used by |
|---|---|---|
| `cell_model.py` | `periodic-cell-model` | all eleven plugins |
| `elements.py` | `periodic-elements` | all eleven plugins |
| `cell_preview.py` | `periodic-cell-preview` | all but the LAMMPS generator |
| `structure_panel.py` | `periodic-structure-panel` | the Gaussian, VASP, Quantum ESPRESSO and CP2K generators |

The plugins:
[Gaussian Input Generator Pro](https://github.com/HiroYokoyama/moleditpy_gaussian_input_generator_pro) ·
[VASP](https://github.com/HiroYokoyama/moleditpy_vasp_input_generator) ·
[Quantum ESPRESSO](https://github.com/HiroYokoyama/moleditpy_quantum_espresso_input_generator) ·
[CP2K](https://github.com/HiroYokoyama/moleditpy_cp2k_input_generator)
build their structure source on the panel.
[Slab Builder](https://github.com/HiroYokoyama/moleditpy_slab_builder),
[MD System Builder](https://github.com/HiroYokoyama/moleditpy_md_system_builder)
the [Quantum ESPRESSO Result Analyzer](https://github.com/HiroYokoyama/moleditpy_quantum_espresso_result_analyzer)
and the [VASP Result Analyzer](https://github.com/HiroYokoyama/moleditpy_vasp_result_analyzer)
take the cell model, the elements and the preview without the panel; the
[LAMMPS](https://github.com/HiroYokoyama/moleditpy_lammps_input_generator)
generator takes only the cell model and the elements. The
[GROMACS](https://github.com/HiroYokoyama/moleditpy_gromacs_input_generator) and
[OpenMM](https://github.com/HiroYokoyama/moleditpy_openmm_script_generator)
generators vendor all four files but call only the panel's CIF Viewer lookup.
Each plugin declares the files it takes in its own
`scripts/materialize-config.json`.

## Why the code is copied rather than imported

A MoleditPy plugin is installed as a self-contained folder in the plugins
directory. It cannot import from another plugin, so **every plugin carries
byte-identical copies** of the modules it takes. This repository is where they
are edited and tested; the copies are written by each plugin's materialize
script and verified against the plugin's pinned submodule.

## Using it in a plugin

A plugin takes the modules as a pinned submodule and copies the files it
needs into its own package before testing and packaging. The VASP and
Quantum ESPRESSO result analyzers are short examples of the whole setup.

1. Add the submodule at the release you want, under the name the scripts
   expect:

   ```bash
   git submodule add https://github.com/HiroYokoyama/moleditpy-periodic-shared.git _periodic_shared
   git -C _periodic_shared checkout v<version>
   ```

2. List the files the plugin takes in `scripts/materialize-config.json`.
   `cell_model.py` and `elements.py` always go together; add
   `cell_preview.py` for the 3D cell box and `structure_panel.py` for the
   structure source panel:

   ```json
   {
     "package": "my_plugin",
     "files": ["cell_model.py", "elements.py", "cell_preview.py"]
   }
   ```

3. Copy `scripts/materialize_shared.py` from
   [moleditpy-common-tools](https://github.com/HiroYokoyama/moleditpy-common-tools)
   (with its entry in `scripts/common-tools.lock.json`; never edit the copy),
   then run it:

   ```bash
   git submodule update --init
   python scripts/materialize_shared.py
   ```

4. Do not commit the copies: list them in `.gitignore`, and in
   `.coveragerc`'s `omit` so coverage measures only the plugin's own code.
5. Import them as modules of the plugin's own package
   (`from .cell_model import ...`).
6. In CI and in the release workflow, check out with
   `submodules: recursive` and run `python3 scripts/materialize_shared.py`
   before the tests and before packaging, so the ZIP carries the copies.
7. Add `tests/test_shared_materialized.py`. It fails with a clear message when
   a copy is missing, and compares each copy byte for byte with the pinned
   submodule and its `VERSION`. The result analyzers' versions can be copied
   as they are, with the package name, file list and pinned version changed.

To take a later release, advance the submodule
(`git -C _periodic_shared checkout v<version>`), run the materialize script,
update the pinned version in the test, and commit the submodule pointer.

## Version and release workflow

All shared modules use one repository version (currently **1.6.1**).
Keep `VERSION`, `periodic_shared.__version__`, and every
`SHARED_MODULE_VERSION` identical. Releases use annotated `v<version>` tags;
pushing one runs the release workflow, which publishes
`periodic-shared-v<version>.zip` holding every module in one archive.

1. Edit the canonical modules and their tests; run `python -m pytest tests/ -v`.
2. Bump the repository version and all module version declarations together.
3. Commit, push main, and wait for CI before pushing the annotated
   `v<version>` tag.
4. In each plugin that takes the update, advance `_periodic_shared` to that
   release commit and run `python scripts/materialize_shared.py`. Plugins may
   lag a shared release and pick it up when they are next touched; the
   Gaussian generator usually leads.
5. Run the plugin's tests, bump its version, push main, wait for CI, then push
   its own `v<version>` release tag.

Never edit materialized copies directly. The submodule pins the shared commit,
and each plugin's tests compare its materialized copies against that pin.

## Checking without changing anything

```bash
python scripts/sync_shared.py ../moleditpy_slab_builder --check
```

Exits non-zero and names the file if a plugin's copy has drifted. This
repository's CI runs that check against the four original plugins as an
informational report — a plugin legitimately lags until it takes the pin, so
it must not fail the build. Each plugin also runs
`tests/test_shared_materialized.py`, which compares its materialized files
byte for byte against its pinned `_periodic_shared` submodule — so a copy
edited by hand in a plugin fails that plugin's own CI.

## What lives where

- Shared modules and **their tests** live here, once. They used to be
  duplicated four times: ~6,300 lines of source and ~5,900 lines of tests.
- Plugin-specific code — writers, dialogs, pseudopotential handling — stays in
  the plugin, and each plugin's coverage now measures only what it owns
  (`.coveragerc` omits the vendored files).

## The `moleditpy_cell` record (version 1)

The periodic plugins record a molecule's cell as the RDKit molecule property
`moleditpy_cell`, a JSON object:

```json
{"version": 1, "lattice": [[ax, ay, az], [bx, by, bz], [cx, cy, cz]], "origin": [0, 0, 0], "pbc": [true, true, true]}
```

| Key | Meaning |
| --- | --- |
| `version` | Format version, the integer `1`. A record written before 1.4.0 has no `version` and is read as version 1. |
| `lattice` | The three cell vectors in Angstrom, as rows. Must be finite and not degenerate. |
| `origin` | Optional. The corner the cell starts from, in Angstrom. Defaults to zero. |
| `pbc` | The periodic directions, three booleans. |
| `incomplete` | Optional. `true` when only the asymmetric unit was read. |
| `expansion_off` | Optional. `true` when that is because the user switched the expansion off. |
| `vacancies` | Optional. Number of vacancy sites of the CIF that were left out. |

Rules for version 1:

- **Readers** refuse a record whose `version` is anything other than the integer
  `1`, rather than guess what a later format means.
- **Readers ignore keys they do not know.** New optional keys may be added within
  version 1. Changing the meaning or the units of a key, or removing one, needs
  version 2.
- **Writers** write `"version": 1`.

`cell_model.cell_from_property` is the reference reader. `CELL_RECORD_VERSION`
holds the version it reads, and `cell_record_version_ok` performs the version check.

## License

LGPL-3.0-or-later, matching the plugins.

## Licensing scope

First-party code in this migration is LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and [dependency/provenance terms](LICENSING.md). Third-party components and historical releases retain their own terms.
