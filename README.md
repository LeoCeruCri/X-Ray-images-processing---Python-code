# X-Ray-images-processing---Python-code

Python code for processing X-ray radiographs of a bubbling fluidized bed with
3D-printed distributor plates, recorded with the TU Delft set-up of three
stationary X-ray source–detector pairs.

**Status:** phase 1 (2D, per projection). The 3D tomographic reconstruction
comes in phase 2.

## Pipeline (phase 1)

| Step | Module | Status |
|---|---|---|
| Read `settings  data.txt`; check VROI, fps, tubes, image height, completeness | `xrayfb.settings`, `xrayfb.run_checks` | done |
| Read TIFF frames (read-only) | `xrayfb.io` | done |
| Block reading in float32, `img_0` skipped | `xrayfb.io` | done |
| Dark subtraction | `xrayfb.corrections` | done |
| Per-frame artefact indicators; valid part of runs with failures | `xrayfb.artifacts`, `scripts/artifact_indicators.py` | provisional thresholds, to calibrate on real runs |
| Dead-pixel lines: map, position check on the empty bed, interpolation; top rows excluded | `xrayfb.dead_pixels` | provisional thresholds, to calibrate on the empty bed |
| Cross-scatter: maps of the empty and packed bed, their estimated effect, and subtraction in the per-frame holdup | `xrayfb.scatter`, `scripts/scatter_maps.py`, `scripts/holdup_frames.py` | done (forward scatter not corrected) |
| Two-point holdup (empty / packed bed) | `xrayfb.holdup` | done (uncorrected) |
| Per-frame holdup: mean and std maps, holdup per height band over time, optional float16 stack | `xrayfb.frame_holdup`, `scripts/holdup_frames.py` | done (uncorrected); band width provisional |
| Validation against runs of known holdup (empty vs empty, packed vs packed) | `xrayfb.validation`, `scripts/validate_holdup.py` | in progress |
| Beam-hardening and dynamic-bias correction | – | pending |
| Bubble detection and properties | – | pending |

## Installation (Windows, VS Code)

Requires Python 3.14 (python.org installer).

```powershell
git clone https://github.com/LeoCeruCri/X-Ray-images-processing---Python-code.git
cd X-Ray-images-processing---Python-code
py -3.14 -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
pre-commit install          # strips notebook outputs on commit
pytest                      # all tests must pass
```

VS Code picks up `.venv` and the tests automatically (`.vscode/settings.json`).

## Usage

1. Copy `configs/example_run.yaml` to `configs/local/<run>.yaml` (ignored by
   git) and set the paths.
2. Run `python scripts/check_dead_pixels.py configs/local/<run>.yaml` once per
   session and set `dead_pixels.shifts` from its output (the dead-line map
   shifts 1-2 px between campaigns; processing stops if it does not fit).
3. Run `python scripts/artifact_indicators.py configs/local/<run>.yaml` (writes
   `flagged_frames.csv`, the frames excluded from the holdup).
4. Run `python scripts/holdup_frames.py configs/local/<run>.yaml`: the mean of
   the per-frame holdup is the result to use. `scripts/quick_holdup.py` (holdup
   of the mean intensity) is only a quick check.

Cross-scatter: with a `scatter` section in the YAML,
`python scripts/scatter_maps.py configs/local/<run>.yaml` writes the maps of both
beds and estimates how much they change the holdup; `holdup_frames.py` then
subtracts them (empty reference - empty map; packed reference and measured
frames - packed map).

Validation runs: a copy of the run YAML with `folders.measurement` set to the
empty (or packed) folder, `frames` and `reference_frames` disjoint (e.g.
701-1350 and 1-700) and a section
`validation: {expected_holdup: 1.0, display_half_range: 0.05}` (0.0 for the
packed bed). Run `artifact_indicators.py` and `holdup_frames.py` on it, then
`python scripts/validate_holdup.py <validation>.yaml`.

## Data rules

- Raw data are never modified: the code only reads them, and `io.write_image`
  refuses to write inside `raw_root`.
- No experimental data in git (`*.tif` is ignored).
- Every parameter goes in a YAML file under `configs/`, none in the code.
- `img_0` (leftover of the previous acquisition) is never read: every frame
  selection starts at `first_valid_frame`.
- Runs are read in blocks of `block_size` frames (float32); time averages are
  accumulated in float64.

## Third-party code

- [RikVolger/3ct-tools](https://github.com/RikVolger/3ct-tools) (MIT): reference
  for the preprocessing steps; adapted code is credited where it is used
  (so far: the settings-file name and layout in `xrayfb.settings`; the dead-line
  map `configs/detector/dead_pixel_lines.yaml`, copied with its licence in
  `configs/detector/LICENSE-3ct-tools`, and the row offset used in
  `xrayfb.dead_pixels`). Do not run
  its readers on raw data: `singlecam_mean` writes `average.tif` into the camera
  folder by default.
- [RikVolger/fluidized-bed-ct](https://github.com/RikVolger/fluidized-bed-ct) and
  [CaTE](https://github.com/RikVolger/CaTE) (GPL-3.0): planned as external
  dependencies for phase 2; their code is not copied into this repository.
