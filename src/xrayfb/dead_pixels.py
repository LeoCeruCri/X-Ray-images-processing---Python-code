"""Correction of the dead pixel lines at the module seams of the detectors.

Each detector is built from modules. Along the seams between modules the
signal is very low or zero, always at the same detector positions:

- single columns, with one list for the part of the detector above the
  horizontal seam (``columns_top``) and another for the part below it
  (``columns_bottom``);
- columns dead over the full height (``columns_full``: the double column
  774-775);
- the horizontal seam itself (detector row 763).

Dead pixels are replaced by linear interpolation between the nearest valid
pixels on either side of the line: across a column line along the row, across
the seam along the column. For a line one pixel wide this is the mean of the
previous and the next pixel.

The line map comes from RikVolger/3ct-tools (MIT, see
``configs/detector/dead_pixel_lines.yaml``); the code here is written anew.
Differences from ``3ct-tools.preprocess.dead_pixels``: lines wider than one
pixel are interpolated linearly (3ct-tools gives both pixels of the double
column the same mean), values are not rounded (images are float32), the seam
may be several rows wide, and the image edges without useful signal are
excluded instead of copied from the next row.

The lines shift by 1-2 px between campaigns. The shifts are set in the run
YAML and checked against the empty-bed mean image
(``verify_line_positions``): the processing stops if the map does not fit.

Orientation: everything works in the raw orientation (rows = VROI =
horizontal position, columns = bed height), as decided on 2026-12-09.

The image edges with very low intensity (``excluded``: the first rows and the
first columns of the raw image) are neither interpolated nor analysed:
``mask_excluded`` sets them to NaN in derived quantities. Raw data are never modified; every function returns a new
array.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

COLUMN_KINDS = ("columns_top", "columns_bottom", "columns_full")
SEAM_KIND = "seam_row"


# --------------------------------------------------------------------------- map


@dataclass(frozen=True)
class CameraLines:
    """Dead columns of one detector, in detector column numbers."""

    columns_top: tuple[int, ...]
    columns_bottom: tuple[int, ...]
    columns_full: tuple[int, ...]


@dataclass(frozen=True)
class DetectorLineMap:
    """Dead lines of the three detectors in detector coordinates.

    Attributes:
        detector_columns: Number of detector columns (image width).
        seam_row: Detector row of the horizontal module seam.
        readout_row_offset: In VROI mode, image row 0 is detector row
            ``start_line - readout_row_offset``.
        cameras: Camera number -> its dead columns.
    """

    detector_columns: int
    seam_row: int
    readout_row_offset: int
    cameras: Mapping[int, CameraLines]


def load_line_map(path: Path) -> DetectorLineMap:
    """Read the dead-line map (``configs/detector/dead_pixel_lines.yaml``)."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cameras = {
        int(cam): CameraLines(**{kind: tuple(int(c) for c in lines[kind]) for kind in COLUMN_KINDS})
        for cam, lines in raw["cameras"].items()
    }
    return DetectorLineMap(
        detector_columns=int(raw["detector_columns"]),
        seam_row=int(raw["seam_row"]),
        readout_row_offset=int(raw["readout_row_offset"]),
        cameras=cameras,
    )


def select_map_columns(
    line_map: DetectorLineMap, selection: Mapping[int, Mapping[str, Iterable[int]]], section: str
) -> dict[int, dict[str, frozenset[int]]]:
    """Validate a camera -> kind -> columns selection of map lines.

    Columns are detector columns as written in the map (before the campaign
    shift). ``section`` names the YAML section in the error messages.

    Raises:
        KeyError: Unknown camera or kind.
        ValueError: A column that is not in the map for that camera and kind.
    """
    out: dict[int, dict[str, frozenset[int]]] = {}
    for cam, kinds in selection.items():
        cam = int(cam)
        if cam not in line_map.cameras:
            raise KeyError(f"dead_pixels.{section}: camera {cam} is not in the line map")
        out[cam] = {}
        for kind, cols in kinds.items():
            if kind not in COLUMN_KINDS:
                raise KeyError(f"dead_pixels.{section}: unknown kind {kind!r} (camera {cam})")
            cols = frozenset(int(c) for c in cols)
            unknown = sorted(cols - set(getattr(line_map.cameras[cam], kind)))
            if unknown:
                raise ValueError(
                    f"dead_pixels.{section}: camera {cam} {kind} has no column {unknown}"
                )
            out[cam][kind] = cols
    return out


def without_absent_lines(
    line_map: DetectorLineMap, absent: Mapping[int, Mapping[str, Iterable[int]]]
) -> DetectorLineMap:
    """Copy of ``line_map`` without the lines that are not dead in a campaign.

    ``absent`` maps camera -> kind (``COLUMN_KINDS``) -> detector columns, as
    written in the map (before the campaign shift).

    Raises:
        KeyError: Unknown camera or kind.
        ValueError: A column that is not in the map for that camera and kind.
    """
    cameras = dict(line_map.cameras)
    for cam, kinds in select_map_columns(line_map, absent, "absent").items():
        lines = {kind: getattr(cameras[cam], kind) for kind in COLUMN_KINDS}
        for kind, cols in kinds.items():
            lines[kind] = tuple(c for c in lines[kind] if c not in cols)
        cameras[cam] = CameraLines(**lines)
    return replace(line_map, cameras=cameras)


def first_detector_row(start_line: int, readout_row_offset: int) -> int:
    """Detector row shown in image row 0 for a VROI starting at ``start_line``.

    Raises:
        ValueError: If ``start_line < readout_row_offset``. 3ct-tools leaves
            that case open (full-frame and top-of-detector VROIs); the offset
            has only been confirmed for start_line = 360.
    """
    if start_line < readout_row_offset:
        raise ValueError(
            f"start_line={start_line} < readout_row_offset={readout_row_offset}: the image-row "
            "offset of this VROI has not been verified"
        )
    return start_line - readout_row_offset


# ------------------------------------------------------------------- run settings


@dataclass(frozen=True)
class LineShifts:
    """Shift (px) of the map lines in one campaign for one camera.

    Positive values move the lines to higher column (or row) numbers.
    """

    columns_top: int = 0
    columns_bottom: int = 0
    columns_full: int = 0
    seam_row: int = 0

    def get(self, kind: str) -> int:
        return getattr(self, kind)


@dataclass(frozen=True)
class CheckSettings:
    """Thresholds of the automatic checks (all dimensionless except px).

    Attributes:
        max_shift: Shifts from -max_shift to +max_shift are tried when the
            line positions are estimated, px.
        max_line_ratio: A mapped line counts as found if every pixel of its
            profile is below this fraction of the value interpolated from its
            neighbours.
        residual_window: Width (px, odd) of the running median used to find
            local minima in the profiles; dips up to (window - 1) / 2 px wide
            are detected. A monotonic profile gives no minimum, however steep.
        residual_tolerance: A profile value more than this fraction below its
            running median is reported as a local minimum.
    """

    max_shift: int
    max_line_ratio: float
    residual_window: int
    residual_tolerance: float

    def __post_init__(self) -> None:
        if self.max_shift < 0:
            raise ValueError("max_shift must be >= 0")
        if not 0 < self.max_line_ratio < 1:
            raise ValueError("max_line_ratio must be between 0 and 1")
        if self.residual_window < 3 or self.residual_window % 2 == 0:
            raise ValueError("residual_window must be an odd number >= 3")
        if not 0 < self.residual_tolerance < 1:
            raise ValueError("residual_tolerance must be between 0 and 1")


@dataclass(frozen=True)
class DeadPixelSettings:
    """Dead-pixel and row-exclusion settings of one run (from its YAML)."""

    line_map: DetectorLineMap
    shifts: Mapping[int, LineShifts]
    seam_half_width: int
    excluded_rows: range
    excluded_columns: range
    check: CheckSettings
    # Map lines that are interpolated but too faint for the position check:
    # camera -> kind -> detector columns (before the shift).
    faint: Mapping[int, Mapping[str, frozenset[int]]] = field(default_factory=dict)

    def layout(
        self,
        camera: int,
        image_shape: tuple[int, int],
        start_line: int,
        shifts: LineShifts | None = None,
    ) -> LineLayout:
        """Image positions of the dead lines of ``camera`` (configured shifts by default)."""
        return build_layout(
            self.line_map,
            camera,
            image_shape,
            start_line,
            self.shifts[camera] if shifts is None else shifts,
            self.seam_half_width,
            self.excluded_rows,
            self.excluded_columns,
            self.faint.get(camera, {}),
        )


# Keys of the dead_pixels section; any other key is an error.
DEAD_PIXEL_KEYS = frozenset({"line_map", "shifts", "absent", "faint", "seam_half_width", "check"})


def _require_known_keys(section: str, values: Mapping, known: Iterable[str]) -> None:
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise KeyError(f"{section}: unknown keys {unknown} (expected some of {sorted(known)})")


def parse_dead_pixel_settings(
    cfg: Mapping, config_dir: Path, cameras: Iterable[int]
) -> DeadPixelSettings | None:
    """Build the settings from the ``dead_pixels`` and ``excluded`` sections.

    Called by ``xrayfb.config.load_config`` with the parsed run YAML. Returns
    None when the YAML has no ``dead_pixels`` section (only the scripts that
    correct dead pixels need it); ``excluded`` is then required.

    ``dead_pixels.line_map`` is resolved relative to ``config_dir`` (the folder
    of the run YAML), so it does not depend on the working directory; an
    absolute path is also accepted. Every camera in ``cameras`` needs shifts.
    """
    dp = cfg.get("dead_pixels")
    if dp is None:
        return None
    if "excluded" not in cfg:
        raise KeyError("A run YAML with dead_pixels also needs excluded")
    _require_known_keys("dead_pixels", dp, DEAD_PIXEL_KEYS)
    _require_known_keys("excluded", cfg["excluded"], {"rows", "columns"})
    # Lines of the published map that are not dead in this campaign.
    absent = {int(cam): kinds for cam, kinds in (dp.get("absent") or {}).items()}
    line_map = without_absent_lines(load_line_map(Path(config_dir) / dp["line_map"]), absent)
    # Lines interpolated but left out of the position check (too faint).
    faint = select_map_columns(line_map, dp.get("faint") or {}, "faint")
    for cam, kinds in faint.items():
        for kind, cols in kinds.items():
            if set(getattr(line_map.cameras[cam], kind)) <= cols:
                raise ValueError(
                    f"dead_pixels.faint: camera {cam} {kind} would have no line left to check"
                )

    shifts = {
        int(cam): LineShifts(**{k: int(v) for k, v in s.items()}) for cam, s in dp["shifts"].items()
    }
    for cam in cameras:
        if cam not in shifts:
            raise KeyError(f"dead_pixels.shifts has no entry for camera {cam}")
        if cam not in line_map.cameras:
            raise KeyError(f"The line map has no entry for camera {cam}")

    seam_half_width = int(dp["seam_half_width"])
    if seam_half_width < 0:
        raise ValueError("seam_half_width must be >= 0")

    excluded = {}
    for axis in ("rows", "columns"):
        ex = cfg["excluded"][axis]
        excluded[axis] = range(int(ex["start"]), int(ex["stop"]))
        if excluded[axis].start != 0:
            raise ValueError(f"excluded {axis} must start at 0 (edge of the raw image)")

    return DeadPixelSettings(
        line_map=line_map,
        shifts=shifts,
        seam_half_width=seam_half_width,
        excluded_rows=excluded["rows"],
        excluded_columns=excluded["columns"],
        faint=faint,
        check=CheckSettings(**dp["check"]),
    )


# ------------------------------------------------------------------------- layout


@dataclass(frozen=True)
class LineSegment:
    """A run of adjacent dead pixels, interpolated across the run.

    For ``axis = 1`` (column line) the dead columns ``first..last`` are
    interpolated from columns ``first - 1`` and ``last + 1`` in the rows
    ``span``. For ``axis = 0`` (seam) the dead rows ``first..last`` are
    interpolated from rows ``first - 1`` and ``last + 1`` in the columns
    ``span``.
    """

    axis: int
    first: int
    last: int
    span: range
    label: str


@dataclass(frozen=True)
class LineLayout:
    """Image positions of the dead lines of one camera for one VROI.

    Attributes:
        shape: Image shape (rows, cols).
        excluded_rows, excluded_columns: First rows and columns of the image,
            neither interpolated nor analysed.
        top_rows, bottom_rows: Analysed rows above and below the seam band.
        seam_rows: Image rows of the seam band (empty if the seam lies outside
            the analysed rows).
        lines: Map lines checked per kind (``COLUMN_KINDS``), as image columns
            after the shift, each line a tuple of adjacent columns. Faint
            columns are left out.
        corrected: Like ``lines`` but including the faint columns: what is
            interpolated.
        segments: What ``correct_dead_lines`` interpolates, in order: column
            segments first, then the seam (so the seam is interpolated from
            rows whose dead columns are already corrected).
    """

    shape: tuple[int, int]
    excluded_rows: range
    excluded_columns: range
    top_rows: range
    bottom_rows: range
    seam_rows: range
    lines: Mapping[str, tuple[tuple[int, ...], ...]]
    corrected: Mapping[str, tuple[tuple[int, ...], ...]]
    segments: tuple[LineSegment, ...] = field(repr=False)

    @property
    def analysed_columns(self) -> range:
        return range(self.excluded_columns.stop, self.shape[1])

    def rows_of(self, kind: str) -> range | tuple[range, range]:
        """Rows in which the lines of ``kind`` are dead (excluding the seam band)."""
        if kind == "columns_top":
            return self.top_rows
        if kind == "columns_bottom":
            return self.bottom_rows
        return (self.top_rows, self.bottom_rows)


def _runs(columns: Iterable[int]) -> list[tuple[int, ...]]:
    """Group sorted, unique column numbers into runs of adjacent columns."""
    runs: list[list[int]] = []
    for c in sorted(set(columns)):
        if runs and c == runs[-1][-1] + 1:
            runs[-1].append(c)
        else:
            runs.append([c])
    return [tuple(r) for r in runs]


def build_layout(
    line_map: DetectorLineMap,
    camera: int,
    image_shape: tuple[int, int],
    start_line: int,
    shifts: LineShifts,
    seam_half_width: int,
    excluded_rows: range,
    excluded_columns: range = range(0),
    faint_columns: Mapping[str, Iterable[int]] | None = None,
) -> LineLayout:
    """Place the dead lines of ``camera`` in an image of ``image_shape``.

    Raises:
        ValueError: If the image width does not match the detector, a line or
            its interpolation neighbours fall outside the image, or the seam
            band is only partly inside the analysed rows.
    """
    n_rows, n_cols = image_shape
    if n_cols != line_map.detector_columns:
        raise ValueError(f"Image has {n_cols} columns, detector map {line_map.detector_columns}")
    first_analysed = excluded_rows.stop
    if first_analysed >= n_rows:
        raise ValueError("excluded rows cover the whole image")
    if excluded_columns.stop >= n_cols:
        raise ValueError("excluded columns cover the whole image")

    # Seam band in image rows.
    centre = line_map.seam_row - first_detector_row(start_line, line_map.readout_row_offset)
    centre += shifts.seam_row
    band = range(centre - seam_half_width, centre + seam_half_width + 1)
    if band.stop - 1 < first_analysed:  # seam above the analysed rows
        top_rows, seam_rows, bottom_rows = (
            range(first_analysed, first_analysed),
            range(0),
            range(first_analysed, n_rows),
        )
    elif band.start >= n_rows:  # seam below the image
        top_rows, seam_rows, bottom_rows = (
            range(first_analysed, n_rows),
            range(0),
            range(n_rows, n_rows),
        )
    elif band.start - 1 >= first_analysed and band.stop < n_rows:
        top_rows, seam_rows, bottom_rows = (
            range(first_analysed, band.start),
            band,
            range(band.stop, n_rows),
        )
    else:
        raise ValueError(
            f"Seam band (image rows {band.start}-{band.stop - 1}) is only partly inside the "
            f"analysed rows {first_analysed}-{n_rows - 1}; it cannot be interpolated"
        )

    cam = line_map.cameras[camera]
    faint_columns = {kind: set(cols) for kind, cols in (faint_columns or {}).items()}
    corrected = {
        kind: tuple(_runs(c + shifts.get(kind) for c in getattr(cam, kind)))
        for kind in COLUMN_KINDS
    }
    lines = {
        kind: tuple(
            _runs(
                c + shifts.get(kind)
                for c in getattr(cam, kind)
                if c not in faint_columns.get(kind, ())
            )
        )
        for kind in COLUMN_KINDS
    }
    for kind, runs in corrected.items():
        for run in runs:
            if run[0] - 1 < excluded_columns.stop or run[-1] + 1 >= n_cols:
                raise ValueError(f"{kind} line {run} has no neighbour inside the image")

    segments: list[LineSegment] = []
    # Top and bottom part separately: the full-height columns join each part, and
    # lines that touch (in either part) are merged into one segment.
    for part, rows, kinds in (
        ("top", top_rows, ("columns_top", "columns_full")),
        ("bottom", bottom_rows, ("columns_bottom", "columns_full")),
    ):
        if len(rows) == 0:
            continue
        cols = [c for kind in kinds for run in corrected[kind] for c in run]
        for run in _runs(cols):
            label = f"{part} col {run[0]}" + (f"-{run[-1]}" if len(run) > 1 else "")
            segments.append(LineSegment(axis=1, first=run[0], last=run[-1], span=rows, label=label))
    if len(seam_rows):
        segments.append(
            LineSegment(
                axis=0,
                first=seam_rows.start,
                last=seam_rows.stop - 1,
                span=range(excluded_columns.stop, n_cols),
                label=f"seam rows {seam_rows.start}-{seam_rows.stop - 1}",
            )
        )
    return LineLayout(
        shape=(n_rows, n_cols),
        excluded_rows=excluded_rows,
        excluded_columns=excluded_columns,
        top_rows=top_rows,
        bottom_rows=bottom_rows,
        seam_rows=seam_rows,
        lines=lines,
        corrected=corrected,
        segments=tuple(segments),
    )


# ---------------------------------------------------------------------- correction


def _interpolation_weights(n_dead: int) -> np.ndarray:
    """Weight of the far neighbour for each of ``n_dead`` pixels (linear interpolation)."""
    return np.arange(1, n_dead + 1) / (n_dead + 1)


def correct_dead_lines(image: np.ndarray, layout: LineLayout) -> np.ndarray:
    """Interpolate every dead line of ``layout``; return a new array.

    Works on one image (rows, cols) or a stack (n_frames, rows, cols). The
    interpolation is linear in the intensities, so correcting a time-averaged
    image gives the same result as averaging corrected frames. Excluded rows
    are copied unchanged.
    """
    if image.shape[-2:] != layout.shape:
        raise ValueError(f"Image shape {image.shape[-2:]} does not match layout {layout.shape}")
    out = np.array(image, dtype=np.result_type(image.dtype, np.float32), copy=True)
    for seg in layout.segments:
        w = _interpolation_weights(seg.last - seg.first + 1)
        span = slice(seg.span.start, seg.span.stop)
        dead = slice(seg.first, seg.last + 1)
        if seg.axis == 1:
            before = out[..., span, seg.first - 1, None]
            after = out[..., span, seg.last + 1, None]
            out[..., span, dead] = before * (1 - w) + after * w
        else:
            before = out[..., seg.first - 1, None, span]
            after = out[..., seg.last + 1, None, span]
            out[..., dead, span] = before * (1 - w)[:, None] + after * w[:, None]
    return out


def analysis_mask(layout: LineLayout) -> np.ndarray:
    """Boolean image, False in the excluded rows and columns."""
    mask = np.ones(layout.shape, dtype=bool)
    mask[: layout.excluded_rows.stop, :] = False
    mask[:, : layout.excluded_columns.stop] = False
    return mask


def mask_excluded(image: np.ndarray, layout: LineLayout) -> np.ndarray:
    """Copy of a derived image (e.g. holdup) with NaN in the excluded rows and columns."""
    out = np.array(image, dtype=np.result_type(image.dtype, np.float32), copy=True)
    out[..., ~analysis_mask(layout)] = np.nan
    return out


# -------------------------------------------------------------------------- checks


class DeadPixelMapError(ValueError):
    """The dead-line map does not fit the image."""


def column_profile(
    image: np.ndarray, rows: range | Iterable[range], excluded_columns: range = range(0)
) -> np.ndarray:
    """Median over ``rows`` of each column of a 2D image; NaN in ``excluded_columns``."""
    rows = [rows] if isinstance(rows, range) else list(rows)
    index = np.concatenate([np.arange(r.start, r.stop) for r in rows])
    if index.size == 0:
        raise ValueError("No rows for the column profile")
    profile = np.median(image[index, :], axis=0).astype(np.float64)
    profile[: excluded_columns.stop] = np.nan
    return profile


def row_profile(image: np.ndarray, layout: LineLayout) -> np.ndarray:
    """Median over the analysed columns of each row; NaN in the excluded rows."""
    profile = np.median(image[:, layout.excluded_columns.stop :], axis=1).astype(np.float64)
    profile[: layout.excluded_rows.stop] = np.nan
    return profile


def line_ratio(profile: np.ndarray, first: int, last: int) -> float:
    """Largest ratio, within ``first..last``, of the profile to its interpolation.

    1 for a line that is not there; close to 0 for a dead line. Neighbours
    outside the profile give NaN.
    """
    if first - 1 < 0 or last + 1 >= profile.size:
        return float("nan")
    w = _interpolation_weights(last - first + 1)
    expected = profile[first - 1] * (1 - w) + profile[last + 1] * w
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.max(profile[first : last + 1] / expected))


@dataclass(frozen=True)
class KindCheck:
    """Position check of one kind of line (``COLUMN_KINDS`` or ``SEAM_KIND``)."""

    kind: str
    configured_shift: int
    best_shift: int
    score_by_shift: Mapping[int, float]
    ratios: Mapping[str, float]
    max_line_ratio: float

    @property
    def missing_lines(self) -> list[str]:
        """Lines whose ratio at the configured position is not below the threshold."""
        return [k for k, r in self.ratios.items() if not r < self.max_line_ratio]

    @property
    def ok(self) -> bool:
        return self.best_shift == self.configured_shift and not self.missing_lines


def _kind_ratios(image: np.ndarray, layout: LineLayout, kind: str) -> dict[str, float]:
    """Line ratio of every line of ``kind`` at the positions of ``layout``."""
    if kind == SEAM_KIND:
        if not len(layout.seam_rows):
            return {}
        profile = row_profile(image, layout)
        r = layout.seam_rows
        return {f"rows {r.start}-{r.stop - 1}": line_ratio(profile, r.start, r.stop - 1)}
    rows = layout.rows_of(kind)
    parts = [p for p in ([rows] if isinstance(rows, range) else rows) if len(p)]
    if not parts:
        return {}
    profile = column_profile(image, parts, layout.excluded_columns)
    return {
        f"col {run[0]}" + (f"-{run[-1]}" if len(run) > 1 else ""): line_ratio(
            profile, run[0], run[-1]
        )
        for run in layout.lines[kind]
    }


def check_kind(
    image: np.ndarray, settings: DeadPixelSettings, camera: int, start_line: int, kind: str
) -> KindCheck:
    """Estimate the shift of one kind of line and check its configured position.

    Every shift in ``[-max_shift, max_shift]`` is tried for this kind (the other
    kinds keep their configured shifts); the best one has the lowest median
    line ratio.
    """
    configured = settings.shifts[camera]
    scores = {}
    for s in range(-settings.check.max_shift, settings.check.max_shift + 1):
        try:
            layout = settings.layout(
                camera, image.shape, start_line, replace(configured, **{kind: s})
            )
        except ValueError:  # this shift puts a line or the seam outside the image
            continue
        ratios = list(_kind_ratios(image, layout, kind).values())
        scores[s] = float(np.nanmedian(ratios)) if ratios else float("nan")
    finite = {s: v for s, v in scores.items() if np.isfinite(v)}
    if not finite:
        raise DeadPixelMapError(f"camera {camera}, {kind}: no valid position to check")
    best = min(finite, key=finite.get)
    ratios = _kind_ratios(image, settings.layout(camera, image.shape, start_line), kind)
    return KindCheck(
        kind=kind,
        configured_shift=configured.get(kind),
        best_shift=best,
        score_by_shift=scores,
        ratios=ratios,
        max_line_ratio=settings.check.max_line_ratio,
    )


def check_line_positions(
    empty_mean: np.ndarray, settings: DeadPixelSettings, camera: int, start_line: int
) -> list[KindCheck]:
    """Check every kind of line of ``camera`` on a dark-corrected empty-bed mean image."""
    return [
        check_kind(empty_mean, settings, camera, start_line, kind)
        for kind in (*COLUMN_KINDS, SEAM_KIND)
    ]


def format_checks(camera: int, checks: list[KindCheck]) -> str:
    """Readable report of ``check_line_positions``."""
    lines = [f"Camera {camera}: dead-line positions"]
    for c in checks:
        status = "OK" if c.ok else "FAIL"
        lines.append(
            f"  {c.kind:15s} configured shift {c.configured_shift:+d}, best {c.best_shift:+d}  [{status}]"
        )
        scores = ", ".join(f"{s:+d}: {v:.3f}" for s, v in sorted(c.score_by_shift.items()))
        lines.append(f"    median ratio by shift: {scores}")
        if c.ratios:
            worst = max(c.ratios.values())
            lines.append(
                f"    worst line ratio at configured shift: {worst:.3f} (limit {c.max_line_ratio})"
            )
        if c.ratios:
            each = ", ".join(f"{k.removeprefix('col ')}: {v:.2f}" for k, v in c.ratios.items())
            lines.append(f"    line ratios at configured shift: {each}")
        if c.missing_lines and len(c.missing_lines) == len(c.ratios):
            lines.append(f"    none of the {len(c.ratios)} lines found at the configured position")
        elif c.missing_lines:
            lines.append(f"    not found at configured position: {', '.join(c.missing_lines)}")
    return "\n".join(lines)


def verify_line_positions(
    empty_mean: np.ndarray, settings: DeadPixelSettings, camera: int, start_line: int
) -> list[KindCheck]:
    """Like ``check_line_positions``, but raise if any kind of line does not fit.

    Raises:
        DeadPixelMapError: With the full report, if a configured shift differs
            from the estimated one or a mapped line is not dark enough.
    """
    checks = check_line_positions(empty_mean, settings, camera, start_line)
    if not all(c.ok for c in checks):
        raise DeadPixelMapError(
            format_checks(camera, checks)
            + "\nSet dead_pixels.shifts in the run YAML (see scripts/check_dead_pixels.py)."
        )
    return checks


def local_minima(profile: np.ndarray, window: int, tolerance: float) -> dict[int, float]:
    """Positions where ``profile`` dips more than ``tolerance`` below its running median.

    Returns position -> profile / running median. NaN entries (excluded edges)
    are ignored, and so are the ``window // 2`` positions at each end, where
    the running median is one-sided.
    """
    valid = np.isfinite(profile)
    filled = np.where(valid, profile, np.nanmedian(profile))
    baseline = ndimage.median_filter(filled, size=window, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = filled / baseline
    half = window // 2
    usable = valid.copy()
    usable[:half] = usable[-half:] = False
    # Stay away from the excluded edges as well: their low values bias the median.
    invalid_idx = np.flatnonzero(~valid)
    for i in invalid_idx:
        usable[max(i - half, 0) : i + half + 1] = False
    hits = np.flatnonzero(usable & (ratio < 1 - tolerance))
    return {int(i): float(ratio[i]) for i in hits}


@dataclass(frozen=True)
class ResidualReport:
    """Local minima left in the profiles of an image."""

    columns_top: Mapping[int, float]
    columns_bottom: Mapping[int, float]
    rows: Mapping[int, float]

    @property
    def ok(self) -> bool:
        return not (self.columns_top or self.columns_bottom or self.rows)


def residual_minima(image: np.ndarray, layout: LineLayout, check: CheckSettings) -> ResidualReport:
    """Local minima of the column profiles (top and bottom part) and the row profile.

    On a corrected empty-bed image there should be none: a minimum marks a
    line that the map misses, or one that is not fully corrected.
    """
    w, tol = check.residual_window, check.residual_tolerance
    top = (
        local_minima(column_profile(image, layout.top_rows, layout.excluded_columns), w, tol)
        if len(layout.top_rows)
        else {}
    )
    bottom = (
        local_minima(column_profile(image, layout.bottom_rows, layout.excluded_columns), w, tol)
        if len(layout.bottom_rows)
        else {}
    )
    return ResidualReport(
        columns_top=top,
        columns_bottom=bottom,
        rows=local_minima(row_profile(image, layout), w, tol),
    )


def mapped_columns(layout: LineLayout, part: str) -> set[int]:
    """Image columns interpolated in ``part`` ('top' or 'bottom'), faint ones included."""
    kinds = ("columns_top", "columns_full") if part == "top" else ("columns_bottom", "columns_full")
    return {c for kind in kinds for run in layout.corrected[kind] for c in run}
