"""Loading of run configuration files (YAML).

Every processing parameter lives in a YAML file under ``configs/``; the
code holds no hard-coded experimental values.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from xrayfb.dead_pixels import DeadPixelSettings, parse_dead_pixel_settings
from xrayfb.frame_holdup import HeightBands
from xrayfb.scatter import ScatterConfig
from xrayfb.settings import ExpectedAcquisition


@dataclass(frozen=True)
class FrameRange:
    """Frame numbers ``start, start + step, ...`` below ``stop``.

    ``stop = None`` means "up to the last frame on disk"; it is resolved when
    the folder is read, because the number of frames differs between cameras
    in runs with acquisition failures.
    """

    start: int
    stop: int | None = None
    step: int = 1

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError(f"step must be >= 1, got {self.step}")
        if self.stop is not None and self.stop <= self.start:
            raise ValueError(f"stop ({self.stop}) must be greater than start ({self.start})")

    def resolve(self, last_frame: int) -> range:
        """Frame numbers of this range, with ``stop = None`` set to ``last_frame + 1``."""
        stop = last_frame + 1 if self.stop is None else self.stop
        return range(self.start, stop, self.step)


@dataclass(frozen=True)
class ArtifactConfig:
    """Parameters of the artefact detection (``artifacts`` section of the YAML)."""

    saturation_level: float
    baseline_frames: FrameRange
    max_abs_robust_z: float
    max_excess_fraction: float
    max_abs_row_z: float
    min_row_change_ratio: float
    margin_frames: int
    lag_window_frames: int
    max_lag_frames: int


@dataclass(frozen=True)
class SaveFramesConfig:
    """Optional per-frame holdup stack (``holdup.save_frames``)."""

    frames: FrameRange
    folder: Path


@dataclass(frozen=True)
class HoldupConfig:
    """Parameters of the per-frame holdup (``holdup`` section of the YAML)."""

    min_contrast: float
    intensity_floor: float
    exclude_flagged_frames: bool
    bands: HeightBands
    save_frames: SaveFramesConfig | None = None


@dataclass(frozen=True)
class ValidationConfig:
    """Expected holdup of a validation run (``validation`` section of the YAML)."""

    expected_holdup: float
    display_half_range: float


@dataclass(frozen=True)
class RunConfig:
    raw_root: Path
    output_root: Path
    cameras: tuple[int, ...]
    measurement: Path
    dark: Path
    empty: Path
    packed: Path
    frames: FrameRange
    reference_frames: FrameRange
    first_valid_frame: int
    block_size: int
    acquisition: ExpectedAcquisition
    # None when the YAML has no ``artifacts`` section (only the artefact
    # script needs it).
    artifacts: ArtifactConfig | None = None
    # None when the YAML has no ``dead_pixels`` section (only the scripts that
    # correct dead pixels need it); see xrayfb.dead_pixels.
    dead_pixels: DeadPixelSettings | None = None
    # None when the YAML has no ``holdup`` section (only scripts/holdup_frames.py
    # needs it).
    holdup: HoldupConfig | None = None
    # Only in the YAML of a validation run (scripts/validate_holdup.py).
    validation: ValidationConfig | None = None
    # None when the YAML has no ``scatter`` section (only scripts/scatter_maps.py
    # needs it).
    scatter: ScatterConfig | None = None


def _load_artifacts(section: dict | None, first_valid_frame: int) -> ArtifactConfig | None:
    if section is None:
        return None
    art = ArtifactConfig(
        saturation_level=float(section["saturation_level"]),
        baseline_frames=FrameRange(**section["baseline_frames"]),
        max_abs_robust_z=float(section["max_abs_robust_z"]),
        max_excess_fraction=float(section["max_excess_fraction"]),
        max_abs_row_z=float(section["max_abs_row_z"]),
        min_row_change_ratio=float(section["min_row_change_ratio"]),
        margin_frames=int(section["margin_frames"]),
        lag_window_frames=int(section["lag_window_frames"]),
        max_lag_frames=int(section["max_lag_frames"]),
    )
    if art.baseline_frames.stop is None:
        raise ValueError("artifacts.baseline_frames needs an explicit stop")
    if art.baseline_frames.start < first_valid_frame:
        raise ValueError("artifacts.baseline_frames.start is below first_valid_frame")
    if art.margin_frames < 0 or art.max_lag_frames < 0:
        raise ValueError("artifacts.margin_frames and max_lag_frames must be >= 0")
    if art.lag_window_frames <= 2 * art.max_lag_frames:
        raise ValueError("artifacts.lag_window_frames must exceed 2 * max_lag_frames")
    return art


HOLDUP_KEYS = frozenset(
    {"min_contrast", "intensity_floor", "exclude_flagged_frames", "bands", "save_frames"}
)


def _load_holdup(
    section: dict | None, first_valid_frame: int, raw_root: Path
) -> HoldupConfig | None:
    if section is None:
        return None
    unknown = sorted(set(section) - HOLDUP_KEYS)
    if unknown:
        raise ValueError(f"holdup: unknown keys {unknown}")
    bands = section["bands"]
    unknown = sorted(set(bands) - {"start", "width", "count"})
    if unknown:
        raise ValueError(f"holdup.bands: unknown keys {unknown}")
    exclude = section["exclude_flagged_frames"]
    if not isinstance(exclude, bool):
        raise TypeError("holdup.exclude_flagged_frames must be true or false")
    cfg = HoldupConfig(
        min_contrast=float(section["min_contrast"]),
        intensity_floor=float(section["intensity_floor"]),
        exclude_flagged_frames=exclude,
        bands=HeightBands(
            start=int(bands["start"]), width=int(bands["width"]), count=int(bands["count"])
        ),
        save_frames=_load_save_frames(section.get("save_frames"), first_valid_frame, raw_root),
    )
    if cfg.min_contrast <= 0 or cfg.intensity_floor <= 0:
        raise ValueError("holdup.min_contrast and holdup.intensity_floor must be positive")
    return cfg


def _load_save_frames(
    section: dict | None, first_valid_frame: int, raw_root: Path
) -> SaveFramesConfig | None:
    if section is None:
        return None
    unknown = sorted(set(section) - {"frames", "folder"})
    if unknown:
        raise ValueError(f"holdup.save_frames: unknown keys {unknown}")
    frames = FrameRange(**section["frames"])
    if frames.stop is None:
        # The stack is large (2.4 MB per frame in the small bed): never "up to the end"
        # by default.
        raise ValueError("holdup.save_frames.frames needs an explicit stop")
    if frames.start < first_valid_frame:
        raise ValueError("holdup.save_frames.frames.start is below first_valid_frame")
    folder = Path(section["folder"])
    _require_absolute("holdup.save_frames.folder", folder)
    if folder.resolve().is_relative_to(raw_root.resolve()):
        raise ValueError("holdup.save_frames.folder must not be inside raw_root")
    return SaveFramesConfig(frames=frames, folder=folder)


def _load_validation(section: dict | None) -> ValidationConfig | None:
    if section is None:
        return None
    unknown = sorted(set(section) - {"expected_holdup", "display_half_range"})
    if unknown:
        raise ValueError(f"validation: unknown keys {unknown}")
    cfg = ValidationConfig(
        expected_holdup=float(section["expected_holdup"]),
        display_half_range=float(section["display_half_range"]),
    )
    if cfg.display_half_range <= 0:
        raise ValueError("validation.display_half_range must be positive")
    return cfg


def _load_scatter(section: dict | None, cameras: list[int], raw_root: Path) -> ScatterConfig | None:
    if section is None:
        return None
    beds = {"empty", "packed"}
    keys = beds | {"measurement_map"}
    if set(section) != keys:
        raise ValueError(f"scatter needs exactly the keys {sorted(keys)}, got {sorted(section)}")
    folders = {}
    for bed in sorted(beds):
        if set(section[bed]) != set(cameras):
            raise ValueError(
                f"scatter.{bed} needs one folder per camera {list(cameras)},"
                f" got {list(section[bed])}"
            )
        folders[bed] = {camera: raw_root / section[bed][camera] for camera in cameras}
        for camera, folder in folders[bed].items():
            if not folder.is_dir():
                raise FileNotFoundError(f"scatter.{bed}, camera {camera}: not found: {folder}")
    return ScatterConfig(**folders, measurement_map=section["measurement_map"])


def _require_absolute(name: str, path: Path) -> None:
    """Refuse relative roots.

    A relative root would depend on the working directory. On Windows this
    includes a bare drive such as ``D:``, which means "the current folder of
    drive D", not its root; the root is ``D:\\``.
    """
    if not path.is_absolute():
        raise ValueError(
            f"{name} must be an absolute path, got {str(path)!r}"
            " (on Windows write the drive root with a backslash, e.g. 'D:\\')"
        )


# Top-level keys of a run YAML. Any other key is an error, so that a misspelt
# or misplaced section is not silently ignored.
KNOWN_KEYS = frozenset(
    {
        "raw_root",
        "output_root",
        "cameras",
        "folders",
        "acquisition",
        "first_valid_frame",
        "block_size",
        "frames",
        "reference_frames",
        "artifacts",
        "excluded",
        "dead_pixels",
        "holdup",
        "validation",
        "scatter",
    }
)


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that refuses repeated keys (PyYAML keeps the last one silently)."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"repeated key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_run_yaml(path: Path) -> dict:
    """Parse a run YAML, refusing repeated and unknown top-level keys."""
    with open(path, encoding="utf-8") as fh:
        # _UniqueKeyLoader is a SafeLoader: no arbitrary Python objects.
        cfg = yaml.load(fh, Loader=_UniqueKeyLoader)
    unknown = sorted(set(cfg) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}")
    return cfg


def load_config(path: Path) -> RunConfig:
    """Read a run configuration and check that the referenced folders exist."""
    cfg = read_run_yaml(path)

    raw_root = Path(cfg["raw_root"])
    output_root = Path(cfg["output_root"])
    for name, root in (("raw_root", raw_root), ("output_root", output_root)):
        _require_absolute(name, root)
    if output_root.resolve().is_relative_to(raw_root.resolve()):
        raise ValueError("output_root must not be inside raw_root")

    first_valid_frame = int(cfg["first_valid_frame"])
    block_size = int(cfg["block_size"])
    if first_valid_frame < 0:
        raise ValueError(f"first_valid_frame must be >= 0, got {first_valid_frame}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    acq = cfg["acquisition"]
    acquisition = ExpectedAcquisition(
        start_line=int(acq["vroi"]["start_line"]),
        stop_line=int(acq["vroi"]["stop_line"]),
        framerate_hz=float(acq["framerate_hz"]),
    )

    frames = FrameRange(**cfg["frames"])
    reference_frames = FrameRange(**cfg["reference_frames"])
    for name, rng in (("frames", frames), ("reference_frames", reference_frames)):
        if rng.start < first_valid_frame:
            raise ValueError(
                f"{name}.start ({rng.start}) is below first_valid_frame ({first_valid_frame})"
            )

    def raw(key: str) -> Path:
        folder = raw_root / cfg["folders"][key]
        if not folder.is_dir():
            raise FileNotFoundError(f"{key}: folder not found: {folder}")
        return folder

    return RunConfig(
        raw_root=raw_root,
        output_root=output_root,
        cameras=tuple(cfg["cameras"]),
        measurement=raw("measurement"),
        dark=raw("dark"),
        empty=raw("empty"),
        packed=raw("packed"),
        frames=frames,
        reference_frames=reference_frames,
        first_valid_frame=first_valid_frame,
        block_size=block_size,
        artifacts=_load_artifacts(cfg.get("artifacts"), first_valid_frame),
        dead_pixels=parse_dead_pixel_settings(cfg, Path(path).parent, cfg["cameras"]),
        holdup=_load_holdup(cfg.get("holdup"), first_valid_frame, raw_root),
        validation=_load_validation(cfg.get("validation")),
        scatter=_load_scatter(cfg.get("scatter"), cfg["cameras"], raw_root),
        acquisition=acquisition,
    )
