"""Acquisition settings written by the TU Delft software (``settings  data.txt``).

Each measurement folder holds one settings file next to its ``camera N``
folders; its name is always ``settings  data.txt`` (lower case, two spaces). Every line is ``<key>[:]<spaces>\\t<value>``; most keys end with a
colon, ``TriggerDelay`` does not. Only the fields this project relies on are
interpreted: date/time, tube kV, mA and On/Off, camera On/Off, VROI (StartLine1/StopLine1), Frames
and Framerate. ``Cam Mode`` is read only to check that the VROI lines apply.
Mfc, Pressure, StartLine2/StopLine2 and Ext Exp do not reflect the runs and
are ignored (decision of 2026-12-03); flow rates come from the YAML.

The file name (two spaces) and the key/value layout follow
``read_detector_settings`` in RikVolger/3ct-tools (MIT,
https://github.com/RikVolger/3ct-tools); the code here is written anew.

Conventions verified on the small-bed data: StopLine1 is exclusive, i.e. the
images have StopLine1 - StartLine1 rows (1150 - 360 = 790); ``Frames`` counts
the valid frames, so a complete run has img_0 ... img_<Frames> on disk.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SETTINGS_FILENAME = "settings  data.txt"
N_TUBES = 3
N_CAMERAS = 3
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"  # followed by "_<n>" in the file
SUPPORTED_CAM_MODE = "VROI"


@dataclass(frozen=True)
class AcquisitionSettings:
    """Fields of ``settings  data.txt`` used by the processing."""

    timestamp: datetime
    timestamp_raw: str
    tube_kv: tuple[float, ...]
    tube_ma: tuple[float, ...]
    start_line: int
    stop_line: int
    n_frames: int
    framerate_hz: float
    tube_on: tuple[bool, ...]
    camera_on: tuple[bool, ...]

    @property
    def vroi_rows(self) -> int:
        """Image height in pixels (StopLine1 is exclusive)."""
        return self.stop_line - self.start_line


def parse_lines(text: str) -> dict[str, str]:
    """Split the settings text into a key -> value dict (values as strings).

    Raises:
        ValueError: On a non-empty line without a tab or a repeated key, which
            would mean the file format has changed.
    """
    fields: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if "\t" not in line:
            raise ValueError(f"Line {number} has no tab separator: {line!r}")
        key, value = line.split("\t", 1)
        key = key.strip().rstrip(":").strip()
        if key in fields:
            raise ValueError(f"Repeated key {key!r} on line {number}")
        fields[key] = value.strip()
    return fields


def _number(fields: Mapping[str, str], key: str, kind=float):
    if key not in fields:
        raise KeyError(f"Missing field {key!r} in the settings file")
    try:
        return kind(fields[key])
    except ValueError as err:
        raise ValueError(f"Field {key!r} is not a number: {fields[key]!r}") from err


def _on_off(fields: Mapping[str, str], key: str) -> bool:
    states = {"On": True, "Off": False}
    if key not in fields:
        raise KeyError(f"Missing field {key!r} in the settings file")
    if fields[key] not in states:
        raise ValueError(f"Field {key!r} is neither On nor Off: {fields[key]!r}")
    return states[fields[key]]


def parse_settings(text: str) -> AcquisitionSettings:
    """Interpret the settings text."""
    fields = parse_lines(text)
    cam_mode = fields.get("Cam Mode")
    if cam_mode != SUPPORTED_CAM_MODE:
        raise ValueError(f"Cam Mode {cam_mode!r} not supported (expected {SUPPORTED_CAM_MODE!r})")
    raw_time = fields["Date/time"]
    timestamp = datetime.strptime(raw_time.rsplit("_", 1)[0], TIMESTAMP_FORMAT)
    start, stop = _number(fields, "StartLine1", int), _number(fields, "StopLine1", int)
    if stop <= start:
        raise ValueError(f"StopLine1 ({stop}) must be greater than StartLine1 ({start})")
    return AcquisitionSettings(
        timestamp=timestamp,
        timestamp_raw=raw_time,
        tube_kv=tuple(_number(fields, f"Tube {i} kV") for i in range(1, N_TUBES + 1)),
        tube_ma=tuple(_number(fields, f"Tube {i} mA") for i in range(1, N_TUBES + 1)),
        start_line=start,
        stop_line=stop,
        n_frames=_number(fields, "Frames", int),
        framerate_hz=_number(fields, "Framerate"),
        tube_on=tuple(_on_off(fields, f"Tube {i}") for i in range(1, N_TUBES + 1)),
        camera_on=tuple(_on_off(fields, f"Cam {i}") for i in range(1, N_CAMERAS + 1)),
    )


def find_settings_file(measurement: Path) -> Path:
    """Path of the settings file in a measurement folder.

    The name is always ``settings  data.txt`` (lower case, two spaces) and is
    matched exactly, so the result is the same on Windows and on Linux.
    """
    path = Path(measurement) / SETTINGS_FILENAME
    if not any(p.name == SETTINGS_FILENAME and p.is_file() for p in path.parent.iterdir()):
        raise FileNotFoundError(f"No {SETTINGS_FILENAME!r} in {measurement}")
    return path


def read_settings(measurement: Path) -> AcquisitionSettings:
    """Read the settings file of a measurement folder (read-only)."""
    path = find_settings_file(measurement)
    return parse_settings(path.read_text(encoding="utf-8", errors="strict"))


@dataclass(frozen=True)
class ExpectedAcquisition:
    """Detector settings every folder of a run must have (``acquisition`` in the YAML)."""

    start_line: int
    stop_line: int
    framerate_hz: float


def check_detector(name: str, settings: AcquisitionSettings, expected: ExpectedAcquisition):
    """Raise if VROI or frame rate differ from the values in the YAML."""
    problems = []
    if (settings.start_line, settings.stop_line) != (expected.start_line, expected.stop_line):
        problems.append(
            f"VROI {settings.start_line}-{settings.stop_line},"
            f" expected {expected.start_line}-{expected.stop_line}"
        )
    if settings.framerate_hz != expected.framerate_hz:
        problems.append(
            f"framerate {settings.framerate_hz:g} Hz, expected {expected.framerate_hz:g} Hz"
        )
    if problems:
        raise ValueError(f"{name}: " + "; ".join(problems))


def check_same_tubes(name: str, settings: AcquisitionSettings, measurement: AcquisitionSettings):
    """Raise if tube kV or mA differ from the measurement (needed for empty/packed)."""
    if settings.tube_kv != measurement.tube_kv or settings.tube_ma != measurement.tube_ma:
        raise ValueError(
            f"{name}: tubes {settings.tube_kv} kV / {settings.tube_ma} mA, measurement has"
            f" {measurement.tube_kv} kV / {measurement.tube_ma} mA"
        )


def check_image_rows(name: str, settings: AcquisitionSettings, image_shape: tuple[int, int]):
    """Raise if the image height does not match StopLine1 - StartLine1."""
    if image_shape[0] != settings.vroi_rows:
        raise ValueError(
            f"{name}: images have {image_shape[0]} rows, VROI gives {settings.vroi_rows}"
        )


def is_complete(settings: AcquisitionSettings, last_frame_on_disk: int) -> bool:
    """True if the last img_<n> on disk is the one announced by ``Frames``."""
    if last_frame_on_disk > settings.n_frames:
        raise ValueError(f"Frame {last_frame_on_disk} on disk beyond Frames = {settings.n_frames}")
    return last_frame_on_disk == settings.n_frames
