"""Consistency checks of a run before any processing.

For the measurement and its dark, empty and packed references:

- ``settings  data.txt`` VROI and frame rate equal the ``acquisition`` values
  of the YAML (all four folders);
- tube kV and mA of the empty and packed references equal the measurement
  (the two-point holdup needs the same source spectrum and intensity);
- the image height of every camera equals StopLine1 - StartLine1;
- whether every camera has all ``Frames`` frames on disk (reported, not an
  error: runs with acquisition failures are processed up to an explicit stop).
"""

from __future__ import annotations

from dataclasses import dataclass

from xrayfb import io, settings

FOLDER_KEYS = ("measurement", "dark", "empty", "packed")
SAME_TUBES_AS_MEASUREMENT = ("empty", "packed")


@dataclass(frozen=True)
class FolderReport:
    name: str
    settings: settings.AcquisitionSettings
    last_frame: dict[int, int]  # camera -> last frame number on disk
    complete: dict[int, bool]  # camera -> all Frames present


def check_folder(name, folder, cameras, expected, first_valid_frame) -> FolderReport:
    acq = settings.read_settings(folder)
    settings.check_detector(name, acq, expected)
    last, complete = {}, {}
    for camera in cameras:
        cam_folder = io.camera_folder(folder, camera)
        available = io.list_frames(cam_folder)
        first = io.select_frames(available, None, first_valid_frame)[0]
        image = io.read_frame(available[first])
        settings.check_image_rows(f"{name}, camera {camera}", acq, image.shape)
        last[camera] = max(available)
        complete[camera] = settings.is_complete(acq, last[camera])
    return FolderReport(name, acq, last, complete)


def verify_run(cfg) -> dict[str, FolderReport]:
    """Run every check on the folders of ``cfg``; raise on the first inconsistency."""
    reports = {
        key: check_folder(
            key, getattr(cfg, key), cfg.cameras, cfg.acquisition, cfg.first_valid_frame
        )
        for key in FOLDER_KEYS
    }
    for key in SAME_TUBES_AS_MEASUREMENT:
        settings.check_same_tubes(key, reports[key].settings, reports["measurement"].settings)
    return reports


def require_explicit_stop_if_incomplete(cfg, reports: dict[str, FolderReport]) -> None:
    """Refuse ``frames.stop: null`` on a measurement with missing frames."""
    meas = reports["measurement"]
    incomplete = [c for c, ok in meas.complete.items() if not ok]
    if incomplete and cfg.frames.stop is None:
        raise ValueError(
            f"Measurement incomplete in camera(s) {incomplete} (last frames"
            f" {[meas.last_frame[c] for c in incomplete]} of {meas.settings.n_frames}):"
            " set frames.stop in the YAML to the end of the valid part"
        )


def format_report(reports: dict[str, FolderReport]) -> str:
    header = (
        f"{'Folder':<13} {'Date/time':<20} {'kV':<15} {'mA':<15} {'VROI':<9} {'fps':<4}"
        f" {'Frames':<7} Last frame per camera"
    )
    lines = [header]
    for r in reports.values():
        s = r.settings
        kv = "/".join(f"{v:g}" for v in s.tube_kv)
        ma = "/".join(f"{v:g}" for v in s.tube_ma)
        cams = "  ".join(
            f"{c}:{n}{'' if r.complete[c] else ' INCOMPLETE'}" for c, n in r.last_frame.items()
        )
        lines.append(
            f"{r.name:<13} {s.timestamp:%Y-%m-%d %H:%M:%S}  {kv:<15} {ma:<15}"
            f" {s.start_line}-{s.stop_line}  {s.framerate_hz:<4g} {s.n_frames:<7} {cams}"
        )
    return "\n".join(lines)
