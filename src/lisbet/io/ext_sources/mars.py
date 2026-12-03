"""MARS multi-annotator data, retaining all humans, rounds, and source behaviors."""

import json
import logging
import re
import zipfile
from pathlib import Path

import numpy as np
import pooch
import xarray as xr
from movement.io import load_poses

from lisbet.io import Record, dump_records

from ._mars_archive import (
    cache_timestamps,
    extract_member,
    file_crc32,
    validate_timestamps,
)
from ._mars_manifest import (
    ANNOTATIONS_HASH,
    ANNOTATIONS_URL,
    RECORDINGS,
    RECORDINGS_HASH,
    RECORDINGS_URL,
    ROUND2_MICE,
)

BEHAVIORS = ("attack", "sniff", "mount", "aggressivemount", "other")
ANNOTATORS = tuple(f"human{i}" for i in range(1, 9))
KEYPOINTS = ("nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail")
CONVERSION_NOTES = (
    "Annotation endpoints are seconds, including integer and scientific notation. "
    "Duration columns and annotation FPS/start/stop headers are ignored for alignment. "
    "video_time is actual elapsed top-view Norpix time relative to the first frame. "
    "Each endpoint maps to the first timestamp at or after it; stopping frames are "
    "inclusive. Out-of-range endpoints are reported and intersected with video bounds; "
    "wholly out-of-range intervals label no frames. Foreground labels are combined "
    "across source channels without removing overlaps. other is the complement of "
    "all foreground labels for each human. Frame coordinates are zero-based; "
    "fps=30 is nominal metadata only. No consensus or train/test split is assigned."
)


def _parse_annotation(text, timestamps, source):
    """Parse the published Bento dialect using timestamps, not header frame counts."""
    lines = text.splitlines(keepends=True)
    stripped = [line.strip() for line in lines]
    if not stripped or stripped[0] != "Bento annotation file":
        raise ValueError(f"{source}: missing Bento annotation header")
    try:
        channels_start = stripped.index("List of channels:")
        behaviors_start = stripped.index("List of annotations:")
        body_start = next(
            i for i, line in enumerate(stripped) if re.fullmatch(r".+?-{10,}", line)
        )
    except (ValueError, StopIteration) as exc:
        raise ValueError(f"{source}: missing channel/behavior sections") from exc
    if not channels_start < behaviors_start < body_start:
        raise ValueError(f"{source}: malformed annotation header")
    channels = set(filter(None, stripped[channels_start + 1 : behaviors_start]))
    behaviors = set(filter(None, stripped[behaviors_start + 1 : body_start]))
    # Some files retain a large unused Bento vocabulary in their headers. Keep
    # it verbatim, but reject unsupported labels if they occur in the body.
    if not channels or not behaviors:
        raise ValueError(f"{source}: missing source channels or vocabulary")

    labels = np.zeros((len(timestamps), len(BEHAVIORS)), dtype=np.int8)
    clipped = []
    channel, behavior = None, None
    awaiting_table_header = False
    for line_number, line in enumerate(stripped[body_start:], start=body_start + 1):
        if not line:
            continue
        context = f"{source}:{line_number}"
        if awaiting_table_header:
            if line.lower().split() != ["start", "stop", "duration"]:
                raise ValueError(f"{context}: expected Start Stop Duration header")
            awaiting_table_header = False
            continue
        if match := re.fullmatch(r"(.+?)-{10,}", line):
            channel = match[1]
            if channel not in channels:
                raise ValueError(f"{context}: undeclared channel {channel}")
            behavior = None
            continue
        if line.startswith(">"):
            behavior = line[1:].strip()
            # aggressivemount occurs in a source body without being declared in
            # that file's vocabulary header. Validate actual labels independently.
            if channel is None or behavior not in BEHAVIORS:
                raise ValueError(f"{context}: unknown behavior {behavior}")
            awaiting_table_header = True
            continue
        fields = line.split()
        if behavior is None or len(fields) != 3:
            raise ValueError(f"{context}: malformed interval {line!r}")
        try:
            start, stop = map(float, fields[:2])
        except ValueError as exc:
            raise ValueError(f"{context}: malformed interval {line!r}") from exc
        if not np.isfinite([start, stop]).all() or start > stop:
            raise ValueError(f"{context}: invalid interval [{start}, {stop}]")

        # Duration values in the source are inconsistent; never infer endpoints
        # or units from them, or from whether a number contains a decimal point.
        for endpoint, value in (("start", start), ("stop", stop)):
            if value < 0 or value > timestamps[-1]:
                clipped.append(
                    {
                        "line": line_number,
                        "channel": channel,
                        "behavior": behavior,
                        "endpoint": endpoint,
                        "seconds": value,
                        "clipped_seconds": float(np.clip(value, 0, timestamps[-1])),
                    }
                )
        if stop < 0 or start > timestamps[-1] or behavior == "other":
            continue
        first, last = np.searchsorted(timestamps, [max(start, 0), stop], side="left")
        last = min(last, len(timestamps) - 1)
        labels[first : last + 1, BEHAVIORS.index(behavior)] = 1

    if awaiting_table_header:
        raise ValueError(f"{source}: missing interval table header")
    labels[:, -1] = ~labels[:, :-1].any(axis=1)
    if clipped:
        logging.warning(
            "%s: clipped %d out-of-range annotation endpoints", source, len(clipped)
        )
    return labels, "".join(lines[:body_start]), clipped


def _annotation_files(annotations_path):
    """Index and validate all 96 files, preserving humans across annotation rounds."""
    root = Path(annotations_path)
    if (root / "cleaned_challenge_annotations").is_dir():
        root = root / "cleaned_challenge_annotations"
    expected = {
        (round_id, mouse): {}
        for round_id, mice in (("round1", RECORDINGS), ("round2", ROUND2_MICE))
        for mouse in mice
    }
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".annot":
            continue
        human_match = re.fullmatch(r"(human[1-8])(_v2)?", path.parent.name)
        mouse_match = re.fullmatch(r"mouse(\d{2})\.annot", path.name, re.IGNORECASE)
        if human_match is None or mouse_match is None:
            raise ValueError(f"Unexpected MARS annotation path: {path}")
        human = human_match[1]
        key = ("round2" if human_match[2] else "round1", f"Mouse{mouse_match[1]}")
        if key not in expected or human in expected[key]:
            raise ValueError(f"Unexpected or duplicate MARS annotation: {path}")
        expected[key][human] = path
    for (round_id, mouse), humans in expected.items():
        missing = set(ANNOTATORS) - humans.keys()
        if missing:
            raise ValueError(
                f"{round_id}/{mouse}: missing annotators {sorted(missing)}"
            )
    return expected


def _load_pose(path, recording_id, recording):
    path = Path(path)
    if (
        path.stat().st_size != recording.pose_size
        or file_crc32(path) != recording.pose_crc32
    ):
        raise ValueError(f"{recording_id}: pose checksum/size mismatch: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        keypoints = np.asarray(raw["keypoints"], dtype=float)
        scores = np.asarray(raw["scores"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{recording_id}: malformed pose arrays") from exc
    if keypoints.shape != (recording.frames, 2, 2, 7):
        raise ValueError(
            f"{recording_id}: expected pose shape ({recording.frames}, 2, 2, 7), "
            f"got {keypoints.shape}"
        )
    if scores.shape != (recording.frames, 2, 7):
        raise ValueError(f"{recording_id}: invalid confidence shape {scores.shape}")
    return load_poses.from_numpy(
        position_array=keypoints.transpose(0, 2, 3, 1),
        confidence_array=scores.transpose(0, 2, 1),
        individual_names=["resident", "intruder"],
        keypoint_names=list(KEYPOINTS),
        fps=None,
        source_software="MARS",
    )


def load_multiannotator(annotations_path, poses_path, timestamps_path):
    """Load MARS's ten recordings and two repeat rounds as twelve LISBET Records.

    Parameters
    ----------
    annotations_path : str or pathlib.Path
        Directory containing ``cleaned_challenge_annotations/`` or its contents.
        All eight ``humanN/`` and ``humanN_v2/`` directories are required.
    poses_path : str or pathlib.Path
        Root of the extracted ``test_1/<recording>/<recording>_pose_top_v1_8.json``
        members. The published pose checksums and frame counts are validated.
    timestamps_path : str or pathlib.Path
        Directory of ``Mouse01.npy`` through ``Mouse10.npy`` timestamp arrays,
        one finite, strictly increasing value in seconds per video/pose frame.
        Arrays are normalized to the first frame. The fetcher creates this cache
        directly from the matching top-view Norpix videos.

    Returns
    -------
    list of lisbet.io.Record
        ``round1/Mouse01`` through ``round1/Mouse10``, plus ``round2/Mouse02``
        and ``round2/Mouse05``. ``target_cls(time, behaviors, annotators)`` retains
        overlaps and human1--human8; no label aggregation or data split is applied.
        Both datasets carry integer ``time`` and elapsed-seconds ``video_time``.
        Raw annotations, headers, provenance, and clipping reports are retained
        in JSON-encoded NetCDF attributes.
    """
    annotation_files = _annotation_files(annotations_path)
    poses = {}
    for mouse, recording in RECORDINGS.items():
        pose = _load_pose(Path(poses_path) / recording.pose_member, mouse, recording)
        times = np.load(Path(timestamps_path) / f"{mouse}.npy", allow_pickle=False)
        times = validate_timestamps(times, pose.sizes["time"], mouse)
        pose = pose.assign_coords(
            time=np.arange(recording.frames),
            video_time=("time", times),
        )
        pose.video_time.attrs.update(units="s", long_name="Elapsed top-view video time")
        pose.attrs.update(fps=30, image_size_px=[1024, 570])
        pose.attrs.update(
            mouse_id=mouse,
            source_recording=recording.source,
            conversion_notes=CONVERSION_NOTES,
            provenance=json.dumps(
                {
                    "annotations_url": ANNOTATIONS_URL,
                    "annotations_hash": ANNOTATIONS_HASH,
                    "recordings_url": RECORDINGS_URL,
                    "recordings_hash": RECORDINGS_HASH,
                    "pose_member": recording.pose_member,
                    "pose_crc32": f"{recording.pose_crc32:08x}",
                    "video_member": recording.video_member,
                    "video_crc32": f"{recording.video_crc32:08x}",
                    "frames": recording.frames,
                    "timing": "Norpix timestamps, relative to first frame",
                },
                sort_keys=True,
            ),
        )
        poses[mouse] = pose

    records = []
    for (round_id, mouse), files in annotation_files.items():
        pose = poses[mouse].copy(deep=False)
        pose.attrs["annotation_round"] = round_id
        arrays, headers, raw_annotations, clipping, sources = [], {}, {}, {}, {}
        for human in ANNOTATORS:
            path = files[human]
            text = path.read_bytes().decode("utf-8-sig")
            labels, header, clipped = _parse_annotation(
                text,
                pose.video_time.values,
                f"{round_id}/{mouse}/{human}",
            )
            arrays.append(labels)
            headers[human] = header
            raw_annotations[human] = text
            clipping[human] = clipped
            sources[human] = path.relative_to(annotations_path).as_posix()
        annotations = xr.Dataset(
            data_vars={
                "target_cls": (
                    ("time", "behaviors", "annotators"),
                    np.stack(arrays, axis=-1),
                )
            },
            coords={
                "time": pose.time,
                "video_time": pose.video_time,
                "behaviors": list(BEHAVIORS),
                "annotators": list(ANNOTATORS),
            },
            attrs={
                **pose.attrs,
                "ds_type": "annotations",
                "source_headers": json.dumps(headers),
                "raw_annotations": json.dumps(raw_annotations),
                "source_annotations": json.dumps(sources),
                "clipped_endpoints": json.dumps(clipping),
            },
        )
        records.append(
            Record(id=f"{round_id}/{mouse}", posetracks=pose, annotations=annotations)
        )
    return records


def fetch_multiannotator(download_path):
    """Fetch, checksum, convert, and save MARS multi-annotator movement records."""
    base = Path(download_path) / "datasets"
    cache = base / ".cache" / "lisbet" / "mars_multiannotator"
    sources = cache / "sources"
    timestamps = cache / "timestamps"
    logging.info("MARS_MultiAnnotator: initial download is approximately 26.6 GB")
    archives = []
    for name, url, checksum in (
        ("annotations.zip", ANNOTATIONS_URL, ANNOTATIONS_HASH),
        ("test_1.zip", RECORDINGS_URL, RECORDINGS_HASH),
    ):
        archives.append(
            pooch.retrieve(
                url=url,
                known_hash=checksum,
                fname=name,
                path=cache,
                progressbar=True,
            )
        )
    with zipfile.ZipFile(archives[0]) as archive:
        for info in archive.infolist():
            if not info.filename.endswith(".annot"):
                continue
            # Only accept the source's known layout; do not extract arbitrary paths.
            if not re.fullmatch(
                r"cleaned_challenge_annotations/human[1-8](?:_v2)?/[Mm]ouse\d{2}\.annot",
                info.filename,
            ):
                raise ValueError(f"Unexpected MARS annotation member: {info.filename}")
            extract_member(archive, info.filename, sources / info.filename)
    _annotation_files(sources)
    with zipfile.ZipFile(archives[1]) as archive:
        for mouse, recording in RECORDINGS.items():
            path = extract_member(
                archive,
                recording.pose_member,
                sources / recording.pose_member,
                size=recording.pose_size,
                crc32=recording.pose_crc32,
            )
            # Check pose frame counts before spending time extracting a video.
            _load_pose(path, mouse, recording)
            cache_timestamps(archive, mouse, recording, timestamps)
    records = load_multiannotator(sources, sources, timestamps)
    dump_records(base / "MARS" / "multi_annotator", records)
