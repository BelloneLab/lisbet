"""MARS annotation alignment, metadata, acquisition, and movement round trips."""

import argparse
import json
import os
import struct
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pooch
import pytest
import xarray as xr

from lisbet import hub
from lisbet.cli.commands.fetch import configure_fetch_dataset_parser
from lisbet.io import dump_records, load_records
from lisbet.io.ext_sources import _mars_archive as archive_io
from lisbet.io.ext_sources import mars


def annotation(body, *, fps="30", stop="99999", extra_vocabulary=""):
    return (
        "Bento annotation file\nMovie file(s): Mouse_Top.seq\n\n"
        "Stimulus name: \nAnnotation start frame: 1\n"
        f"Annotation stop frame: {stop}\nAnnotation framerate: {fps}\n\n"
        "List of channels:\nCh1\nCh2\n\nList of annotations:\n"
        "attack\nsniff\nmount\naggressivemount\nother\n"
        f"{extra_vocabulary}\nCh1----------\n{body}"
    )


def parse(body, timestamps=(0, 0.03, 0.08, 0.1, 0.19, 0.2), **headers):
    return mars._parse_annotation(
        annotation(body, **headers),
        np.asarray(timestamps),
        "round1/Mouse01/human1",
    )


def test_interval_boundaries_are_ceil_and_inclusive():
    labels, _, _ = parse(
        ">attack\nStart Stop Duration\n0.031 0.09 10000\n"
        ">sniff\nStart Stop Duration\n0.03 0.08 -1\n"
        ">mount\nStart Stop Duration\n0.1 0.1 0\n"
    )
    np.testing.assert_array_equal(labels[:, 0], [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(labels[:, 1], [0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(labels[:, 2], [0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(labels[:, -1], [1, 0, 0, 0, 1, 1])


def test_overlaps_across_channels_and_source_other_do_not_mask_foreground():
    labels, _, _ = parse(
        ">attack\nStart Stop Duration\n0 0.1 ignored\n"
        "Ch2----------\n>sniff\nStart Stop Duration\n0.08 0.19 0\n"
        ">aggressivemount\nStart Stop Duration\n0.1 0.1 0\n"
        ">other\nStart Stop Duration\n0 0.2 0\n"
    )
    np.testing.assert_array_equal(labels[3], [1, 1, 0, 1, 0])
    np.testing.assert_array_equal(labels[:, -1], [0, 0, 0, 0, 0, 1])


def test_seconds_include_integers_and_scientific_notation_and_ignore_headers():
    body = (
        ">attack\nStart Stop Duration\n1 2 999\n"
        ">sniff\nStart Stop Duration\n1e-1 5E-1 NaN\n"
    )
    times = [0, 0.1, 0.5, 1, 2, 3]
    normal, _, _ = parse(body, times)
    inconsistent, header, _ = parse(
        body, times, fps="20", stop="6.165667e+02", extra_vocabulary="groom\nbite"
    )
    np.testing.assert_array_equal(normal, inconsistent)
    np.testing.assert_array_equal(normal[:, 0], [0, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(normal[:, 1], [0, 1, 1, 0, 0, 0])
    assert "Annotation framerate: 20" in header
    assert "groom\nbite" in header


def test_clipping_is_reported_and_outside_intervals_add_no_labels(caplog):
    labels, _, clipped = parse(
        ">attack\nStart Stop Duration\n-1 0.03 0\n0.19 4 0\n"
        ">sniff\nStart Stop Duration\n-2 -1 0\n3 4 0\n"
    )
    np.testing.assert_array_equal(labels[:, 0], [1, 1, 0, 0, 1, 1])
    assert not labels[:, 1].any()
    assert len(clipped) == 6
    assert "clipped 6" in caplog.text
    assert clipped[0]["seconds"] == -1
    assert clipped[0]["clipped_seconds"] == 0


@pytest.mark.parametrize(
    "body",
    [
        ">attack\nStart Stop Duration\n0.1 0.03 0\n",
        ">attack\nStart Stop Duration\nNaN 0.1 0\n",
        ">attack\nStart Stop Duration\n0 inf 0\n",
        ">attack\nStart Stop Duration\nbroken 0.1 0\n",
        ">attack\nStart Stop Duration\n0 0.1\n",
        ">attack\nwrong table header\n",
        ">attack\n",
        ">unrecognized\nStart Stop Duration\n0 0.1 0\n",
        "Ch3----------\n>sniff\nStart Stop Duration\n0 0.1 0\n",
        "0 0.1 0\n",
    ],
)
def test_malformed_annotations_name_the_source(body):
    with pytest.raises(ValueError, match="round1/Mouse01/human1"):
        parse(body)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not Bento",
        "Bento annotation file\n",
        "Bento annotation file\nList of annotations:\nCh1----------\n",
    ],
)
def test_missing_headers_are_rejected(text):
    with pytest.raises(ValueError, match="Mouse01"):
        mars._parse_annotation(text, np.array([0, 0.03]), "Mouse01")


def test_empty_annotation_is_all_background():
    labels, _, _ = parse("")
    assert not labels[:, :-1].any()
    assert labels[:, -1].all()


def test_source_behavior_missing_from_header_is_preserved():
    text = annotation(">aggressivemount\nStart Stop Duration\n0 0.1 0\n").replace(
        "aggressivemount\n", "", 1
    )
    labels, header, _ = mars._parse_annotation(text, np.array([0, 0.1]), "Mouse10")
    assert "aggressivemount" not in header
    np.testing.assert_array_equal(labels[:, 3], [1, 1])


@pytest.fixture
def source_data(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    timestamps = tmp_path / "timestamps"
    timestamps.mkdir()
    times = np.array([0, 0.03, 0.08, 0.1, 0.19, 0.2])
    keypoints = np.arange(6 * 2 * 2 * 7, dtype=float).reshape(6, 2, 2, 7)
    scores = np.linspace(0.1, 0.9, 6 * 2 * 7).reshape(6, 2, 7)
    data = json.dumps(
        {"keypoints": keypoints.tolist(), "scores": scores.tolist()}
    ).encode()
    recordings = {}
    # A minimal real SEQ, shared by the synthetic recordings in fetch tests.
    video = bytearray(1024)
    struct.pack_into("<I", video, 0, 0xFEED)
    struct.pack_into("<II", video, 28, 3, 1024)
    struct.pack_into("<9I", video, 548, 1, 1, 8, 8, 1, 102, 6, 0, 9)
    for micros in np.rint(times * 1_000_000).astype(int):
        seconds, remainder = divmod(int(micros), 1_000_000)
        millis, micros = divmod(remainder, 1000)
        video.extend(
            struct.pack("<I", 5)
            + b"x"
            + struct.pack("<IHH", seconds, millis, micros)
            + bytes(8)
        )

    for mouse, original in mars.RECORDINGS.items():
        recording = replace(
            original,
            frames=6,
            pose_size=len(data),
            pose_crc32=zlib.crc32(data),
            video_size=len(video),
            video_crc32=zlib.crc32(video),
        )
        recordings[mouse] = recording
        path = sources / recording.pose_member
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        np.save(timestamps / f"{mouse}.npy", times)
        for round_id in (1, 2) if mouse in mars.ROUND2_MICE else (1,):
            for human in mars.ANNOTATORS:
                folder = human + ("_v2" if round_id == 2 else "")
                path = (
                    sources
                    / "cleaned_challenge_annotations"
                    / folder
                    / f"{mouse.lower()}.annot"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                behavior = (
                    "mount"
                    if round_id == 2
                    else "attack"
                    if human == "human1"
                    else "sniff"
                )
                body = f">{behavior}\nStart Stop Duration\n0.03 0.1 9999\n"
                if human == "human1" and round_id == 1:
                    body += ">sniff\nStart Stop Duration\n0.08 0.19 0\n"
                path.write_text(annotation(body), encoding="utf-8")
    monkeypatch.setattr(mars, "RECORDINGS", recordings)
    return sources, timestamps, keypoints, scores, times, bytes(video)


def test_loader_preserves_poses_vocabulary_humans_rounds_and_provenance(source_data):
    sources, timestamps, keypoints, scores, times, _ = source_data
    records = mars.load_multiannotator(sources, sources, timestamps)
    assert len(records) == 12
    assert [r.id for r in records] == [f"round1/Mouse{i:02}" for i in range(1, 11)] + [
        "round2/Mouse02",
        "round2/Mouse05",
    ]
    for record in records:
        pose, annotations = record.posetracks, record.annotations
        np.testing.assert_array_equal(
            pose.position.transpose("time", "individuals", "space", "keypoints"),
            keypoints,
        )
        np.testing.assert_array_equal(
            pose.confidence.transpose("time", "individuals", "keypoints"), scores
        )
        assert pose.individuals.values.tolist() == ["resident", "intruder"]
        assert pose.keypoints.values.tolist() == list(mars.KEYPOINTS)
        assert pose.attrs["fps"] == 30
        assert pose.time.dtype.kind == "i"
        np.testing.assert_array_equal(pose.time, np.arange(6))
        np.testing.assert_array_equal(pose.video_time, times)
        np.testing.assert_array_equal(annotations.video_time, times)
        assert annotations.target_cls.dims == ("time", "behaviors", "annotators")
        assert annotations.behaviors.values.tolist() == list(mars.BEHAVIORS)
        assert annotations.annotators.values.tolist() == list(mars.ANNOTATORS)
        assert pose.attrs["annotation_round"] == record.id.split("/")[0]
        assert annotations.attrs["annotation_round"] == pose.attrs["annotation_round"]
        assert json.loads(pose.attrs["provenance"])["frames"] == 6
        for field in (
            "raw_annotations",
            "source_headers",
            "source_annotations",
            "clipped_endpoints",
        ):
            assert set(json.loads(annotations.attrs[field])) == set(mars.ANNOTATORS)
    assert records[0].annotations.target_cls.sel(
        time=2, annotators="human1"
    ).values.tolist() == [1, 1, 0, 0, 0]
    assert (
        records[-1].annotations.target_cls.sel(
            time=2, annotators="human1", behaviors="mount"
        )
        == 1
    )


def test_netcdf_roundtrip_is_lossless_and_round_human_selection_works(
    source_data, tmp_path
):
    sources, timestamps, *_ = source_data
    records = mars.load_multiannotator(sources, sources, timestamps)
    # movement 0.0.23 may emit None metadata, which NetCDF cannot encode.
    # Explicitly exercise the compatibility case with every movement version.
    records[0].posetracks.attrs["source_file"] = None
    records[0].annotations.attrs["source_file"] = None
    records[0].posetracks.time.attrs["optional_metadata"] = None
    output = tmp_path / "output"
    dump_records(output, records)
    assert records[0].posetracks.attrs["source_file"] is None
    assert records[0].annotations.attrs["source_file"] is None
    assert records[0].posetracks.time.attrs["optional_metadata"] is None
    for record in records:
        with xr.open_dataset(
            output / record.id / "tracking.nc", engine="scipy"
        ) as pose:
            expected = record.posetracks.copy(deep=False)
            expected.attrs = {
                k: v for k, v in expected.attrs.items() if v is not None
            }
            expected.time.attrs = {
                k: v for k, v in expected.time.attrs.items() if v is not None
            }
            xr.testing.assert_identical(pose, expected)
        with xr.open_dataset(
            output / record.id / "annotations.nc", engine="scipy"
        ) as annotations:
            expected = record.annotations.copy(deep=False)
            expected.attrs = {
                k: v for k, v in expected.attrs.items() if v is not None
            }
            expected.time.attrs = {
                k: v for k, v in expected.time.attrs.items() if v is not None
            }
            xr.testing.assert_identical(annotations, expected)
    reloaded = load_records("movement", output, data_filter="round2/")
    assert {r.id for r in reloaded} == {"round2/Mouse02", "round2/Mouse05"}
    for record in reloaded:
        human = record.annotations.target_cls.sel(annotators="human4")
        assert human.shape == (6, 5)
        np.testing.assert_array_equal(
            record.posetracks.video_time, records[0].posetracks.video_time
        )


def test_missing_annotator_rejected(source_data):
    sources, timestamps, *_ = source_data
    (sources / "cleaned_challenge_annotations/human4/mouse01.annot").unlink()
    with pytest.raises(ValueError, match="round1/Mouse01: missing annotators.*human4"):
        mars.load_multiannotator(sources, sources, timestamps)


def test_duplicate_annotation_rejected(source_data):
    sources, timestamps, *_ = source_data
    folder = sources / "cleaned_challenge_annotations/human1"
    (folder / "Mouse01.annot").write_bytes((folder / "mouse01.annot").read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        mars.load_multiannotator(sources, sources, timestamps)


@pytest.mark.parametrize(
    "times",
    [[0, 0.1], [0, 0.03, 0.08, 0.1, 0.19, np.nan], [0, 0.03, 0.08, 0.1, 0.1, 0.2]],
)
def test_loader_rejects_timestamp_disagreement(source_data, times):
    sources, timestamps, *_ = source_data
    np.save(timestamps / "Mouse03.npy", times)
    with pytest.raises(ValueError, match="Mouse03"):
        mars.load_multiannotator(sources, sources, timestamps)


def test_loader_rejects_changed_pose_file(source_data):
    sources, timestamps, *_ = source_data
    path = sources / mars.RECORDINGS["Mouse04"].pose_member
    path.write_bytes(path.read_bytes().replace(b"0.0", b"1.0", 1))
    with pytest.raises(ValueError, match="Mouse04: pose checksum"):
        mars.load_multiannotator(sources, sources, timestamps)


def test_fetch_cli_accepts_dataset():
    parser = argparse.ArgumentParser()
    configure_fetch_dataset_parser(parser)
    assert (
        parser.parse_args(["MARS_MultiAnnotator"]).dataset_id == "MARS_MultiAnnotator"
    )


def test_hub_fetch_writes_12_records_and_reuses_video_timestamp_cache(
    source_data, tmp_path, monkeypatch
):
    sources, _, _, _, times, video = source_data
    annotation_zip, recording_zip = (
        tmp_path / "annotations.zip",
        tmp_path / "test_1.zip",
    )
    with zipfile.ZipFile(
        annotation_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sources.rglob("*.annot"):
            archive.write(path, path.relative_to(sources))
    with zipfile.ZipFile(
        recording_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for recording in mars.RECORDINGS.values():
            archive.write(sources / recording.pose_member, recording.pose_member)
            archive.writestr(recording.video_member, video)
    requests = []

    def retrieve(**kwargs):
        requests.append(kwargs)
        if kwargs["fname"] == "annotations.zip":
            assert kwargs["url"] == mars.ANNOTATIONS_URL
            assert kwargs["known_hash"] == mars.ANNOTATIONS_HASH
            return annotation_zip
        assert kwargs["url"] == mars.RECORDINGS_URL
        assert kwargs["known_hash"] == mars.RECORDINGS_HASH
        return recording_zip

    monkeypatch.setattr(mars.pooch, "retrieve", retrieve)
    destination = tmp_path / "fetch"
    hub.fetch_dataset("MARS_MultiAnnotator", destination)
    root = destination / "datasets/MARS/multi_annotator"
    records = load_records("movement", root)
    assert len(records) == 12
    assert (
        sum(len(json.loads(r.annotations.attrs["raw_annotations"])) for r in records)
        == 96
    )
    for record in records:
        np.testing.assert_array_equal(record.posetracks.video_time, times)
    monkeypatch.setattr(
        archive_io, "read_norpix_timestamps", lambda *a: pytest.fail("video cache miss")
    )
    hub.fetch_dataset("MARS_MultiAnnotator", destination)
    assert len(requests) == 4
    assert not list(destination.rglob("*.seq"))
    assert len(list(destination.rglob("*.annot"))) == 96


def test_download_checksum_failure_stops_conversion(tmp_path, monkeypatch):
    def bad_download(url, output, pooch_obj):
        Path(output).write_bytes(b"corrupt archive")

    monkeypatch.setattr(pooch.core, "choose_downloader", lambda *a, **kw: bad_download)
    with pytest.raises(ValueError, match="hash"):
        hub.fetch_dataset("MARS_MultiAnnotator", tmp_path)
    assert not list(tmp_path.rglob("*.nc"))


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("LISBET_MARS_DATA_PATH"), reason="requires a real MARS fetch"
)
def test_full_data_acceptance():
    root = Path(os.environ["LISBET_MARS_DATA_PATH"])
    records = load_records("movement", root)
    assert {r.id for r in records} == {f"round1/Mouse{i:02}" for i in range(1, 11)} | {
        "round2/Mouse02",
        "round2/Mouse05",
    }
    assert (
        sum(r.posetracks.sizes["time"] for r in records if r.id.startswith("round1/"))
        == 184499
    )
    assert (
        sum(len(json.loads(r.annotations.attrs["raw_annotations"])) for r in records)
        == 96
    )
    for record in records:
        assert record.annotations.annotators.values.tolist() == list(mars.ANNOTATORS)
        assert record.annotations.behaviors.values.tolist() == list(mars.BEHAVIORS)
        assert record.annotations.attrs["annotation_round"] == record.id.split("/")[0]
        assert np.all(np.diff(record.posetracks.video_time.values) > 0)
        with xr.open_dataset(root / record.id / "tracking.nc", engine="scipy") as pose:
            assert "confidence" in pose
            assert pose.sizes["time"] == mars.RECORDINGS[record.id.split("/")[1]].frames
