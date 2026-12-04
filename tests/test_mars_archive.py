"""Archive integrity, bounded Deflate64 extraction, and timestamp-only reading."""

import json
import struct
import zipfile
import zlib
from dataclasses import replace

import inflate64
import numpy as np
import pytest

from lisbet.io.ext_sources import _mars_archive as archive_io
from lisbet.io.ext_sources._mars_manifest import RECORDINGS


def write_zip(path, members, method=9, *, crc_error=False, truncate=False):
    """Make a tiny real ZIP, including method 9 which stdlib cannot write."""
    central = []
    with path.open("wb") as stream:
        for name, data in members.items():
            name = name.encode()
            if method == 9:
                compressor = inflate64.Deflater()
                compressed = compressor.deflate(data) + compressor.flush()
            elif method == 8:
                compressor = zlib.compressobj(wbits=-15)
                compressed = compressor.compress(data) + compressor.flush()
            else:
                compressed = data
            if truncate:
                compressed = compressed[:-1]
            crc = zlib.crc32(data) ^ int(crc_error)
            offset = stream.tell()
            stream.write(
                struct.pack(
                    "<4s5H3I2H",
                    b"PK\x03\x04",
                    21,
                    0,
                    method,
                    0,
                    0,
                    crc,
                    len(compressed),
                    len(data),
                    len(name),
                    0,
                )
            )
            stream.write(name)
            stream.write(compressed)
            central.append(
                struct.pack(
                    "<4s6H3I5H2I",
                    b"PK\x01\x02",
                    21,
                    21,
                    0,
                    method,
                    0,
                    0,
                    crc,
                    len(compressed),
                    len(data),
                    len(name),
                    0,
                    0,
                    0,
                    0,
                    0,
                    offset,
                )
                + name
            )
        start = stream.tell()
        stream.write(b"".join(central))
        size = stream.tell() - start
        stream.write(
            struct.pack(
                "<4s4H2IH",
                b"PK\x05\x06",
                0,
                0,
                len(central),
                len(central),
                size,
                start,
                0,
            )
        )
    return path


def norpix_bytes(microseconds, trailer_size=16, *, compressed=True):
    """Build a SEQ with deliberately undecodable images and real timestamp trailers."""
    header = bytearray(1024)
    struct.pack_into("<I", header, 0, 0xFEED)
    struct.pack_into("<II", header, 28, 3, 1024)
    image = b"undecodable image"
    struct.pack_into(
        "<9I",
        header,
        548,
        len(image),
        1,
        8,
        8,
        len(image),
        102 if compressed else 100,
        len(microseconds),
        0,
        len(image) + (8 if compressed else trailer_size),
    )
    struct.pack_into("<d", header, 584, 30)
    frames = []
    for timestamp in microseconds:
        seconds, remainder = divmod(int(timestamp), 1_000_000)
        millis, micros = divmod(remainder, 1000)
        trailer = struct.pack("<IHH", seconds, millis, micros)
        length = struct.pack("<I", len(image) + 4) if compressed else b""
        frames.append(length + image + trailer + bytes(trailer_size - 8))
    return header + b"".join(frames)


@pytest.mark.parametrize("method", [0, 8, 9])
def test_extract_and_reuse(tmp_path, monkeypatch, method):
    data = b"highly compressible payload\n" * 10000
    source = write_zip(tmp_path / "data.zip", {"nested/file": data}, method)
    destination = tmp_path / "out" / "file"
    # Small input buffers exercise incremental decoding across block boundaries.
    monkeypatch.setattr(archive_io, "CHUNK_SIZE", 97)
    with zipfile.ZipFile(source) as archive:
        archive_io.extract_member(archive, "nested/file", destination)
        assert destination.read_bytes() == data
        mtime = destination.stat().st_mtime_ns
        with monkeypatch.context() as patch:
            patch.setattr(
                archive_io, "_deflate64_chunks", lambda *a: pytest.fail("cache miss")
            )
            patch.setattr(archive, "open", lambda *a: pytest.fail("cache miss"))
            archive_io.extract_member(archive, "nested/file", destination)
        assert destination.stat().st_mtime_ns == mtime
        destination.write_bytes(b"x" * len(data))
        archive_io.extract_member(archive, "nested/file", destination)
        assert destination.read_bytes() == data


def test_deflate64_output_is_bounded(tmp_path, monkeypatch):
    source = write_zip(tmp_path / "data.zip", {"file": b"x" * 1_000_000})
    monkeypatch.setattr(archive_io, "DEFLATE64_INPUT_CHUNK", 16)
    with zipfile.ZipFile(source) as archive:
        lengths = [
            len(chunk)
            for chunk in archive_io._deflate64_chunks(archive, archive.getinfo("file"))
        ]
    # A maximum-length Deflate64 match requires at least 18 compressed bits.
    # Include a match straddling the input boundary in this expansion bound.
    assert max(lengths) <= (16 * 8 // 18 + 1) * 65538
    assert sum(lengths) == 1_000_000


@pytest.mark.parametrize("method", [0, 8, 9])
@pytest.mark.parametrize("failure", ["crc", "truncated", "size", "expected_crc"])
def test_bad_member_never_replaces_destination(tmp_path, method, failure):
    data = bytes(range(256)) * 20
    source = write_zip(
        tmp_path / "bad.zip",
        {"file": data},
        method,
        crc_error=failure == "crc",
        truncate=failure == "truncated",
    )
    destination = tmp_path / "out" / "file"
    destination.parent.mkdir()
    destination.write_bytes(b"previous file")
    kwargs = {}
    if failure == "size":
        kwargs["size"] = len(data) + 1
    elif failure == "expected_crc":
        kwargs["crc32"] = zlib.crc32(data) ^ 1
    with zipfile.ZipFile(source) as archive, pytest.raises(zipfile.BadZipFile):
        archive_io.extract_member(archive, "file", destination, **kwargs)
    assert destination.read_bytes() == b"previous file"
    assert list(destination.parent.iterdir()) == [destination]


def test_deflate64_rejects_local_header_mismatch(tmp_path):
    path = write_zip(tmp_path / "bad.zip", {"file": b"data"})
    data = bytearray(path.read_bytes())
    data[30:34] = b"evil"
    path.write_bytes(data)
    with (
        zipfile.ZipFile(path) as archive,
        pytest.raises(zipfile.BadZipFile, match="name"),
    ):
        archive_io.extract_member(archive, "file", tmp_path / "out")


@pytest.mark.parametrize("trailer_size", [8, 10, 16])
@pytest.mark.parametrize("compressed", [True, False])
def test_norpix_seeks_images_and_preserves_irregular_microseconds(
    tmp_path, trailer_size, compressed
):
    microseconds = np.array([0, 33456, 70000, 105321]) + 1_400_000_000_000_000
    path = tmp_path / "video.seq"
    path.write_bytes(norpix_bytes(microseconds, trailer_size, compressed=compressed))
    timestamps = archive_io.read_norpix_timestamps(path, "Mouse01", 4)
    np.testing.assert_array_equal(timestamps, [0, 0.033456, 0.07, 0.105321])


@pytest.mark.parametrize(
    "failure",
    ["count", "header", "truncated", "duplicate", "decreasing", "extra_frame"],
)
def test_bad_norpix_names_the_recording(tmp_path, failure):
    times = [0, 33000, 67000]
    if failure == "duplicate":
        times[1] = 0
    elif failure == "decreasing":
        times = [67000, 33000, 0]
    data = norpix_bytes(times)
    if failure == "header":
        data = data[:500]
    elif failure == "truncated":
        data = data[:-1]
    elif failure == "extra_frame":
        data += data[1024:]
    path = tmp_path / "video.seq"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Mouse07"):
        archive_io.read_norpix_timestamps(
            path, "Mouse07", 4 if failure == "count" else 3
        )


@pytest.mark.parametrize(
    "times", [[0, 0], [1, 0], [0, np.nan], [0, np.inf], [[0, 1]], [0]]
)
def test_validate_timestamps_rejects_malformed_data(times):
    with pytest.raises(ValueError, match="Mouse03"):
        archive_io.validate_timestamps(times, 2, "Mouse03")


def test_timestamp_cache_identity_integrity_and_video_cleanup(tmp_path, monkeypatch):
    data = norpix_bytes([100000, 140000, 190000])
    recording = replace(
        RECORDINGS["Mouse01"],
        frames=3,
        video_size=len(data),
        video_crc32=zlib.crc32(data),
    )
    source = write_zip(tmp_path / "data.zip", {recording.video_member: data})
    cache = tmp_path / "timestamps"
    with zipfile.ZipFile(source) as archive:
        path = archive_io.cache_timestamps(archive, "Mouse01", recording, cache)
        np.testing.assert_array_equal(np.load(path), [0, 0.04, 0.09])
        with monkeypatch.context() as patch:
            patch.setattr(
                archive_io, "extract_member", lambda *a, **kw: pytest.fail("cache miss")
            )
            assert (
                archive_io.cache_timestamps(archive, "Mouse01", recording, cache)
                == path
            )
        # A structurally valid but changed array must not silently be trusted.
        np.save(path, [0, 0.04, 0.1])
        archive_io.cache_timestamps(archive, "Mouse01", recording, cache)
        np.testing.assert_array_equal(np.load(path), [0, 0.04, 0.09])
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        metadata["version"] = -1
        metadata_path.write_text(json.dumps(metadata))
        archive_io.cache_timestamps(archive, "Mouse01", recording, cache)
        assert (
            json.loads(metadata_path.read_text())["version"]
            == archive_io.TIMESTAMP_VERSION
        )
        path.unlink()
        monkeypatch.setattr(
            archive_io,
            "read_norpix_timestamps",
            lambda *a: (_ for _ in ()).throw(ValueError("bad video")),
        )
        with pytest.raises(ValueError, match="bad video"):
            archive_io.cache_timestamps(archive, "Mouse01", recording, cache)
    assert not list(cache.rglob("*.seq"))
    assert not list(cache.glob("video-*"))
