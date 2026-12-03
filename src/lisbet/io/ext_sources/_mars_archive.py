"""Bounded ZIP extraction and timestamp-only Norpix reading for MARS."""

import hashlib
import json
import logging
import struct
import tempfile
import zipfile
import zlib
from pathlib import Path

import inflate64
import numpy as np

from ._mars_manifest import RECORDINGS_HASH

CHUNK_SIZE = 1024 * 1024
# inflate64 does not expose unconsumed_tail: limiting its output would discard
# compressed input. Consume small input chunks completely instead. Deflate64's
# maximum match length (65538) and its 16 extra length bits bound expansion of
# each 1 KiB input chunk to about 30 MiB, independent of archive/member size.
DEFLATE64_INPUT_CHUNK = 1024
TIMESTAMP_VERSION = 1


def file_crc32(path):
    """Compute a file's ZIP checksum without reading it all into memory."""
    checksum = 0
    with Path(path).open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            checksum = zlib.crc32(chunk, checksum)
    return checksum


def _deflate64_chunks(archive, info):
    """Read a method-9 member, bounding both input and inflated output buffers."""
    with Path(archive.filename).open("rb") as stream:
        stream.seek(info.header_offset)
        header = stream.read(30)
        if len(header) != 30:
            raise zipfile.BadZipFile(f"Truncated local header: {info.filename}")
        signature, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack(
            "<4s5H3I2H", header
        )
        if signature != b"PK\x03\x04" or method != 9 or flags & 1:
            raise zipfile.BadZipFile(f"Invalid Deflate64 header: {info.filename}")
        name = stream.read(name_len).decode("utf-8" if flags & 0x800 else "cp437")
        if name != info.orig_filename:
            raise zipfile.BadZipFile(f"Inconsistent member name: {info.filename}")
        stream.seek(extra_len, 1)
        if stream.tell() + info.compress_size > archive.start_dir:
            raise zipfile.BadZipFile(f"Truncated member: {info.filename}")
        inflater = inflate64.Inflater()
        remaining = info.compress_size
        while remaining:
            compressed = stream.read(min(remaining, CHUNK_SIZE, DEFLATE64_INPUT_CHUNK))
            if not compressed or inflater.eof:
                raise zipfile.BadZipFile(f"Invalid compressed size: {info.filename}")
            remaining -= len(compressed)
            yield inflater.inflate(compressed)
        if not inflater.eof:
            raise zipfile.BadZipFile(f"Truncated Deflate64 stream: {info.filename}")


def extract_member(archive, member, destination, *, size=None, crc32=None):
    """Atomically extract a selected member, checking size and CRC, or reuse it.

    ``archive`` is an open ZipFile. ``destination`` is an explicit local filename;
    archive paths are never passed to extract/extractall. Method 9 uses inflate64;
    other compression methods supported by Python use ZipFile's streaming reader.
    """
    info = archive.getinfo(member)
    if info.is_dir() or info.flag_bits & 1:
        raise zipfile.BadZipFile(f"Not an unencrypted file: {member}")
    if size is not None and info.file_size != size:
        raise zipfile.BadZipFile(f"Unexpected member size: {member}")
    if crc32 is not None and crc32 != info.CRC:
        raise zipfile.BadZipFile(f"Unexpected member CRC: {member}")
    destination = Path(destination)
    if (
        destination.is_file()
        and destination.stat().st_size == info.file_size
        and file_crc32(destination) == info.CRC
    ):
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
            temporary = Path(out.name)
            size_read, checksum = 0, 0

            def write_chunks(chunks):
                nonlocal size_read, checksum
                for chunk in chunks:
                    size_read += len(chunk)
                    if size_read > info.file_size:
                        raise zipfile.BadZipFile(
                            f"Inflated size exceeds header: {member}"
                        )
                    checksum = zlib.crc32(chunk, checksum)
                    out.write(chunk)

            if info.compress_type == 9:
                write_chunks(_deflate64_chunks(archive, info))
            else:
                with archive.open(info) as stream:
                    write_chunks(iter(lambda: stream.read(CHUNK_SIZE), b""))
            if size_read != info.file_size or checksum != info.CRC:
                raise zipfile.BadZipFile(f"Member size or CRC mismatch: {member}")
        temporary.replace(destination)
    except (ValueError, EOFError, OSError) as exc:
        raise zipfile.BadZipFile(f"Cannot extract {member}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def validate_timestamps(timestamps, frames, recording_id):
    """Validate and normalize elapsed seconds, never substitute nominal FPS."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if timestamps.ndim != 1 or len(timestamps) != frames or frames < 1:
        raise ValueError(
            f"{recording_id}: video/pose frame count disagreement "
            f"(timestamps {timestamps.shape}, poses {frames})"
        )
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError(
            f"{recording_id}: timestamps must be finite and strictly increasing"
        )
    timestamps = timestamps - timestamps[0]
    if not np.isfinite(timestamps).all():
        raise ValueError(f"{recording_id}: invalid elapsed timestamps")
    return timestamps


def read_norpix_timestamps(path, recording_id, expected_frames):
    """Read version-3 Norpix frame trailers by seeking past images, without decoding.

    MARS publishes JPEG-compressed SEQ files. The header's true-image-size field
    describes the uncompressed stride; some writers use a different trailer size
    for compressed frames. Accept a layout only if every frame and the exact file
    length agree, and all timestamps are valid. Raw SEQ frames are also supported.
    """
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(1024)
        if len(header) != 1024:
            raise ValueError(f"{recording_id}: truncated Norpix header")
        magic = struct.unpack_from("<I", header)[0]
        version, header_size = struct.unpack_from("<II", header, 28)
        width, height, depth, _, image_size, image_format, frames, _, stride = (
            struct.unpack_from("<9I", header, 548)
        )
        if magic != 0xFEED or version != 3 or header_size != 1024:
            raise ValueError(f"{recording_id}: unsupported Norpix header/version")
        if frames != expected_frames:
            raise ValueError(
                f"{recording_id}: video/pose frame count disagreement "
                f"(video {frames}, poses {expected_frames})"
            )
        if frames < 1 or width == 0 or height == 0 or depth == 0:
            raise ValueError(f"{recording_id}: invalid Norpix dimensions")
        if image_format not in (100, 200, 102, 201):
            raise ValueError(
                f"{recording_id}: unsupported Norpix image format {image_format}"
            )

        compressed = image_format in (102, 201)
        file_size = path.stat().st_size
        trailer_sizes = dict.fromkeys([stride - image_size, 8, 10, 16])
        for trailer_size in trailer_sizes:
            if trailer_size < 8 or trailer_size > 16:
                continue
            offset = header_size
            microseconds = np.empty(frames, dtype=np.int64)
            for frame in range(frames):
                if compressed:
                    stream.seek(offset)
                    size_bytes = stream.read(4)
                    if len(size_bytes) != 4:
                        break
                    size = struct.unpack("<I", size_bytes)[0]
                    if size < 4:
                        break
                    timestamp_offset = offset + size
                    offset = timestamp_offset + trailer_size
                else:
                    timestamp_offset = offset + image_size
                    offset += stride
                    if stride < image_size + 8:
                        break
                if offset > file_size:
                    break
                stream.seek(timestamp_offset)
                trailer = stream.read(8)
                if len(trailer) != 8:
                    break
                seconds, millis, micros = struct.unpack("<IHH", trailer)
                if millis >= 1000 or micros >= 1000:
                    break
                microseconds[frame] = seconds * 1_000_000 + millis * 1000 + micros
                if frame and microseconds[frame] <= microseconds[frame - 1]:
                    break
            else:
                if offset == file_size:
                    # Subtract before converting epoch timestamps to float so the
                    # original microsecond precision survives normalization.
                    elapsed = (microseconds - microseconds[0]) / 1_000_000
                    return validate_timestamps(elapsed, expected_frames, recording_id)
    raise ValueError(
        f"{recording_id}: invalid/truncated Norpix frames or non-increasing timestamps"
    )


def _timestamp_digest(timestamps):
    return hashlib.sha256(np.asarray(timestamps, dtype="<f8").tobytes()).hexdigest()


def cache_timestamps(archive, recording_id, recording, cache_path):
    """Reuse verified timestamps, or extract just one temporary video to read them."""
    cache_path = Path(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    array_path = cache_path / f"{recording_id}.npy"
    metadata_path = cache_path / f"{recording_id}.json"
    identity = {
        "version": TIMESTAMP_VERSION,
        "archive_hash": RECORDINGS_HASH,
        "member": recording.video_member,
        "crc32": f"{recording.video_crc32:08x}",
        "size": recording.video_size,
        "frames": recording.frames,
    }
    if array_path.is_file() and metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            timestamps = np.load(array_path, allow_pickle=False)
            if metadata == dict(identity, sha256=_timestamp_digest(timestamps)):
                validate_timestamps(timestamps, recording.frames, recording_id)
                return array_path
        except (OSError, ValueError, TypeError, EOFError):
            pass
        logging.warning("%s: rebuilding invalid timestamp cache", recording_id)

    logging.info("%s: extracting top-view video to read timestamps", recording_id)
    with tempfile.TemporaryDirectory(prefix="video-", dir=cache_path) as temporary:
        video = extract_member(
            archive,
            recording.video_member,
            Path(temporary) / "video.seq",
            size=recording.video_size,
            crc32=recording.video_crc32,
        )
        timestamps = read_norpix_timestamps(video, recording_id, recording.frames)
        temporary_array = Path(temporary) / "timestamps.npy"
        np.save(temporary_array, timestamps, allow_pickle=False)
        temporary_array.replace(array_path)
        temporary_metadata = Path(temporary) / "timestamps.json"
        temporary_metadata.write_text(
            json.dumps(dict(identity, sha256=_timestamp_digest(timestamps)), indent=2),
            encoding="utf-8",
        )
        temporary_metadata.replace(metadata_path)
    return array_path
