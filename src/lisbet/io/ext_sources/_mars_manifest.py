"""Verified matches between the MARS annotation challenge and test_1 recordings.

Top-view video sizes and ZIP CRC32s match the corresponding Mouse01--Mouse10
members in the multi-worker videos_seq.zip archive. Pose sizes and CRC32s are
from test_1.zip; frame counts were checked against the published pose arrays.
"""

from dataclasses import dataclass

ANNOTATIONS_URL = (
    "https://data.caltech.edu/records/1zp0n-nfs07/files/annotations.zip?download=1"
)
ANNOTATIONS_HASH = "md5:c2329a85e3632ff0a2d153ba1fbe1473"
RECORDINGS_URL = (
    "https://data.caltech.edu/records/7mh1s-yph35/files/test_1.zip?download=1"
)
RECORDINGS_HASH = "md5:2c532163cffa26164e301246833ac444"


@dataclass(frozen=True)
class Recording:
    """A source recording and the expected uncompressed member metadata."""

    source: str
    frames: int
    pose_size: int
    pose_crc32: int
    video_size: int
    video_crc32: int

    @property
    def pose_member(self):
        return f"test_1/{self.source}/{self.source}_pose_top_v1_8.json"

    @property
    def video_member(self):
        return f"test_1/{self.source}/{self.source}_Top_J85.seq"


RECORDINGS = {
    "Mouse01": Recording(
        "Mouse162_20161017_19-58-28",
        17935,
        18672160,
        0x13EAA9CA,
        2040727656,
        0xE9ABF014,
    ),
    "Mouse02": Recording(
        "Mouse060_20160526_18-16-27",
        24292,
        25451938,
        0xDFDBF6EC,
        3474698918,
        0x9F2F478A,
    ),
    "Mouse03": Recording(
        "Mouse074_20160709_19-15-23",
        19389,
        20294015,
        0x64C90FF6,
        2822849459,
        0x9B49AF77,
    ),
    "Mouse04": Recording(
        "Mouse163_20161018_18-22-45",
        6641,
        6964152,
        0x37B96A6C,
        751471638,
        0x7BCB1764,
    ),
    "Mouse05": Recording(
        "Mouse069_20160709_16-02-03",
        18497,
        19265399,
        0xDC4ADE03,
        2721976174,
        0x9FD62AFD,
    ),
    "Mouse06": Recording(
        "Mouse077_20160709_18-29-34",
        19955,
        20872655,
        0xF2A01856,
        2899298108,
        0x2872D01B,
    ),
    "Mouse07": Recording(
        "Mouse061_20160526_18-38-49",
        18646,
        19494330,
        0x5A1E93DF,
        2674009651,
        0x60B40015,
    ),
    "Mouse08": Recording(
        "Mouse063_20160526_19-14-46",
        19307,
        20211222,
        0xA8B629B7,
        2871377144,
        0x49E7A459,
    ),
    "Mouse09": Recording(
        "Mouse070_20160709_16-58-36",
        20199,
        21113706,
        0xBE0467F6,
        2957133851,
        0xA552C53C,
    ),
    "Mouse10": Recording(
        "Mouse062_20160526_18-56-26",
        19638,
        20529317,
        0xBF245BB6,
        2853536288,
        0xE9A8D3A7,
    ),
}

ROUND2_MICE = ("Mouse02", "Mouse05")
