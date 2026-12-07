.. _mars-multiannotator:

MARS multi-annotator data
=========================

Fetch the MARS annotation challenge with all eight humans and both rounds:

.. code-block:: bash

   betman fetch_dataset MARS_MultiAnnotator --download_path .

From a source checkout, use ``uv run betman fetch_dataset MARS_MultiAnnotator``.
The fetcher downloads the complete ``annotations.zip`` and ``test_1.zip`` archives
from CaltechDATA through Pooch and verifies their published MD5 checksums. The
initial transfer is approximately **26.6 GB**. Allow at least **32 GB of free disk
space** for the archives, extracted poses, temporary video, and converted records.
The archive uses Deflate64; LISBET installs ``inflate64`` for this format.

The cache lives in ``datasets/.cache/lisbet/mars_multiannotator/``. It retains the
archives, original annotation files, published poses, and timestamp arrays.
Only one top-view video is extracted at a time; it is removed after its timestamps
are read. Images are never decoded. Subsequent fetches reuse verified archives,
poses, and timestamp arrays, and regenerate the movement records. A failed download
is not accepted as a cache entry; rerun the command to retry it.

Records and selection
---------------------

The output is:

.. code-block:: text

   datasets/MARS/multi_annotator/
       round1/
           Mouse01/
               tracking.nc
               annotations.nc
           ...
           Mouse10/
               tracking.nc
               annotations.nc
       round2/
           Mouse02/
               tracking.nc
               annotations.nc
           Mouse05/
               tracking.nc
               annotations.nc

These 12 records represent 96 annotation files and 184,499 unique video frames
across ten recordings. Round 2 reuses the corresponding poses and timestamps;
its frames are not additional unique video frames. Source ``humanN_v2`` folders
become ``round2`` records with the same ``humanN`` annotator identities.

Load a round and select a human explicitly:

.. code-block:: python

   from lisbet.io import load_records

   records = load_records(
       data_format="movement",
       data_path="datasets/MARS/multi_annotator",
       data_filter="round1/",  # use "round2/" for the repeat annotations
   )
   labels = records[0].annotations.target_cls.sel(annotators=["human3"])
   sniff = labels.sel(behaviors="sniff")

``load_records`` performs LISBET's usual training preprocessing: coordinate scaling
and removal of pose confidence. To inspect the stored pixel coordinates and
confidence without that preprocessing, open the NetCDF file directly:

.. code-block:: python

   import xarray as xr

   with xr.open_dataset(
       "datasets/MARS/multi_annotator/round1/Mouse01/tracking.nc", engine="scipy"
   ) as tracking:
       position = tracking.position.load()
       confidence = tracking.confidence.load()
       elapsed_seconds = tracking.video_time.load()

The individual order is ``resident, intruder``. Keypoints follow the CalMS21
loader's order: ``nose, left_ear, right_ear, neck, left_hip, right_hip, tail``.
The stored pose estimates and confidence come from the published top-view poses.

Labels and timing
-----------------

``target_cls(time, behaviors, annotators)`` is a multi-label binary array. Its
behavior order is **attack, sniff, mount, aggressivemount, other** and its
annotator order is **human1** through **human8**. Foreground overlaps within or
across source channels are retained. ``other`` is true only where none of the
four foreground behaviors applies for that human. Source channel boundaries
remain available in the raw annotations.

The source spelling ``sniff`` is retained, as is the distinct behavior
``aggressivemount``. This fetcher defines no CalMS21 class reduction, consensus
labels, training policy, or train/test split. Analyses must account for multiple
active behaviors and the selected human and round explicitly.

Correspondence with CalMS21 Task 1
------------------------------------------

The MARS recordings correspond to ten clips in the published CalMS21 Task 1
test set. CalMS21 crops the original pose sequences: its first frame is not
the first frame of the MARS recording. The following mapping was verified by
comparing every pose coordinate in each CalMS21 clip against the corresponding
published MARS pose JSON (all coordinates matched exactly).

================= ========================= ============ ==============
MARS recording    CalMS21 test mouse         Start index  CalMS21 frames
================= ========================= ============ ==============
Mouse01           mouse079                   301          17483
Mouse02           mouse071                   321          23810
Mouse03           mouse077                   321          18907
Mouse04           mouse080                   308          6179
Mouse05           mouse075                   321          18015
Mouse06           mouse078                   321          19473
Mouse07           mouse072                   321          18164
Mouse08           mouse074                   321          18825
Mouse09           mouse076                   328          19710
Mouse10           mouse073                   321          19156
================= ========================= ============ ==============

Start indices are zero-based in the full MARS record. To compare an existing
CalMS21 prediction sequence or label raster with MARS, select the corresponding
frame interval ``[start:start + CalMS21 frames]``, then verify the pose
correspondence. No crop is needed when predictions are generated directly on
the full MARS poses. The same mapping applies to the repeat-round poses.
The annotator IDs in the two datasets use different namespaces; establish
annotator correspondence independently before interpreting annotator-specific
agreement. Likewise, define the mapping from the five MARS behavior categories
to the four CalMS21 Task 1 categories explicitly for the analysis.

The full converted MARS dataset retains the extra frames and all source labels.

Video-time alignment
--------------------

Both tracking and annotation datasets have integer, zero-based ``time`` frame
coordinates and an auxiliary ``video_time(time)`` coordinate in elapsed seconds.
``fps=30`` is nominal metadata for existing LISBET tools. Alignment uses actual
Norpix timestamps normalized to the first video frame, including irregular frame
spacing. Video, pose, and timestamp frame counts must agree exactly, and timestamps
must be finite and strictly increasing; failures identify the recording.

Annotation start and stop values are parsed directly as seconds, including integer
and scientific notation. Each endpoint selects the first video frame with a
timestamp **at or after** that endpoint. The stopping frame is **included**.
For example, with timestamps ``[0.00, 0.03, 0.08, 0.10]``, the interval
``[0.031, 0.09]`` labels frames 2 and 3. A zero-length interval may label one frame.
Intervals are intersected with video bounds, and wholly out-of-range intervals
label no frames. Every clipped endpoint is logged and retained in metadata.
Malformed intervals and missing annotators are rejected.

NetCDF serialization omits unspecified metadata attributes whose value is
``None`` (e.g. ``source_file`` in older movement releases). All valid metadata,
tracking data and annotation values are preserved.

Duration columns and annotation FPS/start/stop headers are ignored for alignment.
Those headers are inconsistent in the source, including FPS values of 20 and 30,
scientific notation in frame fields, unused vocabulary, and an undeclared
``aggressivemount`` label. They remain preserved verbatim as provenance.

Provenance and direct loading
-----------------------------

Both datasets carry ``mouse_id``, ``source_recording``, ``annotation_round``,
``provenance``, and ``conversion_notes`` attributes. Annotations additionally
contain JSON-encoded ``raw_annotations``, ``source_headers``, ``source_annotations``,
and ``clipped_endpoints`` dictionaries keyed by human. For example:

.. code-block:: python

   import json

   source_header = json.loads(records[0].annotations.attrs["source_headers"])["human3"]

The committed manifest in ``lisbet.io.ext_sources._mars_manifest`` maps Mouse01
through Mouse10 to source mice 162, 060, 074, 163, 069, 077, 061, 063, 070, and 062,
respectively. It records source member paths, expected frame counts, uncompressed
sizes, and pose/video CRC32 checksums. Selected members are checked during bounded
extraction, in addition to verification of the complete downloaded archives.

The source loader can also use the prepared cache directly:

.. code-block:: python

   from pathlib import Path
   from lisbet.io.ext_sources import mars

   cache = Path("datasets/.cache/lisbet/mars_multiannotator")
   records = mars.load_multiannotator(
       annotations_path=cache / "sources",
       poses_path=cache / "sources",
       timestamps_path=cache / "timestamps",
   )

To run the full-data acceptance test after fetching from a source checkout:

.. code-block:: bash

   LISBET_MARS_DATA_PATH="$PWD/datasets/MARS/multi_annotator" \
       uv run --extra tests pytest tests/test_mars.py -k full_data_acceptance

Sources and citations
---------------------

Please cite the source datasets and MARS paper:

* Segalin et al. (2021), `MARS: multi-worker behavior annotation data
  <https://doi.org/10.22002/D1.2121>`_ (annotations).
* Segalin et al. (2021), `MARS: behavior annotation data
  <https://doi.org/10.22002/D1.2012>`_ (``test_1.zip`` poses and top-view videos).
* Segalin et al. (2021), `The Mouse Action Recognition System (MARS): a software
  pipeline for automated analysis of social behaviors in mice
  <https://doi.org/10.7554/eLife.63720>`_.

The timestamp endpoint convention follows ``parse_annot`` and ``bouts_to_rast``
in the supplied `MARS annotation parser
<https://data.caltech.edu/records/1zp0n-nfs07/files/annotation_parsers.py>`_.
The original `Norpix reader
<https://data.caltech.edu/records/7mh1s-yph35/files/data_reader.py>`_ documents the
source video layout.
