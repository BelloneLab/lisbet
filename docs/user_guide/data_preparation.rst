.. _data-preparation:

Data Preparation
================

LISBET currently supports several key point tracking formats, including DeepLabCut and SLEAP.
However, to ensure proper data loading and analysis, your dataset must have a specific structure.

Directory Structure
-------------------

Each experiment should be organized as a leaf directory containing a ``tracking file`` in CSV format with the key points, an optional ``annotation file`` in CSV format, and any additional experiment-related files.
If your directory contains a single CSV file, LISBET will assume it is the ``tracking file``.
Otherwise, LISBET will try to (in order):

1. Look for files following the naming conventions of the chosen key point tracking tool (e.g., DeepLabCut).
2. Look for any CSV file containing the tag "tracking" in its name (e.g., "myexperiment_tracking_42.csv").

Finally, in case no ``tracking file`` can be found using all methods above or multiple files are conflicting, LISBET will raise an error.

Directory Tree and Experimental Conditions
------------------------------------------

The path to each experiment (leaf directory) serves multiple purposes: it uniquely identifies the experiment within LISBET (experimentID), and any intermediate directory in the path is interpreted as an experimental condition or group.

For example, a directory structure might look like:

::

   mydataset/
   ├── wild-type/
   │   ├── protocol-A/
   │   │   ├── experiment1/
   │   │   │   ├── tracking.csv
   │   │   │   └── annotations.csv
   │   │   └── experiment2/
   │   │        ├── ...
   │   └── protocol-B/
   │        ├── ...
   └── knockout/
       └── protocol-A/
           └── experiment1/
                 ├── ...

In this case, ``wild-type`` and ``knockout`` represent different mouse lines, while ``protocol-A`` and ``protocol-B`` represent different experimental protocols.
This hierarchical organization enables easy comparison across conditions, as demonstrated in the examples section.

The complete path to each leaf directory (e.g., ``wild-type/protocol-A/experiment1``) becomes the experimentID, which you can use to filter and select specific data for analysis.

Key Point Configuration
-----------------------

LISBET models require that the set of body parts (key points) and their names match exactly (including order) the configuration used during model training.
This is especially important when using pre-trained models, as the input features must correspond to those expected by the model.

To accommodate datasets with different keypoint names, extra keypoints, or different orders, LISBET provides the `--select_coords` and `--rename_coords` options in its CLI.
These options allow you to drop unnecessary keypoints, reorder them, and rename individuals or keypoints to match the model’s requirements.

You can inspect the required keypoint layout for any model using:

.. code-block:: console

   $ betman model_info models/<your_model>/model_config.yml

This will display the expected `input_features` for the model.
Make sure your dataset matches this specification using the selection and renaming options as needed.

While this requirement may seem restrictive, it ensures reproducibility and reliable behavior classification.
Future releases may provide more flexibility for custom keypoint sets and automatic mapping between conventions.


Window processing engines
-------------------------

The public window selectors and datasets accept an ``engine`` argument with two
choices. Before any user-supplied transform is applied, the representations are:

``xarray``
    The backward-compatible default. Samples are ``xarray.Dataset`` objects and keep
    coordinate labels, additional data variables, and the debugging attributes added
    by self-supervised datasets.

``numpy``
    Samples are writable, independent ``numpy.ndarray`` objects containing only the
    ``position`` values. Their canonical shape is ``(time, individual, keypoint,
    space)``. Coordinate labels, additional xarray data variables, and debugging
    attributes are not available on this representation.

For example:

.. code-block:: python

    from lisbet.datasets import WindowDataset

    dataset = WindowDataset(records, window_size=200, engine="numpy")
    window = dataset[0]
    assert window.shape == (200, n_individuals, n_keypoints, n_space)

LISBET's built-in training, development validation, evaluation, and prediction
pipelines use the NumPy engine internally. This is an implementation choice rather
than a command-line setting; direct users of the dataset classes continue to get
``xarray`` unless they explicitly request ``engine="numpy"``. Custom transforms used
with the NumPy engine must accept the canonical array described above and should
return either another canonical array or the model-ready value expected by the next
transform.


Annotation formats
------------------

LISBET supports multiple annotation input formats through the ``annot_format``
option, which determines how manual annotations are read from each sequence
directory and converted into the internal LISBET representation. For existing
LISBET datasets or workflows, users should normally keep the default
``movement`` format, which expects annotations already stored in the
LISBET/NetCDF structure. Use ``csv-events`` for simple manual annotation tables
in which each row defines a behavior with a start and end time, and use
``boris`` for BORIS tabular CSV exports with paired ``START`` and ``STOP``
events. All supported formats are converted internally to the same xarray
annotation structure, so the downstream training and evaluation workflow remains
unchanged.

Supported annotation formats are:

``movement``
    The default LISBET annotation format. This option loads NetCDF annotation
    files from each sequence directory. Annotation files are detected when their
    file names contain ``annotations`` or ``manual_scoring`` and end with
    ``.nc``. This format is expected to already follow the internal LISBET
    annotation structure.

``csv-events``
    A generic interval-based CSV annotation format. The CSV file must contain at
    least the following columns:

    - ``behavior``
    - ``start_time``
    - ``end_time``

    Times are expected in seconds. They are converted to frame indices using the
    FPS information from the corresponding pose-tracking data when available.

``boris``
    A BORIS tabular CSV export format. This option supports BORIS event tables
    in which state behaviors are represented by paired ``START`` and ``STOP``
    rows. The required BORIS columns are:

    - ``Time``
    - ``Media file path``
    - ``Behavior``
    - ``Status``

    The optional ``FPS`` column is used to infer the frame rate when available.
    If no FPS information is available, LISBET falls back to the default FPS
    used by the annotation loader.

All supported annotation formats are converted internally to the LISBET
annotation representation:

.. code-block:: text

    xarray.Dataset
        Dimensions:
            time
            behaviors
            annotators

        Data variable:
            target_cls(time, behaviors, annotators)

For example, BORIS annotations can be used during model training with:

.. code-block:: bash

    betman train_model /path/to/dataset --data_format movement --annot_format boris

The same option can also be used for evaluation:

.. code-block:: bash

    betman evaluate_model /path/to/dataset /path/to/model_config.yml /path/to/weights.pt --data_format movement --annot_format boris

If ``annot_format`` is not provided, LISBET uses:

.. code-block:: text

    annot_format = movement

This ensures backward compatibility with existing LISBET datasets and workflows.

Pose dimension names
--------------------

LISBET uses the singular xarray pose dimensions ``individual`` and ``keypoint``,
as in movement 0.17 and later. Existing NetCDF pose datasets with
``individuals`` and ``keypoints`` are normalized on load; no modification of
existing files is required. New LISBET pose exports use the singular names.
Movement 0.17 and later require Python 3.12 or higher. Older supported Python
versions can continue to use compatible movement releases.

Existing model configurations retain their ``input_features.individuals`` and
``input_features.keypoints`` keys and their original feature order. The CLI
``--select_coords`` and ``--rename_coords`` syntax is unchanged. The dimensions
``time``, ``space``, and the annotation dimensions ``behaviors`` and
``annotators`` are unchanged.
