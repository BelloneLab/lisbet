"""Compatibility with pose datasets saved before movement 0.17."""

LEGACY_POSE_DIMS = {"individuals": "individual", "keypoints": "keypoint"}


def normalize_pose_dimensions(dataset):
    """Return a dataset with singular pose dimensions, without changing values."""
    mapping = {old: new for old, new in LEGACY_POSE_DIMS.items() if old in dataset.dims}
    return dataset.rename(mapping) if mapping else dataset


def pose_dimension_name(name, dataset=None):
    """Resolve a pose dimension alias, preserving direct legacy transform inputs."""
    canonical = LEGACY_POSE_DIMS.get(name, name)
    if dataset is not None and canonical not in dataset.dims:
        for old, new in LEGACY_POSE_DIMS.items():
            if new == canonical and old in dataset.dims:
                return old
    return canonical
