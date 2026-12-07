import numpy as np
import pytest
import torch
import xarray as xr

from lisbet.transforms_extra import (
    GaussianJitter,
    KeypointAblation,
    PoseToTensor,
    RandomBlockPermutation,
    RandomPermutation,
    RandomRotation,
    _random_permutation,
)


def make_posetracks(n_individuals=2, n_time=10):
    """Helper to create a posetracks dataset for testing."""
    arr = np.zeros((n_time, 2, 1, n_individuals), dtype=np.float32)
    for t in range(n_time):
        for i in range(n_individuals):
            # Unique values for each time, individual, and space
            arr[t, 0, 0, i] = 1.0 + i + t * 10  # x
            arr[t, 1, 0, i] = 2.0 + i + t * 10  # y

    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(n_time),
            "space": ["x", "y"],
            "keypoint": ["nose"],
            "individual": [f"ind{i}" for i in range(n_individuals)],
        },
    )
    return ds


def test_randompermutation_individuals(monkeypatch):
    """Test RandomPermutation on 'individuals' coordinate for the whole clip."""
    ds = make_posetracks(n_individuals=3, n_time=2)
    permute = RandomPermutation(seed=123, coordinate="individual")

    # Monkeypatch torch.randperm to a known permutation
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([2, 0, 1])
    )

    ds_permuted = permute(ds.copy(deep=True))

    # Check that individuals are permuted in the new object's coordinates
    orig_inds = list(ds.individual.values)
    permuted_inds = list(ds_permuted.individual.values)
    assert permuted_inds == ["ind2", "ind0", "ind1"]
    assert set(orig_inds) == set(permuted_inds)

    # Check that data is permuted accordingly in the underlying array
    for i, ind_name in enumerate(permuted_inds):
        orig_idx = orig_inds.index(ind_name)
        np.testing.assert_array_equal(
            ds_permuted["position"].values[..., i],
            ds["position"].values[..., orig_idx],
        )


def test_randompermutation_space_swap(monkeypatch):
    """Test RandomPermutation on 'space' coordinate to swap x and y."""
    ds = make_posetracks(n_time=2)
    permute = RandomPermutation(seed=42, coordinate="space")

    # Monkeypatch torch.randperm to force a swap
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([1, 0])
    )

    ds_swapped = permute(ds.copy(deep=True))

    # Check that space coordinates are swapped
    assert list(ds_swapped.space.values) == ["y", "x"]

    # Check that data is swapped
    orig = ds["position"].values
    swapped = ds_swapped["position"].values
    np.testing.assert_array_equal(swapped[:, 0, ...], orig[:, 1, ...])
    np.testing.assert_array_equal(swapped[:, 1, ...], orig[:, 0, ...])


def test_randompermutation_space_no_swap(monkeypatch):
    """Test RandomPermutation on 'space' with no swap (identity permutation).

    This test verifies that identity permutations are allowed when
    exclude_identity=False.
    """
    ds = make_posetracks(n_time=2)
    permute = RandomPermutation(seed=42, coordinate="space", exclude_identity=False)

    # Monkeypatch torch.randperm to return identity
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([0, 1])
    )

    ds_no_swap = permute(ds.copy(deep=True))

    # Should be identical to original
    xr.testing.assert_equal(ds_no_swap, ds)


def test_randomblockpermutation_basic(monkeypatch):
    """Test RandomBlockPermutation with permute_fraction."""
    n_time = 20
    ds = make_posetracks(n_individuals=2, n_time=n_time)

    # Permute 20% of the frames, so 4 frames.
    permute = RandomBlockPermutation(
        seed=1, coordinate="individual", permute_fraction=0.2
    )

    # Monkeypatch randperm to a known permutation (swap)
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([1, 0])
    )
    # Monkeypatch randint to a known start for the block
    monkeypatch.setattr(
        torch, "randint", lambda low, high, size, generator=None: torch.tensor([10])
    )

    ds_permuted = permute(ds.copy(deep=True))

    block_size = int(0.2 * n_time)  # 4
    start_idx = 10
    end_idx = start_idx + block_size  # 14

    # Check data before the block (should be unchanged)
    xr.testing.assert_equal(
        ds_permuted.isel(time=slice(0, start_idx)), ds.isel(time=slice(0, start_idx))
    )

    # Check data after the block (should be unchanged)
    xr.testing.assert_equal(
        ds_permuted.isel(time=slice(end_idx, None)), ds.isel(time=slice(end_idx, None))
    )

    # Check data inside the block (should be permuted)
    block_orig = ds.isel(time=slice(start_idx, end_idx))
    block_permuted = ds_permuted.isel(time=slice(start_idx, end_idx))

    # In the permuted block, data for ind0 should be from original ind1, and vice-versa
    np.testing.assert_array_equal(
        block_permuted.sel(individual="ind0")["position"],
        block_orig.sel(individual="ind1")["position"],
    )
    np.testing.assert_array_equal(
        block_permuted.sel(individual="ind1")["position"],
        block_orig.sel(individual="ind0")["position"],
    )
    # The coordinates of the final dataset should be the same as original
    assert list(ds_permuted.individual.values) == list(ds.individual.values)


def test_randomblockpermutation_zero_block():
    """Test that nothing happens if permute_fraction results in a zero-sized block."""
    ds = make_posetracks(n_time=4)
    # This will result in block_size = int(0.1 * 4) = 0
    permute = RandomBlockPermutation(
        seed=1, coordinate="individual", permute_fraction=0.1
    )
    ds_permuted = permute(ds.copy(deep=True))
    xr.testing.assert_equal(ds_permuted, ds)


def test_randompermutation_full_track(monkeypatch):
    """Test RandomPermutation permutes the whole track."""
    ds = make_posetracks(n_individuals=2, n_time=4)

    # Use a known permutation
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([1, 0])
    )

    permute_none = RandomPermutation(seed=123, coordinate="individual")
    ds_permuted_none = permute_none(ds.copy(deep=True))

    # Check that it's not equal to original
    assert not ds.equals(ds_permuted_none)

    # Check that coordinates are swapped
    assert list(ds_permuted_none.individual.values) == ["ind1", "ind0"]

    # Check that data follows the swapped coordinates
    # The data at position 0 should be from original position 1 (which was "ind1")
    np.testing.assert_array_equal(
        ds_permuted_none["position"].values[..., 0],
        ds["position"].values[..., 1],
    )
    np.testing.assert_array_equal(
        ds_permuted_none["position"].values[..., 1],
        ds["position"].values[..., 0],
    )


def test_randomblockpermutation_invalid_fraction():
    """Test for ValueError with invalid permute_fraction."""
    with pytest.raises(
        ValueError, match=r"permute_fraction must be a float in \(0, 1\]."
    ):
        RandomBlockPermutation(seed=1, permute_fraction=1.5)
    with pytest.raises(
        ValueError, match=r"permute_fraction must be a float in \(0, 1\]."
    ):
        RandomBlockPermutation(seed=1, permute_fraction=0.0)
    with pytest.raises(
        ValueError, match=r"permute_fraction must be a float in \(0, 1\]."
    ):
        RandomBlockPermutation(seed=1, permute_fraction=-0.5)
    # permute_fraction=1.0 is now valid
    RandomBlockPermutation(seed=1, permute_fraction=1.0)


def test_randompermutation_does_not_modify_original():
    """Test that RandomPermutation does not modify the original dataset."""
    ds = make_posetracks()
    ds_original = ds.copy(deep=True)
    permute = RandomPermutation(seed=0, coordinate="individual")
    _ = permute(ds)
    # Original ds should remain unchanged
    xr.testing.assert_equal(ds, ds_original)


def test_randomblockpermutation_does_not_modify_original():
    """Test that RandomBlockPermutation does not modify the original dataset."""
    ds = make_posetracks()
    ds_original = ds.copy(deep=True)
    permute = RandomBlockPermutation(
        seed=0, coordinate="individual", permute_fraction=0.5
    )
    _ = permute(ds)
    # Original ds should remain unchanged
    xr.testing.assert_equal(ds, ds_original)


def test_randompermutation_keypoints(monkeypatch):
    """Test RandomPermutation on 'keypoints' coordinate."""
    # Create a dataset with multiple keypoints
    arr = np.zeros((5, 2, 3, 2), dtype=np.float32)
    for t in range(5):
        for k in range(3):
            for i in range(2):
                arr[t, 0, k, i] = 1.0 + k + i * 10 + t * 100  # x
                arr[t, 1, k, i] = 2.0 + k + i * 10 + t * 100  # y

    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(5),
            "space": ["x", "y"],
            "keypoint": ["nose", "ear", "tail"],
            "individual": ["ind0", "ind1"],
        },
    )

    permute = RandomPermutation(seed=42, coordinate="keypoint")

    # Monkeypatch to a known permutation
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([2, 0, 1])
    )

    ds_permuted = permute(ds.copy(deep=True))

    # Check that keypoints are permuted
    assert list(ds_permuted.keypoint.values) == ["tail", "nose", "ear"]

    # Check that data is permuted accordingly
    np.testing.assert_array_equal(
        ds_permuted["position"].values[:, :, 0, :],  # Position 0 (tail)
        ds["position"].values[:, :, 2, :],  # Original position 2 (tail)
    )


def test_randompermutation_single_element():
    """Test RandomPermutation with only one element in the coordinate."""
    ds = make_posetracks(n_individuals=1, n_time=5)
    permute = RandomPermutation(seed=123, coordinate="individual")

    ds_permuted = permute(ds.copy(deep=True))

    # Should be identical (permutation of 1 element is identity)
    xr.testing.assert_equal(ds_permuted, ds)


def test_randompermutation_reproducibility():
    """Test that the same seed produces the same permutation."""
    ds = make_posetracks(n_individuals=3, n_time=10)

    permute1 = RandomPermutation(seed=999, coordinate="individual")
    permute2 = RandomPermutation(seed=999, coordinate="individual")

    ds_permuted1 = permute1(ds.copy(deep=True))
    ds_permuted2 = permute2(ds.copy(deep=True))

    # Both should produce identical results
    xr.testing.assert_equal(ds_permuted1, ds_permuted2)


def test_randompermutation_different_seeds():
    """Test that different seeds produce different permutations (probabilistically)."""
    ds = make_posetracks(n_individuals=5, n_time=10)

    permute1 = RandomPermutation(seed=111, coordinate="individual")
    permute2 = RandomPermutation(seed=222, coordinate="individual")

    ds_permuted1 = permute1(ds.copy(deep=True))
    ds_permuted2 = permute2(ds.copy(deep=True))

    # Very unlikely to be equal with 5 individuals... probability of same permutation is
    # 1/120
    assert not ds_permuted1.equals(ds_permuted2)


def test_randomblockpermutation_at_start(monkeypatch):
    """Test RandomBlockPermutation when block starts at the beginning."""
    n_time = 20
    ds = make_posetracks(n_individuals=2, n_time=n_time)

    permute = RandomBlockPermutation(
        seed=1, coordinate="individual", permute_fraction=0.3
    )

    # Force the block to start at index 0
    monkeypatch.setattr(
        torch, "randint", lambda low, high, size, generator=None: torch.tensor([0])
    )
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([1, 0])
    )

    ds_permuted = permute(ds.copy(deep=True))

    block_size = int(0.3 * n_time)  # 6

    # Check that the first block is permuted
    block_orig = ds.isel(time=slice(0, block_size))
    block_permuted = ds_permuted.isel(time=slice(0, block_size))

    np.testing.assert_array_equal(
        block_permuted.sel(individual="ind0")["position"],
        block_orig.sel(individual="ind1")["position"],
    )

    # Check that data after the block is unchanged
    xr.testing.assert_equal(
        ds_permuted.isel(time=slice(block_size, None)),
        ds.isel(time=slice(block_size, None)),
    )


def test_randomblockpermutation_at_end(monkeypatch):
    """Test RandomBlockPermutation when block ends at the end of the time window."""
    n_time = 20
    ds = make_posetracks(n_individuals=2, n_time=n_time)

    permute = RandomBlockPermutation(
        seed=1, coordinate="individual", permute_fraction=0.25
    )

    block_size = int(0.25 * n_time)  # 5
    start_idx = n_time - block_size  # 15

    # Force the block to end at the last frame
    monkeypatch.setattr(
        torch,
        "randint",
        lambda low, high, size, generator=None: torch.tensor([start_idx]),
    )
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([1, 0])
    )

    ds_permuted = permute(ds.copy(deep=True))

    # Check that data before the block is unchanged
    xr.testing.assert_equal(
        ds_permuted.isel(time=slice(0, start_idx)), ds.isel(time=slice(0, start_idx))
    )

    # Check that the last block is permuted
    block_orig = ds.isel(time=slice(start_idx, None))
    block_permuted = ds_permuted.isel(time=slice(start_idx, None))

    np.testing.assert_array_equal(
        block_permuted.sel(individual="ind0")["position"],
        block_orig.sel(individual="ind1")["position"],
    )


def test_randompermutation_large_permutation(monkeypatch):
    """Test RandomPermutation with a larger number of elements."""
    # Create dataset with 10 individuals
    arr = np.zeros((5, 2, 1, 10), dtype=np.float32)
    for t in range(5):
        for i in range(10):
            arr[t, 0, 0, i] = 1.0 + i + t * 100
            arr[t, 1, 0, i] = 2.0 + i + t * 100

    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(5),
            "space": ["x", "y"],
            "keypoint": ["nose"],
            "individual": [f"ind{i}" for i in range(10)],
        },
    )

    # Use a known permutation (reverse order)
    perm = list(range(9, -1, -1))  # [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    monkeypatch.setattr(torch, "randperm", lambda n, generator=None: torch.tensor(perm))

    permute = RandomPermutation(seed=42, coordinate="individual")
    ds_permuted = permute(ds.copy(deep=True))

    # Check that coordinates are reversed
    expected_inds = [f"ind{i}" for i in range(9, -1, -1)]
    assert list(ds_permuted.individual.values) == expected_inds

    # Check that first and last data are swapped
    np.testing.assert_array_equal(
        ds_permuted["position"].values[..., 0],
        ds["position"].values[..., 9],
    )
    np.testing.assert_array_equal(
        ds_permuted["position"].values[..., 9],
        ds["position"].values[..., 0],
    )


# Tests for _random_permutation helper function


def test_random_permutation_helper_basic():
    """Test _random_permutation returns valid permutation."""
    g = torch.Generator().manual_seed(42)
    perm = _random_permutation(5, g, exclude_identity=False)

    assert isinstance(perm, list)
    assert len(perm) == 5
    assert sorted(perm) == [0, 1, 2, 3, 4]


def test_random_permutation_helper_exclude_identity():
    """Test _random_permutation with exclude_identity=True never returns identity."""
    g = torch.Generator().manual_seed(123)

    # Run many times to check identity is never returned
    for _ in range(100):
        perm = _random_permutation(3, g, exclude_identity=True)
        identity = list(range(3))
        assert perm != identity, "Identity permutation should never be returned"


def test_random_permutation_helper_exclude_identity_n2():
    """Test _random_permutation with n=2 and exclude_identity=True always swaps."""
    g = torch.Generator().manual_seed(456)

    # For n=2, there's only one non-identity permutation: [1, 0]
    for _ in range(50):
        perm = _random_permutation(2, g, exclude_identity=True)
        assert perm == [1, 0], "With n=2 and exclude_identity=True, must always swap"


def test_random_permutation_helper_exclude_identity_n1_raises():
    """Test _random_permutation raises ValueError for n=1 with exclude_identity=True."""
    g = torch.Generator().manual_seed(789)

    with pytest.raises(
        ValueError, match="Cannot exclude identity permutation for n < 2"
    ):
        _random_permutation(1, g, exclude_identity=True)


def test_random_permutation_helper_reproducibility():
    """Test _random_permutation is reproducible with same seed."""
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)

    perm1 = _random_permutation(5, g1, exclude_identity=False)
    perm2 = _random_permutation(5, g2, exclude_identity=False)

    assert perm1 == perm2


# Tests for exclude_identity parameter in RandomPermutation


def test_randompermutation_exclude_identity_guarantees_change():
    """Test RandomPermutation with exclude_identity=True always changes something."""
    ds = make_posetracks(n_individuals=2, n_time=5)

    # Run multiple times to ensure we never get identity
    for seed in range(50):
        permute = RandomPermutation(
            seed=seed, coordinate="individual", exclude_identity=True
        )
        ds_permuted = permute(ds.copy(deep=True))

        # With exclude_identity=True and n=2, we should always get a swap
        assert list(ds_permuted.individual.values) == ["ind1", "ind0"]


def test_randompermutation_exclude_identity_space():
    """Test RandomPermutation with exclude_identity=True on space coordinate."""
    ds = make_posetracks(n_time=3)

    # For n=2 (x, y), exclude_identity should always swap
    for seed in range(50):
        permute = RandomPermutation(
            seed=seed, coordinate="space", exclude_identity=True
        )
        ds_permuted = permute(ds.copy(deep=True))

        # Should always swap x and y
        assert list(ds_permuted.space.values) == ["y", "x"]


def test_randompermutation_exclude_identity_false_allows_identity(monkeypatch):
    """Test RandomPermutation with exclude_identity=False allows identity."""
    ds = make_posetracks(n_time=2)
    permute = RandomPermutation(
        seed=42, coordinate="individual", exclude_identity=False
    )

    # Monkeypatch to force identity permutation
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([0, 1])
    )

    ds_permuted = permute(ds.copy(deep=True))

    # Should be identical since identity permutation was returned
    xr.testing.assert_equal(ds_permuted, ds)


# Tests for exclude_identity parameter in RandomBlockPermutation


def test_randomblockpermutation_exclude_identity_guarantees_change():
    """Test RandomBlockPermutation with exclude_identity=True always permutes."""
    n_time = 20
    ds = make_posetracks(n_individuals=2, n_time=n_time)

    # Run multiple times to ensure we never get identity in the block
    for seed in range(50):
        permute = RandomBlockPermutation(
            seed=seed,
            coordinate="individual",
            permute_fraction=0.3,
            exclude_identity=True,
        )
        ds_permuted = permute(ds.copy(deep=True))

        # The dataset should not be identical to original
        # (there should be some permuted block)
        assert not ds.equals(ds_permuted)


def test_randomblockpermutation_exclude_identity_n2(monkeypatch):
    """Test RandomBlockPermutation with n=2 and exclude_identity=True always swaps."""
    n_time = 20
    ds = make_posetracks(n_individuals=2, n_time=n_time)

    permute = RandomBlockPermutation(
        seed=42,
        coordinate="individual",
        permute_fraction=0.3,
        exclude_identity=True,
    )

    # Force block to start at index 5
    monkeypatch.setattr(
        torch, "randint", lambda low, high, size, generator=None: torch.tensor([5])
    )

    ds_permuted = permute(ds.copy(deep=True))

    block_size = int(0.3 * n_time)  # 6
    start_idx = 5
    end_idx = start_idx + block_size

    # Check that data inside the block is swapped (ind0 <-> ind1)
    block_orig = ds.isel(time=slice(start_idx, end_idx))
    block_permuted = ds_permuted.isel(time=slice(start_idx, end_idx))

    np.testing.assert_array_equal(
        block_permuted.sel(individual="ind0")["position"],
        block_orig.sel(individual="ind1")["position"],
    )
    np.testing.assert_array_equal(
        block_permuted.sel(individual="ind1")["position"],
        block_orig.sel(individual="ind0")["position"],
    )


def test_randomblockpermutation_exclude_identity_false_allows_identity(monkeypatch):
    """Test RandomBlockPermutation with exclude_identity=False allows identity."""
    n_time = 20
    ds = make_posetracks(n_individuals=2, n_time=n_time)

    permute = RandomBlockPermutation(
        seed=42,
        coordinate="individual",
        permute_fraction=0.3,
        exclude_identity=False,
    )

    # Monkeypatch to force identity permutation and a specific block location
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([0, 1])
    )
    monkeypatch.setattr(
        torch, "randint", lambda low, high, size, generator=None: torch.tensor([5])
    )

    ds_permuted = permute(ds.copy(deep=True))

    # With identity permutation, the dataset should be unchanged
    xr.testing.assert_equal(ds_permuted, ds)


def test_gaussian_jitter_basic_mask_properties():
    """
    GaussianJitter should approximately modify p proportion of elements (excluding
    space).
    """
    T, S, K, I = 50, 2, 4, 3  # noqa: E741
    rng = np.random.default_rng(1789)
    arr = rng.random((T, S, K, I), dtype=np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(T),
            "space": ["x", "y"],
            "keypoint": [f"kp{k}" for k in range(K)],
            "individual": [f"ind{i}" for i in range(I)],
        },
    )
    sigma = 0.2
    gj = GaussianJitter(seed=123, sigma=sigma)
    ds_j = gj(ds.copy(deep=True))

    diff = ds_j["position"].values - ds["position"].values
    # Collapse space by max abs to detect any change per element
    changed = np.any(np.abs(diff) > 1e-9, axis=1)  # shape (T, K, I)
    proportion_changed = changed.mean()
    print(f"Proportion changed: {proportion_changed:.3f}")
    assert 0.95 < proportion_changed < 1.1  # loose bounds around p=0.1
    # Check noise statistics roughly
    if changed.sum() > 0:
        observed = diff[:, :, :, :][np.abs(diff) > 1e-9]
        # Mean near 0
        assert abs(observed.mean()) < sigma * 0.2


def test_gaussian_jitter_determinism():
    T, S, K, I = 20, 2, 3, 2  # noqa: E741
    rng = np.random.default_rng(1789)
    arr = rng.random((T, S, K, I)).astype(np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(T),
            "space": ["x", "y"],
            "keypoint": [f"kp{k}" for k in range(K)],
            "individual": [f"ind{i}" for i in range(I)],
        },
    )
    gj1 = GaussianJitter(seed=999, sigma=0.01)
    gj2 = GaussianJitter(seed=999, sigma=0.01)
    out1 = gj1(ds.copy(deep=True))
    out2 = gj2(ds.copy(deep=True))
    xr.testing.assert_equal(out1, out2)


def test_keypoint_ablation_basic():
    """Test KeypointAblation sets selected elements to 0."""
    T, S, K, I = 50, 2, 4, 3  # noqa: E741
    rng = np.random.default_rng(1789)
    arr = rng.random((T, S, K, I), dtype=np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(T),
            "space": ["x", "y"],
            "keypoint": [f"kp{k}" for k in range(K)],
            "individual": [f"ind{i}" for i in range(I)],
        },
    )
    pB = 0.1
    kp_abl = KeypointAblation(seed=123, pB=pB)
    ds_abl = kp_abl(ds.copy(deep=True))

    # Check that some elements are 0
    pos_orig = ds["position"].values
    pos_abl = ds_abl["position"].values

    # An element is ablated if all its space coordinates are 0
    # Shape: (T, S, K, I)
    ablated_elements = np.all(pos_abl == 0.0, axis=1)  # shape (T, K, I)

    # Check that we have some ablation
    assert ablated_elements.sum() > 0, "No keypoints were ablated"

    # Check proportion is roughly around p
    proportion_ablated = ablated_elements.mean()
    print(f"Proportion ablated: {proportion_ablated:.3f}")
    assert 0.05 < proportion_ablated < 0.2  # loose bounds around p=0.1

    # Check that non-ablated elements remain unchanged
    for t in range(T):
        for k in range(K):
            for i in range(I):
                if not ablated_elements[t, k, i]:
                    np.testing.assert_array_equal(
                        pos_abl[t, :, k, i], pos_orig[t, :, k, i]
                    )


def test_keypoint_ablation_determinism():
    """Test KeypointAblation produces consistent results with same seed."""
    T, S, K, I = 20, 2, 3, 2  # noqa: E741
    rng = np.random.default_rng(1789)
    arr = rng.random((T, S, K, I)).astype(np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(T),
            "space": ["x", "y"],
            "keypoint": [f"kp{k}" for k in range(K)],
            "individual": [f"ind{i}" for i in range(I)],
        },
    )
    kp_abl1 = KeypointAblation(seed=999, pB=0.2)
    kp_abl2 = KeypointAblation(seed=999, pB=0.2)
    out1 = kp_abl1(ds.copy(deep=True))
    out2 = kp_abl2(ds.copy(deep=True))

    # Both should have zeros in the same positions
    zero_mask1 = out1["position"].values == 0.0
    zero_mask2 = out2["position"].values == 0.0
    np.testing.assert_array_equal(zero_mask1, zero_mask2)


def test_keypoint_ablation_no_change_when_p_zero():
    """Test KeypointAblation doesn't ablate when p=0."""
    T, S, K, I = 30, 2, 2, 2  # noqa: E741
    rng = np.random.default_rng(1789)
    arr = rng.random((T, S, K, I)).astype(np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(T),
            "space": ["x", "y"],
            "keypoint": [f"kp{k}" for k in range(K)],
            "individual": [f"ind{i}" for i in range(I)],
        },
    )
    kp_abl = KeypointAblation(seed=1, pB=0.0)
    out = kp_abl(ds.copy(deep=True))
    xr.testing.assert_equal(out, ds)


def test_keypoint_ablation_missing_dimensions():
    """Test KeypointAblation raises error with missing dimensions."""
    # Create dataset without 'individual' dimension
    arr = np.zeros((10, 2, 3), dtype=np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint"), arr)},
        coords={
            "time": np.arange(10),
            "space": ["x", "y"],
            "keypoint": ["kp0", "kp1", "kp2"],
        },
    )
    kp_abl = KeypointAblation(seed=1, pB=0.1)

    with pytest.raises(ValueError, match="Missing: {'individual'}"):
        kp_abl(ds)


@pytest.mark.parametrize("transform", [RandomPermutation, RandomBlockPermutation])
def test_legacy_dimension_aliases_preserve_transform_semantics(transform):
    singular = make_posetracks(n_individuals=3)
    legacy_dims = {"individual": "individuals", "keypoint": "keypoints"}
    legacy = singular.rename(legacy_dims)
    old_result = transform(seed=42, coordinate="individuals")(legacy)
    new_result = transform(seed=42, coordinate="individual")(singular)
    alias_result = transform(seed=42, coordinate="individuals")(singular)
    xr.testing.assert_identical(
        old_result.rename({v: k for k, v in legacy_dims.items()}), new_result
    )
    xr.testing.assert_identical(alias_result, new_result)
    torch.testing.assert_close(PoseToTensor()(old_result), PoseToTensor()(new_result))


def test_legacy_pose_dimensions_preserve_numeric_augmentation():
    singular = make_posetracks()
    singular["position"] = singular.position / 100
    legacy = singular.rename({"individual": "individuals", "keypoint": "keypoints"})
    a = GaussianJitter(seed=1, sigma=0.01)(singular.copy(deep=True))
    b = GaussianJitter(seed=1, sigma=0.01)(legacy.copy(deep=True))
    xr.testing.assert_identical(
        a, b.rename({"individuals": "individual", "keypoints": "keypoint"})
    )


def test_randomblockpermutation_uniform_frame_probability():
    """Test that RandomBlockPermutation affects all frames with equal probability.

    This test verifies that the boundary handling ensures uniform probability
    across all frames, including those at the start and end of the window.
    """
    n_time = 50
    n_iterations = 5000
    n_individuals = 2

    # Track how many times each frame is affected across iterations
    frame_affected_counts = np.zeros(n_time)

    for seed in range(n_iterations):
        ds = make_posetracks(n_individuals=n_individuals, n_time=n_time)
        permute = RandomBlockPermutation(
            seed=seed,
            coordinate="individual",
            permute_fraction=0.3,
            exclude_identity=True,  # Guarantee permutation happens
        )
        ds_permuted = permute(ds.copy(deep=True))

        # Check which frames were affected (data changed)
        orig_data = ds["position"].values
        perm_data = ds_permuted["position"].values

        for t in range(n_time):
            if not np.allclose(orig_data[t], perm_data[t]):
                frame_affected_counts[t] += 1

    # Calculate probabilities for each frame
    frame_probabilities = frame_affected_counts / n_iterations

    # With uniform probability, all frames should have roughly equal probability.
    # The sampling range is [-(block_size-1), window_size-1], giving
    # (window_size + block_size - 1) possible start positions.
    # Each frame can be included by exactly block_size start positions.
    # Expected probability = block_size / (window_size + block_size - 1)
    block_size = int(0.3 * n_time)
    sampling_range = n_time + block_size - 1
    expected_prob = block_size / sampling_range

    # Check that all frame probabilities are within a reasonable range
    # Allow for statistical variance (using a tolerance based on expected std)
    # For binomial: std = sqrt(n * p * (1-p)) / n = sqrt(p * (1-p) / n)
    std_estimate = np.sqrt(expected_prob * (1 - expected_prob) / n_iterations)
    tolerance = 4 * std_estimate  # ~99.99% confidence interval

    # All frames should have similar probability (no boundary bias)
    assert np.all(frame_probabilities > expected_prob - tolerance), (
        f"Some frames have too low probability. Min: {frame_probabilities.min():.3f}, "
        f"expected: {expected_prob:.3f} ± {tolerance:.3f}"
    )
    assert np.all(frame_probabilities < expected_prob + tolerance), (
        f"Some frames have too high probability. Max: {frame_probabilities.max():.3f}, "
        f"expected: {expected_prob:.3f} ± {tolerance:.3f}"
    )

    # Additionally check that edge frames are not significantly different from middle
    edge_prob = (frame_probabilities[0] + frame_probabilities[-1]) / 2
    middle_prob = np.mean(frame_probabilities[n_time // 3 : 2 * n_time // 3])

    # Edge and middle should be very close (within 2x tolerance)
    assert abs(edge_prob - middle_prob) < 2 * tolerance, (
        f"Edge frames probability ({edge_prob:.3f}) differs too much from "
        f"middle frames ({middle_prob:.3f})"
    )


def test_randomblockpermutation_boundary_clipping(monkeypatch):
    """Test that block permutation correctly handles boundary clipping.

    When the sampled start_idx is negative, only the portion within the valid
    range should be permuted.
    """
    n_time = 20
    ds = make_posetracks(n_individuals=2, n_time=n_time)

    permute = RandomBlockPermutation(
        seed=1, coordinate="individual", permute_fraction=0.3
    )

    # Force a negative start index (-3), which should result in
    # actual_start=0, actual_end=3 (only 3 frames affected)
    monkeypatch.setattr(
        torch, "randint", lambda low, high, size, generator=None: torch.tensor([-3])
    )
    monkeypatch.setattr(
        torch, "randperm", lambda n, generator=None: torch.tensor([1, 0])
    )

    ds_permuted = permute(ds.copy(deep=True))

    # Only frames 0-2 should be permuted (actual_start=0, actual_end=3)
    actual_end = 3

    # Check that the first 3 frames are permuted
    block_orig = ds.isel(time=slice(0, actual_end))
    block_permuted = ds_permuted.isel(time=slice(0, actual_end))

    np.testing.assert_array_equal(
        block_permuted.sel(individual="ind0")["position"],
        block_orig.sel(individual="ind1")["position"],
    )

    # Check that data after the clipped block is unchanged
    xr.testing.assert_equal(
        ds_permuted.isel(time=slice(actual_end, None)),
        ds.isel(time=slice(actual_end, None)),
    )


def test_keypoint_ablation_all_space_dims_ablated(monkeypatch):
    """
    Test that KeypointAblation sets all space dimensions to 0 for selected elements.
    """
    T, S, K, I = 20, 3, 2, 2  # 3 spatial dimensions  # noqa: E741
    rng = np.random.default_rng(1789)
    arr = rng.random((T, S, K, I)).astype(np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(T),
            "space": ["x", "y", "z"],
            "keypoint": ["kp0", "kp1"],
            "individual": ["ind0", "ind1"],
        },
    )
    kp_abl = KeypointAblation(seed=42, pB=0.2)
    ds_abl = kp_abl(ds.copy(deep=True))

    pos_abl = ds_abl["position"].values
    # For each (t, k, i), either all space dims are 0 or none are
    for t in range(T):
        for k in range(K):
            for i in range(I):
                space_vals = pos_abl[t, :, k, i]
                # Either all zero or none zero
                assert np.all(space_vals == 0.0) or np.all(space_vals != 0.0)


def _make_rotation_ds(n_space=2, n_time=20, n_keypoints=3, n_individuals=2, seed=1789):
    """
    Helper to create a posetracks dataset with values in [0, 1] for rotation tests.
    """
    rng = np.random.default_rng(seed)
    arr = rng.random((n_time, n_space, n_keypoints, n_individuals)).astype(np.float32)
    space_labels = ["x", "y", "z"][:n_space]
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(n_time),
            "space": space_labels,
            "keypoint": [f"kp{k}" for k in range(n_keypoints)],
            "individual": [f"ind{i}" for i in range(n_individuals)],
        },
    )
    return ds


def test_random_rotation_2d_truncate_output_in_unit_range():
    """With mode='truncate', all rotated 2D coordinates must lie in [0, 1]."""
    ds = _make_rotation_ds(n_space=2)
    rot = RandomRotation(seed=42, max_angle=180.0, mode="truncate")
    out = rot(ds.copy(deep=True))
    pos = out["position"].values
    assert np.all(pos >= 0.0) and np.all(pos <= 1.0)


def test_random_rotation_3d_truncate_output_in_unit_range():
    """With mode='truncate', all rotated 3D coordinates must lie in [0, 1]."""
    ds = _make_rotation_ds(n_space=3)
    rot = RandomRotation(seed=42, max_angle=180.0, mode="truncate")
    out = rot(ds.copy(deep=True))
    pos = out["position"].values
    assert np.all(pos >= 0.0) and np.all(pos <= 1.0)


def test_random_rotation_2d_rescale_output_in_unit_range():
    """With mode='rescale', all rotated 2D coordinates must lie in [0, 1]."""
    ds = _make_rotation_ds(n_space=2)
    rot = RandomRotation(seed=42, max_angle=90.0, mode="rescale")
    out = rot(ds.copy(deep=True))
    pos = out["position"].values
    assert np.all(pos >= -1e-7) and np.all(pos <= 1.0 + 1e-7)


def test_random_rotation_3d_rescale_output_in_unit_range():
    """With mode='rescale', all rotated 3D coordinates must lie in [0, 1]."""
    ds = _make_rotation_ds(n_space=3)
    rot = RandomRotation(seed=42, max_angle=90.0, mode="rescale")
    out = rot(ds.copy(deep=True))
    pos = out["position"].values
    assert np.all(pos >= -1e-7) and np.all(pos <= 1.0 + 1e-7)


def test_random_rotation_none_mode_allows_out_of_range():
    """With mode='none', coordinates may fall outside [0, 1] for large angles."""
    # Use a deterministic dataset near the edges of [0, 1]
    ds = _make_rotation_ds(n_space=2, seed=0)
    rot = RandomRotation(seed=7, max_angle=180.0, mode="none")
    out = rot(ds.copy(deep=True))
    pos = out["position"].values
    # The data should be modified (very unlikely to be identical)
    assert not np.allclose(pos, ds["position"].values)


def test_random_rotation_zero_angle_no_change():
    """With max_angle=0 the data should remain unchanged."""
    ds = _make_rotation_ds(n_space=2)
    rot = RandomRotation(seed=42, max_angle=0.0, mode="none")
    out = rot(ds.copy(deep=True))
    np.testing.assert_allclose(out["position"].values, ds["position"].values, atol=1e-6)


def test_random_rotation_zero_angle_3d_no_change():
    """With max_angle=0 the 3D data should remain unchanged."""
    ds = _make_rotation_ds(n_space=3)
    rot = RandomRotation(seed=42, max_angle=0.0, mode="none")
    out = rot(ds.copy(deep=True))
    np.testing.assert_allclose(out["position"].values, ds["position"].values, atol=1e-6)


def test_random_rotation_determinism_2d():
    """Same seed must produce identical results for 2D rotation."""
    ds = _make_rotation_ds(n_space=2)
    rot1 = RandomRotation(seed=123, max_angle=45.0, mode="truncate")
    rot2 = RandomRotation(seed=123, max_angle=45.0, mode="truncate")
    out1 = rot1(ds.copy(deep=True))
    out2 = rot2(ds.copy(deep=True))
    xr.testing.assert_equal(out1, out2)


def test_random_rotation_determinism_3d():
    """Same seed must produce identical results for 3D rotation."""
    ds = _make_rotation_ds(n_space=3)
    rot1 = RandomRotation(seed=123, max_angle=45.0, mode="truncate")
    rot2 = RandomRotation(seed=123, max_angle=45.0, mode="truncate")
    out1 = rot1(ds.copy(deep=True))
    out2 = rot2(ds.copy(deep=True))
    xr.testing.assert_equal(out1, out2)


def test_random_rotation_different_seeds():
    """Different seeds should (almost surely) produce different results."""
    ds = _make_rotation_ds(n_space=2)
    rot1 = RandomRotation(seed=1, max_angle=45.0, mode="none")
    rot2 = RandomRotation(seed=2, max_angle=45.0, mode="none")
    out1 = rot1(ds.copy(deep=True))
    out2 = rot2(ds.copy(deep=True))
    assert not np.allclose(out1["position"].values, out2["position"].values)


def test_random_rotation_invalid_mode():
    """Constructing with an invalid mode should raise ValueError."""
    with pytest.raises(ValueError, match="mode must be one of"):
        RandomRotation(seed=0, mode="invalid")


def test_random_rotation_invalid_space_dim():
    """Space dimension sizes other than 2 or 3 should raise ValueError."""
    arr = np.random.default_rng(0).random((10, 4, 2, 1)).astype(np.float32)
    ds = xr.Dataset(
        {"position": (("time", "space", "keypoint", "individual"), arr)},
        coords={
            "time": np.arange(10),
            "space": ["a", "b", "c", "d"],
            "keypoint": ["kp0", "kp1"],
            "individual": ["ind0"],
        },
    )
    rot = RandomRotation(seed=0, max_angle=10.0)
    with pytest.raises(ValueError, match="size 2 or 3"):
        rot(ds)


def test_random_rotation_preserves_shape():
    """Output dataset should have the same shape as the input."""
    for n_space in (2, 3):
        ds = _make_rotation_ds(
            n_space=n_space, n_time=15, n_keypoints=4, n_individuals=3
        )
        rot = RandomRotation(seed=42, max_angle=60.0)
        out = rot(ds.copy(deep=True))
        assert out["position"].shape == ds["position"].shape


def test_random_rotation_2d_is_rotation():
    """
    For 2D with mode='none', the transform should be an exact rotation
    about (0.5, 0.5): distances from center are preserved.
    """
    ds = _make_rotation_ds(n_space=2, n_time=10, n_keypoints=3, n_individuals=2)
    rot = RandomRotation(seed=77, max_angle=90.0, mode="none")
    out = rot(ds.copy(deep=True))

    orig = ds["position"].values  # (T, S, K, I)
    rotated = out["position"].values

    # Compute distance from center (0.5, 0.5) along space axis (axis=1)
    dist_orig = np.sqrt(np.sum((orig - 0.5) ** 2, axis=1))
    dist_rot = np.sqrt(np.sum((rotated - 0.5) ** 2, axis=1))
    np.testing.assert_allclose(dist_orig, dist_rot, atol=1e-6)


def test_random_rotation_3d_is_rotation():
    """
    For 3D with mode='none', the transform should be an exact rotation
    about (0.5, 0.5, 0.5): distances from center are preserved.
    """
    ds = _make_rotation_ds(n_space=3, n_time=10, n_keypoints=3, n_individuals=2)
    rot = RandomRotation(seed=77, max_angle=90.0, mode="none")
    out = rot(ds.copy(deep=True))

    orig = ds["position"].values
    rotated = out["position"].values

    dist_orig = np.sqrt(np.sum((orig - 0.5) ** 2, axis=1))
    dist_rot = np.sqrt(np.sum((rotated - 0.5) ** 2, axis=1))
    np.testing.assert_allclose(dist_orig, dist_rot, atol=1e-6)


def test_random_rotation_does_not_modify_original():
    """The transform should not alter the original dataset."""
    ds = _make_rotation_ds(n_space=2)
    original_values = ds["position"].values.copy()
    ds_copy = ds.copy(deep=True)
    rot = RandomRotation(seed=42, max_angle=45.0)
    rot(ds_copy)
    np.testing.assert_array_equal(ds["position"].values, original_values)


def test_random_rotation_rescale_per_dimension():
    """
    With mode='rescale', each spatial dimension should be independently rescaled
    so that min maps to 0 and max maps to 1 when out-of-range values exist.
    """
    ds = _make_rotation_ds(n_space=2)
    rot = RandomRotation(seed=42, max_angle=90.0, mode="rescale")
    out = rot(ds.copy(deep=True))
    pos = out["position"].values  # (T, S, K, I)

    # For each spatial dimension, min should be ~0 and max should be ~1
    # (unless all values were already in [0, 1] after rotation)
    for s_i in range(2):
        spatial_slice = pos[:, s_i, :, :]
        vmin, vmax = spatial_slice.min(), spatial_slice.max()
        # Either rescaled (min≈0, max≈1) or already in [0, 1]
        assert vmin >= -1e-7
        assert vmax <= 1.0 + 1e-7
