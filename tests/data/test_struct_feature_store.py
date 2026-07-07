import torch
import pytest

from selex_rbm.data.struct_features import (
    FeatureRecord,
    StructFeatureLayout,
    StructuralFeatureStore,
)


@pytest.fixture(name="base_tensor")
def fixture_base_tensor() -> torch.Tensor:
    return torch.arange(12, dtype=torch.float32)


def test_layout_without_struct_features(base_tensor: torch.Tensor) -> None:
    store = StructuralFeatureStore(base_dim=12, sequence_length=3)
    store.register_record(0, FeatureRecord())

    layout = store.get_layout()
    assert isinstance(layout, StructFeatureLayout)
    assert layout.base_dim == 12
    assert layout.sequence_length == 3
    assert layout.sequence_attr_dim == 0
    assert layout.per_base_states == 0
    assert layout.msa_tokens == 0
    assert layout.mask_channels == 0
    assert layout.total_dim == 12
    assert store.enabled_blocks == []

    concatenated = store.concat_visible(0, base_tensor)
    assert torch.allclose(concatenated, base_tensor)


def test_concat_with_multiple_feature_blocks(base_tensor: torch.Tensor) -> None:
    store = StructuralFeatureStore(base_dim=12, sequence_length=3)
    record = FeatureRecord(
        sequence_attrs=torch.tensor([0.1, 0.2], dtype=torch.float32),
        per_base=torch.tensor(
            [
                [1.0, 0.0],
                [0.5, 0.5],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        ),
        per_base_mask=torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32),
        msa=torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        ),
        msa_mask=torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
    )
    store.register_record(0, record)

    layout = store.get_layout()
    assert layout.sequence_attr_dim == 2
    assert layout.per_base_states == 2
    assert layout.msa_tokens == 3
    assert layout.mask_channels == 2
    assert layout.total_dim == 12 + 2 + 3 * 2 + 3 * 3
    assert set(store.enabled_blocks) == {"sequence", "per_base", "msa"}

    concatenated = store.concat_visible(0, base_tensor)
    expected = torch.cat(
        [
            base_tensor,
            record.sequence_attrs,
            record.per_base.reshape(-1),
            record.msa.reshape(-1),
        ]
    )
    assert torch.allclose(concatenated, expected)

    masks = store.collect_masks(0)
    assert set(masks.keys()) == {"per_base", "msa"}
    assert torch.allclose(masks["per_base"], record.per_base_mask)
    assert torch.allclose(masks["msa"], record.msa_mask)

    # Sequence with missing optional features should yield zero padding
    store.register_record(
        1, FeatureRecord(sequence_attrs=torch.tensor([0.3, 0.4], dtype=torch.float32))
    )
    concatenated_missing = store.concat_visible(1, base_tensor)
    per_base_zeros = torch.zeros(3 * layout.per_base_states, dtype=torch.float32)
    msa_zeros = torch.zeros(3 * layout.msa_tokens, dtype=torch.float32)
    expected_missing = torch.cat(
        [
            base_tensor,
            torch.tensor([0.3, 0.4], dtype=torch.float32),
            per_base_zeros,
            msa_zeros,
        ]
    )
    assert torch.allclose(concatenated_missing, expected_missing)
    masks_missing = store.collect_masks(1)
    assert torch.allclose(masks_missing["per_base"], torch.zeros(3, dtype=torch.float32))
    assert torch.allclose(masks_missing["msa"], torch.zeros(3, dtype=torch.float32))


def test_dot_bracket_features_extend_layout_and_masks(base_tensor: torch.Tensor) -> None:
    store = StructuralFeatureStore(base_dim=12, sequence_length=4)
    dot_bracket = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    store.register_record(0, FeatureRecord(dot_bracket=dot_bracket))

    layout = store.get_layout()
    assert layout.dot_bracket_tokens == 3
    assert "dot_bracket" in store.enabled_blocks
    assert layout.mask_channels == 1

    concatenated = store.concat_visible(0, base_tensor)
    assert concatenated.numel() == layout.total_dim

    masks = store.collect_masks(0)
    assert set(masks.keys()) == {"dot_bracket"}
    assert torch.allclose(masks["dot_bracket"], torch.zeros(4, dtype=torch.float32))

    # Missing dot-bracket record should yield zero padding and zero mask
    store.register_record(1, FeatureRecord())
    concatenated_missing = store.concat_visible(1, base_tensor)
    expected = torch.cat([base_tensor, torch.zeros(12, dtype=torch.float32)])
    assert torch.allclose(concatenated_missing, expected)
    masks_missing = store.collect_masks(1)
    assert torch.allclose(masks_missing["dot_bracket"], torch.zeros(4, dtype=torch.float32))


def test_incompatible_feature_shapes_raise() -> None:
    store = StructuralFeatureStore(base_dim=12, sequence_length=3)
    store.register_record(0, FeatureRecord(per_base=torch.zeros(3, 2)))

    with pytest.raises(ValueError):
        store.register_record(1, FeatureRecord(per_base=torch.zeros(2, 2)))

    with pytest.raises(ValueError):
        store.register_record(2, FeatureRecord(sequence_attrs=torch.zeros(3)))


def test_concat_without_base_block() -> None:
    store = StructuralFeatureStore(base_dim=0, sequence_length=3)
    record = FeatureRecord(
        msa=torch.ones((3, 2), dtype=torch.float32),
        msa_mask=torch.zeros(3, dtype=torch.float32),
    )
    store.register_record(0, record)

    base = torch.zeros(12, dtype=torch.float32)
    concatenated = store.concat_visible(0, base)
    assert concatenated.numel() == 6
    assert torch.allclose(concatenated, record.msa.reshape(-1))

    masks = store.collect_masks(0)
    assert "msa" in masks
    assert torch.allclose(masks["msa"], record.msa_mask)
