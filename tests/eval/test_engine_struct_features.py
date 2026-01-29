from __future__ import annotations

import json
from pathlib import Path
import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data.struct_features import FeatureRecord, StructuralFeatureStore
from selex_rbm.eval.config import EvalRunConfig
from selex_rbm.eval.engine import EvaluationEngine
from selex_rbm.models import AugmentedVisibleLayout, MultiTemperatureRBM, SingleTemperatureRBM
from selex_rbm.training.services.dataset import DatasetService


def test_evaluation_engine_handles_struct_features(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "1R.csv").write_text(
        "Aptamer_sequence,read_counts\nAAAA,10\nCCCC,5\n",
        encoding="utf-8",
    )
    (data_dir / "2R.csv").write_text(
        "Aptamer_sequence,read_counts\nAAAA,8\nCCCC,12\n",
        encoding="utf-8",
    )

    split_path = tmp_path / "split_info.json"
    payload = {
        "train_seqs": ["AAAA"],
        "test_seqs": ["CCCC"],
        "metadata": {
            "seed": 0,
            "created_at": "2025-10-03T00:00:00Z",
            "dataset_dir": str(data_dir.resolve()),
            "dataset_files": ["1R.csv", "2R.csv"],
            "num_train": 1,
            "num_test": 1,
            "split_fraction": 0.5,
            "version": 1,
        },
    }
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    checkpoint_dir = tmp_path / "ckpt"
    checkpoint_dir.mkdir()
    pretrain_dir = checkpoint_dir / "pretrainE"
    pretrain_dir.mkdir()

    sequence_length = 4
    hidden_factor = 1
    hidden_units = sequence_length * hidden_factor
    msa_tokens = 1
    layout = AugmentedVisibleLayout(
        sequence_length=sequence_length,
        base_states=4,
        include_base=True,
        msa_tokens=msa_tokens,
    )

    single_rbm = SingleTemperatureRBM(sequence_length, 4, hidden_units)
    torch.save(
        {"model_state_dict": single_rbm.state_dict()},
        pretrain_dir / "pretrained_E_in_MultiTemperatureRBM.pth",
    )

    potts_rbm = MultiTemperatureRBM(
        sequence_length,
        4,
        hidden_units,
        num_betas=2,
        hidden_units_g=hidden_units,
        visible_layout=layout,
    )
    torch.save(
        {"model_state_dict": potts_rbm.state_dict()}, checkpoint_dir / "checkpoint_epoch_1.pth"
    )

    manifest_path = tmp_path / "struct_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    def _fake_load_struct_features(
        self, context, dataset
    ):  # pragma: no cover - monkeypatched in test
        records = {
            seq_id: FeatureRecord(msa=torch.zeros(sequence_length, msa_tokens))
            for seq_id in range(dataset.num_seqs)
        }
        store = StructuralFeatureStore.from_records(
            base_dim=sequence_length * 4,
            sequence_length=sequence_length,
            records=records,
        )
        metadata = {
            "sequence_attrs": {"composition_dim": 0, "cluster_dim": 0, "numeric_dim": 0},
            "include_base_one_hot": True,
            "struct_feature_manifest": str(manifest_path),
            "struct_feature_enabled": ["msa"],
        }
        context.metadata["struct_feature_metadata"] = metadata
        context.metadata["struct_feature_manifest"] = metadata["struct_feature_manifest"]
        context.metadata["struct_feature_enabled"] = metadata["struct_feature_enabled"]
        return store, metadata

    cfg = EvalRunConfig(
        data_dir=data_dir,
        checkpoint_dir=checkpoint_dir,
        epoch=1,
        single_checkpoint=pretrain_dir / "pretrained_E_in_MultiTemperatureRBM.pth",
        split_json=split_path,
        struct_features=StructFeatureConfig(
            enabled=["msa"], cache_root=str(tmp_path / "struct_cache")
        ),
        output_dir=tmp_path / "eval_output",
        summary_path=tmp_path / "eval_output" / "summary.txt",
        fac_hidden_unit_e=1,
        fac_hidden_unit_g=1,
    )

    engine = EvaluationEngine(cfg)
    torch.manual_seed(0)

    from selex_rbm import utils as utils_module

    original_pick = utils_module.pick_free_gpu
    utils_module.pick_free_gpu = lambda: "cpu"
    original_loader = DatasetService._load_struct_features
    DatasetService._load_struct_features = _fake_load_struct_features
    try:
        result = engine.run()
    finally:
        utils_module.pick_free_gpu = original_pick
        DatasetService._load_struct_features = original_loader

    assert result.output_dir.exists()
    assert result.summary_path.exists()
    summary_text = result.summary_path.read_text(encoding="utf-8")
    assert "Dot-bracket consistency" in summary_text
    assert "no dot-bracket records available" in summary_text
