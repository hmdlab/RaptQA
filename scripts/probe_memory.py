"""Utility script for short GPU memory parity probes."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from selex_rbm.config import TrainingConfig
from selex_rbm.data import RnaSeqBetaDataset, prepare_train_test_split
from selex_rbm.training import Trainer
from selex_rbm.training.config import apply_runtime_overrides, load_training_config
from selex_rbm.training.sampling import prepare_sampling_resources
from selex_rbm.utils import (
    format_bytes,
    log_cuda_memory,
    normalise_device,
    pick_free_gpu,
    tensor_nbytes,
)


def _derive_output_dir(cfg: TrainingConfig) -> Path:
    pre = cfg.pretrain
    main = cfg.main

    param_str = (
        f"lrMain{main.lr_main}_lrBeta{main.lr_beta}"
        f"_l1sq{main.l1_square_lambda}_betaReg{main.beta_reg_lambda}"
    )

    if pre.enable_E or pre.enable_G:
        param_str += (
            f"_lrE{pre.lr_E}_lrG{pre.lr_G}"
            f"_useE{pre.enable_E}_useG{pre.enable_G}_Npre{pre.top_k}"
            f"_epE{pre.epochs_E}_epG_{pre.epochs_G}_cdPre{pre.cd_k}"
        )

    param_str += (
        f"_epMain{main.epochs}_usePCD{main.use_pcd}"
        f"_hE{pre.hidden_factor_E}_hG{pre.hidden_factor_G}_batch{main.batch_size}"
        f"_pctStart{main.pct_start}_divFactor{main.div_factor}"
        f"_finalDiv{main.final_div_factor}_threePhase{main.three_phase}"
    )

    return Path(cfg.data.data_dir).expanduser() / f"Result_{param_str}"


def _load_metrics_timestamps(metrics_path: Path) -> List[datetime]:
    epochs_seen: Dict[int, datetime] = {}
    with metrics_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            record = json.loads(line)
            if record.get("phase") != "main" or record.get("split") != "train":
                continue
            epoch = int(record.get("epoch", -1))
            if epoch not in epochs_seen:
                epochs_seen[epoch] = datetime.fromisoformat(record["timestamp"])
    return [epochs_seen[idx] for idx in sorted(epochs_seen)]


def _compute_epoch_deltas(timestamps: Iterable[datetime]) -> List[float]:
    ordered = list(sorted(timestamps))
    deltas: List[float] = []
    for prev, curr in zip(ordered, ordered[1:]):
        deltas.append((curr - prev).total_seconds())
    return deltas


def _collect_component_bytes(sampling) -> Dict[str, int]:
    components: Dict[str, int] = {}
    components["train_weights"] = tensor_nbytes(sampling.train_weights)
    components["test_weights"] = tensor_nbytes(sampling.test_weights)
    if sampling.gpu is not None:
        gpu = sampling.gpu
        components.update(
            {
                "all_onehot": tensor_nbytes(gpu.all_onehot),
                "all_bidx": tensor_nbytes(gpu.all_bidx),
                "train_indices": tensor_nbytes(gpu.train_indices),
                "test_indices": tensor_nbytes(gpu.test_indices),
                "train_onehot": tensor_nbytes(gpu.train_onehot),
                "train_bidx": tensor_nbytes(gpu.train_bidx),
                "test_onehot": tensor_nbytes(gpu.test_onehot),
                "test_bidx": tensor_nbytes(gpu.test_bidx),
            }
        )
    return components


def run_sampling_breakdown(
    *,
    config_path: Path,
    device: Optional[str],
    top_k: Optional[int],
    load_E_from: Optional[Path],
    skip_pretrain: bool,
    delete_caches: List[str],
) -> Dict[str, object]:
    cfg = load_training_config(str(config_path))
    apply_runtime_overrides(cfg, device=device)

    if top_k is not None:
        cfg.pretrain.top_k = int(top_k)
    if skip_pretrain:
        cfg.pretrain.epochs_E = 0
        cfg.pretrain.epochs_G = 0
    if load_E_from is not None:
        cfg.pretrain.load_E_from = str(load_E_from.resolve())

    device_candidate = cfg.runtime.device or pick_free_gpu()
    canonical_device, remapped_from = normalise_device(device_candidate)

    dataset = RnaSeqBetaDataset(cfg.data.data_dir)
    train_seqs, test_seqs, _ = prepare_train_test_split(
        dataset=dataset,
        split_file=cfg.data.split_file,
        test_fraction=cfg.data.test_fraction,
        random_seed=cfg.data.split_seed,
    )

    train_indices: List[int] = []
    test_indices: List[int] = []
    for i in range(len(dataset)):
        _, _, _, seq_id = dataset.get_full_record(i)
        seq_str = dataset.id_to_seq[seq_id]
        if seq_str in test_seqs:
            test_indices.append(i)
        else:
            train_indices.append(i)

    device_obj = torch.device(canonical_device)
    if torch.cuda.is_available() and device_obj.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        log_cuda_memory("sampling_breakdown:before", device_obj)

    sampling = prepare_sampling_resources(
        dataset,
        train_indices=train_indices,
        test_indices=test_indices,
        batch_size=cfg.main.batch_size,
        use_gpu_sampling=cfg.main.use_gpu_sampling,
        device=device_obj,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
        recycle_subsets=cfg.main.recycle_gpu_sampling_caches,
        recycle_buffer_shards=cfg.main.recycle_buffer_shards,
    )

    components = _collect_component_bytes(sampling)

    allocated = None
    reserved = None
    if torch.cuda.is_available() and device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)
        allocated = torch.cuda.memory_allocated(device=device_obj)
        reserved = torch.cuda.memory_reserved(device=device_obj)

    post_delete: Dict[str, int] = {}
    if (
        delete_caches
        and sampling.gpu is not None
        and torch.cuda.is_available()
        and device_obj.type == "cuda"
    ):
        gpu = sampling.gpu
        for name in delete_caches:
            target = name.lower()
            if target == "train_onehot" and hasattr(gpu, "train_onehot"):
                gpu.train_onehot = None  # type: ignore[assignment]
            elif target == "test_onehot" and hasattr(gpu, "test_onehot"):
                gpu.test_onehot = None  # type: ignore[assignment]
            elif target == "all_onehot" and hasattr(gpu, "all_onehot"):
                gpu.all_onehot = None  # type: ignore[assignment]
            elif target == "train_bidx" and hasattr(gpu, "train_bidx"):
                gpu.train_bidx = None  # type: ignore[assignment]
            elif target == "test_bidx" and hasattr(gpu, "test_bidx"):
                gpu.test_bidx = None  # type: ignore[assignment]
            elif target == "all_bidx" and hasattr(gpu, "all_bidx"):
                gpu.all_bidx = None  # type: ignore[assignment]
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device_obj)
        post_delete = {
            "allocated_bytes": torch.cuda.memory_allocated(device=device_obj),
            "reserved_bytes": torch.cuda.memory_reserved(device=device_obj),
        }
        log_cuda_memory("sampling_breakdown:post_delete", device_obj)

    result: Dict[str, object] = {
        "mode": "sampling_breakdown",
        "config_path": str(config_path),
        "requested_device": device,
        "device_candidate": device_candidate,
        "device_canonical": canonical_device,
        "device_remapped_from": remapped_from,
        "top_k": top_k if top_k is not None else cfg.pretrain.top_k,
        "load_E_from": cfg.pretrain.load_E_from,
        "skip_pretrain": skip_pretrain,
        "component_bytes": components,
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
        "post_delete_bytes": post_delete,
    }

    human_components = {key: format_bytes(value) for key, value in components.items()}
    result["component_human_readable"] = human_components

    if post_delete:
        result["post_delete_human_readable"] = {k: format_bytes(v) for k, v in post_delete.items()}

    return result


def run_probe(
    *,
    config_path: Path,
    device: Optional[str],
    top_k: Optional[int],
    load_E_from: Optional[Path],
    main_epochs: Optional[int],
    skip_pretrain: bool,
    entrypoint: str,
) -> Dict[str, object]:
    cfg = load_training_config(str(config_path))

    # Apply runtime overrides first so metadata snapshots match the invocation.
    apply_runtime_overrides(cfg, device=device)

    if top_k is not None:
        cfg.pretrain.top_k = int(top_k)
    if skip_pretrain:
        cfg.pretrain.epochs_E = 0
        cfg.pretrain.epochs_G = 0
    if load_E_from is not None:
        cfg.pretrain.load_E_from = str(load_E_from.resolve())
    if main_epochs is not None:
        cfg.main.epochs = int(main_epochs)

    device_candidate = cfg.runtime.device or pick_free_gpu()
    canonical_device, remapped_from = normalise_device(device_candidate)

    summary_pre = None
    summary_post = None
    max_reserved = None
    max_allocated = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        summary_pre = torch.cuda.memory_summary()

    t0 = time.perf_counter()
    if entrypoint == "legacy":
        from selex_rbm_core import main as legacy_main

        legacy_main(cfg)
    else:
        Trainer(cfg).run()
    wall = time.perf_counter() - t0

    if torch.cuda.is_available():
        summary_post = torch.cuda.memory_summary()
        max_reserved = torch.cuda.max_memory_reserved()
        max_allocated = torch.cuda.max_memory_allocated()

    output_dir = _derive_output_dir(cfg)
    metrics_path = output_dir / "metrics.jsonl"

    epoch_stats: Dict[str, object] = {}
    if metrics_path.exists():
        epoch_timestamps = _load_metrics_timestamps(metrics_path)
        if len(epoch_timestamps) >= 2:
            deltas = _compute_epoch_deltas(epoch_timestamps)
            epoch_stats = {
                "epochs_recorded": len(epoch_timestamps),
                "per_epoch_seconds": deltas,
                "per_epoch_avg_seconds": statistics.mean(deltas),
            }
        else:
            epoch_stats = {"epochs_recorded": len(epoch_timestamps), "per_epoch_seconds": []}

    result: Dict[str, object] = {
        "config_path": str(config_path),
        "requested_device": device,
        "device_candidate": device_candidate,
        "device_canonical": canonical_device,
        "device_remapped_from": remapped_from,
        "top_k": top_k if top_k is not None else cfg.pretrain.top_k,
        "load_E_from": cfg.pretrain.load_E_from,
        "skip_pretrain": skip_pretrain,
        "entrypoint": entrypoint,
        "wall_time_seconds": wall,
        "output_dir": str(output_dir),
        "metrics_path": str(metrics_path),
        "max_memory_reserved_bytes": max_reserved,
        "max_memory_allocated_bytes": max_allocated,
        "memory_summary_pre": summary_pre,
        "memory_summary_post": summary_post,
        "epoch_stats": epoch_stats,
        "resolved_config": asdict(cfg),
    }

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a short GPU memory probe.")
    parser.add_argument(
        "--config", required=True, type=Path, help="TOML configuration file to load."
    )
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. cuda:0).")
    parser.add_argument(
        "--top-k", type=int, default=None, help="Override pretrain.top_k for this run."
    )
    parser.add_argument(
        "--load-E-from",
        type=Path,
        default=None,
        help="Path to an existing pretrain checkpoint to load (skips E pretrain).",
    )
    parser.add_argument(
        "--main-epochs",
        type=int,
        default=None,
        help="Override the main training epochs.",
    )
    parser.add_argument(
        "--skip-pretrain",
        action="store_true",
        help="Set pretrain epochs to zero so only the main loop runs.",
    )
    parser.add_argument(
        "--entrypoint",
        choices=["refactored", "legacy"],
        default="refactored",
        help="Choose between the refactored Trainer CLI or the legacy shim.",
    )
    parser.add_argument(
        "--sampling-breakdown",
        action="store_true",
        help="Only build sampling resources and report component-wise memory usage.",
    )
    parser.add_argument(
        "--delete-caches",
        nargs="*",
        choices=[
            "train_onehot",
            "test_onehot",
            "all_onehot",
            "train_bidx",
            "test_bidx",
            "all_bidx",
        ],
        default=None,
        help="After sampling breakdown, drop the selected GPU caches and report memory (debug only).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the probe summary as JSON.",
    )

    args = parser.parse_args()

    if args.sampling_breakdown:
        result = run_sampling_breakdown(
            config_path=args.config,
            device=args.device,
            top_k=args.top_k,
            load_E_from=args.load_E_from,
            skip_pretrain=args.skip_pretrain,
            delete_caches=args.delete_caches or [],
        )
    else:
        result = run_probe(
            config_path=args.config,
            device=args.device,
            top_k=args.top_k,
            load_E_from=args.load_E_from,
            main_epochs=args.main_epochs,
            skip_pretrain=args.skip_pretrain,
            entrypoint=args.entrypoint,
        )

    output = json.dumps(result, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":  # pragma: no cover
    main()
