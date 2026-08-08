"""Sampling engine for RBM generated sequences."""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import pandas as pd
import torch
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from selex_rbm.config import write_toml_config
from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    collapse_beta_potts_to_single,
    onehot_to_rna_seq,
    sample_from_rbm,
    sample_from_single_rbm,
)
from selex_rbm.serialization import load_tensor_payload
from selex_rbm.utils import pick_free_gpu

from .config import SampleRunConfig, serialise_sample_config
from .annealing import AnnealingSchedule, default_schedule, simulated_annealing_samples

RbmModel = Union[MultiTemperatureRBM, SingleTemperatureRBM]


@dataclass
class SamplingResult:
    output_dir: Path
    csv_path: Path
    metadata_path: Path
    summary_path: Path


_EPOCH_PATTERN = re.compile(r"(\d+)")


def _extract_epoch(path: Path) -> int:
    match = _EPOCH_PATTERN.search(path.stem)
    if not match:
        return -1
    return int(match.group(1))


def _list_checkpoint_candidates(root: Path) -> list[Tuple[int, Path]]:
    if not root.exists():
        return []
    candidates = []
    for path in root.glob("checkpoint_epoch_*.pth"):
        epoch = _extract_epoch(path)
        if epoch >= 0:
            candidates.append((epoch, path))
    return sorted(candidates, key=lambda item: item[0])


def _resolve_checkpoint_path(cfg: SampleRunConfig) -> Path:
    search_roots: List[Path] = []

    def _add_root(path: Path) -> None:
        resolved = path
        if resolved not in search_roots:
            search_roots.append(resolved)

    _add_root(cfg.checkpoint_dir)

    data_dir = Path(cfg.data_dir)
    _add_root(data_dir / cfg.checkpoint_dir.name)
    _add_root(data_dir / "processed" / "counts" / cfg.checkpoint_dir.name)

    for root in search_roots:
        candidate = root / f"checkpoint_epoch_{cfg.epoch}.pth"
        if candidate.exists():
            return candidate

    best_epoch = -1
    best_path: Path | None = None
    exact_message: str | None = None
    for root in search_roots:
        for epoch, path in _list_checkpoint_candidates(root):
            if epoch <= cfg.epoch and epoch > best_epoch:
                best_epoch = epoch
                best_path = path
                exact_message = f"<= requested epoch {cfg.epoch}"

    if best_path is None:
        over_epoch = None
        over_path: Path | None = None
        for root in search_roots:
            for epoch, path in _list_checkpoint_candidates(root):
                if epoch >= cfg.epoch and (over_epoch is None or epoch < over_epoch):
                    over_epoch = epoch
                    over_path = path
        if over_path is not None and over_epoch is not None:
            best_epoch = over_epoch
            best_path = over_path
            exact_message = f">= requested epoch {cfg.epoch}"

    if best_path is None:
        for root in search_roots:
            for epoch, path in _list_checkpoint_candidates(root):
                if epoch > best_epoch:
                    best_epoch = epoch
                    best_path = path
                    exact_message = "highest available"

    if best_path is not None:
        print(
            (
                f"[WARN] checkpoint_epoch_{cfg.epoch}.pth not found under "
                f"{cfg.checkpoint_dir}. Falling back to checkpoint_epoch_{best_epoch}.pth "
                f"from {best_path.parent} ({exact_message})."
            ),
            file=sys.stderr,
        )
        return best_path

    search_list = ", ".join(str(root) for root in search_roots)
    raise FileNotFoundError(
        f"Unable to locate checkpoint for epoch {cfg.epoch} under any of: {search_list}"
    )


def _checkpoint_path(cfg: SampleRunConfig) -> Path:
    return _resolve_checkpoint_path(cfg)


def _default_output_dir(checkpoint_path: Path, ignore_g: bool) -> Path:
    match = re.search(r"epoch[_\-]?(\d+)", checkpoint_path.stem, re.IGNORECASE)
    base = checkpoint_path.parent / f"epoch_{match.group(1)}" if match else checkpoint_path.parent
    if ignore_g:
        return base.with_name(base.name + "_Eonly")
    return base


def _load_rbm(ckpt_path: Path, device: torch.device) -> Tuple[str, RbmModel, int]:
    payload = load_tensor_payload(ckpt_path, map_location=device)
    state = payload["model_state_dict"] if "model_state_dict" in payload else payload

    weight_param = next(v for k, v in state.items() if k.endswith("W"))
    D, Q, hidden_e = weight_param.shape
    if Q != 4:
        raise ValueError("Only Q=4 (A,C,G,U) RBMs are supported.")

    u_param = next((v for k, v in state.items() if k.endswith("U")), None)
    hidden_g = u_param.shape[2] if u_param is not None else hidden_e

    beta_schedule_keys = [k for k in state if k.startswith("beta_schedule")]
    model: RbmModel
    if beta_schedule_keys:
        mdl_type = "MultiTemperatureRBM"
        if "beta_schedule.fixed_betas" in state:
            num_betas = state["beta_schedule.fixed_betas"].shape[0]
        elif "beta_schedule.diff_params" in state:
            num_betas = state["beta_schedule.diff_params"].shape[0] + 2
        else:
            raise RuntimeError("Unable to infer number of betas from checkpoint.")
        model = MultiTemperatureRBM(D, Q, hidden_e, num_betas, hidden_g).to(device)
    else:
        mdl_type = "SingleTemperatureRBM"
        model = SingleTemperatureRBM(D, Q, hidden_e).to(device)

    model.load_state_dict(state, strict=False)
    model.eval()
    return mdl_type, model, D


def _list_round_files(data_dir: Path) -> List[Tuple[int, Path]]:
    patt = re.compile(r"(\d+)R", re.IGNORECASE)
    files = [
        (int(match.group(1)), path)
        for path in sorted(data_dir.glob("*.csv"))
        if (match := patt.search(path.name))
    ]
    if not files:
        raise FileNotFoundError(f"No *R*.csv files found under {data_dir}")
    return files


def _pick_round_file(data_dir: Path, beta_index: int) -> Tuple[int, Path, int]:
    files = _list_round_files(data_dir)
    idx = beta_index % len(files)
    round_num, path = files[idx]
    return round_num, path, idx


def _load_mode_length_sequences(csv_path: Path, target_len: int) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    if not {"Aptamer_sequence", "read_counts"}.issubset(df.columns):
        raise ValueError(f"{csv_path.name}: missing required columns")

    length_weights: Dict[int, float] = defaultdict(float)
    rows: List[Tuple[str, float]] = []
    for seq, rc in zip(df["Aptamer_sequence"], df["read_counts"]):
        seq_u = str(seq).upper().replace("T", "U").strip()
        rc_f = float(rc)
        rows.append((seq_u, rc_f))
        length_weights[len(seq_u)] += rc_f
    mode_length = max(length_weights.items(), key=lambda kv: kv[1])[0]
    selected_length = target_len or mode_length
    return {s: rc for s, rc in rows if len(s) == selected_length}


def _build_rank_map(seq_counts: Dict[str, float]) -> Dict[str, int]:
    return {
        seq: rank + 1
        for rank, (seq, _) in enumerate(sorted(seq_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    }


def _nearest_map(
    queries: Sequence[str],
    choices: Sequence[str],
    choice_counts: Dict[str, float],
    rank_map: Dict[str, int],
    top_y: int,
) -> Dict[str, List[Dict[str, object]]]:
    if not choices:
        return {q: [] for q in queries}
    distances = cdist(queries, choices, scorer=Levenshtein.distance)
    result: Dict[str, List[Dict[str, object]]] = {}
    for qi, query in enumerate(queries):
        order = sorted(
            range(len(choices)),
            key=lambda ci: (
                distances[qi, ci],
                -choice_counts[choices[ci]],
                choices[ci],
            ),
        )
        neighbours: List[Dict[str, object]] = []
        for ci in order[:top_y]:
            neighbour = choices[ci]
            neighbours.append(
                {
                    "sequence": neighbour,
                    "distance": int(distances[qi, ci]),
                    "orig_count": choice_counts[neighbour],
                    "orig_rank": rank_map[neighbour],
                }
            )
        result[query] = neighbours
    return result


def _write_csv(
    path: Path,
    samples: Sequence[Tuple[str, int]],
    nearest: Dict[str, List[Dict[str, object]]],
    top_y: int,
    encoding: str,
) -> None:
    header = ["sequence", "count"] + sum(
        (
            [f"nearest{idx}_seq", f"dist{idx}", f"orig_count{idx}", f"orig_rank{idx}"]
            for idx in range(1, top_y + 1)
        ),
        [],
    )
    with path.open("w", newline="", encoding=encoding) as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        for seq, cnt in samples:
            row = [seq, cnt]
            for info in nearest.get(seq, []):
                row.extend(
                    [info["sequence"], info["distance"], info["orig_count"], info["orig_rank"]]
                )
            row += [""] * (len(header) - len(row))
            writer.writerow(row)


class SamplingEngine:
    """Coordinate sampling runs based on :class:`SampleRunConfig`."""

    def __init__(self, config: SampleRunConfig) -> None:
        self.config = config

    def _resolve_config(self) -> SampleRunConfig:
        cfg = self.config
        checkpoint_path = _checkpoint_path(cfg)
        output_dir = (
            Path(cfg.output_dir)
            if cfg.output_dir
            else _default_output_dir(checkpoint_path, cfg.ignore_g)
        )
        resolved = cfg.with_updates(output_dir=output_dir)
        self.config = resolved
        return resolved

    def run(self) -> SamplingResult:
        cfg = self._resolve_config()
        output_dir = cfg.output_dir
        if output_dir is None:
            raise ValueError("Resolved sampling config is missing output_dir")
        output_dir.mkdir(parents=True, exist_ok=True)

        summary_lines: List[str] = []

        def log(message: str) -> None:
            print(message)
            summary_lines.append(message)

        if cfg.config_path and cfg.save_config_copy:
            src = Path(cfg.config_path)
            dst = output_dir / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
            log(f"[INFO] Copied config to {dst}")

        resolved_cfg_path = output_dir / "sample_config_resolved.toml"
        write_toml_config(serialise_sample_config(cfg), resolved_cfg_path)
        log(f"[INFO] Wrote resolved config to {resolved_cfg_path}")

        device_str = pick_free_gpu()
        device = torch.device(device_str)
        log(f"[INFO] Using device: {device_str}")

        ckpt_path = _checkpoint_path(cfg)
        mdl_type, rbm, D = _load_rbm(ckpt_path, device)

        round_num, csv_round, beta_idx = _pick_round_file(cfg.data_dir, cfg.beta_index)
        log(f"[INFO] Selected round {round_num} ({csv_round.name}), beta_idx={beta_idx}")

        rbm_model: RbmModel = rbm
        if isinstance(rbm, MultiTemperatureRBM):
            if cfg.ignore_g:
                rbm_model = collapse_beta_potts_to_single(
                    rbm, beta_idx, include_g=False, device=device
                )
                mdl_type = "SingleTemperatureRBM"
                log("[INFO] Collapsed multi-β RBM to single-β (IGNORE_G=True)")
            else:
                rbm_model = rbm

        orig_counts = _load_mode_length_sequences(csv_round, D)
        rank_map = _build_rank_map(orig_counts)
        orig_sequences = list(orig_counts.keys())

        sampler_mode = (cfg.sampler_mode or "gibbs").lower()
        if sampler_mode not in {"gibbs", "annealing"}:
            raise ValueError(f"Unsupported sampler_mode '{cfg.sampler_mode}'")

        schedule: AnnealingSchedule | None = None
        if sampler_mode == "annealing":
            schedule = self._build_annealing_schedule(cfg)
            log(
                "[INFO] Using simulated annealing sampler: temps="
                + ",".join(f"{t:.3g}" for t in schedule.temperatures)
                + f", steps_per_temp={schedule.steps_per_temp}, burn_in={schedule.burn_in}"
            )
            if isinstance(rbm_model, SingleTemperatureRBM):
                vis = simulated_annealing_samples(
                    rbm_model,
                    beta_idx=0,
                    num_samples=cfg.num_samples,
                    schedule=schedule,
                    device=device,
                )
            else:
                vis = simulated_annealing_samples(
                    rbm_model,
                    beta_idx=beta_idx,
                    num_samples=cfg.num_samples,
                    schedule=schedule,
                    device=device,
                )
        else:
            if isinstance(rbm_model, SingleTemperatureRBM):
                vis = sample_from_single_rbm(rbm_model, cfg.num_samples, cfg.burn_in, device)
            else:
                vis = sample_from_rbm(rbm_model, beta_idx, cfg.num_samples, cfg.burn_in, device)
        generated = [onehot_to_rna_seq(vis[i].cpu()) for i in range(vis.size(0))]
        top_samples = Counter(generated).most_common(cfg.top_x)

        nearest_info = _nearest_map(
            [seq for seq, _ in top_samples], orig_sequences, orig_counts, rank_map, cfg.top_y
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = output_dir / f"rbm_samples_{timestamp}.csv"
        _write_csv(csv_path, top_samples, nearest_info, cfg.top_y, cfg.csv_encoding)
        log(f"[INFO] Saved CSV to {csv_path}")

        metadata = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": str(ckpt_path),
            "checkpoint_type": mdl_type,
            "round_num": round_num,
            "beta_index": beta_idx,
            "num_samples": cfg.num_samples,
            "top_x": cfg.top_x,
            "top_y": cfg.top_y,
            "burn_in": cfg.burn_in,
            "ignore_g": cfg.ignore_g,
            "csv": csv_path.name,
            "round_csv": csv_round.name,
            "sampler_mode": sampler_mode,
        }
        if sampler_mode == "annealing":
            metadata.update(
                {
                    "annealing_temperatures": list(schedule.temperatures if schedule else []),
                    "annealing_steps_per_temp": schedule.steps_per_temp if schedule else None,
                    "annealing_burn_in": schedule.burn_in if schedule else None,
                }
            )
        metadata_path = output_dir / f"rbm_samples_{timestamp}.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        log(f"[INFO] Saved metadata to {metadata_path}")

        summary_path = output_dir / "sampling_summary.txt"
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

        return SamplingResult(
            output_dir=output_dir,
            csv_path=csv_path,
            metadata_path=metadata_path,
            summary_path=summary_path,
        )

    def _build_annealing_schedule(self, cfg: SampleRunConfig) -> AnnealingSchedule:
        if cfg.annealing_temperatures and len(cfg.annealing_temperatures) > 0:
            temps = [float(t) for t in cfg.annealing_temperatures]
        else:
            temps = list(default_schedule().temperatures)

        steps_per_temp = cfg.annealing_steps_per_temp or default_schedule().steps_per_temp
        burn_in = cfg.annealing_burn_in if cfg.annealing_burn_in is not None else cfg.burn_in
        return AnnealingSchedule(
            temperatures=temps,
            steps_per_temp=int(steps_per_temp),
            burn_in=int(burn_in),
        )


__all__ = ["SamplingEngine", "SamplingResult"]
