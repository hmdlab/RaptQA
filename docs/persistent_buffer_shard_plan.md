# Persistent Buffer Shard Recycling Plan

_Last updated: 2025-09-25 (post-implementation update)_

## Goals
- Re-introduce persistent GPU sampling buffers to reduce VRAM churn while keeping default behaviour unchanged (opt-in via config flag).
- Provide deterministic fallbacks (CPU / chunked) when GPU memory is insufficient, with observability so operators understand which path executed.
- Supply regression tests and benchmarks comparing legacy behaviour, recycled buffers, and fallback modes.

## Scope & Deliverables
1. **Configuration Surface** ✅ 2025-09-25
   - `[main].recycle_buffer_shards` 追加済み（デフォルト `false`）。README / Developer Guide / Performance Notes / probe_memory スクリプト更新済み。
   - 起動時に `[INFO] Enabled persistent buffer shard recycling ...` を出力し、Telemetry で使用状況を観測可能にした。
2. **Implementation Outline** ✅ 2025-09-25
   - `selex_rbm.training.sampling.BufferShardManager` を導入し、GPU サンプリング初期化・`GpuSamplingTensors.materialise_*` 経由で再利用。
   - `torch.cuda.mem_get_info` 判定と CUDA OOM ハンドリングでの CPU フォールバックを実装。`SamplingResources.fallback_reason` で trainer ログへ伝播。
3. **Testing Strategy** ✅ 2025-09-25
   - `tests/test_sampling_resources.py` に shard 再利用テストと強制フォールバックテストを追加（CPU 環境互換）。
  - GPU 統合テストは CI リソース待ち。GPU runner 確保後に `config/tests/toy_smoke.toml` + `recycle_buffer_shards=true` の smoke を追加予定。
4. **Benchmarks & Validation** ⏳
   - RAPT3 main / heavy ログでの VRAM 測定は未着手。実装確認後に `docs/performance_notes.md` へピーク/スループット差を追記する。
   - Release ノートの「Validation Evidence」表に結果を反映すること。
5. **Documentation** ✅ 2025-09-25
   - README、Developer Guide、Performance Notes を更新し、断片化抑止とピーク削減トレードオフ、WARN ログの扱いを記録。

## Dependencies & Timeline
- Config + manager implementation: target start 2025-09-27, complete by 2025-09-30.
- GPU integration tests require access to CI runner with CUDA; schedule once implementation merged.
- Benchmarks to run immediately after tests pass; expected 0.5 day to collect and document.

## Open Questions
- Do we need per-dataset shard sizing heuristics or will static buckets suffice?
- Should telemetry hook into existing run metadata (e.g., `run_manifest.json`) for long-term tracking?
- Need confirmation from ops whether fallback warnings should escalate to errors in production jobs.

_Keep this document updated as design decisions land. Benchmarks / GPU CI テストを完了したら、`docs/development_plan.md` の Phase 4 リストと Progress Log を再更新すること。_
