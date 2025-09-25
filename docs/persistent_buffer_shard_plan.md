# Persistent Buffer Shard Recycling Plan

_Last updated: 2025-09-25_

## Goals
- Re-introduce persistent GPU sampling buffers to reduce VRAM churn while keeping default behaviour unchanged (opt-in via config flag).
- Provide deterministic fallbacks (CPU / chunked) when GPU memory is insufficient, with observability so operators understand which path executed.
- Supply regression tests and benchmarks comparing legacy behaviour, recycled buffers, and fallback modes.

## Scope & Deliverables
1. **Configuration Surface**
   - Add `[main].recycle_buffer_shards` (bool, default `false`).
   - Document interaction with existing `main.recycle_gpu_sampling_caches` toggle; when both are enabled, shard recycling should layer on top without breaking compatibility.
   - Emit telemetry (JSONL + console) noting when shards are initialised, reused, or released.
2. **Implementation Outline**
   - Introduce `BufferShardManager` responsible for allocating tensor pools keyed by (device, dtype, shape bucket).
   - Integrate manager in sampler hot paths (PCD chains, evaluation samplers). Re-use existing cache lifecycle hooks where possible.
   - Detect OOM or insufficient VRAM via `torch.cuda.mem_get_info()`; on failure, degrade to chunked CPU sampler with a warning.
3. **Testing Strategy**
   - Unit tests covering `BufferShardManager` (allocation, reuse, release) using `torch.cuda.is_available()` gating + CPU simulation.
   - Integration test (GPU optional) running `config/toy_smoke.toml` with `recycle_buffer_shards=true` to ensure training completes and telemetry is emitted.
   - CPU fallback test monkeypatching `torch.cuda.mem_get_info` to force low-memory behaviour.
4. **Benchmarks & Validation**
   - Re-run RAPT3 main 1000-epoch and heavy logging scenarios with shard recycling on/off; record VRAM deltas and throughput in `docs/performance_notes.md`.
   - Update release notes "Validation Evidence" table with benchmark dates/results.
5. **Documentation**
   - Update `docs/README.md` and `docs/developer_guide.md` to describe the new flag and fallback behaviour once implemented.
   - Add troubleshooting notes (e.g., how to disable recycling if memory fragmentation occurs).

## Dependencies & Timeline
- Config + manager implementation: target start 2025-09-27, complete by 2025-09-30.
- GPU integration tests require access to CI runner with CUDA; schedule once implementation merged.
- Benchmarks to run immediately after tests pass; expected 0.5 day to collect and document.

## Open Questions
- Do we need per-dataset shard sizing heuristics or will static buckets suffice?
- Should telemetry hook into existing run metadata (e.g., `run_manifest.json`) for long-term tracking?
- Need confirmation from ops whether fallback warnings should escalate to errors in production jobs.

_Keep this document updated as design decisions land. Once implementation starts, move completed items into `docs/development_plan.md` progress log._
