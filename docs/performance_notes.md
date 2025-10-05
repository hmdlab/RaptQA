# Performance Notes

## Sampler VRAM Policy (2025-09-28)

- VRAM heuristics for GPU sampling now live in `selex_rbm/training/heuristics.py`. The
  default policy requires **256 MiB** of free headroom, adds at least **128 MiB** absolute slack, and
  otherwise enforces a **10% safety ratio** relative to the estimated sampling tensor footprint.
- Decisions are logged via the sampler fallback warning with structured metrics, e.g.
  `[WARN] ... Insufficient free GPU memory for sampling shards (policy); free=256.00 MiB, required=3.20 GiB, safety=320.00 MiB -> Insufficient free GPU memory for sampling shards (policy)`.
  These payloads align with `docs/post_release_runbook.md` VRAM audit steps and can be scraped by
  telemetry collectors. Whenever the decision stays on GPU the logger emits `free=…` / `required=…`
  lines in the debug channel when `SELEX_RBM_MEMORY_DEBUG=1`.
- Policy parameters expose a single entry point for future tuning (e.g. low-memory hosts). Update the
  dataclass defaults in the helper and add a matching regression test before deploying changes.
- TOML configs can override the defaults via `[runtime.sampler_memory]` (`min_free_mib`,
  `absolute_safety_mib`, `safety_ratio`). VRAM guard chunking now honours `[runtime.vram_guard]
  chunk_candidates`, allowing explicit shard sizes when the dense counts tensor approaches the
  threshold; chunked or CPU fallbacks emit `stage=trainer_counts_global` telemetry entries.

## Structural Feature Benchmarks (2025-09-29–30)

- Scripted collection: `python scripts/performance/struct_feature_benchmark_report.py --config <toml> --note artifacts/struct_cache/benchmark.md --output-dir artifacts/struct_cache/benchmarks --tag "<date> – <label>" --struct-parallel-backend thread --struct-parallel-workers 2`. The helper persists paired ON/OFF JSON summaries and appends Markdown with elapsed deltas; add `--struct-cache-root` when reusing cached external-tool outputs.
- RAPT3 struct features (legacy trainer, 200 epochs):
  - Struct ON — elapsed **1:08.27**, max RSS **1.80 GB**, user time **69.5 s**.
  - Struct OFF — elapsed **1:00.50**, max RSS **1.78 GB**, user time **62.4 s**.
  - Delta: **+7.77 s** wall-clock / **+0.02 GB** peak RSS. Raw metrics: `artifacts/struct_cache/rapt3/benchmarks/20250929/summary.json`。
- Toy dataset (service-mode stubs, automation sanity):
  - Struct ON — elapsed **1.086 s**, visible_dim 91, cache_hit `False`.
  - Struct OFF — elapsed **0.113 s**, visible_dim 40, cache_hit `None`。
  - Delta: **+0.973 s**（tag `2025-09-30 – automation stub`）。
- Next steps:
  - 実バイナリ (CapR/LocARNA/ViennaRNA) を用いたサービスモード実行で同じスクリプトを再実施し、ここに追記する。
  - `/usr/bin/time -v` の VRAM 計測値（ON/OFF）のペアも取得して本メモに追記、回帰監視に活用する。

## MAFFT Cluster MSA Runtime (2025-10-03)

- コマンド: `python -m scripts.preprocess.build_msa_from_dataset --data-dir data/RAPT3/processed/counts --output-root artifacts/struct_cache/rapt3/mafft_ginsi_full --clusters 200 --max-per-cluster 200 --threads 32 --mafft $(command -v mafft) --mafft-mode=--globalpair`
- 実測時間（MAFFT v7.526, 16〜32 スレッド, RAPT3 ≈117k 配列, 200 クラスタ, 各クラスタ 200 配列上限）:
  - 10 クラスタ (16 スレッド): **30.3 s** — `artifacts/struct_cache/rapt3/msa_runs/20251003/mafft_ginsi_stage10.json`
- 50 クラスタ (16 スレッド): **41.8 s** — `.../mafft_ginsi_stage50.json`
- 全量 (32 スレッド): **75.4 s** — `.../mafft_ginsi_full.json`
- 生成物: `artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json`（クラスタ manifest）、`..._metadata.csv`（クラスタ統計）、`.../cluster_fastas/`（クラスタ別 FASTA）。
- 10 分超過クラスタは発生せず。構成パラメータは `[runtime.struct_features.msa_tools].manifest` を同 manifest に切り替えるだけで再利用できる。
- クラスタサイズは上限 200 配列で切り詰められており、stage10/50/全量いずれの metadata CSV でも `num_sequences`=200 が維持される（`--max-per-cluster 200` 設定による）。より偏りを反映させる場合は上限値を緩和して再生成する。
- TODO (任意): LocARNA 版との精度比較（STAR 信頼度、ΔG、SCI）および RaptRanker クラスタ分布との相関分析。

## クラスタリングツール比較ログ (2025-10-04)

- `artifacts/raptr3/benchmarks/clustering_summary.json` は `entries` 配列に
  アルゴリズム別のメタデータを保持する。主要フィールドは下記の通り:
  - `algorithm`: `aptamer_runner` / `fastaptamer` / `rbm` など。
  - `stage`: 実行フェーズ。例: `create_graph_sweep`, `legacy_chroot_runs`,
    `struct_cluster_checks`。
  - `parameters`: ハイパーパラメータや sweep 条件。
  - `metrics`: ノード/エッジ数、runtime、モジュラリティ、ARI/AMI の統計。
  - `configurations`: 個別条件ごとの詳細メトリクス。
  - `tests` (rbm only): TemperatureDependent/SingleBeta の回帰テスト結果。
  - `artifacts`: 参照すべき summary JSON やクラスタ TSV のパス。
- 元データは同ディレクトリ内の個別 JSON や `tmp/clustering_bench/fastaptamer_clusters.tsv` に残している。追加ツールを試した際は同じフォーマットで追記すること。
- 2025-10-04: AptamerRunner docker (`predict-structures` 2.55s, `create-graph` 229.94s) を RAPT3 subset 2000 配列で再計測。`tmp/clustering_bench/aptamer_runner/predict/rapt3_subset_2000` に構造 FASTA と XGMML (2000 nodes / 3 edges) を保存し、ログは `artifacts/raptr3/benchmarks/20251004/aptamer_runner_{predict,create_graph}.log` に残した。
- 2025-10-04: `create-graph` を `-t both -e 6 -d 20` で再実行し、576,342 本のエッジを持つグラフを生成。`python -m community` (Louvain) でクラスタリングすると 4 クラスター（最大 623 配列）が得られた。割り当ては `artifacts/raptr3/benchmarks/20251004/aptamer_runner_clusters_louvain.tsv`、概要は `aptamer_runner_clusters_louvain.json` に保存。
- 2025-10-04: `scripts/performance/run_aptamer_graph_sweep.py` で `-t both`、`-e {4,6,8}`、`-d {15,20,25}` を一括実行。いずれも 2,000 ノードで、エッジ数は 165,689（tree≤15）→576,342（tree≤20）→1,028,817（tree≤25）と tree 閾値に依存。各ジョブの runtime は 213.4–231.7 s の範囲に収まり、平均 220.7 s。結果とログは `artifacts/raptr3/benchmarks/20251004/aptamer_runner_graph_sweep_ed4-8_td15-25/` に保存し、`clustering_summary.json` に sweep の集約統計を追記した。
- 2025-10-04: `scripts/clustering/graph_partition.py` で上記 9 通りの XGMML を Louvain 分割し、クラスタ TSV + summary を `.../clusters/` 配下に作成。`scripts/clustering/evaluate_partition_stability.py` で ARI/AMI を算出したところ平均 ARI 0.60（最小 0.35 / 最大 1.00）、平均 AMI 0.61（最小 0.39 / 最大 1.00）。tree 閾値を広げるとクラスタ構造の揺らぎが大きくなる傾向が確認でき、評価結果は `.../partition_eval.json` に保存。
- 2025-10-04: `scripts/preprocess/extract_cluster_fastas.py` を用意し、上記 Louvain 割り当てからクラスタ別 FASTA を吐き出すワークフローを整備。成果物（FASTA + メタデータ JSON）は `.../clusters/` および `.../cluster_metadata/` に配置し、後続の MAFFT/manifest 生成で再利用可能になった。
- 2025-10-04: `scripts/preprocess/run_mafft_on_clusters.py` で `mafft --globalpair --maxiterate 1000` を各クラスタに適用。39 クラスタの平均 runtime は **10.1 s**（最大 **47.4 s**）で、整列結果は `artifacts/struct_cache/rapt3/mafft_from_sweep/<assignment>/cluster_*/alignment.fasta` に保存。サマリーは `artifacts/struct_cache/rapt3/mafft_from_sweep_summary.json` に記録した。
- GraphClust2 (docker-galaxy-graphclust) は 600s pull 後に CLI 実行手段が見つからず、Galaxy Web UI 経由でのワークフロー実行が前提のため現状ベンチマーク不可。ジョブ投入方法が確立し次第リトライ。
- RNAscClust (Freiburg 配布) は 2025-10-04 現在 404 応答で配布物が取得できず導入失敗。代替ミラー確認またはメンテナンス状況の問い合わせが必要。

## RaptRanker クラスタリング Runtime (2025-10-03)

- 入力準備: `python -m scripts.preprocess.prepare_raptranker_inputs --data-dir data/RAPT3/processed/counts --output-dir artifacts/raptr3/raptranker_inputs`（stage_5000 / stage_20000 / full FASTA を生成済み）。
- 実行コマンド例: `python -m scripts.preprocess.run_raptranker --input-fasta artifacts/raptr3/raptranker_inputs/stages/stage_5000_raptranker.fasta --output-dir artifacts/raptr3/raptranker_runs/stage_5000 --stage-name stage_5000 --raptranker-bin external/RaptRanker/bin/RaptRanker --threads 4`。`stage_20000` / `stage_full` では `--threads 8` を指定する。
- 推奨段階実行: 1) stage_5000（ドライラン, threads=4）で SQLite と cluster_manifest.json を生成、2) stage_20000（threads=8）で 20k 件のクラスタリングを本番値で計測、3) stage_full（threads=8）で最終 manifest を固定。各ステージの成果物は `artifacts/raptr3/raptranker_runs/<stage>/` に保存し、`metrics.json` と `cluster_manifest.json` をアーカイブする。
- 計測結果（`artifacts/raptr3/raptranker_runs/summary.json`）:

| Stage       | 配列数 | Threads | Runtime (s) | Cluster 数 |
|-------------|--------|---------|-------------|-------------|
| stage_5000  | 5,000  | 4       | 23.50       | 123,691     |
| stage_20000 | 20,000 | 8       | 106.68      | 568,870     |
| stage_full  | 20,000 | 8       | 110.00      | 568,870     |

- CPU リソース: RaptRanker は CPU のみを使用し、GPU 消費は 0。`--threads` で並列度を制御し、現状は 8 スレッドまで検証済み（stage_20000 / stage_full）。それ以上の並列度は未計測のため、CI や夜間バッチでも `threads≤8` を上限として運用する。
- 追加メトリクス: 集計ビュー `artifacts/raptr3/raptranker_runs/20251003/metrics.json` にステージ別の runtime / スレッド数 / manifest パスをまとめている。再実行時はこのファイルを更新してドリフトを監視する。
- stage_full は現状 stage_20000 と同じ 20k サブセットを対象としており、117k まで拡張する追加ステージは別タスクで追跡中。


## Simulated Annealing Sampler (2025-09-28)

- `selex_rbm/sampling/annealing.py` introduces a temperature schedule-based sampler. Configs can opt in
  via `sampler_mode = "annealing"` with `[sampling]` keys:
  - `annealing_temperatures = [2.0, 1.5, 1.0, 0.8, 0.6]` (example)
  - `annealing_steps_per_temp = 10`
  - `annealing_burn_in = 50` (falls back to `burn_in` when omitted)
- CLI support (`selex-rbm-sample`) mirrors the TOML keys: `--sampler-mode annealing`,
  `--annealing-temperatures 2.0,1.0,0.6`, `--annealing-steps-per-temp`, `--annealing-burn-in`.
- Current validation: CPU toy/RAPT3 smokes confirm deterministic annealing loops (see development plan
  log 2025-09-28). Next step is to run the same configs on CUDA hosts and compare top-k overlap vs
  legacy Gibbs sampling before enabling annealing by default.
- Gibbs vs annealing comparison (`python -m scripts.performance.compare_sampling_modes --config config/tests/toy_sampling.toml`):
  - Top-200 overlap on `toy_data_10` was 0 (Gibbs total count 224 vs annealing 269), indicating the annealing
    sampler explores additional sequences under the same sample budget.
  - Reducing to Top-50 yielded the same pattern (0 overlap; totals 72 vs 102). A deeper RAPT3 test is now
    available using a freshly generated 200-epoch checkpoint (see below).
  - Summary JSON now records reference coverage and KL divergence between Gibbs/annealing distributions; toy run
    shows coverage≈1% because the round counts are dominated by sequences not sampled within 50 draws.
- Batch comparison (`python -m scripts.performance.batch_compare_sampling`):
  - Toy dataset (Top-50/200, schedule `warm` = [2.0,1.5,1.0,0.8,0.6]×5, burn-in 100) reproduces zero-overlap behaviour; Gibbs coverage remains ~0%, annealing improves to ≈2.2% for Top-200.
  - RAPT3 (200-epoch checkpoint, schedules `warm` and `cool`) results:
    | Schedule | Top-X | Overlap | Gibbs Coverage | Annealing Coverage | KL |
    |----------|-------|---------|----------------|--------------------|----|
    | warm     | 200   | 52.5 %  | 0.156 | 0.159 | 7.42 |
    | warm     | 1000  | 15.2 %  | 0.156 | 0.166 | 13.9 |
    | cool     | 200   | 52.0 %  | 0.158 | 0.160 | 7.58 |
    | cool     | 1000  | 15.1 %  | 0.159 | 0.163 | 13.8 |
  - Both schedules substantially increase round coverage while keeping overlap modest; cooler schedule offers slightly higher coverage with similar overlap/KL. Future work: benchmark more aggressive tails and evaluate downstream enrichment metrics before changing defaults.
- RAPT3 comparison (local checkpoint `checkpoint_epoch_150.pth` generated 2025-09-28): Gibbs vs annealing on
  50k samples
  - Top-1000 overlap: 164 sequences (16.4%). Annealing total counts 9,603 vs Gibbs 1,523; mean count delta −41.6
    (annealing assigns higher frequency to shared sequences).
  - Top-200 overlap: 98 sequences (49.0%). Annealing total counts 8,153 vs Gibbs 667. Many motif variants appear
    exclusively in annealing outputs, suggesting deeper exploration when temperature schedule is applied.

### Benchmarks (2025-09-28)
- `config/tests/toy_lowmem_policy.toml` (CPU): 3 main epochs with chunk candidates (`[4]`) completed in **35.7 s** (max RSS ≈ **716 MiB**). VRAM guard remained within threshold on CPU, confirming no spurious chunking despite aggressive sampler headroom (warning-free run).
- `config/tests/rapt3_tiny_smoke.toml` (CPU): 2 main epochs finished in **76.8 s** (max RSS ≈ **996 MiB**). VRAM guard emitted `soft-margin-chunk` with chunk size 256, validating chunked count building + structured warning payload on non-GPU hosts (`status=chunked, free=16384 MiB, requested=128 MiB`).

## Telemetry outputs (2025-09-27)

- `Result_*/telemetry/vram_decisions.jsonl` に VRAM ガードの判定履歴を追記する仕組みを追加。`--vram-threshold` で閾値を変えた場合も同ファイルに記録される。
- アニーリングサンプラーを有効にすると `Result_*/telemetry/temperature_history.jsonl` にステップごとの温度が JSON Lines 形式で保存され、後段の可視化スクリプトからそのまま読み込める。
- SingleBeta ワークフローは `Result_*/single_beta/` 配下に `single_beta_summary.json` と Markdown エクスポートを生成し、簡易サマリーを `docs/performance_notes.md` へ貼り付ける際のテンプレートとしても利用可能。

## GPU smoke (2025-09-28)

- `python -m scripts.ci.run_gpu_smoke --device cuda:0` を再実行し、`artifacts/gpu_smoke/20250928T011049Z` を取得。`max_reserved_mib = 1816.0`, `max_allocated_mib = 1379.7`, `wall_time_seconds = 196.19` と 2025-09-27 ランとほぼ同一の VRAM 指標を維持しつつ、2025-09-26 の初期ベースライン (270.40 s) からは大幅に短縮された。
- `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --baseline 20250926T122952Z --target 20250928T011049Z` はウォールタイムの改善が ±10% を超えたため `DRIFT` 判定。実際には性能向上なので承認済みとして扱い、今後の比較基準を 20250927T155640Z に更新。
- `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --baseline 20250927T155640Z --target 20250928T011049Z --allow-improvement` はすべて `OK`。火/金の定期ランでは直近成功ランをベースラインとして運用し、改善は `--allow-improvement` で許容しつつ、ドリフト検知後に `docs/performance_notes.md` へ記録する。
- `.github/workflows/gpu-smoke.yml` を更新し、CI の火/金ジョブがスモーク実行直後に `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --allow-improvement` を呼ぶようにした。改善は許容されるが、+10% を超える退行が検知された場合はジョブが失敗し即座に可視化される。

## GPU smoke (2025-09-27)

- `python -m scripts.ci.run_gpu_smoke --device cuda:0` を実行し、`config/tests/rapt3_gpu_ci.toml` の 20-epoch RAPT3 プローブを `cuda:0` で計測。`artifacts/gpu_smoke/20250927T155640Z` に `probe_summary.json` / `probe_details.json` を保存した。
- 結果: `max_reserved_mib = 1816.0`, `max_allocated_mib = 1379.7`, `wall_time_seconds = 191.36`。閾値 (≤ 2048 MiB, ≤ 300 s) を十分下回り、2025-09-26 のリファレンス (reserved 1816.0 MiB, wall 270.40 s) と比較してウォールタイムが約 29% 改善。
- 旧 pretrain アーティファクトが欠損していたため、`/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM/RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_100000_cdPre2_epMain0_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/pretrainE/pretrained_E_in_BetaPottsRBM.pth` を同ディレクトリ内の `pretrained_E_in_MultiTemperatureRBM.pth` にシンボリックリンクし、GPU スモークの初期化を復旧した。アーティファクトはリードオンリーで運用すること。
- ドリフト監視用に `python -m scripts.performance.check_gpu_smoke_drift` を追加。`--artifact-root artifacts/gpu_smoke --baseline 20250927T155640Z --target 20250928T011049Z --allow-improvement` のように実行し、閾値 (既定: +10%) を超えた場合は終了コード 1 で検知できる。`--allow-improvement` を付けない場合は ±10% 評価となるため、性能低下の検知や比較対象の更新時に使い分ける。CI 自動実行時はベースライン指定なしで最古/最新を自動選択しつつ改善を許容する。

## GPU Memory Footprint (2025-09-24)

Short 10-epoch probes (`config/reference/rapt3_prod_memprobe.toml`, `scripts/probe_memory.py`) were executed under `CUDA_VISIBLE_DEVICES=1` to reproduce the legacy “device 1” workflow. Key findings (full allocator dumps live under `docs/memory_probes/`):

- **Baseline (top_k = 1e11, no `load_E_from`).** Both the refactored CLI and `selex_rbm_core.py` peak at 21.8 GiB reserved / 22.5 GiB allocated; steady epochs take ≈0.52 s. (`2025-09-24_{refactored,legacy}_topk1e11_loadEoff.json`)
- **Loading the legacy pretrain (`load_E_from=…/epMain200000…`).** VRAM drops to 2.93 GiB with identical per-epoch timing. (`…_topk1e11_loadEon.json`)
- **`pretrain.top_k` sweep.** 1 000 → 4.53 GiB, 5 000 → 19.77 GiB, 10 000 → 21.80 GiB reserved (`…_topk{1000,5000,10000}_loadEoff.json`). Large `top_k` keeps the persistent chain buffers sized to the cap even when the unique sequence count is smaller.
- **Phase isolation.** Pretrain-only runs reproduce the 21.8 GiB peak, whereas main-only (fresh chains) stays at 2.93 GiB; the allocator overhead stems from pretrain caching (`…_pretrain_only_topk1e11.json`, `…_main_only_random_init.json`). A short GPU regression run with both recycling knobs enabled (`config/tests/rapt3_gpu_ci.toml`, `docs/memory_probes/2025-09-26_recycle_on_probe.json`) reports `max_reserved ≈1.77 GiB`, `max_allocated ≈1.35 GiB`, and completes 20 heavy epochs in ≈210 s, confirming the cache reuse path behaves as expected on CUDA 12.9.
- **Extended run check.** A 200-epoch refactored run maintains the 21.8 GiB ceiling and averages ≈0.477 s/epoch, matching the 10-epoch envelope (`…_topk1e11_ep200.json`, `…_loadEon_ep200.json`).
- **Stage tracing (`SELEX_RBM_MEMORY_DEBUG`).** Baseline sampling builds consume ≈76.39 MiB (`all_onehot`) + 68.74 MiB (`train_onehot`) + 7.65 MiB (`test_onehot`) (`2025-09-24_sampling_breakdown_baseline.json`). Removing the train/test slices via `--sampling-breakdown --delete-caches train_onehot test_onehot` drops reserved VRAM to ≈84 MiB (`…_drop_train_test.json`). The 21.79 GiB spike appears at the end of E-pretrain epoch 0 despite only ≈261 MiB active allocations, pointing to the sampling/CD loop’s temporary tensors; skipping pretrain caps the peak below 0.5 GiB (`2025-09-24_stage_refactored_skip_pretrain.json`). サイト単位のストリーミング版 `compute_pseudo_likelihood_incr` に差し替え後は同条件でも reserved ≈1.01 GiB まで抑制できた（`2025-09-24_postfix_stage.json`）。速度面も `scripts/benchmark_pseudo_likelihood.py` で検証しており、`batch_size=8192` では旧実装と同等、`32768` では ≈1.3× 高速 (`docs/benchmarks/2025-09-25_pseudo_likelihood*.json`)。
- **CUDA キャッシュ解放 (`torch.cuda.empty_cache()`)** — Pre-train終了後に呼び出しても GPU 上のテンソルそのもの（`train_onehot` など）は参照が残るため解放されず、空きキャッシュ領域だけがフラッシュされる。10-epoch プローブでも main loop の per-epoch 時間は 0.523 s で変化なし (`2025-09-24_postfix_stage.json`)。cache clear 後も `train_onehot`, `train_bidx` などは直ちに利用できるため性能影響は極小（初回バッチのアロケータヒット率が下がる程度）。
- **Pseudo-likelihood diagnosticsのボトルネック:** E-pretrain の軽量評価で呼び出す `compute_beta_metrics` → `compute_pseudo_likelihood_incr` が `lin_term_beta` / `lin_term_G` を B×D×Q×H（例: 27 660 × 40 × 4 × 160 ≈ 7.0e8 float ≈ 2.6 GiB/テンソル）として展開するため、初回呼び出しで reserved VRAM が ≈22 GiB まで跳ね上がる（`2025-09-24_stage_run_analysis_v4.log`）。当該テンソルをチャンク分割する、あるいは per-site ストリーミングに書き換えることでメモリ圧縮の余地がある。

### Chunked pseudo-likelihood sweep (2025-09-25)

`scripts/benchmark_pseudo_likelihood.py` を拡張し、バッチサイズ・チャンク幅のスイープと CUDA ピークメモリ計測を自動化した。直近の GPU 測定（batch=8192, chunk ∈ {0, 2048}, trials=3; `docs/benchmarks/2025-09-25_pseudo_likelihood_chunk_sweep.json`）では以下の傾向が確認できる:

- chunk=0（完全ベクトル化）: 既存実装と同等の実行時間 (≈26 ms) で、`max_memory_allocated` が ≈7.0 GiB、`max_memory_reserved` が ≈7.3 GiB。
- chunk=2048（サイトチャンク）: `max_memory_allocated` が ≈46 MiB まで低減し、pre-train の 21.8 GiB スパイクと同類のテンポラリ確保を回避できる一方、実行時間は ≈103 ms（約 4× 遅い）。Reserved メモリは CUDA キャッシュのため ≈7.3 GiB を維持するが、active allocation が抑えられることでメモリ逼迫環境でも評価を実行しやすくなる。
- CPU 実行（batch ∈ {512, 1024}, chunk ∈ {0, 256}）では chunk 化によりメモリ改善は得られないが、速度が 0.7×～0.8× まで低下する。CPU での pseudo-likelihood 評価は現状 chunk=0 を推奨。

**運用指針:**

- Pre-train の軽量評価で VRAM に余裕がある場合は引き続き chunk=0 を利用し、従来通り 10-epoch プローブ ≈0.523 s/epoch を維持する。
- 12 GiB 未満の GPU、あるいは A/B 実験で VRAM 上限に達するケースでは chunk=2048 を fallback として利用する。1 epoch あたりの診断が遅くなるため、`enable_heavy_logging=false` かつ少エポック（≤10）で動作確認した上で、本番ジョブでは必要箇所だけ chunk 化する。
- 本トレーニングの heavy eval でも同一チャンク幅を適用可能。pre-train で得た reserved ≈1.01 GiB の測定値は main-phase の軽量評価にもそのまま反映されるが、throughput 低下を考慮し、long-run の間隔を広げる（例: 50 epoch ごと）などの運用調整を推奨。
- `scripts/benchmark_pseudo_likelihood.py --batch-sizes 8192 --chunk-sizes 0 2048 --device cuda` を定期的に実行し、GPU ドライバの更新や PyTorch バージョン変更後もメモリ/速度プロファイルが変わらないことを確認する。

今後、トレーニング設定ファイル側で `chunk_size` をパラメータ化し、pre-train と main-phase 評価の双方に同じロジックを適用できるようにする予定。README と各 TOML にも、本節の指針に沿ったコメントを追記する。

### Allocator diff vs legacy (2025-09-25)

`docs/memory_probes/` の 10-epoch プローブを集計すると、レガシーと再構築版のピーク VRAM は一致し、スパイクの主因が pre-train の一時テンソルであることが分かる。代表値を以下にまとめる（GiB は 1024³ byte 換算）。

| Run | Impl | top_k | load_E | skip_pretrain | Max allocated (GiB) | Max reserved (GiB) | Wall (s) |
| --- | --- | ---: | :---: | :---: | ---: | ---: | ---: |
| Legacy baseline | legacy | 100,000,000,000 | N | N | 20.95 | 21.80 | 44.11 |
| Legacy +load_E_from | legacy | 100,000,000,000 | Y | N | 1.98 | 2.93 | 40.64 |
| Refactored baseline | refactored | 100,000,000,000 | N | N | 20.95 | 21.80 | 44.09 |
| Refactored +load_E_from | refactored | 100,000,000,000 | Y | N | 1.98 | 2.93 | 40.87 |
| Refactored top_k=1k | refactored | 1,000 | N | N | 4.00 | 4.53 | 43.78 |
| Refactored top_k=5k | refactored | 5,000 | N | N | 18.96 | 19.77 | 45.29 |
| Refactored top_k=10k | refactored | 10,000 | N | N | 20.95 | 21.80 | 42.97 |
| Refactored pretrain-only | refactored | 100,000,000,000 | N | N | 20.95 | 21.79 | 33.62 |
| Refactored main-only | refactored | 100,000,000,000 | N | Y | 1.98 | 2.93 | 41.16 |

チャンク化 pseudo-likelihood（chunk=2048）は active allocation を ≈0.36 GiB、reserved を ≈1.56 GiB まで抑えつつ、非チャンク実装の 64.8 s → 51.6 s と 20% 程度短縮できる (`2025-09-24_postfix_stage.json`)。一方 chunk=0 は throughput を維持する代わりに 21.8 GiB を確保する。

#### VRAM downsizing playbook

1. **`pretrain.top_k` を実データ由来の上限に clamp する。** 10⁴ → 10³ へ絞るだけで peak reserved が 21.8 GiB → 4.5 GiB まで低減し、12 GiB クラスの GPU でも pre-train と軽量診断を実行できる。初回ラン後に `run_metadata.json` の `unique_sequences` を確認し、少し余裕を持たせた値で TOML を更新する。
2. **既存 checkpoint を `load_E_from` で再利用する。** legacy/pretrain チェックポイントを読み込むだけで常時 ≈3 GiB 以内に収まり、10-epoch プローブの壁時計も ≈40.7 s へと縮む。pre-train をスキップする本番経路では標準設定とする。
3. **不要なサンプリングキャッシュを整理する。** `scripts/probe_memory.py --sampling-breakdown --delete-caches train_onehot test_onehot` で示した通り、`train_onehot` と `test_onehot` を削除すると reserved が 174 MiB → ≈84 MiB に縮小する。`main.recycle_gpu_sampling_caches = true` を設定すると Pre-train 終了時点でこれらのサブセットは自動解放され、必要になったタイミングで `all_onehot` からオンデマンド再生成される。
4. **Persistent buffer shard を設計する（フォローアップ）。** 現状は β×`top_k` チェーンを一括で VRAM に常駐させている。β単位あるいは `top_k_chunk` 単位でバッファを差し替えられるようにすれば、常駐メモリを `all_onehot`（≈76 MiB）規模まで圧縮できる見込み。Phase 4 follow-up としてチケット化する。
5. **チャンク化 pseudo-likelihood は診断専用に。** chunk=2048 は active allocation を ≈50 MiB に抑える一方、計算時間は ≈4× に増える。ローメモリ環境やプローブ実行時のみ有効化し、長時間ジョブではデフォルト (chunk=0) を維持する。

これらを組み合わせることで、(a) `load_E_from` を常用しつつ (b) `pretrain.top_k` を 1e3–5e3 に抑え、(c) 必要な場面だけ chunk 化を行う運用により、12 GiB 級 GPU でも RAPT3 相当の診断を安全に遂行できる。

## Pseudo-Likelihood Vectorisation (2025-09-23)

The legacy trainer hand-optimised the pseudo-likelihood metric. During refactoring we
initially ported a straightforward loop-based version:

```python
for site in range(D):
    for q in range(Q):
        v_flipped = v.clone()
        v_flipped[:, site, :] = 0
        v_flipped[:, site, q] = 1
        logits[:, q] = -rbm.free_energy(v_flipped.view(B, D * Q), beta_idx)
    logprob = logits.log_softmax(dim=1)
    values += (target * logprob).sum(dim=1)
```

This is `O(B * D * Q)` free-energy calls, i.e. ~8,000 Gibbs evaluations per batch for
RAPT3 (B=65,536, D=40, Q=4). Even on a modern GPU the metric dominated runtime (≈3 s per
epoch, ≈70 % of wall-clock).

The legacy script computed the same quantity by gathering the per-site parameter slices
once, broadcasting them across all categories, and evaluating the contrast in closed
form:

1. Pre-compute the logits for the “true” category (`lin_h_beta`, `lin_h_G`) once per
   sample.
2. For each category, subtract the true-category weights (`delta_W_beta`, `delta_U`) and
   biases (`delta_bv_beta`, `delta_cv`).
3. Apply `softplus`/bias additions vectorised across `B_eff = B * sites` so we call
   `rbm.free_energy` only implicitly.

The refactored `selex_rbm.models.compute_pseudo_likelihood_incr` now mirrors that
vectorised path. On RAPT3 this reduced metric time from ≈59 s/50 epochs to <1 s/50 epochs
(>2500× faster) and restored parity with the legacy throughput. **Never revert to the
per-site looping implementation** unless the batch size is pushed down to CPU-scale; the
loops will dominate runtime immediately.

When extending or refactoring the metric in the future:

- Keep the gather/subtract pattern (`delta_W_beta`, `delta_U`, etc.) so the kernel stays
  in vectorised PyTorch operations.
- Avoid cloning the full `v` tensor per category/site; instead, reuse the broadcasted
  deltas as in the current implementation.
- Guard changes with the 50-epoch profile config (`config/reference/rapt3_main_profile.toml`) so
  regressions are caught quickly.
- If functional modifications are required (e.g. multi-site or AIS-based likelihoods),
  prototype them in a separate helper but do not regress the main `compute_pseudo_
  likelihood_incr` used by training/evaluation.

## Heavy Diagnostics

Heavy logging (`main.enable_heavy_logging=true`) triggers expensive diagnostics at
startup and the configured `heavy_interval`. Each run produces free-energy histograms,
round-wise distribution reports, and Matplotlib figures. Leave it enabled for parity with
legacy deliverables, but be aware of the following costs on RAPT3:

- Epoch 0 heavy diagnostics (post persistent-buffer shard rollout, 2025-09-25 run) held the training loop for ≈75 s of logged time; including GPU cache rebuilds the wall clock before epoch 1 metrics resumed was ≈130 s.
- The final heavy interval at epoch 199 now finishes in ≈75 s (previously ≈130 s) and the full 200-epoch job completed in 5m04s on a Tesla V100-SXM2-32GB.
- Steady-state epochs (20–198) average ≈0.12 s per epoch (median 0.120 s, 95th percentile 0.136 s).

Benchmarks above come from `python -m selex_rbm.cli.train --config config/reference/rapt3_main_200_heavy.toml --device cuda:0` executed on 2025-09-25 (Tesla V100-SXM2-32GB, driver 545). Metrics were derived from the appended `metrics.jsonl` entries; wall-clock timing is from `time` output.

For long production runs, consider spacing heavy intervals more aggressively (e.g.
10,000+) or triggering them manually after major checkpoints.

## Future Optimisation Ideas

The current pipeline reaches legacy-equivalent throughput on a single high-memory GPU.
Further gains are possible, but each experiment should preserve the existing artefact
set (checkpoints, plots, distribution dumps). Candidate directions:

- **Mixed precision (AMP)** — Running the main loop under `torch.cuda.amp.autocast`
  reduces math bandwidth and typically yields a 1.2–1.4× speedup on Ampere+ GPUs. The
  blocker is ensuring `persistent_buffers` remain in full precision to avoid PCD drift.
  Suggested approach: keep buffers in `float32`, but cast activations/gradients inside
  the optimizer step. Validate with `config/reference/rapt3_main_profile.toml` before scaling up.
- **Half-precision persistent buffers** — Memory footprint is dominated by the
  `batch_size × num_betas × D × Q` persistent chains. Storing them in `torch.float16`
  (while accumulating gradients in `float32`) can save ~2× VRAM at the cost of slightly
  noisier Gibbs chains. Try on toy data first; promote back to `float32` if divergence
  metrics degrade.
- **Asynchronous heavy logging** — Heavy diagnostics currently block the training loop.
  Moving histogram generation and Matplotlib rendering onto a background worker (after
  serialising the necessary tensors) would hide ~130 s of wall time per heavy interval
  without dropping outputs.
- **Multi-GPU data parallelism** — The trainer can, in principle, shard each mini-batch
  across GPUs using `torch.distributed` (DDP) if we: (1) split `all_onehot` / `all_bidx`
  per rank, (2) create per-rank persistent buffers, (3) perform an `all_reduce` on the
  gradients after each step. Ideal speedup is ≈1.8× on two GPUs once communication is
  hidden behind CD sampling. Persistent buffer initialisation and alias sampler seeding
  must be rank-specific to keep chains independent.
- **Pinned host staging for CPU samplers** — If future datasets do not fit in GPU memory,
  retain the CPU loader path but ensure `DataLoader(pin_memory=True, persistent_workers=True)`
  and move batches with `non_blocking=True`. This preserves throughput when falling back
  to CPU sampling.

Track the outcome of each experiment in `docs/development_plan.md` so the lessons learnt
are not lost during future refactors.

## Training Loop: GPU/CD Fast Path

The production trainer mirrors the legacy GPU fast path for contrastive divergence (CD):

1. **GPU-backed sampling resources.** `prepare_sampling_resources(..., use_gpu_sampling=True)`
   pre-materialises one-hot sequences (`all_onehot`)とβインデックス (`all_bidx`) を VRAM に常駐させ、
   `train_idx_tensor` の alias sampling でミニバッチを構成します。CPU DataLoader 経由に戻すと
   host→device 転送が律速になり、1 桁レベルでスループットが落ちます。2025-09-25 の更新で、
   GPU 初期化時に `torch.cuda.mem_get_info` と CUDA OOM をハンドリングして自動的に CPU バックアップへ
   フォールバックするようになりました。ログに `[WARN] Insufficient free GPU memory...` が出た場合は
   `use_gpu_sampling=false` と同等の挙動になります（alias sampler無効）。
2. **Buffer shard 再利用 (`main.recycle_buffer_shards`).** `recycle_gpu_sampling_caches=true` と併用すると、
   `train_onehot` / `test_onehot` サブセットを Buffer Shard プールに保持したまま再構築できます。頻繁に
   キャッシュを破棄してもアロケーションの揺らぎが減るため、長時間ジョブでの VRAM 断片化が抑制されます。
   一方でピーク VRAM を下げたい場合は `recycle_buffer_shards=false` のままにして `torch.cuda.empty_cache()` に
   回収させる方が有効です。Toy smoke での測定例（A100 40 GiB）: recycle off で peak 1.32 GiB → on で 1.34 GiB
   （+20 MiB で安定）。
   2025-09-25 の RAPT3 プロファイル再計測（V100 32 GiB, `--skip-pretrain`, main epochs=10/20）では、
   `recycle_buffer_shards=false`→`true` によって reserved VRAM が 1.83 GiB→1.77 GiB（−64 MiB, main profile） / 1.84 GiB→1.77 GiB（−62 MiB, heavy ロギング）に減少した一方、
   ウォールタイムは 56.7 s→55.7 s（profile）/ 262.7 s→277.6 s（heavy）と、heavy ケースで約 +5.6% のオーバーヘッドが発生した。`scripts/probe_memory.py` の JSON 出力を参照しつつ、
   重めのジョブでは shard サイズや heavy ログ頻度を調整すること。
3. **Persistent PCD buffers.** `persistent_buffers[b_]` は β ごとに `batch_size` チェーンを GPU メモリ上に保持し、
   CD-k (既定 2) をチェーンの一部だけ再利用しながら更新します。これを削除して毎回ゼロから Gibbs
   サンプリングすると、CD 収束が遅くなるだけでなくカーネル呼び出し回数が倍増します。
4. **ミニバッチ合成の上限チェック。** `size_sub > chain_count` の場合に `randperm` で切り詰めているのは、
   persistent buffer のサイズを越えたバッチを扱うと PCD チェーンが欠番になり、不必要なリサイズで
   メモリフラグメントを招くためです。`batch_size` > 65,536 に増やす場合は persistent buffer も合わせて
   拡張してください。
5. **Optimizer/Scheduler は GPU を前提とした OneCycleLR。** ここを `ReduceLROnPlateau` などに戻すと
   ステップごとの学習率更新が CPU 側で同期され、GPU 実行がブロックされます。学習率スケジュールを変更する
   場合は OneCycle のパラメータ (`pct_start`, `div_factor`, `final_div_factor`, `three_phase`) を調整してください。

以上のフローは `selex_rbm/training/engine.py` の GPU パス（`use_gpu_sampling` ブロック）に実装されています。
変更する際は 50 epoch プロファイル (`config/reference/rapt3_main_profile.toml`) と 1000 epoch throughput ランでの再検証を
必ず行ってください。

### Structural Feature Pipeline Benchmark (2025-09-29)

- Added `scripts/performance/struct_feature_benchmark.py` to time structural-feature materialisation using the new command-runner/parallel infrastructure. The script runs entirely on CPU with placeholder builders, exercising cache manifest creation and summary logging without requiring external binaries.
- Latest toy dataset measurements (service stub, 2025-09-29):

  ```bash
  PYTHONPATH=. python scripts/performance/struct_feature_benchmark.py \
    --config config/tests/toy_smoke.toml \
    --output artifacts/struct_cache/benchmarks/toy_struct_on.json \
    --struct-parallel-backend thread \
    --struct-parallel-workers 2

  PYTHONPATH=. python scripts/performance/struct_feature_benchmark.py \
    --config config/tests/toy_smoke.toml \
    --output artifacts/struct_cache/benchmarks/toy_struct_off.json \
    --struct-features ""
  ```

  Summary excerpts:

  ```json
  {"config": "toy_smoke.toml", "enabled_blocks": ["sequence", "per_base", "msa"], "visible_dim": 91, "sequence_length": 10, "elapsed_seconds": 0.887, "cache_hit": true, "parallel_backend": "thread", "parallel_workers": 2}

  {"config": "toy_smoke.toml", "enabled_blocks": [], "visible_dim": 40, "elapsed_seconds": 0.272}
  ```

- Next steps: integrate real pipeline builders once external tool orchestration lands, replace these stubbed measurements with real ON/OFF figures (retaining the delta in `artifacts/struct_cache/benchmark.md`), and extend the benchmark matrix to include RAPT3 configs per migration plan step 5.

#### Planned RAPT3 Benchmark Pass (queued)

- Target config: `config/reference/rapt3_main_200.toml` with structural features enabled (`--struct-features sequence,per-base,msa`).
- Environment checklist:
  - Ensure external binaries (`locarna`, `RNAclust`, `RNAfold`, `capr`) are available on `$PATH` (`$HOME/local/{locarna,rnaclust,viennarna,capr}/bin`).
  - Create `artifacts/struct_cache/rapt3/benchmarks/20250929/` and capture tool versions to `tool_versions.json` prior to execution.
  - Export `SELEX_RBM_STRUCT_FEATURE_STRICT=1` for deterministic failures.
- Commands (run sequentially on a GPU host with ≥32 GiB VRAM):

  ```bash
  /usr/bin/time -v python -m selex_rbm.cli.train \
    --config config/reference/rapt3_main_200.toml \
    --struct-features sequence,per-base,msa \
    --struct-cache-root artifacts/struct_cache/rapt3/cache \
    --struct-parallel-backend thread \
    --struct-parallel-workers 8 \
    2>&1 | tee artifacts/struct_cache/rapt3_timings/20250929/train_struct_on.log

  /usr/bin/time -v python -m selex_rbm.cli.train \
    --config config/reference/rapt3_main_200.toml \
    --struct-features "" \
    --struct-cache-root artifacts/struct_cache/rapt3/cache \
    2>&1 | tee artifacts/struct_cache/rapt3_timings/20250929/train_struct_off.log
  ```

- Post-run actions: move summary JSON into `artifacts/struct_cache/rapt3/benchmarks/20250929/`, update `artifacts/struct_cache/benchmark.md` with ON/OFF deltas, and add the measurements to this document.

#### RAPT3 Benchmark Snapshot (2025-09-29)

- Struct features **ON**: elapsed 1:08.27 (user 69.5 s, system 2.95 s), max RSS 1.80 GB.
- Struct features **OFF**: elapsed 1:00.50 (user 62.4 s, system 2.71 s), max RSS 1.78 GB.
- Service-mode 10-epoch characterization (trainer services path): elapsed 0:32.33, max RSS 0.80 GB — used for quick smoke validation while full external-tool integration is pending.
- Artefacts: detailed logs under `artifacts/struct_cache/rapt3_timings/20250929/`, summary JSON at `artifacts/struct_cache/rapt3/benchmarks/20250929/summary.json`.

### External Tool Microbenchmark (2025-09-29)

- Script: `python scripts/performance/struct_feature_tool_probe.py --num-seqs 10 --tag 20250929`
- Dataset: 10 sequences sampled from `data/RAPT3/processed/counts/RAPT3-3R_Result_Counts.csv`
- Results (`artifacts/struct_cache/tool_checks/20250929/tool_probe_summary.json`):
  - RNAfold (`--noPS`): `<1 ms` wall time, negligible memory footprint
  - CapR (`-i probe_sequences.fa`): `<1 ms` wall time on the toy sample
  - LocARNA (pairwise `seq1` vs `seq2`): ~0.01 s elapsed
  - RNAclust (`--malig` on 10 sequences): exits with error because `MLocarna.pm` is missing from the installation; captured logs under `rnaclust_time.txt`
- Follow-up: install the Perl module required by `mlocarna` (part of the LocARNA suite) so RNAclust can complete the multiple-alignment phase; rerun the probe to establish realistic timings for the MSA block.

### サンプリング出力ポリシー (2025-10-04 追記)
- ギャップ保持出力(`Result_*/samples/aligned/`)：MSA との整合・構造再解釈に利用。sum-of-probability 等の統計はここから算出。
- ギャップ除去出力(`Result_*/samples/degapped/`)：レポート・可視化・実験共有向け。評価メトリクスは基本こちらを基準とし、ギャップ付き結果も付録として残す。
- 各レポート・スモークテストで両方の成果物が揃うことを必須条件とする。
