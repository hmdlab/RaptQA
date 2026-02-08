# SELEX RBM ツールキット概要

本ドキュメントは、SELEX RBM のモジュール構成・CLI ワークフロー・理論背景をまとめた技術リファレンスです。エンドユーザ向けのガイドラインはリポジトリ直下の [`README.md`](../README.md) を参照し、開発フローやタスク状況は `docs/development_plan.md` / `docs/developer_guide.md` をソース・オブ・トゥルースとして扱ってください。

## 0. このドキュメントの読み方
- **はじめて使う場合**: `README.md` → 本書 §1〜§3 → 参照したい CLI / 理論項の順番で確認するとスムーズです。
- **コードメンテナンス時**: §1 でパッケージ構造を掴み、§2 のワークフロー詳細で入出力と依存関係を確認した上で、§4 の理論式や §5 の移行ガイドを参照してください。
- **関連ドキュメント**:
  | ドキュメント | 目的 |
  | --- | --- |
  | `docs/development_plan.md` | フェーズ別タスク・進捗ログ・リスク管理 |
  | `docs/developer_guide.md` | コーディング規約、テストカレンダー、運用手順 |
  | `docs/performance_notes.md` | GPU メモリ/スループット計測と最適化メモ |
  | `docs/rapt3_production_validation.md` | RAPT3 データの完全再現手順 |
  | `docs/release_notes_draft.md` | v0.3.0 リリースサマリと未完タスク |
  | `docs/post_release_runbook.md` | リリース直後の運用手順と次フェーズ準備 |

## 1. システム構成とモジュール
| パス | 役割 | 主なエントリポイント |
| --- | --- | --- |
| `selex_rbm/training/` | Trainer、設定ローダー、サンプリング資源、可視化 | `Trainer`, `load_training_config`, `prepare_sampling_resources` |
| `selex_rbm/training/services/` | Feature flag 付きモジュラーサービス (Dataset/MainLoop/Sampler/Diagnostics) | `DatasetService`, `SamplerService`, `run_trainer_with_services` |
| `selex_rbm/eval/` | 評価フローと AIS 推定、レポート生成 | `EvaluationRunner`, `EvaluationConfig` |
| `selex_rbm/analysis/` | エネルギー解析、隠れユニット統計、レポート組み立て | `motif`, `plots`, `reports` |
| `selex_rbm/qubo/` | QUBO 生成とシミュレータ/アニーラ連携 | `QuboBuilder`, `SimulatedSolver` |
| `selex_rbm/preprocess/` | FASTQ 変換、フィルタリング、対数変換 | `batch_fastq_to_csv`, `log_transform_counts` |
| `selex_rbm/cli/` | CLI サブコマンド (`python -m selex_rbm.cli.*`) | `train`, `eval`, `sample`, `preprocess`, `qubo` |
| `selex_rbm/legacy/` | 旧 `selex_rbm_core.py` 互換レイヤー | `legacy.*` モジュール群 |

補助スクリプト (`scripts/*.py`) は CLI ではカバーしきれないバッチ処理や可視化を担います。互換レイヤーは `selex_rbm.legacy.*` と一部の `scripts/legacy/` で維持されています。

## 2. CLI ワークフロー詳細

### 2.1 データ前処理
```bash
python -m selex_rbm.cli.preprocess fastq-to-csv \
  data/RAPT3/raw/fastq <PREFIX> <SUFFIX> \
  --output-dir data/RAPT3/raw/csv

python -m selex_rbm.cli.preprocess log-transform \
  data/RAPT3/raw/csv \
  data/RAPT3/processed/counts
```
- FASTQ→CSV 変換では prefix/suffix を指定することで定常領域を除去し、ラウンドごとのカウント表を生成します。
- `log-transform` は RBM 学習で使用する log1p 正規化を実施し、`processed/counts/*.csv` を出力します。
- 詳細な抽出・フィルタリング要件は `scripts/fastq_htselex_dataset_extractor.py` と `python -m selex_rbm.cli.preprocess --help` を参照してください。

### 2.2 学習 (`selex_rbm.cli.train`)
```bash
python -m selex_rbm.cli.train \
  --config config/reference/rapt3_main_1000_fast.toml \
  --device cuda:0
```
- TOML は `[data]`, `[pretrain]`, `[main]`, `[logging]`, `[artifact]` などのセクションで構成されます。完全な項目一覧は `config/templates/default_config.toml`、用途別テンプレート一覧は `config/README.md` を参照してください。
- 主要オプション:
  - `runtime.use_trainer_services` — モジュラーサービス経由で `DatasetService` / `SamplerService` / `MainLoopService` を有効化します。デフォルト `false`。Objective A 完了後は `true` が既定ルートになる予定で、legacy `Trainer` 呼び出しは v0.4.0 で段階的に非推奨化します。CLI からは `--trainer-services` / `--no-trainer-services` で強制切り替えできます。
  - `main.recycle_gpu_sampling_caches` — GPU キャッシュを必要時に再構築して VRAM を節約。デフォルト `false` (legacy 同等)。
  - `main.recycle_buffer_shards` — Buffer shard を保持して再アロケーションを抑制。VRAM 使用量とウォールタイムのトレードオフは `docs/performance_notes.md` を参照。
  - `pretrain.top_k` — ラウンド別上位シーケンス数の制限。VRAM 12 GiB 未満なら 10 000 以下を推奨。
  - `use_non_negative`, `l1_square_lambda`, `beta_reg_lambda` などの正則化パラメータ。
  - `[runtime.annealing_schedule]` — `TemperatureSchedule` に基づく温度列。`mode=linear`/`exponential` や `values=[...]` を指定し、CLI `--annealing-schedule` でも同じキーを渡せます。旧 `BetaSchedule` は互換エイリアスのみ残っているため、新規実装は `TemperatureSchedule` を参照してください。
- 出力: `Result_*` ディレクトリに `config/`, `checkpoints/`, `reports/`, `samples/` などを保存します。

### 2.3 評価 (`selex_rbm.cli.eval`)
```bash
python -m selex_rbm.cli.eval --config config/reference/eval_rapt3.toml
```
- `EvaluationConfig` により、AIS 温度スケジュール、テストセット、レポート出力先を制御します。
- 生成物: `evaluation/` 以下にログ尤度、ROC/PR 曲線、隠れユニット統計 JSON、Matplotlib 図表などを保存。
- AIS 温度数 (`ais.num_intermediate_temps`) やサンプル数 (`ais.num_particles`) は精度と計算量のトレードオフです。既定は 1000/2048。

### 2.4 サンプリング (`selex_rbm.cli.sample`)
```bash
python -m selex_rbm.cli.sample --config config/reference/rapt3_sampling.toml
```
- TOML `sampler_mode` (CLI `--sampler-mode`) で Gibbs (`gibbs`, 既定) とシミュレーテッドアニーリング (`annealing`) を切り替え。
- アニーリング時は `annealing_temperatures = [2.0, 1.5, 1.0, 0.8, 0.6]`、`annealing_steps_per_temp`、`annealing_burn_in`
  を設定可能。CLI からは `--annealing-temperatures`, `--annealing-steps-per-temp`, `--annealing-burn-in` で上書きできます。
- 出力サンプルは CSV (`generated_sequences.csv`) とメタデータ JSON (`rbm_samples_*.json`) として `samples/` に保存されます。
- Gibbs/annealing の比較は `python -m scripts.performance.compare_sampling_modes --config ...` を使用すると
  top-X シーケンスの重複率やカウント差分が `comparison_summary.json` に出力されます。
  出力には重み付きカバレッジ（ラウンド read count に対する割合）と KL ダイバージェンスも含まれ、
  サンプラー探索範囲の違いを定量化できます。

### 2.5 QUBO 生成 (`selex_rbm.cli.qubo`)
```bash
python -m selex_rbm.cli.qubo --config config/reference/qubo_rapt3.toml
```
- `solver.mode` で SQBM＋ (`sqbm`)、デジタルアニーラ (`da`)、シミュレータ (`simulated`) を選択可能。
- `simulation_device` の既定は `"auto"`。CUDA が初期化できない場合は CPU へフォールバックします。
- 出力: `qubo/` に QUBO 行列 (`qubo.json`)、アニーラ送信用 CSV、メタ情報 (`solver_summary.json`) を保存。

### 2.6 品質管理と GPU スモーク
- 開発者向けチェックリスト: `ruff check .` → `python -m black --check --fast .` → `mypy` → `PYTHONPATH=. pytest -q` → `PYTHONPATH=. python tests/run_smoke_suite.py`。
- **MSA パスの既定**: CI では `SELEX_RBM_SMOKE_MSA=1` を明示しない限り MSA パスを skip。`mlocarna` / `RNAalifold` / `RNAfold` が揃った環境でのみ有効化し、skip 時は `docs/release_report.md` に記録します。
- GPU メモリ回帰チェック: `python -m scripts.ci.run_gpu_smoke` を実行するか、`.github/workflows/gpu-smoke.yml` の定期実行結果を確認します (閾値: reserved ≤2.3 GiB, wall ≤300 s)。
- **gpu-smoke の queue 停滞時**: GitHub Actions で `gpu-smoke` が 60 分以上 `queued` のまま進まない場合、self-hosted GPU runner の稼働状態とラベルを確認し、必要なら再起動/ラベル修正を実施します。復旧に時間がかかる場合は `docs/developer_guide.md` §3.1 の手動 smoke 手順で代替検証し、状況と対応を `docs/development_plan.md` の Progress Log に記録してください。
- パッケージング検証 (`docs/release_tagging.md`) ではクリーン仮想環境で wheel を再インストールし、同じテストスイートを走らせます。

## 3. データ / アーティファクト構造

```
data/
  <dataset>/
    raw/         # FASTQ や生データ
    processed/   # 学習・解析で参照する正規化済みカウント表
    metadata/    # train/test split や補助情報
config/          # TOML 設定 (reference/tests/templates)
Result_*/        # 各ジョブのチェックポイントとレポート
artifacts/
  release/0.3.0/           # wheels, チェックサム, スモークログ
  gpu_smoke/<timestamp>/   # VRAM プローブ JSON
  nightly/YYYYMMDD/        # テストスイートの証跡
```

> **共有データユーティリティ**
> - `selex_rbm.data.shared.load_or_prepare_split` を経由して `split_info.json` を扱うと、トレーニングと評価の両方で共通のメタデータ検証・警告が有効になります。
> - Top-N 可視化や報告では `selex_rbm.data.shared.top_n_sequences` を利用するとソート順・tie break が揃い、`TopNEntry` 構造体に `dataset_index` 等の補助情報が付与されます。

### 3.1 収録データセット
| データセット | ラウンド数 | FASTQ | 備考 |
|--------------|:---------:|:-----:|------|
| `CDga7`      | 2         | ✓     | QC 用の小規模データ |
| `RAPT3`      | 4         | ✓     | 主たる学習/解析対象 |
| `RAPT4`      | 6         | ✓     | 追加ラウンドを含む |
| `RAPT20`     | 8         | —     | カウント表のみ |
| `TBc10`      | 4         | ✓     | ベンチマーク用途 |
| `toy_data_10`| 3         | ✓     | スモーク・CI 用 |

### 3.2 結果ディレクトリ構成
| パス | 内容 |
| --- | --- |
| `Result_*/config/` | 実行時の最終設定 (TOML, CLI override) |
| `Result_*/checkpoints/` | `epXXXX` ごとの RBM 重み (`.pt`) |
| `Result_*/reports/` | 評価/解析 JSON、Matplotlib 図版、テキストログ |
| `Result_*/samples/` | RBM サンプル FASTA/CSV、サマリ JSON |
| `Result_*/qubo/` | QUBO 行列、アニーラ用メタデータ |
| `Result_*/logs/` | TensorBoard ログ、学習統計 | 

## 4. 理論背景 (Methods サマリ)

### 4.1 SELEX 進化ダイナミクスのボルツマン近似

HT-SELEX のラウンド $r$ で観測される配列分布 $q_r(s)$ は、前ラウンド $q_{r-1}(s)$ に対する指数重み付けとしてモデリングします（Di et al., 2022 の定式化に準拠）。

```math
q_r(s) \propto q_{r-1}(s) \exp\{-\alpha_{r-1} E(s)\}, \qquad \alpha_{r-1} \ge 0.
```

基準ラウンドの背景分布を $\mu(s) \propto \exp\{-G(s)\}$ とすると、任意ラウンドは

```math
q_r(s) = \frac{1}{Z_r} \exp\{-G(s) - \beta_r E(s)\}, \qquad
\beta_r = \sum_{k=0}^{r-1} \alpha_k,
```

で与えられます。ゲージ自由度を固定するため、本実装では

```math
\beta_0 = 0, \qquad \beta_1 = 1,
```

を課し、残りのラウンドは単調増加制約

```math
\beta_{r+1} = \beta_r + \Delta\beta_r, \qquad
\Delta\beta_r = \mathrm{softplus}(\theta_r) \ge 0
```

のもとで学習します。ここで $\mathrm{softplus}(x) = \log(1 + e^x)$ です。背景項 $G(s)$ はラウンド非依存の系統誤差（ライブラリ構成偏り、PCR バイアス等）を吸収します。

### 4.2 multi-β RBM によるエネルギー分解

長さ $D$ の配列を one-hot ベクトル $\mathbf v \in [0,1]^{4D}$ として扱い、適応度 RBM と背景 RBM を可視層共有で構築します。各 RBM の同時エネルギーは

```math
\begin{aligned}
\mathcal{H}_E(\mathbf v, \mathbf h^E)
  &= - \sum_{i,q,j} W_{iqj} v_{iq} h^E_j\\
  &\quad - \sum_{i,q} b_{iq} v_{iq}\\
  &\quad - \sum_{j} c_j h^E_j, \\
\mathcal{H}_G(\mathbf v, \mathbf h^G)
  &= - \sum_{i,q,k} U_{iqk} v_{iq} h^G_k\\
  &\quad - \sum_{i,q} d_{iq} v_{iq}\\
  &\quad - \sum_{k} e_k h^G_k.
\end{aligned}
```

可視層のみを周辺化すると自由エネルギー

```math
F_r(\mathbf v) = F_G(\mathbf v) + F_E^{(\beta_r)}(\mathbf v)
```

が得られ、各項は

```math
\begin{aligned}
F_G(\mathbf v)
  &= - \sum_{i,q} d_{iq} v_{iq}\\
  &\quad - \sum_{k} \log\Bigl(1 + \exp\bigl(e_k + \sum_{i,q} U_{iqk} v_{iq}\bigr)\Bigr),
\end{aligned}
```

```math
\begin{aligned}
F_E^{(\beta)}(\mathbf v)
  &= - \beta \sum_{i,q} b_{iq} v_{iq}\\
  &\quad - \sum_{j} \log\Bigl(1 + \exp\bigl(\beta [ c_j + \sum_{i,q} W_{iqj} v_{iq} ]\bigr)\Bigr).
\end{aligned}
```

ラウンド条件付き分布は $P_r(\mathbf v) = Z_r^{-1} \exp\{-F_r(\mathbf v)\}$ として定義されます。

### 4.3 対数尤度と PCD 学習

学習では、観測データ集合 $\mathcal{D} = \{(\mathbf v^{(i)}, r^{(i)})\}$ に対する対数尤度

```math
\mathcal{L}(\Theta) = \sum_{(\mathbf v, r) \in \mathcal{D}} \left[-F_r(\mathbf v; \Theta) - \log Z_r(\Theta)\right]
```

を最大化します。勾配は

```math
\nabla_\Theta \mathcal{L} = \mathbb{E}_{\text{data}}[-\nabla_\Theta F_r(\mathbf v)] - \mathbb{E}_{\text{model}}[-\nabla_\Theta F_r(\mathbf v)]
```

で表され、後者を効率良く推定するため **Persistent Contrastive Divergence (PCD)** を採用します。ブロック化 Gibbs で必要となる条件付き確率は、隠れ層について

```math
p_r(h^G_k=1 \mid \mathbf v) = \sigma\Bigl(e_k + \sum_{i,q} U_{iqk} v_{iq}\Bigr),
```
```math
p_r(h^E_j=1 \mid \mathbf v; r) = \sigma\Bigl(\beta_r [ c_j + \sum_{i,q} W_{iqj} v_{iq} ]\Bigr),
```

可視層について

```math
p_r(v_{iq}=1 \mid \mathbf h^G, \mathbf h^E; r) = \frac{\exp\left(d_{iq} + \sum_k U_{iqk} h^G_k + \beta_r \left[b_{iq} + \sum_j W_{iqj} h^E_j\right]\right)}{\sum_{q'\in\{\mathrm{A,C,G,U}\}} \exp\left(d_{iq'} + \sum_k U_{iq'k} h^G_k + \beta_r \left[b_{iq'} + \sum_j W_{iq'j} h^E_j\right]\right)}
```

と与えられます（シグモイド関数 $\sigma$）。逆温度列 $\{\beta_r\}$ も他のパラメータと同時に最適化され、SELEX の実データから選択圧を推定します。

### 4.4 正則化と制約

実装済みの正則化項および制約は次の通りです。

- **非負制約 (`use_non_negative`)**: 更新ごとに $W, U$ を $\max(\cdot, 0)$ へ射影し、隠れユニットの寄与を解釈しやすくします。
- **$L_1^{2}$ 正則化 (`l1_square_lambda`)**:

  $$
  \mathcal{R}_{\mathrm{L1}^2}
    = \lambda_{\mathrm{L1}^2} \sum_{j=1}^{H_E}
      \left( \sum_{i,q} \lvert W_{iqj} \rvert \right)^{2},
  $$
  隠れユニット単位でのスパース化を促します。
- **β L2 正則化 (`beta_reg_lambda`)**:

  $$
  \mathcal{R}_{\beta}
    = \lambda_{\beta} \sum_r \bigl(\beta_r - 1\bigr)^2,
  $$
  過度な選択圧の発散を抑えます（デフォルトで $\lambda_{\beta} = 10^{-6}$）。
- **活性スパース化 (`activation_sparsity_lambda`)**: 必要な場合のみ有効化し、平均発火率を目標値に近づけます（既定では無効）。

総損失は

$$
\mathcal{L}_{\text{total}} = -\mathcal{L}(\Theta) + \mathcal{R}_{\mathrm{L1}^2} + \mathcal{R}_{\beta} + \cdots
$$

として最小化します。

### 4.5 AIS による対数尤度推定

汎化評価では自由エネルギーから対数尤度

```math
\log P(\mathbf v \mid r) = -F_r(\mathbf v) - \log Z_r
```

を推定します。分配関数 $Z_r$ は Annealed Importance Sampling (AIS) により

```math
\hat Z_r = Z_0 \cdot \frac{1}{M} \sum_{m=1}^M \exp\bigl(\log w^{(m)}\bigr),
```

で近似します。基準分布 $Z_0$ は一様分布上で閉形式に求まり、中間温度列 $\tau_k = (k/K)^\alpha$（既定: $K=1000, \alpha=4$）に沿ってブロック化 Gibbs 更新を行います。

### 4.6 QUBO 変換とアニーラ連携

適応度 RBM の二次形式と one-hot 制約を一体化し、アニーラ入力用の QUBO を構築します。

```math
\mathcal{H}(\mathbf v, \mathbf h) = E(\mathbf v, \mathbf h) + \lambda_P \sum_{i=1}^D \left( \sum_{q=1}^4 v_{iq} - 1 \right)^2.
```

ペナルティ係数 $\lambda_P$ は制約違反を抑えるハイパーパラメータです。生成された QUBO を SQBM+ や Fujitsu Digital Annealer へ投入し、低エネルギー配列をサンプリングします。

### 4.7 隠れユニット解析の指標

配列 $\mathbf v$ に対する隠れユニット $j$ の応答は、モチーフマッチングスコアと活性化ポテンシャルで評価します。

```math
\begin{aligned}
S_j(\mathbf v) &= \sum_{i,q} W_{iqj} v_{iq},\\
A_j(\mathbf v) &= c_j + S_j(\mathbf v),\\
p_r(h_j = 1 \mid \mathbf v) &= \sigma\bigl(\beta_r A_j(\mathbf v)\bigr).
\end{aligned}
```

これにより、RBM が抽出したモチーフの普遍性と特異性を定量化できます。

## 5. 旧 `selex_rbm_core.py` からの移行

従来は `selex_rbm_core.py` を直接 import し、`main()` を介してトレーニングや解析を実行するワークフローが大半でした。本リポジトリでは互換性を維持しつつ、以下の構成へ移行しています。

- **CLI 統合**: `python -m selex_rbm.cli.train`, `eval`, `sample`, `qubo`, `preprocess` で従来のスクリプトを網羅。
- **モジュール API**: `from selex_rbm.training import Trainer`, `from selex_rbm.analysis import motif` など直接インポートが可能。
- **互換レイヤー**: `selex_rbm.legacy.*` と `scripts/legacy/*` は v0.3.0 まで残存。段階的な削除スケジュールは `docs/development_plan.md` を参照。

### 5.1 トレーニング / コアパイプライン対応表
| Legacy invocation | Modular replacement | Notes |
|-------------------|---------------------|-------|
| `python -m selex_rbm.legacy.rbm --config <cfg>` | `python -m selex_rbm.cli.train --config <cfg>` | `selex-rbm-train` エントリポイントも利用可。 |
| `python -m selex_rbm.legacy.sample_rbm --config <cfg>` | `python -m selex_rbm.cli.sample --config <cfg>` | 出力レイアウトは legacy と互換。 |
| `python -m selex_rbm.legacy.run_qubo --config <cfg>` | `python -m selex_rbm.cli.qubo --config <cfg>` | SQBM/DA/シミュレータを TOML で制御。 |
| `python -m selex_rbm.legacy.eval_selex_rbm --config <cfg>` | `python -m selex_rbm.cli.eval --config <cfg>` | AIS 設定や出力先を一元管理。 |

`selex-rbm-train` は CLI オプションでも shared data utility のサービス層を直接制御できます。

- `--vram-threshold <MiB>`: VRAM ガードの閾値を一時的に上書きし、低メモリ端末でも fallback ロジックを即座に評価。
- `--annealing-schedule mode=linear,start=1.0,end=0.1,steps=5`: アニーリングサンプラーの温度スケジュールを key=value 形式で指定。`values=1.0|0.5|0.25` のようにリスト指定も可能。
- `--single-beta <round_id>`: 指定ラウンド用の SingleBeta ワークフローを起動し、結果サマリーを `Result_*/single_beta/` に出力。

#### SingleBeta ワークフローの実行手順

SingleBeta パイプラインは **単一ラウンド** の SELEX カウントから `SingleTemperatureRBM` を学習し、評価・サンプリング・QUBO の各ステージを自動で実行します。最小構成のサンプルは `config/tests/toy_single_beta.toml` に用意しています。

```bash
python -m selex_rbm.cli.train \
  --config config/tests/toy_single_beta.toml \
  --single-beta R6 \
  --device cpu
```

`[runtime.single_beta]` セクションでは以下を指定します。

| キー | 説明 |
|------|------|
| `round_id` | 対象ラウンド (例: `R6`)。CLI `--single-beta` でも指定可能。 |
| `input_counts_path` | ラウンド別カウント CSV が存在するディレクトリ。省略時は `data.data_dir` を利用。 |
| `output_suffix` | `Result_<suffix>/` ディレクトリ名。未設定時は `round_id` を使用。 |
| `inherit_eval` | 既存の評価/サンプリング/QU BO artefact が存在する場合に再利用するか (`true` で再計算スキップ)。 |

実行後のディレクトリ構成:

```
Result_<suffix>/
├── checkpoints/
│   └── single_beta_epoch_<N>.pth
└── single_beta/
    ├── single_beta_summary.json / .md
    ├── eval/
    ├── samples/
    ├── qubo/
    └── logs/
```

`single_beta_summary.json` には `train` / `eval` / `sample` / `qubo` 各ステージの状態・出力パスが記録されます。`inherit_eval = true` の状態で既存 artefact が見つかると `status: "inherited"` として記録され、再実行した場合は `status: "completed"` になります。

**トラブルシュート**

- **チェックポイント不足**: `Result_<suffix>/checkpoints/` に `single_beta_epoch_<N>.pth` が存在しないと eval / sample / QUBO が `status: "skipped"` になります。必要に応じて `inherit_eval = false` で再実行し、チェックポイントが生成されることを確認してください。
- **eval/samples が再利用されない**: `inherit_eval = true` でも artefact ディレクトリが空の場合は再計算されます。再利用したい場合は既存ファイルを残したままにするか、`inherit_eval = false` で整合性を確保してください。
- **出力先の衝突**: 既存の `Result_<suffix>` を再利用する際は、実験ごとに `output_suffix` を切り替えるか、完了後に不要な artefact をアーカイブしてください。まとめて削除する場合は `Result_<suffix>/single_beta/` を空にしてから実行すると `status: "completed"` に更新されます。

### 5.2 解析パイプライン対応表
| Legacy invocation | Modular replacement | Notes |
|-------------------|---------------------|-------|
| `python -m selex_rbm.legacy.calculate_qubo_contribution --config <cfg>` | `python scripts/calculate_qubo_contribution.py --config <cfg>` | QUBO 貢献度解析 (互換テンプレートあり)。 |
| `python -m selex_rbm.legacy.plot_energy_vs_enrichment --config <cfg>` | `python scripts/plot_energy_vs_enrichment.py --config <cfg>` | エネルギー vs エンリッチメント図。 |
| `python -m selex_rbm.legacy.plot_qubo_metrics --config <cfg>` | `python scripts/plot_qubo_metrics.py --config <cfg>` | QUBO メトリクス CSV/PNG を生成。 |
| `python -m selex_rbm.legacy.plot_rbm_hidden --config <cfg>` | `python scripts/plot_rbm_hidden.py --config <cfg>` | 隠れユニット可視化。 |
| `python -m selex_rbm.legacy.visualize_sequence_diversity --config <cfg>` | `python scripts/visualize_sequence_diversity.py --config <cfg>` | 多様性解析レポート。 |

### 5.3 データ前処理 / ユーティリティ対応表
| Legacy invocation | Modular replacement | Notes |
|-------------------|---------------------|-------|
| `python scripts/legacy/fastq_htselex_dataset_extractor.py --config <cfg>` | `python scripts/fastq_htselex_dataset_extractor.py --config <cfg>` | FASTQ 変換・図表生成。 |
| `python scripts/legacy/filter_rna_sequences.py [config/filter_rna_sequences.toml]` | `python scripts/filter_rna_sequences.py config/filter_rna_sequences.toml` | シーケンスフィルタリング（位置引数で設定ファイルを指定）。 |
| legacy 互換なし | `bash scripts/postprocess_model_data.sh --dataset RAPT3` | `artifacts/model_data/sqbm_solutions/*.csv` の後処理（距離フィルタ）を一括実行。`--all` で全データセット。 |
| `python scripts/legacy/find_checkpoints.py --start ...` | `python scripts/find_checkpoints.py --start ...` | チェックポイント探索。 |
| legacy 互換なし（CLI 推奨） | `python scripts/log_transform_counts.py ...` or `python -m selex_rbm.cli.preprocess log-transform ...` | カウントの log1p 変換。 |
| `python scripts/legacy/make_testdata.py [config/make_testdata.toml]` | `python scripts/make_testdata.py config/make_testdata.toml` | toy データ生成（位置引数で設定ファイルを指定）。 |

### 5.4 継続対応中の領域
| Legacy invocation | 現状 | Notes |
|-------------------|------|-------|
| `python scripts/legacy/inspect_rna_seq_beta.py` | 未移行 | PWM 可視化ツール。Phase 5 backlog にてモジュール化予定。 |

### 5.5 Trainer サービス移行ロードマップ
- v0.3.x では `runtime.use_trainer_services = false` が既定ですが、Objective A 完了後はサービス経由 (`true`) を標準化します。CLI では `python -m selex_rbm.cli.train --trainer-services` で新経路を強制、`--no-trainer-services` で legacy を選択できます。CI（`eval-smoke`, `gpu-smoke`）では 2025-10-05 以降、サービス経路のみを実行対象にする予定です。
- 直接 `Trainer` クラスをインスタンス化しているスクリプトは `selex_rbm.training.services.run_trainer_with_services` へ切り替えてください。データローダやメトリクスフックは `DatasetService` / `DiagnosticsService` で注入できます。
- 温度スケジュールは `TemperatureSchedule` へ移行済みです。従来の `BetaSchedule` インポートは互換エイリアスですが、v0.5.0 で削除予定のため、ドキュメント・コードともに新名称へ置き換えてください。
- 互換 API が見つからない場合は `docs/development_plan.md` の Progress Log に記載し、削除スケジュールを調整してください。

## 6. 参考リソース
- **性能最適化**: `docs/performance_notes.md` — VRAM プローブ、chunk 化、buffer shard の効果を記録。
- **GPU CI 手順**: `docs/ci_gpu_smoke.md` — CI ランナーでの GPU スモーク実行方法とスケジュール例。
- **リリース関連**: `docs/release_signoff.md`, `docs/release_tagging.md` — ステークホルダー承認とタグ付けの手順。
- **履歴ノート**: `docs/archive/v0.3.0/development_plan.md` — 旧フェーズの設計検討や実験ログを保存。

---
理論面やアーキテクチャに関する追加の質問があれば、`docs/development_plan.md` のリスク・フォローアップ、または `docs/rapt3_production_validation.md` の再現結果を合わせて参照してください。
