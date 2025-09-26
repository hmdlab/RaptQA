# SELEX RBM ツールキット概要

本リポジトリは、HT-SELEX データを対象とした多温度 (multi-β) RBM 学習と QUBO 最適化によるアプタマー設計パイプラインを再構成したものです。詳細な理論・実験結果は `/home/uno/Work/AIST-RNA-annealer/250717_doc/main.tex` にまとまっており、ここではソフトウェア構成と主要な数理的背景を整理します。

## 1. 背景と設計思想

この README は、モジュール化された SELEX RBM ツールキットのアーキテクチャと CLI ワークフローを俯瞰するための開発者向けガイドです。最新のタスク進行とオペレーション手順は `docs/development_plan.md` と `docs/developer_guide.md` がソース・オブ・トゥルースであり、作業前に必ず両方を確認してください。

関連ドキュメント:
- `docs/development_plan.md` — フェーズ別ゴール、スコープ変更、進捗ログを集約しています。
- `docs/developer_guide.md` — コーディング規約、テストポリシー、日々の運用手順をまとめています。
- `docs/performance_notes.md` — GPU/CPU 最適化や heavy logging のコスト指標を記録しています。
- `docs/release_notes_draft.md` — v0.3.0 向けのリリースノート草案と未完タスクのトラッキング。

設計上の要点:
- SELEX の連続ラウンドは、逆温度 β を段階的に引き上げる焼きなまし過程とみなせます。
- RBM を適応度エネルギー $E$ と背景エネルギー $G$ に分け、ラウンドごとに β を割り当てることで、全ラウンドを一括して学習します。
- 学習済み RBM のエネルギーを QUBO に写像すると、アニーラ (SQBM / Fujitsu Digital Annealer) を用いた新規配列設計が可能になります。
- 隠れユニットの重み・活性を解析することで、協調的なモチーフを抽出し、生物学的な解釈に繋げます。

## 2. 理論背景（Methods サマリ）

### 2.1 SELEX 進化ダイナミクスのボルツマン近似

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

### 2.2 multi-β RBM によるエネルギー分解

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

### 2.3 対数尤度と PCD 学習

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

### 2.4 正則化と制約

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

これらを合わせた総損失は次の式として最小化します。

$$
\mathcal{L}_{\text{total}} = -\mathcal{L}(\Theta) + \mathcal{R}_{\mathrm{L1}^2} + \mathcal{R}_{\beta} + \cdots
$$

として最小化します。

### 2.5 AIS による対数尤度推定

汎化評価では自由エネルギーから対数尤度

```math
\log P(\mathbf v \mid r) = -F_r(\mathbf v) - \log Z_r
```

を推定します。分配関数 $Z_r$ は Annealed Importance Sampling (AIS) により

```math
\hat Z_r = Z_0 \cdot \frac{1}{M} \sum_{m=1}^M \exp\bigl(\log w^{(m)}\bigr),
```

で近似します。基準分布 $Z_0$ は一様分布上で閉形式に求まり、中間温度列 $\tau_k = (k/K)^\alpha$（既定: $K=1000, \alpha=4$）に沿ってブロック化 Gibbs 更新を行います。

### 2.6 QUBO 変換とアニーラ連携

適応度 RBM の二次形式と one-hot 制約を一体化し、アニーラ入力用の QUBO を構築します。

```math
\mathcal{H}(\mathbf v, \mathbf h) = E(\mathbf v, \mathbf h) + \lambda_P \sum_{i=1}^D \left( \sum_{q=1}^4 v_{iq} - 1 \right)^2.
```

ペナルティ係数 $\lambda_P$ は制約違反を抑えるハイパーパラメータです。生成された QUBO を SQBM+（トークン `SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF`）や Fujitsu Digital Annealer（トークン `DA/Z95sIHn9pJJLM11c7P2ClIYSaSrJ0zm9`）へ投入し、低エネルギー配列をサンプリングします。

### 2.7 隠れユニット解析の指標

配列 $\mathbf v$ に対する隠れユニット $j$ の応答は、モチーフマッチングスコアと活性化ポテンシャルで評価します。

```math
\begin{aligned}
S_j(\mathbf v) &= \sum_{i,q} W_{iqj} v_{iq},\\
A_j(\mathbf v) &= c_j + S_j(\mathbf v),\\
p_r(h_j = 1 \mid \mathbf v) &= \sigma\bigl(\beta_r A_j(\mathbf v)\bigr).
\end{aligned}
```

これにより、RBM が抽出したモチーフの普遍性と特異性を切り分けます。

## 3. リポジトリ構成

```
data/
  <dataset>/
    raw/         # FASTQ や生データ (存在する場合)
    processed/   # 学習・解析で参照する正規化済みカウント表
    metadata/    # 学習用の train/test split 情報
config/          # TOML 形式のサンプル設定ファイル
scripts/         # 旧来のラッパー。互換目的で保持
selex_rbm/       # モジュール化された実装本体
  training/      # Trainer・設定・サンプリング・可視化など
  eval/          # 評価フロー (Phase 2 で分離済み, 2025-09-22 完了)
  analysis/      # 可視化・統計解析モジュール
  legacy/        # 旧来スクリプトの互換レイヤー
  cli/           # `python -m selex_rbm.cli.*` で呼び出す CLI
  ...
docs/            # 本 README と開発ガイド
```

## 4. 旧 `selex_rbm_core.py` からの移行ガイド

従来は `selex_rbm_core.py` を直接 import し、`main()` を介してトレーニングや解析を実行するワークフローが大半でした。本リポジトリでは互換性を維持しつつ、次の構成へ移行しています。

- **CLI は `selex_rbm.cli.*` に統合**
  - `python -m selex_rbm.cli.train --config <toml>` : 旧 `rbm.py` / `train_main` に対応。
  - `python -m selex_rbm.cli.sample --config <toml>` : 旧 `sample_rbm.py` の置き換え。
  - `python -m selex_rbm.cli.qubo --config <toml>` : 旧 `run_qubo.py` をモジュール化。
  - `python -m selex_rbm.cli.eval --config <toml>` : 旧 `eval_rbm.py` の後継。
- **ライブラリ API の直接利用**
  - トレーニングは `from selex_rbm.training import Trainer` で `Trainer(cfg).run()` を呼び出す。
  - 前処理は `selex_rbm.preprocess.fastq.batch_fastq_to_csv` などの関数を import して活用。
  - チェックポイントや実験ログは `selex_rbm.logging` で提供されるマネージャを使用。
- **互換レイヤー**
  - `selex_rbm.legacy.*` が旧スクリプトを保持しており、既存ノートブックは import パスを変更するだけで動作を継続できます。
  - `scripts/legacy/` 以下に、互換 CLI をそのまま呼び出せるラッパーを格納しています (`python scripts/legacy/<name>.py`)。
- **移行時の推奨手順**
  1. `import selex_rbm_core as core` などの行を、目的のモジュール (`selex_rbm.training`, `selex_rbm.analysis` 等) に差し替える。
  2. CLI を使っているシェル・CI 設定は `selex-rbm-<command>`/`python -m selex_rbm.cli.<command>` に置換する。
  3. 既存の設定オブジェクトは TOML に移行し、`selex_rbm.config.load_training_config` で読み込む。
  4. 未移植の補助スクリプトについては当面 `selex_rbm.legacy` を利用しつつ、Phase 3.2 のロードマップに沿って順次モジュール化する。

互換層は当面保持しますが、新規コードは必ずモジュール化された API を利用してください。

## 5. 収録データセット

| データセット | ラウンド数 | FASTQ | 備考 |
|--------------|:---------:|:-----:|------|
| `CDga7`      | 2         | ✓     | 序盤ラウンドの QC 用。 |
| `RAPT3`      | 4         | ✓     | 論文で使用した主データ。 |
| `RAPT4`      | 6         | ✓     | 追加アーカイブ付。 |
| `RAPT20`     | 8         | —     | カウント表のみ。 |
| `TBc10`      | 4         | ✓     | ベンチマーク用途。 |
| `toy_data_10`| 3         | ✓     | スモークテスト用の極小データ。 |

`processed/counts/` 以下にある CSV (および付随する FASTA/Excel) が学習・解析の入力となります。`metadata/split_info.json` には再現性のある train/test split が記録されています。

## 6. コマンドラインワークフロー

### 6.1 学習
```
python -m selex_rbm.cli.train --config config/tests/toy_test.toml
```
- `[data]` セクション: データディレクトリと split の指定。
- `[pretrain]` セクション: E/G 事前学習の有無やエポック数。
- `[main]` セクション: multi-β 学習のエポック、学習率、サンプリング方式など。
- 既定の正則化は「非負制約 (`use_non_negative = True`)」と「$L_1^{2}$ ペナルティ (`l1_square_lambda = 1e-3`)」。活性スパース化は `activation_sparsity_lambda` を正に設定した場合のみ有効になります。β に対する L2 正則化 (`beta_reg_lambda`) はデフォルトで `1e-6` が与えられています。
- GPU サンプリングキャッシュの再生成制御 (`main.recycle_gpu_sampling_caches`): 既定は `false` で legacy 同等の VRAM 使用量を維持します。`true` にすると Pre-train 終了時に `train_onehot`/`test_onehot` を自動的に破棄し、必要なタイミングで `all_onehot` からオンデマンド再構築します。GPU メモリが逼迫するジョブで有効化し、効果や副作用は `docs/performance_notes.md` とリリースノート草案の「Validation Evidence」を参照してください。
- Buffer Shard 再利用 (`main.recycle_buffer_shards`): デフォルト `false`。`true` にすると GPU サンプリングを有効にした際、`train_onehot`/`test_onehot` のテンソル領域を Buffer Shard として保持し、`recycle_gpu_sampling_caches` と組み合わせた再構築でも再アロケーションを抑えます。メモリ断片化や OOM に悩まされる長時間ジョブで利用し、挙動は `docs/persistent_buffer_shard_plan.md` と `docs/performance_notes.md` の最新メモを参照してください。

### 6.2 評価
```
python -m selex_rbm.cli.eval --config config/reference/eval_toy.toml
```
TOML 内のパラメータでサンプリング密度や AIS ハイパーパラメータを制御できます。実際の評価エンジンは Phase 2.1 (2025-09-22 完了) で細分化済みです。

### 6.3 QUBO 生成
```
export AMPLIFY_TOKEN_SQBM=SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF
python -m selex_rbm.cli.qubo --config config/reference/qubo_toy.toml
```
結果はチェックポイントディレクトリ配下に保存されます。トークンが未設定の場合は実行時にエラーを返します。
- `[solver]` セクション: `mode` や `simulation_samples` に加えて `simulation_device` を指定できます。デフォルトは `"auto"` で、CUDA が利用可能な場合は `cuda:0` を選択し、デバイスが見つからない・初期化に失敗した場合は自動的に CPU へフォールバックします。GPU を使いたくない場合は明示的に `"cpu"` を設定してください。Resolved config とサマリーには実際に使用したデバイスが記録されます。

### 6.4 スモークテスト
```
python tests/run_smoke_suite.py
```
`toy_data_10` を用いて以下を一気通貫で実行します。
1. スモールスケール学習 (`config/tests/toy_smoke.toml`)
2. 評価
3. QUBO 生成
4. 旧来解析 (サンプリング、貢献度解析、エネルギー vs エンリッチメント、QUBO 指標、隠れユニット解析、多様性可視化)

#### GPU メモリ・スループットスモーク (RAPT3 short heavy)

```
selex-rbm-gpu-smoke --device cuda:0 --artifact-dir artifacts/gpu_smoke
```

- `selex-rbm-gpu-smoke` は `scripts/run_gpu_ci_smoke.py` の console script で、既定 `config/tests/rapt3_gpu_ci.toml` を実行し、Pre-train をスキップした 20 epoch heavy run で VRAM と wall-time を計測します。CI などスクリプト化された環境では `python -m scripts.ci.run_gpu_smoke` を使うと、環境変数から artefact ルートやデバイスを自動設定できます。
- 実行結果は `artifacts/gpu_smoke/<timestamp>/probe_summary.json` / `probe_details.json` に保存され、VRAM (MiB) と wall 秒数が 2 GiB / 300 s の閾値を超えると非ゼロ終了コードで失敗します。
- GPU が利用できない環境でスキップしたい場合は `--allow-no-gpu` を付与してください (成功コード 0 が返ります)。コンソールスクリプトが利用できない環境では `python -m scripts.run_gpu_ci_smoke ...` でも同等に動作します。
- 手動実行時も JSON を `docs/performance_notes.md`・`docs/development_plan.md` の Progress Log から参照できるようリンクし、重度の変動があれば原因を調査します。

## 7. ソフトウェアアーキテクチャ

- **`selex_rbm/training/engine.py`**: `Trainer` クラスが事前学習と multi-β 学習、軽量/重量評価、チェックポイント保存を調整します。ファイル出力はすべて `ArtifactManager` 経由で行います。
- **`selex_rbm/training/config.py`**: TOML の読み込み・検証・CLI からの上書きを一元管理します。
- **`selex_rbm/training/artifacts.py`**: ランディレクトリ配下のサブフォルダ・ファイルパスを管理するためのユーティリティ。
- **ヘルパーモジュール** (`metrics.py`, `plots.py`, `reporting.py`, `sampling.py` など): テスト容易性を重視し、小さな関数群として分割。
- **CLI** (`selex_rbm/cli/*.py`): 最小限の引数解釈とエンジン呼び出しのみを担当。

## 8. テスト

| コマンド | 内容 |
|----------|------|
| `python -m unittest discover tests` | ユニットテスト。メトリクス・アーティファクト管理・プロットの基本動作確認を実施。 |
| `python tests/run_smoke_suite.py` | `toy_data_10` を用いたエンドツーエンドの回帰テスト。 |

コミット前には上記 2 種類のテストを必ず実行し、成功後すぐに `git commit`/`git push` してください。

## 9. 拡張手順

1. 変更内容を `docs/development_plan.md` と照らし合わせ、必要なら計画書も更新します。
2. 新機能は既存のパッケージ構成に合わせて実装し、公開する API は `__init__.py` にエクスポートします。
3. 可能な限り軽量なユニットテストを追加し、必要に応じてスモークテストの検査項目も拡張します。
4. `docs/README.md` や `docs/developer_guide.md` を更新し、利用者・開発者双方が迷わないよう情報を残します。

## 10. 参考資料

- 数式・理論的背景: `/home/uno/Work/AIST-RNA-annealer/250717_doc/main.tex`
- 旧来スクリプト: `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM`
- 長期的なリファクタリング計画: `docs/development_plan.md`

以上をベースに、Phase 3 以降で評価・サンプリング・QUBO モジュールを順次モダナイズしていきます。

## 11. レガシー互換性と廃止予定

`selex_rbm.legacy` 配下と `scripts/legacy/` のラッパーは互換維持のために残されていますが、
Phase 3 完了後に予定している 0.3 系リリースで削除対象となります。現在は import 時に
`DeprecationWarning` を発行するため、新規コードは必ず `selex_rbm.cli` / `selex_rbm.preprocess` / `selex_rbm.analysis` に移行してください。

移行ガイドは「旧 `selex_rbm_core.py` からの移行ガイド」節を参照し、CI やノートブックの
呼び出しを段階的に置き換えてください。互換ラッパーを使用する場合は 0.3 リリースまでに
移行を完了させることを推奨します。最新のスケジュール更新は常に `docs/development_plan.md` の Phase 5 セクションに反映されます。

### 0.3 リリースまでのタイムライン (更新: 2025-09-24)

| 日付 | マイルストーン | 説明 |
|------|-----------------|------|
| 2025-09-24 | 廃止スケジュールの公開 | docs/development_plan.md と本ガイド、developer guide にタイムラインを明記。 |
| 2025-09-24 | RAPT3 メイン 1000 エポック・ベンチマーク | ✅ seed=4321 run (2025-09-24): wall=130 s、metrics epochs 1–999 ≈0.0896 s/epoch。legacy ≈0.09 s/epoch と一致。 |
| 2025-09-24 | RAPT3 heavy 診断 + 評価スイート | ✅ 200-epoch heavy run wall=193 s (steady ≈0.33 s/epoch; heavy eval ≈129 s)・Eval wall=55 s (AIS multi-β 1.119±0.197 vs single 1.218±0.239)。可視化差分なし。 |
| 2025-09-24 | RAPT3 QUBO 回帰 | シミュレータ (num_solves=200, wall=43 s)。`ep999_k3000_wc2.5_mh0_to10000_ns200_simulated/` と legacy ns1000 を突き合わせ。 |
| 2025-10-03 | リリース候補フリーズ | 全 P0/P1 チェックがグリーンであることを確認し、変更履歴とバージョン更新を準備。 |
| 2025-10-05 | v0.3.0 タグ発行 & legacy 削除 | `selex_rbm.legacy` と `scripts/legacy/*` を削除し、互換レイヤーを廃止。 |

## 12. レガシー CLI マッピング（付録）

Phase 5 では `selex_rbm.legacy` と `scripts/legacy/` を 0.3.0 タグ後に廃止する予定です。移行時は以下の手順を推奨します。

1. **設定ファイルを更新** — `config/reference/` から最も近いテンプレートをコピーし、コメントを読みながら legacy 設定値を反映します。全オプションのデフォルトは `config/templates/default_config.toml` を参照してください。テスト専用の `toy_*` は `config/tests/` に分離されています。
2. **CLI へ置き換え** — 旧コマンドを `python -m selex_rbm.cli.<command>` 形式に更新し、必要に応じて `--device` や上書き引数を付与します。`selex-rbm-<command>` ラッパーも同等に使用できます。
3. **スクリプト／ノートブックの import を整理** — `import selex_rbm_core` を廃止し、`selex_rbm.training`, `selex_rbm.analysis`, `selex_rbm.qubo` などのモジュールを直接参照します。レガシー互換 API は v0.3.0 で削除予定です。

下表は、既存の自動化やノートブックをモジュール化された CLI / API へ移行する際の対応表です。新しいコマンドはいずれも `python -m selex_rbm.cli.<command>` 形式で呼び出せ、必要に応じて `scripts/` 配下の薄いラッパーを利用できます。

### 12.1 トレーニング / コアパイプライン

| Legacy invocation | Modular replacement | Notes |
|-------------------|---------------------|-------|
| `python scripts/legacy/rbm.py --config <cfg>` | `python -m selex_rbm.cli.train --config <cfg>` | エントリポイント `selex-rbm-train` も利用可。`config/*.toml` が新フォーマット。 |
| `python scripts/legacy/sample_rbm.py --config <cfg>` | `python -m selex_rbm.cli.sample --config <cfg>` | サンプリング結果のディレクトリ構成は従来と同一。`ignore_g` などのフラグは TOML/CLI で指定。 |
| `python scripts/legacy/run_qubo.py --config <cfg>` | `python -m selex_rbm.cli.qubo --config <cfg>` | SQBM/DA 連携設定は TOML に集約。既定でシミュレータを CPU 優先に設定。 |
| `python scripts/legacy/eval_selex_rbm.py --config <cfg>` | `python -m selex_rbm.cli.eval --config <cfg>` | AIS などの計算量調整オプションは CLI フラグで上書き可能。 |

### 12.2 解析パイプライン

| Legacy invocation | Modular replacement | Notes |
|-------------------|---------------------|-------|
| `python scripts/legacy/calculate_qubo_contribution.py --config <cfg>` | `python scripts/calculate_qubo_contribution.py --config <cfg>` | `QuboContributionConfig` に準拠した TOML を使用。出力 CSV / ロゴの仕様は legacy と互換。 |
| `python scripts/legacy/plot_energy_vs_enrichment.py --config <cfg>` | `python scripts/plot_energy_vs_enrichment.py --config <cfg>` | `EnergyVsEnrichmentConfig` を利用。生成物は `energy_vs_enrichment/` 配下に保存。 |
| `python scripts/legacy/plot_qubo_metrics.py --config <cfg>` | `python scripts/plot_qubo_metrics.py --config <cfg>` | QUBO 指標の JSON/PNG を一括生成。互換テンプレートは `config/analysis_qubo_metrics.toml`。 |
| `python scripts/legacy/plot_rbm_hidden.py --config <cfg>` | `python scripts/plot_rbm_hidden.py --config <cfg>` | 隠れユニットヒートマップ／統計を `HiddenUnitPlotConfig` で制御。 |
| `python scripts/legacy/visualize_sequence_diversity.py --config <cfg>` | `python scripts/visualize_sequence_diversity.py --config <cfg>` | `SequenceDiversityConfig` を読み込み、多様性サマリ JSON と可視化を生成。 |

### 12.3 データ前処理 / ユーティリティ

| Legacy invocation | Modular replacement | Notes |
|-------------------|---------------------|-------|
| `python scripts/legacy/fastq_htselex_dataset_extractor.py --config <cfg>` | `python scripts/fastq_htselex_dataset_extractor.py --config <cfg>` | `HtSelexExtractorConfig` に従い FASTQ からラウンド別 CSV や図表を生成。 |
| `python scripts/legacy/fastq_htselex_dataset_extractor.py <FASTQ args>` | `python -m selex_rbm.cli.preprocess fastq-to-csv <input_dir> <prefix> <suffix>` | 単発変換は CLI サブコマンドを使用。RNA/DNA 置換を自動処理。 |
| `python scripts/legacy/filter_rna_sequences.py --config <cfg>` | `python scripts/filter_rna_sequences.py --config <cfg>` | `SequenceFilterConfig` で距離閾値や許容長を管理。出力 CSV レイアウトは互換。 |
| `python scripts/legacy/find_checkpoints.py --start ... --end ...` | `python scripts/find_checkpoints.py --start ... --end ...` | `CheckpointQueryConfig` 経由で Result_* ディレクトリから最新チェックポイントを列挙。 |
| `python scripts/legacy/make_testdata.py --config <cfg>` | `python scripts/make_testdata.py --config <cfg>` | `ToyDatasetConfig` でサンプルシーケンス／ノイズ設定を管理。生成結果は `data/toy_data_*` 以下に格納。 |
| `python scripts/legacy/log_transform_counts.py ...` | `python scripts/log_transform_counts.py ...` or `python -m selex_rbm.cli.preprocess log-transform ...` | read_counts の log1p 変換。CLI オプションで列名・アルファベットを調整可能。 |

### 12.4 継続対応中

| Legacy invocation | Current status | Notes |
|-------------------|----------------|-------|
| `python scripts/legacy/inspect_rna_seq_beta.py` | Still legacy-only | 汎用ラウンド統計・PWM 可視化ツール。Phase 5 backlog でモジュール化予定 (`docs/development_plan.md` 参照)。当面は legacy 版を継続利用。 |

移行後は新しい CLI/モジュールの戻り値・出力ディレクトリを基準にダウンストリーム自動化を更新してください。追加のマッピングが必要になった場合は、本節と `docs/development_plan.md` の Phase 5 セクションを併せて拡充します。
