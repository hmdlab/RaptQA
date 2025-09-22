# SELEX RBM ツールキット概要

本リポジトリは、HT-SELEX データを対象とした多温度 (multi-β) RBM 学習と QUBO 最適化によるアプタマー設計パイプラインを再構成したものです。詳細な数式や実験結果は `/home/uno/Work/AIST-RNA-annealer/250717_doc/main.tex` に整理されており、ここではソフトウェア構成と利用手順をまとめています。

## 1. 背景とモデルの考え方

- SELEX の各ラウンドは逆温度 β を段階的に引き上げる焼きなまし過程とみなせます。
- RBM を「適応度エネルギー」\(E\) と「背景エネルギー」\(G\) に分け、ラウンドごとに β を割り当てることで、全ラウンドを一括して学習します。
- 学習済み RBM のエネルギーを QUBO に写像すると、アニーラ (SQBM / Fujitsu Digital Annealer) を用いた新規配列設計が可能になります。
- 隠れユニットの重み・活性を解析することで、協調的なモチーフを抽出し、生物学的な解釈に繋げます。

## 2. 数理モデルと損失関数

多温度 RBM のラウンド \(r\) における配列確率は、下式で定義されます。

\[
P_r(s \mid \theta) = \frac{\exp\{\beta_r E(s; \theta_E) + G(s; \theta_G)\}}{Z_r(\theta)},
\qquad Z_r(\theta) = \sum_{s'} \exp\{\beta_r E(s'; \theta_E) + G(s'; \theta_G)\}.
\]

ここで \(E\) は適応度エネルギー、\(G\) は背景エネルギー、\(\beta_r\) はラウンド特有の逆温度です。観測された read count \(n_{r,s}\) を用いると、最大化すべき対数尤度は次の通りです。

\[
\mathcal{L}(\theta) = \sum_{r} \sum_{s} n_{r,s} \left[ \beta_r E(s; \theta_E) + G(s; \theta_G) - \log Z_r(\theta) \right].
\]

学習では \(-\mathcal{L}(\theta)\) に正則化項を加えた損失を最小化します。既定の正則化は以下の 2 つです。

1. **非負制約 (`use_non_negative`):** 重み行列 \(W, U\) を更新後に \(\max(W, 0)\) へクリップし、隠れユニットの寄与を解釈しやすくします。
2. **L1\(^2\) 正則化 (`l1\_square\_lambda`):** 隠れユニットごとの L1 ノルムを二乗したペナルティ

   \[
   \mathcal{R}_{\mathrm{L1}^2} = \lambda_{\mathrm{L1}^2} \sum_{h=1}^{H} \left( \sum_{i=1}^{D} \sum_{a=1}^{Q} |W_{i,a,h}| \right)^{2},
   \]

   により各ユニットの感受野を局在化させます。

必要に応じて、隠れユニットの過剰活性化を抑えるスパース化項 (`activation_sparsity_lambda`) や β のドリフトを抑える L2 正則化 (`beta_reg_lambda`) も追加できます。これらの定式化は `/home/uno/Work/AIST-RNA-annealer/250717_doc/main.tex` の Methods 節（式 (3)–(7)）と対応しています。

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
  eval/          # 評価フロー (Phase 2 で本格分離予定)
  analysis/      # 可視化・統計解析モジュール
  legacy/        # 旧来スクリプトの互換レイヤー
  cli/           # `python -m selex_rbm.cli.*` で呼び出す CLI
  ...
docs/            # 本 README と開発ガイド
```

## 4. 収録データセット

| データセット | ラウンド数 | FASTQ | 備考 |
|--------------|:---------:|:-----:|------|
| `CDga7`      | 2         | ✓     | 序盤ラウンドの QC 用。 |
| `RAPT3`      | 4         | ✓     | 論文で使用した主データ。 |
| `RAPT4`      | 6         | ✓     | 追加アーカイブ付。 |
| `RAPT20`     | 8         | —     | カウント表のみ。 |
| `TBc10`      | 4         | ✓     | ベンチマーク用途。 |
| `toy_data_10`| 3         | ✓     | スモークテスト用の極小データ。 |

`processed/counts/` 以下にある CSV (および付随する FASTA/Excel) が学習・解析の入力となります。`metadata/split_info.json` には再現性のある train/test split が記録されています。

## 5. コマンドラインワークフロー

### 5.1 学習
```
python -m selex_rbm.cli.train --config config/toy_test.toml
```
- `[data]` セクション: データディレクトリと split の指定。
- `[pretrain]` セクション: E/G 事前学習の有無やエポック数。
- `[main]` セクション: multi-β 学習のエポック、学習率、サンプリング方式など。
- 既定の正則化は「非負制約 (`use_non_negative = True`)」と「L1\(^2\) ペナルティ (`l1_square_lambda = 1e-3`)」。活性スパース化は `activation_sparsity_lambda` を正に設定した場合のみ有効になります。β に対する L2 正則化 (`beta_reg_lambda`) はデフォルト無効です。

### 5.2 評価
```
python -m selex_rbm.cli.eval --config config/eval_toy.toml
```
TOML 内のパラメータでサンプリング密度や AIS ハイパーパラメータを制御できます。実際の評価エンジンは Phase 2.1 でより細分化される予定です。

### 5.3 QUBO 生成
```
export AMPLIFY_TOKEN_SQBM=SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF
python -m selex_rbm.cli.qubo --config config/qubo_toy.toml
```
結果はチェックポイントディレクトリ配下に保存されます。トークンが未設定の場合は実行時にエラーを返します。

### 5.4 スモークテスト
```
python tests/run_smoke_suite.py
```
`toy_data_10` を用いて以下を一気通貫で実行します。
1. スモールスケール学習 (`config/toy_smoke.toml`)
2. 評価
3. QUBO 生成
4. 旧来解析 (サンプリング、貢献度解析、エネルギー vs エンリッチメント、QUBO 指標、隠れユニット解析、多様性可視化)

## 6. ソフトウェアアーキテクチャ

- **`selex_rbm/training/engine.py`**: `Trainer` クラスが事前学習と multi-β 学習、軽量/重量評価、チェックポイント保存を調整します。ファイル出力はすべて `ArtifactManager` 経由で行います。
- **`selex_rbm/training/config.py`**: TOML の読み込み・検証・CLI からの上書きを一元管理します。
- **`selex_rbm/training/artifacts.py`**: ランディレクトリ配下のサブフォルダ・ファイルパスを管理するためのユーティリティ。
- **ヘルパーモジュール** (`metrics.py`, `plots.py`, `reporting.py`, `sampling.py` など): テスト容易性を重視し、小さな関数群として分割。
- **CLI** (`selex_rbm/cli/*.py`): 最小限の引数解釈とエンジン呼び出しのみを担当。

## 7. テスト

| コマンド | 内容 |
|----------|------|
| `python -m unittest discover tests` | ユニットテスト。メトリクス・アーティファクト管理・プロットのスモーク確認を実施。 |
| `python tests/run_smoke_suite.py` | 端末からの再現性確認。学習→評価→QUBO→解析の一連を実行。 |

コミット前には上記 2 種類のテストを必ず実行し、成功後すぐに `git commit`/`git push` してください。

## 8. 拡張手順

1. 変更内容を `docs/refactoring_plan.md` と照らし合わせ、必要なら計画書も更新します。
2. 新機能は既存のパッケージ構成に合わせて実装し、公開する API は `__init__.py` にエクスポートします。
3. 可能な限り軽量なユニットテストを追加し、必要に応じてスモークテストの検査項目も拡張します。
4. `docs/README.md` や `docs/developer_guide.md` を更新し、利用者・開発者双方が迷わないよう情報を残します。

## 9. 参考資料

- 数式・理論的背景: `/home/uno/Work/AIST-RNA-annealer/250717_doc/main.tex`
- 旧来スクリプト: `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM`
- 長期的なリファクタリング計画: `docs/refactoring_plan.md`

以上をベースに、Phase 2 以降で評価・サンプリング・QUBO モジュールを順次モダナイズしていきます。
