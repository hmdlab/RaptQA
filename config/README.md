# Config Catalog

このディレクトリは、用途別に TOML 設定を整理しています。

- `reference/`: 実運用・再現実験向けテンプレート
- `tests/`: CI/スモーク/回帰テスト向け最小構成
- `runs/`: 特定実行環境（ABCI-Q, Fujitsu DA local）向け実行設定
- `templates/`: 全オプションを網羅した雛形
- 直下 (`config/*.toml`): 補助ユーティリティ（後処理・データ生成）設定

## `reference/`（本番・解析テンプレート）

### 学習（train）
| ファイル | 用途 |
| --- | --- |
| `reference/rapt3_prod.toml` | RAPT3 本番相当のフル学習（200k epochs）再現用。 |
| `reference/rapt3_main_1000.toml` | RAPT3 1000 epoch 基準学習。 |
| `reference/rapt3_main_1000_fast.toml` | 1000 epoch の軽量診断版（throughput 計測向け）。 |
| `reference/rapt3_main_200.toml` | 200 epoch の軽量回帰確認。 |
| `reference/rapt3_main_200_heavy.toml` | 200 epoch の heavy logging 計測。 |
| `reference/rapt3_main_profile.toml` | 50 epoch の短時間プロファイル測定。 |
| `reference/rapt3_prod_memprobe.toml` | メモリ挙動観測用の短期 run。 |
| `reference/cdga7_main_500.toml` | CDga7 の基準学習（500 epochs）。 |
| `reference/cdga7_main_500_heavy.toml` | CDga7 の heavy logging 計測。 |
| `reference/rapt3_single_beta.toml` | RAPT3 の SingleBeta ワークフロー検証。 |

### 評価（eval）
| ファイル | 用途 |
| --- | --- |
| `reference/eval_rapt3.toml` | RAPT3 基準チェックポイント評価（AIS あり）。 |
| `reference/eval_cdga7.toml` | CDga7 評価（AIS あり）。 |
| `reference/eval_toy.toml` | toy データ評価（AIS 無効、短時間）。 |

### サンプリング（sample）
| ファイル | 用途 |
| --- | --- |
| `reference/rapt3_sampling.toml` | RAPT3 サンプリング基準設定（Gibbs/Annealing 切替）。 |
| `reference/rapt3_struct_sampling_base.toml` | 構造特徴付きサンプリングの土台設定。 |

### QUBO（qubo）
| ファイル | 用途 |
| --- | --- |
| `reference/qubo_rapt3.toml` | RAPT3 向け QUBO 生成（既定は simulator、SQBM へ切替可能）。 |
| `reference/qubo_cdga7.toml` | CDga7 向け QUBO 生成（SQBM 前提）。 |
| `reference/qubo_toy.toml` | toy データ向け QUBO スモーク。 |

### 構造特徴実験
| ファイル | 用途 |
| --- | --- |
| `reference/rapt3_temperature_dependent.toml` | RAPT3 + 温度依存 + 構造特徴（sequence/per_base/msa）構成。 |
| `reference/rapt3_training_legacy_no_msa.toml` | legacy 互換寄り（MSA なし）構造特徴学習。 |
| `reference/rapt3_struct_clusters.toml` | クラスタマニフェストを用いた構造特徴学習。 |
| `reference/rapt3_struct_experiment_short.toml` | dot-bracket 短期実験（~120 epochs）。 |
| `reference/rapt3_struct_experiment_long.toml` | dot-bracket 長期実験（~100k epochs）。 |
| `reference/rapt3_struct_experiment_short_sample.toml` | 短期サンプル実験（dot-bracket）。 |
| `reference/rapt3_struct_experiment_short_msa_sample.toml` | 短期サンプル実験（sequence+msa）。 |

## `tests/`（CI・スモーク）

### 評価スモーク
| ファイル | 用途 |
| --- | --- |
| `tests/eval_rapt3_ci.toml` | RAPT3 評価 CI スモーク（AIS 無効）。 |
| `tests/eval_toy_ci.toml` | toy 評価 CI スモーク（AIS 無効）。 |

### 学習スモーク・回帰
| ファイル | 用途 |
| --- | --- |
| `tests/toy_smoke.toml` | toy 学習の標準スモーク。 |
| `tests/toy_test.toml` | toy のやや長め回帰テスト。 |
| `tests/rapt3_tiny_smoke.toml` | RAPT3 極小スモーク（VRAM guard/chunk 挙動確認）。 |
| `tests/rapt3_gpu_ci.toml` | GPU CI 用 RAPT3 heavy 短期ラン。 |
| `tests/toy_lowmem_policy.toml` | 低メモリ方針（VRAM guard fallback/chunk）検証。 |
| `tests/rapt3_sampling_train.toml` | サンプリング比較用チェックポイント作成。 |

### サンプリング比較
| ファイル | 用途 |
| --- | --- |
| `tests/toy_sampling.toml` | toy サンプリング比較（主に Gibbs）。 |
| `tests/rapt3_sampling_compare_local.toml` | RAPT3 ローカル比較（中規模チェックポイント）。 |
| `tests/rapt3_sampling_compare.toml` | RAPT3 深いチェックポイント比較（大規模）。 |

### SingleBeta
| ファイル | 用途 |
| --- | --- |
| `tests/toy_single_beta.toml` | SingleBeta の標準スモーク。 |
| `tests/toy_single_beta_custom_output.toml` | SingleBeta の出力先カスタム検証。 |

### 構造特徴スモーク
| ファイル | 用途 |
| --- | --- |
| `tests/toy_struct_sequence.toml` | sequence 特徴のみ。 |
| `tests/toy_struct_dot_bracket.toml` | dot-bracket/per-base 特徴のみ。 |
| `tests/toy_struct_msa.toml` | MSA 特徴のみ。 |
| `tests/rapt3_struct_msa_smoke.toml` | RAPT3 MSA 経路スモーク（CPU/短期）。 |
| `tests/rapt3_struct_msa_sampling.toml` | RAPT3 構造特徴付きサンプリング確認。 |

## `runs/`（実行環境別）

| ファイル | 用途 |
| --- | --- |
| `runs/abciq_qubo_rapt3_sqbm.toml` | ABCI-Q で SQBM 実行するための RAPT3 QUBO 設定。 |
| `runs/qubo_rapt3_fujitsu_da_local.toml` | Fujitsu DA local 実行向け RAPT3 QUBO 設定。 |

## `templates/`

| ファイル | 用途 |
| --- | --- |
| `templates/default_config.toml` | 全オプションを網羅したマスター雛形。新規設定作成の出発点。 |

## `config/*.toml`（補助ユーティリティ）

| ファイル | 用途 |
| --- | --- |
| `filter_rna_sequences.toml` | `artifacts/model_data/sqbm_solutions` の後処理（距離フィルタ）設定。 |
| `make_testdata.toml` | toy データ生成ユーティリティ設定。 |

## 使い分けの目安

1. 新規実験開始: `templates/default_config.toml` をコピー。
2. 既存ワークフロー再現: `reference/` から最も近いテンプレートをコピー。
3. CI/最小確認: `tests/` をそのまま利用。
4. 専用環境で QUBO 実行: `runs/` を利用。
