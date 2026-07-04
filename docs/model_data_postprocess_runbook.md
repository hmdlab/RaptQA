# artifacts/model_data 後処理 Runbook

この文書は `artifacts/model_data/sqbm_solutions/*.csv` を入力として、
距離フィルタ済みの配列 CSV を再生成するための運用手順です。

## 1. 対象と目的

- 対象スクリプト: `scripts/postprocess_model_data.sh`
- 実処理本体: `scripts/filter_rna_sequences.py`
- 既定設定: `config/filter_rna_sequences.toml`
- 出力: `filtered_sequences_with_details.csv` 相当の long-form CSV

## 2. 前提条件

1. `python3` が利用可能であること。
2. 依存ライブラリ `pandas`, `rapidfuzz` を含む環境であること
   （`pyproject.toml` の依存に準拠）。
3. 入力 CSV が `artifacts/model_data/sqbm_solutions/` に配置されていること。

## 3. 最短実行

RAPT3 の最新 SQBM CSV を自動選択して後処理する場合:

```bash
bash scripts/postprocess_model_data.sh --dataset RAPT3
```

全データセットを一括処理する場合:

```bash
bash scripts/postprocess_model_data.sh --all
```

設定ファイルで直接 1 回だけ実行する場合:

```bash
bash scripts/postprocess_model_data.sh --config config/filter_rna_sequences.toml
```

実行せずにコマンドだけ確認する場合:

```bash
bash scripts/postprocess_model_data.sh --dataset RAPT3 --dry-run
```

## 4. オプション

`scripts/postprocess_model_data.sh` は以下を受け付けます。

- `--config PATH`: ベース TOML（既定: `config/filter_rna_sequences.toml`）
- `--dataset NAME`: `RAPT1` / `RAPT3` / `RAPT4` などの接頭辞指定
- `--all`: 検出した全データセットを処理
- `--output-root DIR`: `--dataset` / `--all` 時の出力ルート
- `--python PYTHON`: 実行 Python（既定: `python3`）
- `--dry-run`: 実行せず、展開されるコマンドのみ出力

`--dataset` と `--all` は同時指定できません。

## 5. 入出力の解釈

### 5.1 入力の自動選択

- `--dataset RAPT3` の場合、次を対象に **更新時刻が最新** の 1 ファイルを選びます。
  - `artifacts/model_data/sqbm_solutions/RAPT3_qubo_solutions_*.csv`
- `--all` の場合、同ディレクトリからデータセット接頭辞を抽出してループします。

### 5.2 出力先

- `--dataset` / `--all` 時の既定出力:
  - `artifacts/model_data/filtered_sequences/<DATASET>/`
- ファイル名:
  - `<input_basename>_filtered_sequences_with_details.csv`

## 6. 設定ファイル（`config/filter_rna_sequences.toml`）要点

- `input_csv`: 入力 wide-form CSV
- `exclude_dist_zero`: `dist1 == 0` を除外するか
- `target_row_name`: 配列行名（既定 `sequence`）
- `additional_info_rows`: 付帯情報として転記する行名
- `initial_sequence_index`: 初期採択シーケンス（1 始まり）
- `distance_threshold`: 採択済み配列との最小編集距離閾値
- `output_filename`, `output_dir`: 出力先

## 7. よくある失敗と対処

- `Python executable not found`: `--python` を正しい実行バイナリに変更。
- `Config not found`: `--config` パスを確認。
- `No SQBM CSV found for dataset`: ファイル命名規則
  (`<DATASET>_qubo_solutions_*.csv`) と配置先を確認。
- `No sequences available after applying initial filters`:
  `exclude_dist_zero` と `dist1` 行の内容を確認。
- `initial_sequence_index is out of range`: 前処理後の有効件数に応じて
  `initial_sequence_index` を調整。

## 8. 補足（再現性）

- `artifacts/model_data/postprocess_manifests/*.json` は過去実行の来歴です。
  本 Runbook のラッパーは manifest を新規生成しません。
- バンドル整合性は `artifacts/model_data/SHA256SUMS.txt` で確認できます。
