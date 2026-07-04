# `filtered_sequences_with_details.csv` スキーマ

本書は `scripts/filter_rna_sequences.py` が出力する
`*_filtered_sequences_with_details.csv` の仕様を定義します。

## 1. 生成元

- CLI: `python scripts/filter_rna_sequences.py <config.toml>`
- ラッパー: `bash scripts/postprocess_model_data.sh ...`
- 実装: `selex_rbm/preprocess/filtering.py`

## 2. 入力（前提）

入力は `sqbm_solutions` の wide-form CSV です。

- 列: 各解候補（例: `1`, `2`, ...）
- 行: 属性（例: `objective`, `sequence`, `nearest1_seq`, `dist1`, `orig_rank1`）

最低限、以下の行が実質的に必要です。

- `sequence`（`target_row_name` で変更可能）
- `objective`（出力に含める場合）

`exclude_dist_zero = true` の場合は `dist1` 行があると厳密除外が有効になります。

## 3. 選抜ロジック（要約）

1. `sequence` 行から候補を取得。
2. `exclude_dist_zero` が有効かつ `dist1` 行が存在する場合、`dist1 == 0` を除外。
3. `initial_sequence_index`（1 始まり）を起点として 1 件目を採択。
4. 以降、採択済み全配列との Levenshtein 距離が
   `distance_threshold` 以上なら採択。
5. `additional_info_rows` の値を横持ちで転記して CSV 化。

## 4. 出力列

既定設定（`additional_info_rows = ["objective", "nearest1_seq", "dist1", "orig_rank1"]`）
の場合、出力列は次です。

| 列名 | 型 | 必須 | 説明 |
| --- | --- | --- | --- |
| `Solution_ID` | string | yes | 入力 CSV の元列名（候補 ID）。 |
| `Sequence` | string | yes | 選抜された RNA 配列。 |
| `Objective (Energy)` | float or string | no | 入力 `objective` 行の値。欠損は空欄。 |
| `Nearest_Original_Sequence` | string | no | 入力 `nearest1_seq` 行の値。 |
| `Distance_to_Nearest_Original` | int/float | no | 入力 `dist1` 行の値。 |
| `Original_Count_Rank` | int/float | no | 入力 `orig_rank1` 行の値。 |

## 5. 列名マッピング

内部キーは以下で公開列名へ変換されます。

| 内部キー | 出力列名 |
| --- | --- |
| `original_col_name` | `Solution_ID` |
| `sequence` | `Sequence` |
| `objective` | `Objective (Energy)` |
| `nearest1_seq` | `Nearest_Original_Sequence` |
| `dist1` | `Distance_to_Nearest_Original` |
| `orig_rank1` | `Original_Count_Rank` |

`additional_info_rows` に未知キーを指定した場合は、
そのキー名のまま列として出力されます（値が無ければ空欄）。

## 6. エラー条件

以下は例外で停止します。

- フィルタ後に候補が 0 件
- `initial_sequence_index` が有効範囲外
- 結果 0 件（通常は起こらないがガードあり）

## 7. 推奨検証

```bash
# 1) 生成
bash scripts/postprocess_model_data.sh --dataset RAPT3

# 2) ヘッダ確認
head -n 1 artifacts/model_data/filtered_sequences/RAPT3/*_filtered_sequences_with_details.csv
```

ヘッダが `Solution_ID,Sequence,...` で始まればスキーマ整合です。
