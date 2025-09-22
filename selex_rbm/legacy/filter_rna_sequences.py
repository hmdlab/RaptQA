import os

import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

# =================================================
# 1. パラメータ設定
# =================================================

# 入力するCSVファイルのパス
INPUT_CSV_PATH = "./RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/ep199999_k1000_wc2.5_mh0_to10000_ns1000/qubo_solutions_20250805_173221.csv"

# ★★ 新しいオプション ★★
# Trueに設定すると、'dist1' (Distance_to_Nearest_Original) が0のシーケンスを
# 編集距離の比較前に除外します。
EXCLUDE_DIST_ZERO = True

# 抽出するシーケンスが含まれる行の名前（CSVの1列目の値）
TARGET_ROW_NAME = "sequence"

# シーケンスと共に出力したい追加情報が記載された行の名前
ADDITIONAL_INFO_ROWS = ["objective", "nearest1_seq", "dist1", "orig_rank1"]

# 最初の基準となるシーケンスの番号（1から始まる番号）
# 例: 1 を指定すると、CSV内の1番目のシーケンス（2列目）が基準になります
INITIAL_SEQUENCE_INDEX = 1

# 抽出条件となる編集距離のしきい値
# この値「以上」離れているシーケンスが抽出されます
DISTANCE_THRESHOLD = 4

# 結果を保存する出力ファイル名（CSV形式）
OUTPUT_FILENAME = "filtered_sequences_with_details.csv"


def filter_sequences_with_details():
    """
    CSVファイルからRNAシーケンスと関連データを読み込み、指定された編集距離の条件に基づいて
    データを抽出し、結果を新しいCSVファイルに出力します。
    最後に、抽出されたシーケンス間の編集距離マトリックスを表示します。
    """
    try:
        # =================================================
        # ① データの読み込みと準備
        # =================================================
        print(f"INFO: 入力ファイル '{INPUT_CSV_PATH}' を読み込んでいます...")
        # 1列目をインデックスとしてCSVを読み込む
        df = pd.read_csv(INPUT_CSV_PATH, index_col=0)

        # 指定された行名のデータをシーケンスとして取得 (Series形式)
        rna_sequences = df.loc[TARGET_ROW_NAME].dropna().astype(str)

        # (★★ ここから修正 ★★)
        # オプションがTrueの場合、'dist1'が0のシーケンスを事前に除外する
        if EXCLUDE_DIST_ZERO:
            print(
                "INFO: オプション 'EXCLUDE_DIST_ZERO' が有効です。'dist1'が0のシーケンスを除外します。"
            )
            if "dist1" in df.index:
                # 'dist1'の行を取得し、数値に変換（変換できない値は無視）
                dist1_values = pd.to_numeric(df.loc["dist1"], errors="coerce")

                # 'dist1'が0である列名（ソリューションID）を特定
                cols_to_exclude = dist1_values[dist1_values == 0].index

                if not cols_to_exclude.empty:
                    print(f"      -> 除外対象の列: {cols_to_exclude.tolist()}")
                    original_count = len(rna_sequences)
                    # rna_sequencesから該当する列（シーケンス）を除外
                    rna_sequences = rna_sequences.drop(
                        index=cols_to_exclude, errors="ignore"
                    )
                    print(
                        f"      -> {original_count}個から{len(rna_sequences)}個のシーケンスに絞り込みました。"
                    )
                else:
                    print("      -> 'dist1'が0のシーケンスは見つかりませんでした。")
            else:
                print(
                    "WARNING: 'dist1'の行が見つからないため、除外処理をスキップしました。"
                )
        # (★★ ここまで修正 ★★)

        # --- 事前チェック ---
        if rna_sequences.empty:
            print(f"エラー: 有効なシーケンスが見つかりませんでした。(絞り込み処理後)")
            return
        if not (1 <= INITIAL_SEQUENCE_INDEX <= len(rna_sequences)):
            print(
                f"エラー: パラメータ 'INITIAL_SEQUENCE_INDEX' ({INITIAL_SEQUENCE_INDEX}) が、"
                f"絞り込み後のシーケンスの範囲（1〜{len(rna_sequences)}）を超えています。"
            )
            return

        # =================================================
        # ② 初期設定
        # =================================================
        selected_sequences_data = []  # 抽出結果を辞書のリストとして格納

        # 最初の基準シーケンスを選択 (1始まりのインデックスを0始まりに変換)
        initial_list_index = INITIAL_SEQUENCE_INDEX - 1
        initial_col_name = rna_sequences.index[initial_list_index]
        initial_sequence = rna_sequences.iloc[initial_list_index]

        # 基準シーケンスの関連情報を辞書にまとめる
        initial_data = {
            "original_col_name": initial_col_name,
            "sequence": initial_sequence,
        }
        for row_name in ADDITIONAL_INFO_ROWS:
            if row_name in df.index:
                initial_data[row_name] = df.loc[row_name, initial_col_name]
            else:
                initial_data[row_name] = None  # CSVに該当行がない場合はNone

        selected_sequences_data.append(initial_data)
        print(
            f"INFO: 基準シーケンスを設定しました (列名: {initial_col_name}, シーケンス: '{initial_sequence}')"
        )

        # =================================================
        # ③ シーケンスの探索と追加
        # =================================================
        print("INFO: 条件に合うシーケンスを探索しています...")

        for current_col_name, current_sequence in rna_sequences.items():
            is_distant_from_all = True

            # 既に選択済みの全シーケンスとの距離を検証
            for selected_item in selected_sequences_data:
                selected_seq = selected_item["sequence"]
                distance = Levenshtein.distance(current_sequence, selected_seq)

                if distance < DISTANCE_THRESHOLD:
                    is_distant_from_all = False
                    break

            # 全ての選択済みシーケンスから十分に離れていた場合のみ追加
            if is_distant_from_all:
                current_data = {
                    "original_col_name": current_col_name,
                    "sequence": current_sequence,
                }
                for row_name in ADDITIONAL_INFO_ROWS:
                    if row_name in df.index:
                        current_data[row_name] = df.loc[row_name, current_col_name]
                    else:
                        current_data[row_name] = None

                selected_sequences_data.append(current_data)
                print(
                    f"  -> 追加 (列名: {current_col_name}, シーケンス: '{current_sequence}')"
                )

        # =================================================
        # 4. CSVファイルへの出力
        # =================================================
        if not selected_sequences_data:
            print(
                "INFO: 条件に合うシーケンスが見つからなかったため、ファイルは出力されませんでした。"
            )
            return

        # 辞書のリストからPandas DataFrameを作成
        df_output = pd.DataFrame(selected_sequences_data)

        # ヘッダー（列名）を分かりやすい英語に変換するための辞書
        header_rename_map = {
            "original_col_name": "Solution_ID",
            "sequence": "Sequence",
            "objective": "Objective (Energy)",
            "nearest1_seq": "Nearest_Original_Sequence",
            "dist1": "Distance_to_Nearest_Original",
            "orig_rank1": "Original_Count_Rank",
        }
        df_output.rename(columns=header_rename_map, inplace=True)

        # 入力ファイルと同じディレクトリに出力パスを生成
        input_directory = os.path.dirname(INPUT_CSV_PATH)
        output_path = os.path.join(input_directory, OUTPUT_FILENAME)

        # ファイルに出力
        df_output.to_csv(output_path, index=False, encoding="utf-8")

        print("\n" + "=" * 40)
        print("✅ 処理が完了しました。")
        print(
            f"{len(selected_sequences_data)}個のシーケンス（と関連データ）を抽出しました。"
        )
        print(f"結果は '{output_path}' に保存されています。")
        print("=" * 40)

        # =================================================
        # 5. デバッグ用：編集距離マトリックスの出力
        # =================================================
        if len(selected_sequences_data) > 1:
            print("\n--- 抽出されたシーケンス間の編集距離マトリックス ---")
            sequences_to_compare = [
                item["sequence"] for item in selected_sequences_data
            ]
            labels = [item["original_col_name"] for item in selected_sequences_data]

            # cdistで全ペアの距離行列を効率的に計算
            distance_matrix = cdist(
                sequences_to_compare,
                sequences_to_compare,
                scorer=Levenshtein.distance,
                workers=-1,
            )

            # DataFrameに変換して見やすく表示
            df_matrix = pd.DataFrame(distance_matrix, index=labels, columns=labels)
            print(df_matrix)

    except FileNotFoundError:
        print(
            f"エラー: ファイル '{INPUT_CSV_PATH}' が見つかりません。パスを確認してください。"
        )
    except KeyError as e:
        print(
            f"エラー: CSVファイルに必要な行が見つかりません: {e}。'TARGET_ROW_NAME'などの設定を確認してください。"
        )
    except Exception as e:
        print(f"予期せぬエラーが発生しました: {e}")


def main() -> None:
    """Entry point used by CLI wrappers."""

    filter_sequences_with_details()


if __name__ == "__main__":
    main()
