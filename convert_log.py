import os

import numpy as np
import pandas as pd

# 入力フォルダと出力フォルダを指定
input_dir = "./toy_data_10"  # CSVファイルが置いてあるフォルダ
output_dir = "./toy_data_10_log"  # 加工後のCSVファイルを出力するフォルダ

# 出力フォルダが存在しなければ作成
os.makedirs(output_dir, exist_ok=True)

# 入力フォルダ内のファイルを全て確認
for file_name in os.listdir(input_dir):
    # CSVファイルのみを対象にする
    if file_name.endswith(".csv"):
        input_path = os.path.join(input_dir, file_name)
        # CSVを読み込む
        df = pd.read_csv(input_path)

        # read_counts 列に対して log(1 + x) を適用
        # （必要に応じて列名を確認してください。）
        if "read_counts" in df.columns:
            df["read_counts"] = np.log1p(df["read_counts"])
        else:
            # 万一列名が異なる場合は、適切に処理してください
            # 例: df["read_counts_log"] = np.log1p(df["read_counts"])
            pass

        # 出力先のパスを生成
        output_path = os.path.join(output_dir, file_name)

        # 加工後のデータフレームをCSV出力 (インデックスは不要なら index=False)
        df.to_csv(output_path, index=False)

        print(f"Processed: {file_name} -> {output_path}")
