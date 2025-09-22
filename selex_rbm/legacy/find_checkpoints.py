import os
import re
from datetime import datetime
from pathlib import Path

# --- 設定項目 ---

# 1. 検索対象の期間を指定します
# 例: 2025年7月26日 22:00:00 から 2025年7月26日 23:59:59 まで
# START_TIME = datetime(2025, 7, 27, 13, 0, 0)
# END_TIME = datetime(2026, 7, 26, 23, 59, 59)
START_TIME = datetime(2025, 9, 9, 12, 20, 0)
END_TIME = datetime(2026, 7, 27, 13, 0, 0)

# 2. メインのデータディレクトリを指定します
MAIN_DATA_DIR = Path("./RAPT4")
# MAIN_DATA_DIR = Path("./TBc10/")
# MAIN_DATA_DIR = Path("./CDga7/")
# MAIN_DATA_DIR = Path("./RAPT20/")

# --- スクリプト本体 (高速化版) ---


def find_checkpoints_in_time_range(
    main_dir: Path, start_dt: datetime, end_dt: datetime
):
    """
    指定されたディレクトリ内で、最もエポック番号の大きいチェックポイントを探し、
    そのファイルの更新日時が指定期間内であれば情報を出力する。
    """
    print(f"検索期間: {start_dt}  ~  {end_dt}\n")

    if not main_dir.is_dir():
        print(f"エラー: ディレクトリ '{main_dir}' が見つかりません。")
        return

    found_count = 0
    # 'Result_'で始まるサブディレクトリを探索
    for result_dir in main_dir.glob("Result_*"):
        if not result_dir.is_dir():
            continue

        file_with_max_epoch = None
        max_epoch = -1

        # ファイル名から最大のエポック番号を持つファイルを見つける (高速)
        for pth_file in result_dir.glob("checkpoint_epoch_*.pth"):
            match = re.search(r"checkpoint_epoch_(\d+)\.pth", pth_file.name)
            if match:
                epoch_number = int(match.group(1))
                if epoch_number > max_epoch:
                    max_epoch = epoch_number
                    file_with_max_epoch = pth_file

        # 最大エポックのファイルが見つかった場合のみ処理を続行
        if file_with_max_epoch:
            # 更新日時のチェックは最大エポックのファイルに対して一度だけ行う
            mtime = file_with_max_epoch.stat().st_mtime
            file_mtime_dt = datetime.fromtimestamp(mtime)
            # print(f"チェックポイントファイル: {file_with_max_epoch.name}")
            # print(f"更新日時: {file_mtime_dt}")

            if start_dt <= file_mtime_dt <= end_dt:
                # 指定された形式で出力
                print(f'# DATA_DIR = Path("./{main_dir.name}")')
                print(f'# CKPT_DIR = DATA_DIR / Path("{result_dir.name}")')
                print(f"# EPOCH: int = {max_epoch}")
                print("#" * 30)
                found_count += 1

    if found_count == 0:
        print(
            "指定された期間内に更新された、エポック番号が最大のチェックポイントは見つかりませんでした。"
        )


def main() -> None:
    """Entry point used by CLI wrappers."""

    find_checkpoints_in_time_range(MAIN_DATA_DIR, START_TIME, END_TIME)


if __name__ == "__main__":
    main()
