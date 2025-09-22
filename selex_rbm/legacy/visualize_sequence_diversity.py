import os

import logomaker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from sklearn.manifold import TSNE

# =================================================
# 1. パラメータ設定
# =================================================

# 入力するCSVファイルのパス
INPUT_CSV_PATH = "./RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/ep199999_k1000_wc2.5_mh0_to10000_ns1000/qubo_solutions_20250805_173221.csv"
# INPUT_CSV_PATH = "./RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/ep199999_k2000_wc2.5_mh0_to10000_ns3000/qubo_solutions_20250908_080911.csv"

# 抽出するシーケンスが含まれる行の名前
TARGET_ROW_NAME = "sequence"

# 色付けに使用する値が含まれる行の名前
OBJECTIVE_ROW_NAME = "objective"

# 生成されるグラフのファイル名の接頭辞
OUTPUT_FILE_PREFIX = "diversity_visualization"

# =================================================
# 2. 可視化関数の定義
# =================================================


def create_sequence_logo(sequences, output_path):
    """
    (アラインメント無しで)シーケンスロゴを作成します。
    注意: 全ての配列が同じ長さである必要があります。
    """
    print("INFO: 1/5 シーケンスロゴを作成中...")
    if not all(len(s) == len(sequences[0]) for s in sequences):
        print(
            "ERROR: シーケンスロゴの作成には、全ての配列が同じ長さである必要があります。処理をスキップします。"
        )
        return

    try:
        counts_df = logomaker.alignment_to_matrix(sequences)
        logo = logomaker.Logo(counts_df)
        logo.style_spines(visible=False)
        logo.ax.set_ylabel("Frequency")
        logo.ax.set_title("Positional Nucleotide Frequency (Sequence Logo)")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"      -> 保存しました: {output_path}")
    except Exception as e:
        print(f"ERROR: シーケンスロゴの作成中にエラーが発生しました: {e}")


def create_clustered_heatmap(distance_matrix, labels, output_path):
    """距離行列からクラスタリング付き（並べ替えあり）のヒートマップを作成します。"""
    print("INFO: 2/5 クラスタリング付きヒートマップを作成中...")
    try:
        df_dist = pd.DataFrame(distance_matrix, index=labels, columns=labels)
        g = sns.clustermap(df_dist, cmap="coolwarm", figsize=(12, 12))
        g.fig.suptitle(
            "Clustered Heatmap of Edit Distances (Sorted by Similarity)", y=1.02
        )
        g.ax_heatmap.set_xticks([])
        g.ax_heatmap.set_yticks([])
        g.ax_heatmap.set_xlabel("Sequences (clustered)")
        g.ax_heatmap.set_ylabel("Sequences (clustered)")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"      -> 保存しました: {output_path}")
    except Exception as e:
        print(
            f"ERROR: クラスタリング付きヒートマップの作成中にエラーが発生しました: {e}"
        )


def create_original_order_heatmap(distance_matrix, labels, output_path):
    """距離行列から元のファイル順（並べ替えなし）のヒートマップを作成します。"""
    print("INFO: 3/5 元の順序のヒートマップを作成中...")
    try:
        df_dist = pd.DataFrame(distance_matrix, index=labels, columns=labels)
        plt.figure(figsize=(12, 10))
        sns.heatmap(df_dist, cmap="coolwarm")
        plt.title("Heatmap of Edit Distances (Original Order)")
        plt.xlabel("Sequences (original order)")
        plt.ylabel("Sequences (original order)")
        ax = plt.gca()
        ax.set_xticks([])
        ax.set_yticks([])
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"      -> 保存しました: {output_path}")
    except Exception as e:
        print(f"ERROR: 元の順序のヒートマップ作成中にエラーが発生しました: {e}")


def create_histogram(distance_matrix, output_path):
    """ペアワイズ編集距離の分布を示すヒストグラムを作成します。"""
    print("INFO: 4/5 編集距離のヒストグラムを作成中...")
    try:
        upper_triangle_indices = np.triu_indices(distance_matrix.shape[0], k=1)
        distances = distance_matrix[upper_triangle_indices]
        sns.histplot(distances, kde=True, bins=30)
        plt.title("Distribution of Pairwise Edit Distances")
        plt.xlabel("Edit Distance")
        plt.ylabel("Frequency")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"      -> 保存しました: {output_path}")
    except Exception as e:
        print(f"ERROR: ヒストグラムの作成中にエラーが発生しました: {e}")


# =============================================================================
# === 変更箇所: t-SNEプロット関数を修正 ===
# 軸ラベル、タイトル、グリッド線を削除し、外枠の太さと色を調整します。
# カラーバーのラベルも変更します。
# =============================================================================
def create_tsne_plot(distance_matrix, labels, objective_values, output_path):
    """編集距離行列を元にt-SNEによる2次元散布図を作成します（objective値で色付け）。"""
    print("INFO: 5/5 t-SNE散布図を作成中...")
    if len(labels) <= 1:
        print("ERROR: t-SNEの実行には2つ以上の配列が必要です。処理をスキップします。")
        return

    try:
        perplexity_value = min(30, len(labels) - 1)
        tsne = TSNE(
            n_components=2,
            metric="precomputed",
            init="random",
            random_state=42,
            perplexity=perplexity_value,
            max_iter=1000,
        )
        tsne_results = tsne.fit_transform(distance_matrix)

        plt.figure(figsize=(12, 8))

        # グリッド線を削除するために "white" スタイルを適用
        sns.set_style("white")
        ax = plt.gca()  # 現在の軸を取得

        # matplotlibのscatter関数を直接使用
        scatter = ax.scatter(  # ax.scatterに変更
            x=tsne_results[:, 0],
            y=tsne_results[:, 1],
            c=objective_values,  # 色付けに使う数値のリスト
            cmap="coolwarm",  # カラーマップを指定
            s=10,  # 点のサイズ
            alpha=0.8,  # 透明度
            linewidths=0,  # 点の枠線を非表示に
        )

        # カラーバーを追加し、ラベルを設定
        cbar = plt.colorbar(scatter)
        cbar.set_label("Energy", rotation=270, labelpad=15)  # ラベルを "Energy" に変更

        # 軸ラベルを削除
        ax.set_xlabel("")
        ax.set_ylabel("")

        # グラフタイトルを削除
        ax.set_title("")

        # 軸の目盛りも非表示にする場合
        ax.set_xticks([])
        ax.set_yticks([])

        # 外枠を黒く、太く設定
        for spine in ax.spines.values():
            spine.set_edgecolor("black")
            spine.set_linewidth(2)  # 線の太さを調整

        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"      -> 保存しました: {output_path}")
    except Exception as e:
        print(f"ERROR: t-SNEプロットの作成中にエラーが発生しました: {e}")


# =================================================
# 3. メイン処理
# =================================================


def main():
    """メインの処理を実行します。"""
    print("--- 多様性可視化プログラムを開始します ---")
    try:
        print(f"INFO: 入力ファイル '{INPUT_CSV_PATH}' を読み込んでいます...")
        df = pd.read_csv(INPUT_CSV_PATH, index_col=0)

        rna_sequences_series = df.loc[TARGET_ROW_NAME].dropna().astype(str)
        sequences = rna_sequences_series.tolist()
        labels = rna_sequences_series.index.tolist()

        if len(sequences) < 2:
            print(
                "ERROR: 可視化には少なくとも2つ以上のシーケンスが必要です。プログラムを終了します。"
            )
            return
        print(f"INFO: {len(sequences)}個のシーケンスを読み込みました。")

        try:
            objective_series = df.loc[OBJECTIVE_ROW_NAME][
                rna_sequences_series.index
            ].astype(float)
            objective_values = objective_series.tolist()
            print(f"INFO: {len(objective_values)}個のobjective値を読み込みました。")
        except KeyError:
            print(
                f"ERROR: CSVファイルに '{OBJECTIVE_ROW_NAME}' の行が見つかりません。t-SNEの色付けはスキップされます。"
            )
            objective_values = None
        except ValueError:
            print(
                f"ERROR: '{OBJECTIVE_ROW_NAME}' の行に数値に変換できない値が含まれています。処理を中断します。"
            )
            return

        output_directory = os.path.dirname(INPUT_CSV_PATH)
        if not output_directory:
            output_directory = "."

        print("INFO: 全ての配列ペア間の編集距離を計算中...")
        distance_matrix = cdist(
            sequences, sequences, scorer=Levenshtein.distance, workers=-1
        )

        # --- 各グラフの生成 ---
        create_sequence_logo(
            sequences,
            os.path.join(output_directory, f"{OUTPUT_FILE_PREFIX}_1_sequence_logo.png"),
        )
        create_clustered_heatmap(
            distance_matrix,
            labels,
            os.path.join(
                output_directory, f"{OUTPUT_FILE_PREFIX}_2_heatmap_clustered.png"
            ),
        )
        create_original_order_heatmap(
            distance_matrix,
            labels,
            os.path.join(
                output_directory, f"{OUTPUT_FILE_PREFIX}_3_heatmap_original_order.png"
            ),
        )
        create_histogram(
            distance_matrix,
            os.path.join(output_directory, f"{OUTPUT_FILE_PREFIX}_4_histogram.png"),
        )

        if objective_values is not None:
            create_tsne_plot(
                distance_matrix,
                labels,
                objective_values,
                os.path.join(
                    output_directory, f"{OUTPUT_FILE_PREFIX}_5_tsne_plot_colored.png"
                ),
            )
        else:
            print(
                "INFO: objective値が見つからなかったため、色付きt-SNEプロットは作成されませんでした。"
            )

        print("\n--- 全ての処理が完了しました ---")

    except FileNotFoundError:
        print(
            f"エラー: ファイル '{INPUT_CSV_PATH}' が見つかりません。パスを確認してください。"
        )
    except KeyError as e:
        print(
            f"エラー: CSVファイルに必要な行が見つかりません: {e}。'{TARGET_ROW_NAME}'を確認してください。"
        )
    except Exception as e:
        print(f"予期せぬエラーが発生しました: {e}")


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    main()
