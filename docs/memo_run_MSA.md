  ### 0. 前提と環境変数

  今回、以下のツールを利用します。

  | ツール | パスの例 |
  |--------|---------|
| LocARNA 2.0.1 *(任意)* | /home/uno/local/locarna/bin |
  | ViennaRNA 2.7.0 | /home/uno/local/viennarna/bin |
  | RNAclust 1.3 | micromamba 環境 rnaclust-env |
| mlocarna (LocARNA同梱, 任意) | /home/uno/local/locarna/bin/mlocarna |

  まずは RNAclust 用の micromamba 環境を有効化し、PATH/ライブラリ系を通します。

# (任意) RNAclust を利用する場合のみ環境をアクティブ化
# micromamba activate rnaclust-env

# MAFFT/ViennaRNA を PATH に追加
export PATH=$HOME/local/viennarna/bin:$HOME/local/mafft/bin:$PATH

# (任意) LocARNA/MLocARNA を併用する場合の追加設定
# export PATH=$HOME/local/locarna/bin:$PATH
# export LD_LIBRARY_PATH=$HOME/local/locarna/lib:${LD_LIBRARY_PATH}
# export PERL5LIB=$HOME/local/locarna/lib/perl:${PERL5LIB}
# export LOCARNA_DATA_PATH=$HOME/local/locarna/share/locarna

  以降のコマンドはこの環境を維持したまま実行してください。

  ———

  ### 1. クラスタリング用 FASTA の準備

  既に 200 本の代表シーケンスを抽出した FASTA が artifacts/rapt3_cluster_work/rapt3_top200.fasta にあります。別の集合で試したい場合は、同じディレクトリ配下に新しい FASTA を置いてください。

  cd /home/uno/Work/AIST-RNA-annealer/RaptQA-dev
  mkdir -p artifacts/rapt3_cluster_work
  # 例: 新しい FASTA を生成するなら、独自スクリプトやフィルタで作成してこのディレクトリに置く

  ———

### 2. manifest/クラスタ FASTA/メタデータの生成（MAFFT ベース）

  クラスタリング結果を RBM で利用するために、manifest JSON・クラスタ別 FASTA・クラスタメタデータ CSV を一括生成します。

  cd /home/uno/Work/AIST-RNA-annealer/RaptQA-dev

  python -m scripts.preprocess.build_msa_from_dataset \
      --data-dir data/RAPT3/processed/counts \
      --output-root artifacts/struct_cache/rapt3/mafft_ginsi_full \
      --clusters 200 --max-per-cluster 200 \
      --threads 32 \
      --mafft "$(command -v mafft)" \
      --mafft-mode=--globalpair

  python -m scripts.preprocess.generate_msa_manifest \
      artifacts/struct_cache/rapt3/mafft_ginsi_full \
      --output artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json \
      --dataset-dir data/RAPT3/processed/counts \
      --cluster-fasta-dir artifacts/struct_cache/rapt3/mafft_ginsi_full/cluster_fastas \
      --metadata-csv artifacts/struct_cache/rapt3/mafft_ginsi_full_metadata.csv

  主なオプション：

  - --output : manifest JSON の出力先
  - --sequence-length : RAPT3 の配列長（40）
  - --dataset-dir : データセットディレクトリ（配列 ID 解決に使用）
  - --cluster-fasta-dir : クラスタ別 FASTA の出力ディレクトリ
  - --metadata-csv : クラスタ概要 CSV の出力先

  成功すると以下のファイルが更新されます：

  - artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json（本体）
  - artifacts/struct_cache/rapt3/mafft_ginsi_full/cluster_fastas/cluster_XXXX.fasta
  - artifacts/struct_cache/rapt3/mafft_ginsi_full_metadata.csv

  200 クラスタ / 183 配列が manifest に紐付きます。

  ———

  ### 5. 動作確認

  簡単な整合性チェックには jq や torch.load を使うと便利です。

  # 1. manifest のクラスタ数
  jq '.clusters | length' artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json

  # 2. 代表的なクラスタ情報を閲覧
  jq '.clusters[0]' artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json

  # 3. 生成されたクラスタ FASTA の冒頭を確認
  head artifacts/struct_cache/rapt3/mafft_ginsi_full/cluster_fastas/cluster_0001.fasta

  学習・サンプリングで活用する場合は、冒頭でお渡しした config/tests/rapt3_struct_msa_smoke.toml（学習）や config/tests/rapt3_struct_msa_sampling.toml（サンプリング）を参考に、struct_features.enabled = ["sequence","msa"] と
  struct_features.msa_tools.manifest を上記 manifest に向けてください。

  ———

  ### 6. よくあるつまづきポイント

  | 症状 | 対処 |
  |------|------|
| mlocarna が Consistency transformation is supported only in probabilistic mode と落ちる *(任意機能)* | --probabilistic を付けて再実行 |
| Perl モジュールが見つからず RNAclust が失敗する *(任意機能)* | PERL5LIB に LocARNA の lib/perl と micromamba 環境の Perl パスを追加 |
| locarna がデータファイルを見つけられない *(任意機能)* | LOCARNA_DATA_PATH=$HOME/local/locarna/share/locarna を設定 |
  | manifest の seq_id がほとんど unknown になる | データセット側の上位配列を増やす（rapt3_top200.fasta のサイズを増やす）か、--sequence-length を適正値（40）にする |

  ———
