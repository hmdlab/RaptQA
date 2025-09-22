# SELEX RBM プロジェクト

このリポジトリは HT-SELEX データを対象とした multi-β RBM 学習および QUBO 最適化パイプラインの再実装です。詳細な使い方や開発ルールは以下を参照してください。

- [docs/README.md](docs/README.md) — ソフトウェア全体の概要と利用手順
- [docs/developer_guide.md](docs/developer_guide.md) — 開発者向けガイドライン
- [docs/refactoring_plan.md](docs/refactoring_plan.md) — リファクタリングの進捗・計画 (英語)

## クイックスタート

```bash
# 学習 (toy データ)
python -m selex_rbm.cli.train --config config/toy_smoke.toml --no-config-copy

# ユニットテスト
python -m unittest discover tests

# スモークテスト
python tests/run_smoke_suite.py
```

コミット前にはユニットテストとスモークテストを両方実行し、成功後すぐに `git commit`・`git push` を行ってください。
