# v0.3.0 Stakeholder Sign-off Checklist

このドキュメントは v0.3.0 リリースに必要な承認プロセスを集約し、誰が・いつサインオフしたかを追跡するためのテンプレートです。リリース前にすべての承認を取得し、このファイルをタグと共にアーカイブしてください。

## 1. 署名表
| 項目 | 担当者 | 役割 | エビデンス (リンク/パス) | サインオフ日 | コメント |
|------|--------|------|---------------------------|---------------|----------|
| トレーニングワークフロー | TBD | Training Lead |  |  |  |
| 評価 / 解析ワークフロー | TBD | Evaluation Lead |  |  |  |
| QUBO / アニーラパイプライン | TBD | QUBO Lead |  |  |  |
| GPU メモリ / パフォーマンス | TBD | Performance WG |  |  |  |
| パッケージング & 配布 | TBD | Release Engineer |  |  |  |
| ドキュメント / Onboarding | TBD | Docs Owner |  |  |  |
| QA / 自動化 | TBD | QA Owner |  |  |  |

> **記入方法:** "エビデンス" 欄には `artifacts/` ディレクトリや外部ドライブ、ダッシュボードのリンクを記載してください。コメント欄には承認時に気づいた留意点やフォローアップを簡潔にメモします。

## 2. 承認手順
1. `docs/release_notes_draft.md` と `CHANGELOG.md` を確認し、対象範囲や既知の懸念事項が自分の領域に反映されているかをチェックする。
2. 所管の検証ログ（例: `artifacts/release/0.3.0/`, `docs/performance_notes.md`, GPU smoke artefacts 等）をレビューし、必要なら追加の検証を実施する。
3. 問題がなければ上表にサインする（Git で本ファイルを更新しコミット）。懸念があれば `docs/development_plan.md` の Phase 5 セクションに追記し、問題が解決するまでサインを保留する。
4. すべてのステークホルダーがサインし終えたら Release Lead が最終確認を行い、タグ付け (`git tag v0.3.0`) と artefact 公開の Go/No-Go 判定を出す。

## 3. リリース判定メモ
- **Go 条件:**
  - 全ステークホルダーがサイン済みで、エビデンスリンクが有効。
  - `.github/workflows/gpu-smoke.yml` の最新実行が成功し、`artifacts/gpu_smoke/` に 10% 以内の変動で収まっている。
  - `.venv_release` による配布スモークが直近 48 時間以内に通過している。
- **No-Go 条件 (例):**
  - 重要なワークフローで回帰が再現する。
  - GPU スモークが失敗、あるいは artefact が取得できない。
  - 署名表に空欄が残っている。

## 4. タグ確定後に行うこと
- `docs/release_notes_draft.md` の内容を `CHANGELOG.md` / GitHub Releases に反映し、ドラフトをクローズする。
- `dist/` の成果物を公式リリースストレージへアップロードし、`artifacts/release/0.3.0/sha256.txt` を公開する。
- v0.3.0 タグ時点の `docs/development_plan.md` とこのファイルをアーカイブディレクトリ (`docs/archive/v0.3.0/` など) にコピーする。
- 次フェーズ (ポストリリースバックログ) のオーナーに引き継ぎメモを共有する。

## 5. 変更履歴
| 日付 | 変更内容 | 編集者 |
|------|----------|--------|
| 2025-09-26 | テンプレート初版作成。 | Project Maintainer |
