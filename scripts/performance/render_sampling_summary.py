"""Render sampling comparison summaries to Markdown."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, List


def _markdown_table(rows: Iterable[List[str]]) -> str:
    rows = list(rows)
    if not rows:
        return ""
    header, *data = rows
    separator = ["---" for _ in header]
    table_rows = ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
    for row in data:
        table_rows.append("| " + " | ".join(row) + " |")
    return "\n".join(table_rows)


def render_summary(csv_path: Path) -> str:
    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        header = [
            "schedule",
            "top_x",
            "overlap_ratio",
            "gibbs_cov",
            "anneal_cov",
            "kl_divergence",
        ]
        rows = [header]
        for row in reader:
            rows.append(
                [
                    row["schedule"],
                    row["top_x"],
                    f"{float(row['overlap_ratio']):.3f}",
                    f"{float(row['gibbs_reference_coverage'] or 0):.3f}",
                    f"{float(row['annealing_reference_coverage'] or 0):.3f}",
                    f"{float(row['kl_divergence'] or 0):.3f}",
                ]
            )
    return _markdown_table(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render sampling comparison CSV to Markdown table."
    )
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("--output", type=Path, help="Optional path to write Markdown output")
    args = parser.parse_args()

    markdown = render_summary(args.summary_csv)
    if args.output:
        args.output.write_text(markdown + "\n", encoding="utf-8")
    else:
        print(markdown)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
