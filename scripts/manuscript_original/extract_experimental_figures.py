#!/usr/bin/env python3
"""Extract and convert selected sensorgrams from a pinned measurement deck.

The PPTX contains vector sensorgrams in EMF format. The script extracts the
selected graphics, normalizes their legend identifiers, and verifies hashes of
the source deck and embedded files before conversion.

Dependencies (system):
- emf2svg-conv (from `emf2svg`)
- rsvg-convert (from `librsvg2-bin`)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

ROOT_DIR = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
FIG_DIR = ROOT_DIR / "reproduced_figures" / "manuscript_original"

PPTX_PATH = Path(
    os.environ.get(
        "RAPTQA_SPR_PPTX",
        ROOT_DIR / "external_artifacts" / "260227 解析結果.pptx",
    )
).resolve()
PPTX_SHA256 = "3830de15fe96e8c9d46de0da8ee33bbd6fe033894c445148a261362aabf16f9b"
PPTX_EXTRACT_DIR = ROOT_DIR / ".cache" / "experimental_figure_sources" / PPTX_SHA256[:12]
FIXED_SOURCE_DATE_EPOCH = "1772150400"  # 2026-02-27 00:00:00 UTC


@dataclass(frozen=True)
class _Cmd:
    name: str
    hint: str


@dataclass(frozen=True)
class _SensorgramSource:
    member: str
    sha256: str
    label_replacements: tuple[tuple[str, str], ...]


SENSORGRAM_SOURCES = {
    "fig_spr_rapt1_sensorgram_a": _SensorgramSource(
        member="ppt/media/image4.emf",
        sha256=("ee9e9de5d4027ab4ed2ac85f2c81468abebcc291aac382a6547656a86e90f8d7"),
        label_replacements=(
            ("R1_260202_s1", "#1"),
            ("R1_260202_s2", "#2"),
            ("R1_260202_s4", "#3"),
            ("R1_260202_s5", "#4"),
            ("R1_260202_s6", "#5"),
            ("R1_RaptGen(A-PC)", "pos (A-PC)"),
        ),
    ),
    "fig_spr_rapt1_sensorgram_b": _SensorgramSource(
        member="ppt/media/image5.emf",
        sha256=("2c27c22063a4c117e4e574f05d3447db8b9554e59968371a3a466f18d93cdb4a"),
        label_replacements=(
            ("R1_260202_s10", "#9"),
            ("R1_260202_s11", "#10"),
            ("R1_260202_s7", "#6"),
            ("R1_260202_s8", "#7"),
            ("R1_260202_s9", "#8"),
            ("R1_RaptGen(A-PC)", "pos (A-PC)"),
        ),
    ),
    "fig_spr_rapt3_sensorgram": _SensorgramSource(
        member="ppt/media/image6.emf",
        sha256=("18c0c9303bdb4b5ea6f1dccca28b8061162429126aa64006b6d2ecf8b3fbf768"),
        label_replacements=(
            ("n_r3_251124_P-B-PC", "pos (B-PC)"),
            ("n_r3_251124_pool", "neg (pool)"),
            ("R3_260202_s1", "#1"),
            ("R3_260202_s445", "#2"),
            ("R3_260202_s663", "#3"),
            ("R3_260202_s1263", "#4"),
            ("R3_260202_s1598", "#5"),
            ("R3_260202_s1681", "#6"),
            ("R3_260202_s1691", "#7"),
            ("R3_260202_s1946", "#8"),
            ("R3_260202_s2274", "#9"),
            ("R3_260202_s2483", "#10"),
        ),
    ),
    "fig_spr_rapt4_sensorgram": _SensorgramSource(
        # image8 contains the same hFGF9 traces in a narrower placement.  The
        # existing published full-width panel was made from image7.
        member="ppt/media/image7.emf",
        sha256=("2879f03a90239526078d499400f135be8efa44d6921426c253e4ee45869f9ecb"),
        label_replacements=(
            ("n_r4_251124_pool", "neg (pool)"),
            ("n_r4_251124_posi", "pos (6R-006)"),
            ("R4_260115_s1", "#1"),
            ("R4_260115_s199", "#2"),
            ("R4_260115_s423", "#3"),
            ("R4_260202_s449", "#4"),
            ("R4_260202_s605", "#5"),
            ("R4_260202_s688", "#6"),
            ("R4_260115_s691", "#7"),
            ("R4_260202_s757", "#8"),
            ("R4_260202_s758", "#9"),
            ("R4_260202_s769", "#10"),
        ),
    ),
}


_REQUIRED_CMDS = [
    _Cmd("emf2svg-conv", "sudo apt-get install -y emf2svg"),
    _Cmd("rsvg-convert", "sudo apt-get install -y librsvg2-bin"),
]


def _run(cmd: list[str], *, cwd: Optional[Path] = None) -> None:
    environment = os.environ.copy()
    environment["SOURCE_DATE_EPOCH"] = FIXED_SOURCE_DATE_EPOCH
    subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        env=environment,
    )


def _require_cmds() -> None:
    missing: list[str] = []
    for c in _REQUIRED_CMDS:
        if shutil.which(c.name) is None:
            missing.append(f"- {c.name} (install: {c.hint})")
    if missing:
        raise RuntimeError("Missing required commands:\n" + "\n".join(missing))


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_pptx_extracted() -> Path:
    """Return the extracted `ppt/media` directory for the measurement PPTX."""

    if not PPTX_PATH.exists():
        raise FileNotFoundError(f"Missing PPTX: {PPTX_PATH}")
    actual_pptx_sha256 = _sha256_file(PPTX_PATH)
    if actual_pptx_sha256 != PPTX_SHA256:
        raise RuntimeError(
            "Measurement deck SHA-256 mismatch: "
            f"expected {PPTX_SHA256}, got {actual_pptx_sha256}"
        )

    with zipfile.ZipFile(PPTX_PATH) as archive:
        for source in SENSORGRAM_SOURCES.values():
            try:
                payload = archive.read(source.member)
            except KeyError as error:
                raise RuntimeError(
                    f"Pinned sensorgram is missing from PPTX: {source.member}"
                ) from error
            actual_emf_sha256 = _sha256_bytes(payload)
            if actual_emf_sha256 != source.sha256:
                raise RuntimeError(
                    f"Sensorgram SHA-256 mismatch for {source.member}: "
                    f"expected {source.sha256}, got {actual_emf_sha256}"
                )
            output = PPTX_EXTRACT_DIR / source.member
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.is_file() or _sha256_file(output) != source.sha256:
                output.write_bytes(payload)

    media_dir = PPTX_EXTRACT_DIR / "ppt" / "media"
    if not media_dir.exists():
        raise RuntimeError(f"Extraction failed; missing {media_dir}")
    return media_dir


def _inject_viewbox(svg_text: str) -> str:
    """Add a viewBox to EMF-derived SVGs so renderers don't output blank pages."""

    if "viewBox=" in svg_text:
        return svg_text

    # emf2svg-conv produces negative-Y coordinates and a clipping rectangle like:
    #   d="M 0.0000,-470.8000 L 720.0000,-470.8000 L 720.0000,0.0000 ..."
    m = re.search(
        r'd="M\s+([-\d.]+),([-\d.]+)\s+L\s+([-\d.]+),([-\d.]+)\s+L\s+([-\d.]+),([-\d.]+)',
        svg_text,
    )
    if not m:
        # Keep the file as-is; rsvg-convert may still succeed for some SVGs.
        return svg_text

    x0 = float(m.group(1))
    y0 = float(m.group(2))
    x1 = float(m.group(3))
    y2 = float(m.group(6))

    # We expect the first point at lower-left, the second at lower-right, and
    # the third at upper-right; only the outer coordinates are needed here.
    width = x1 - x0
    height = y2 - y0
    if width <= 0 or height <= 0:
        return svg_text

    viewbox = f"{x0:g} {y0:g} {width:g} {height:g}"
    return re.sub(r"<svg\b", f'<svg viewBox="{viewbox}"', svg_text, count=1)


def _strip_svg_titles(svg_text: str) -> str:
    # Remove slide-style titles; captions live in LaTeX.
    out_lines: list[str] = []
    for line in svg_text.splitlines():
        if "Adjusted sensorgram" in line:
            continue
        out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if svg_text.endswith("\n") else "")


def _normalize_sensorgram_labels(
    svg_text: str,
    replacements: Mapping[str, str] | tuple[tuple[str, str], ...],
) -> str:
    """Replace exact legend labels without modifying paths or coordinates."""

    items = replacements.items() if isinstance(replacements, Mapping) else replacements
    for raw_label, published_label in items:
        source = f"<![CDATA[{raw_label}]]>"
        target = f"<![CDATA[{published_label}]]>"
        occurrences = svg_text.count(source)
        if occurrences != 1:
            raise RuntimeError(f"Expected one SVG legend label {raw_label!r}, found {occurrences}")
        svg_text = svg_text.replace(source, target, 1)
    return svg_text


def _convert_sensorgram_emf(
    emf_path: Path,
    *,
    out_stem: str,
    label_replacements: Mapping[str, str] | tuple[tuple[str, str], ...] = (),
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_svg = FIG_DIR / f"{out_stem}.svg"
    out_pdf = FIG_DIR / f"{out_stem}.pdf"

    _run(["emf2svg-conv", "-p", "-i", str(emf_path), "-o", str(out_svg)])

    svg_text = out_svg.read_text(encoding="utf-8", errors="replace")
    svg_text = _inject_viewbox(svg_text)
    svg_text = _strip_svg_titles(svg_text)
    svg_text = _normalize_sensorgram_labels(svg_text, label_replacements)
    out_svg.write_text(svg_text, encoding="utf-8")

    _run(["rsvg-convert", "-f", "pdf", "-o", str(out_pdf), str(out_svg)])


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pptx",
        type=Path,
        default=PPTX_PATH,
        help="measurement PPTX (validated against its pinned SHA-256)",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=FIG_DIR,
        help="directory for extracted SVG/PDF assets",
    )
    parser.add_argument(
        "--extract-dir",
        type=Path,
        default=PPTX_EXTRACT_DIR,
        help="temporary directory for validated PPTX media",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    global PPTX_PATH, FIG_DIR, PPTX_EXTRACT_DIR

    args = _parse_args(argv)
    PPTX_PATH = args.pptx.resolve()
    FIG_DIR = args.figure_dir.resolve()
    PPTX_EXTRACT_DIR = args.extract_dir.resolve()
    _require_cmds()
    media_dir = _ensure_pptx_extracted()

    for out_stem, source in SENSORGRAM_SOURCES.items():
        _convert_sensorgram_emf(
            media_dir / Path(source.member).name,
            out_stem=out_stem,
            label_replacements=source.label_replacements,
        )


if __name__ == "__main__":
    main()
