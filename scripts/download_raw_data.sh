#!/usr/bin/env bash
# =============================================================================
# download_raw_data.sh — Download raw HT-SELEX FASTQ from DDBJ/SRA
# =============================================================================
#
# This script downloads raw FASTQ files for the three HT-SELEX datasets used
# in the RaptQA paper, then runs the preprocessing pipeline to produce replay
# count CSVs for comparison with the released training inputs.
#
# Prerequisites:
#   - SRA Toolkit (fasterq-dump): https://github.com/ncbi/sra-tools
#   - Python environment with selex_rbm installed (pip install -e .)
#
# Note: Pre-processed count CSVs are already included in
#       selex_data/*/processed/counts/. This script is only needed if you
#       want to re-run raw-read extraction from public FASTQ.
#
# Usage:
#   bash scripts/download_raw_data.sh [RAPT1|RAPT3|RAPT4|all]
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---------------------------------------------------------------------------
# Dataset definitions
# ---------------------------------------------------------------------------

# Transglutaminase 2 (TG2; repository identifier RAPT1) — DRA009383
# (Ishida et al., 2020; Iwano et al., 2022)
# Sequencer: Ion Torrent PGM, Rounds 0–8
RAPT1_RUNS=("DRR201861" "DRR201862" "DRR201863" "DRR201864" "DRR201865" "DRR201866" "DRR201867" "DRR201868" "DRR201869")
RAPT1_ROUND_NAMES=("RAPT1-0R" "RAPT1-1R" "RAPT1-2R" "RAPT1-3R" "RAPT1-4R" "RAPT1-5R" "RAPT1-6R" "RAPT1-7R" "RAPT1-8R")
RAPT1_FWD_PRIMER="GGGAGCAGGAGAGAGGTCAGATG"
RAPT1_REV_PRIMER="CCTATGCGTGCTAGTGTGA"
RAPT1_MIN_LEN=28
RAPT1_MAX_LEN=32

# Integrin αVβ3 (RAPT3) — DRA009384 (Ishida et al., 2020)
# Sequencer: Ion Torrent PGM, Rounds 3–6
RAPT3_RUNS=("DRR201870" "DRR201871" "DRR201872" "DRR201873")
RAPT3_ROUND_NAMES=("RAPT3-3R" "RAPT3-4R" "RAPT3-5R" "RAPT3-6R")
# Operational 36-nt extraction anchor used to generate the released model
# inputs.  The preprocessing search is an exact substring match and therefore
# does not constrain bases upstream of this anchor.
RAPT3_FWD_PRIMER="AATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
RAPT3_REV_PRIMER="TATGTGCGCATACATGGATCCTC"
RAPT3_RANDOM_LEN=40  # nt

# hFGF9 (RAPT4) — DRA019577 (Kimura et al., 2026)
# Sequencer: Illumina iSeq 100, Rounds 1–6
RAPT4_RUNS=("DRR615208" "DRR615209" "DRR615210" "DRR615211" "DRR615212" "DRR615213")
RAPT4_ROUND_NAMES=("RAPT4-1R" "RAPT4-2R" "RAPT4-3R" "RAPT4-4R" "RAPT4-5R" "RAPT4-6R")
RAPT4_FWD_PRIMER="GGGAAGCTCCGTCGAGCT"
RAPT4_REV_PRIMER="TACGCCTGCGTAGCTCCT"
RAPT4_RANDOM_LEN=35  # nt

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

check_sra_tools() {
    if ! command -v fasterq-dump &>/dev/null; then
        echo "ERROR: fasterq-dump not found. Install SRA Toolkit first:"
        echo "  https://github.com/ncbi/sra-tools/wiki/01.-Downloading-SRA-Toolkit"
        exit 1
    fi
}

download_dataset() {
    local dataset_name="$1"
    shift
    local -n runs_ref="$1"
    shift
    local -n names_ref="$1"
    shift
    local fwd_primer="$1"
    local rev_primer="$2"
    local min_length="$3"
    local max_length="$4"

    local fastq_dir="$ROOT_DIR/selex_data/$dataset_name/raw/fastq"
    local csv_dir="$ROOT_DIR/selex_data/$dataset_name/raw/csv"
    mkdir -p "$fastq_dir" "$csv_dir"

    echo "============================================"
    echo " Downloading $dataset_name from DDBJ/SRA"
    echo "============================================"

    for i in "${!runs_ref[@]}"; do
        local run="${runs_ref[$i]}"
        local name="${names_ref[$i]}"
        local target="$fastq_dir/${name}.fastq"

        if [[ -f "$target" ]]; then
            echo "  [skip] $target already exists"
            continue
        fi

        echo "  Downloading $run → $name.fastq ..."
        fasterq-dump "$run" --outdir "$fastq_dir" --progress
        # fasterq-dump outputs <accession>.fastq; rename to our convention
        if [[ -f "$fastq_dir/${run}.fastq" ]]; then
            mv "$fastq_dir/${run}.fastq" "$target"
        elif [[ -f "$fastq_dir/${run}_1.fastq" ]]; then
            # Paired-end: use only forward read
            mv "$fastq_dir/${run}_1.fastq" "$target"
            rm -f "$fastq_dir/${run}_2.fastq"
        fi
        echo "  Done: $target"
    done

    echo ""
    echo "  Running preprocessing: fastq-to-csv ..."
    python -m selex_rbm.cli.preprocess fastq-to-csv \
        "$fastq_dir" "$fwd_primer" "$rev_primer" \
        --output-dir "$csv_dir" \
        --min-length "$min_length" \
        --max-length "$max_length"

    echo "  Preprocessing complete. CSV files in: $csv_dir"
    echo ""
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DATASET="${1:-all}"
check_sra_tools

case "$DATASET" in
    RAPT1|rapt1|TG2|tg2)
        download_dataset "RAPT1" RAPT1_RUNS RAPT1_ROUND_NAMES \
            "$RAPT1_FWD_PRIMER" "$RAPT1_REV_PRIMER" \
            "$RAPT1_MIN_LEN" "$RAPT1_MAX_LEN"
        ;;
    RAPT3|rapt3)
        download_dataset "RAPT3" RAPT3_RUNS RAPT3_ROUND_NAMES \
            "$RAPT3_FWD_PRIMER" "$RAPT3_REV_PRIMER" \
            "$RAPT3_RANDOM_LEN" "$RAPT3_RANDOM_LEN"
        ;;
    RAPT4|rapt4)
        download_dataset "RAPT4" RAPT4_RUNS RAPT4_ROUND_NAMES \
            "$RAPT4_FWD_PRIMER" "$RAPT4_REV_PRIMER" \
            "$RAPT4_RANDOM_LEN" "$RAPT4_RANDOM_LEN"
        ;;
    all|ALL)
        download_dataset "RAPT1" RAPT1_RUNS RAPT1_ROUND_NAMES \
            "$RAPT1_FWD_PRIMER" "$RAPT1_REV_PRIMER" \
            "$RAPT1_MIN_LEN" "$RAPT1_MAX_LEN"
        download_dataset "RAPT3" RAPT3_RUNS RAPT3_ROUND_NAMES \
            "$RAPT3_FWD_PRIMER" "$RAPT3_REV_PRIMER" \
            "$RAPT3_RANDOM_LEN" "$RAPT3_RANDOM_LEN"
        download_dataset "RAPT4" RAPT4_RUNS RAPT4_ROUND_NAMES \
            "$RAPT4_FWD_PRIMER" "$RAPT4_REV_PRIMER" \
            "$RAPT4_RANDOM_LEN" "$RAPT4_RANDOM_LEN"
        ;;
    *)
        echo "Usage: $0 [RAPT1|RAPT3|RAPT4|all]"
        echo ""
        echo "Datasets:"
        echo "  RAPT1  TG2           (DRA009383, rounds 0-8)"
        echo "  RAPT3  Integrin αVβ3 (DRA009384, rounds 3-6)"
        echo "  RAPT4  hFGF9         (DRA019577, rounds 1-6)"
        echo "  all    All three datasets"
        exit 1
        ;;
esac

echo "============================================"
echo " Download and preprocessing complete."
echo ""
echo " Extracted raw-count CSVs are in:"
echo "   selex_data/<DATASET>/raw/csv/"
echo ""
echo " The versioned canonical training tables remain in:"
echo "   selex_data/<DATASET>/processed/counts/"
echo "============================================"
