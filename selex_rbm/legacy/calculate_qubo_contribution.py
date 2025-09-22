#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calculate_contribution.py ― 配列を入力として、各モチーフの貢献度を計算する
"""

from __future__ import annotations

from selex_rbm.legacy._compat import warn_legacy_module

import sys
import traceback
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from logomaker import Logo

# Emit import-time deprecation guidance for legacy usage.
warn_legacy_module(__name__)

# ──────────────────────────────────────────────────────────
# 設定
# ──────────────────────────────────────────────────────────

# INPUT_SEQUENCES: List[str] = [
#     "GCUGUGUCUACGUCCGGAUUGGGGACCUGCACGGCCCAUG",
# ]
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.01_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999

# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre10000_epE1000_epG_1000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.002_lrBeta0.0002_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.002_lrBeta0.0002_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.05_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 197000
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 199999
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor20.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.2_divFactor10.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.2_divFactor20.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.2_divFactor50.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
#
# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.01_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.01_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.005_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.1_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.05_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.02_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.01_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path( "Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path( "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0001_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0008_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0015_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################

# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.00075_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 75000
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0008_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 75000
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_1e-05_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 82000
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0001_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 80000
##############################


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain300000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 299999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain300000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 299999
##############################


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain300000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 299999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain300000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 299999
##############################


# # ./RAPT4
# INPUT_SEQUENCES: List[str] = [
#     "AATTGATGCAACTTATAGTTGGCACCGACCTGCAC",
#     "GAGGGCACCCAAGGCTGCCGGGTGCCATGCACACA",
#     "CACCAGCGCGAATTCGGATTGCCGACGCGCGACTC",
#     "GCCTACGAAGTCCAAGGCTGCCGGACTTGATTTCC",
#     "TAACTGGGGGCATCTCGGTTGCCGGGCCCTAACCA",
# ]

# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.1_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.2_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.002_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.005_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg1e-05_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.005_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT4")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE64_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
DATA_DIR = Path("./RAPT4")
CKPT_DIR = DATA_DIR / Path(
    "Result_lrMain0.0005_lrBeta0.0001_reg0.01_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
)
EPOCH: int = 99999
##############################


# # ./TBc10/
# INPUT_SEQUENCES: List[str] = [
#     "ACTCTCTCGGCGTACTGAACGTCGCAATCGGAACA",
#     "GTAACTCTCTCGCCGTACTCTAACGTCGGAATCAA",
#     "CAAAGTTGTATCTGGTGATCAGGCGCTCCCGAACA",
#     "GCTCTCGCCGACTTATGGGTTCCTGAGGCGAGTAT",
#     "TCTCGGCGTACTCAACGTCGCACGTCACAGCCACA",
# ]


# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0002_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0001_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.002_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.002_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.1_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.2_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.005_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.002_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./TBc10")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.01_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################


# # ./CDga7/
# INPUT_SEQUENCES: List[str] = [
#     "AAGGGCTGTAGGGCGGGCTGCCGGA",
#     "GATGAGCACACTGGGTGGAGCGGGC",
#     "GACAGATAACATTGGAACGCAACAC",
#     "GATGAGCTAAAGGGATGGTAGGGGC",
#     "TAGAAACAGATTACATTGGAACATG",
# ]
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.1_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.2_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg5e-05_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg5e-05_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg5e-05_betaReg1e-06_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.1_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.01_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0001_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg1e-05_betaReg1e-06_epMain100000_usePCDTrue_hE32_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg1e-05_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################


# # ./RAPT20
# INPUT_SEQUENCES: List[str] = [
#     "TTGTAATATGTAGACTAAGACATAAAGCGGTTGTCTTAAC",
#     "AATGACAAGAGTTGCAAAGGGAGAAGGGAGACCATGTCCT",
#     "TTGTAATATGTAGACTAAGACATAAAGCGGTTGTCTGAAC",
#     "AATGACAAGAGTTGCAAAGGGAGAAGGGAGACCATGTCCA",
#     "CCAAACTGAAGAGGAAGCGGAACGAGGAGGGGTTTGGACA",
# ]


# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0002_betaReg1e-06_epMain100000_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE2_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path( "Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.0005_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.002_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.1_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.2_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.5_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.05_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.02_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.005_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.001_betaReg1e-06_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.02_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT20")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.0005_lrBeta0.0001_reg0.01_betaReg1e-06_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999
##############################


CKPT_PATH = CKPT_DIR / f"checkpoint_epoch_{EPOCH}.pth"
CSV_ENCODING = "utf-8-sig"
PLOT_DPI = 300  # プロット画像の解像度


# ───────────────────────── 出力ディレクトリ ─────────────────────────
def build_out_dir(base: Path, *, epoch: int) -> Path:
    """出力ディレクトリ 'epoch_XXXXX' を生成する。"""
    tag = f"epoch_{epoch}"
    out_dir = base / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


OUT_DIR = build_out_dir(CKPT_DIR, epoch=EPOCH)


# ─────────────────────── checkpoint → numpy ───────────────────────
def load_rbm_params(
    ckpt: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Checkpoint から RBMパラメータ (W, b_v, b_h) を読み込む。"""
    st_raw = torch.load(ckpt, map_location="cpu")
    st = st_raw["model_state_dict"] if "model_state_dict" in st_raw else st_raw

    W_E = next(v for k, v in st.items() if k.endswith("W")).cpu()
    b_vE = next(v for k, v in st.items() if k.endswith("b_v")).cpu()
    b_hE = next(v for k, v in st.items() if k.endswith("b_h")).cpu()

    return W_E.numpy(), b_vE.numpy(), b_hE.numpy()


# ───────────────────────── 貢献度計算 ─────────────────────────
def calculate_contributions(sequences: List[str], W: np.ndarray, b_h: np.ndarray) -> List[dict]:
    """与えられた配列リストに対して、各隠れ層ユニットの貢献度を計算する。"""
    D, Q, H = W.shape
    base_map = {"A": 0, "C": 1, "G": 2, "U": 3}
    W_flat = W.reshape(D * Q, H)

    results = []
    print(f"[INFO] Analyzing {len(sequences)} sequences...")

    for i, seq in enumerate(sequences):
        print(f"[INFO] Processing sequence {i+1}/{len(sequences)}: '{seq}'")
        if len(seq) != D:
            print(
                f"[WARN] Skipping sequence '{seq}' (length {len(seq)}) because it does not match model dimension D={D}."
            )
            continue

        v_mat = np.zeros((D, Q), dtype=np.int8)
        try:
            for pos, char in enumerate(seq.upper().replace("T", "U")):
                v_mat[pos, base_map[char]] = 1
        except KeyError as e:
            print(f"[WARN] Skipping sequence '{seq}' due to invalid character: {e}")
            continue

        v_flat = v_mat.flatten()
        motif_scores = v_flat @ W_flat
        potential_contrib = motif_scores + b_h

        h_vec = (potential_contrib > 0).astype(int)
        actual_contrib = potential_contrib

        results.append(
            {
                "sequence": seq,
                "motif_scores": motif_scores.tolist(),
                "contributions": actual_contrib.tolist(),
                "h_bits": h_vec.tolist(),
                "h_on": int(h_vec.sum()),
            }
        )
    return results


# ───────────────────────── ロゴプロット機能 ─────────────────────────
def plot_logo_for_unit(
    w_unit: np.ndarray,
    sequence: str,
    unit_index: int,
    contribution: float,
    score: float,
    output_path: Path,
) -> None:
    """
    単一隠れユニットの重みをロゴで描画する。
    まず全体をグレーで描き、その後入力配列の各位置の文字をハイライトする。
    """
    logo_df = pd.DataFrame(w_unit, columns=list("ACGU"))

    # 【修正】グラフの高さを変更
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # 1. ロゴ全体を薄いグレーで初期化
    logo = Logo(
        logo_df,
        ax=ax,
        color_scheme="#E0E0E0",
        shade_below=0.0,
        vpad=0.05,
    )

    # 2. 入力配列の各位置の文字を、ループで個別に色付け
    color_map = {"A": "#1f77b4", "C": "#ff7f0e", "G": "#2ca02c", "U": "#d62728"}
    for pos, base in enumerate(sequence.upper().replace("T", "U")):
        if base in color_map:
            logo.style_single_glyph(p=pos, c=base, color=color_map[base])

    # 3. 外観の調整
    ax.set_ylabel("Weights")
    ax.set_xlabel("Position")
    title = f"Sequence: {sequence}\nUnit: {unit_index} (Contrib: {contribution:.3f}, Score: {score:.3f})"

    ax.set_title(title, fontsize=12)

    # 4. 5bpごとの区切り線と目盛り
    seq_len = w_unit.shape[0]

    # 区切り線は4.5, 9.5...の位置に描画
    tick_positions = [i - 0.5 for i in range(5, seq_len + 1, 5)]
    for pos in tick_positions:
        ax.axvline(x=pos, color="gray", linestyle="--", linewidth=0.7, alpha=0.8)

    # 【修正】X軸の目盛りラベル(5, 10...)を、区切り線と同じ位置(4.5, 9.5...)に設定
    tick_labels = [str(i) for i in range(5, seq_len + 1, 5)]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)

    # 5. 保存
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(output_path, dpi=PLOT_DPI)
    plt.close(fig)


# ───────────────────────── CSV 保存 ─────────────────────────
def save_results_csv(results: List[dict], out_dir: Path) -> None:
    """計算結果を転置した形式でCSVファイルに保存する。"""
    if not results:
        print("[WARN] No valid results to save.")
        return

    all_unit_data = []
    for seq_idx, res in enumerate(results):
        sequence = res["sequence"]
        h_on = res["h_on"]
        num_units = len(res["h_bits"])

        for unit_idx in range(num_units):
            all_unit_data.append(
                {
                    "seq_idx": seq_idx + 1,
                    "sequence": sequence,
                    "unit_idx": unit_idx,
                    "h_on_total": h_on,
                    "h_bit": res["h_bits"][unit_idx],
                    "motif_score": res["motif_scores"][unit_idx],
                    "contribution": res["contributions"][unit_idx],
                }
            )

    df = pd.DataFrame(all_unit_data)
    # 貢献度が0でない（活性化した）ユニットのみをフィルタリングする場合は以下の行を有効化
    # df = df[df["contribution"] != 0].copy()

    out_path = out_dir / "contribution_analysis_results_long.csv"
    df.to_csv(out_path, index=False, encoding=CSV_ENCODING)
    print(f"\n[INFO] Long-format results saved to -> {out_path.resolve()}")

    # H = len(results[0]["h_bits"])
    # cols = (
    #     ["rank", "sequence", "h_on"]
    #     + [f"h{i}" for i in range(H)]
    #     + [f"s{i}" for i in range(H)]
    #     + [f"c{i}" for i in range(H)]
    # )
    # rows = []
    # for i, res in enumerate(results, start=1):
    #     row = {"rank": i, "sequence": res["sequence"], "h_on": res["h_on"]}
    #     row.update({f"h{i}": res["h_bits"][i] for i in range(H)})
    #     row.update({f"s{i}": res["motif_scores"][i] for i in range(H)})
    #     row.update({f"c{i}": res["contributions"][i] for i in range(H)})
    #     rows.append(row)
    #
    # df = pd.DataFrame(rows, columns=cols)
    # df_transposed = df.set_index("rank").T
    # out_path = out_dir / "contribution_analysis_results.csv"
    # df_transposed.to_csv(out_path, encoding=CSV_ENCODING)
    # print(f"\n[INFO] Transposed results saved to -> {out_path.resolve()}")


# ───────────────────────── main ─────────────────────────
def main() -> None:
    try:
        # 1. RBMパラメータの読み込み
        print(f"[INFO] Loading RBM parameters from: {CKPT_PATH}")
        if not CKPT_PATH.exists():
            print(f"[ERROR] Checkpoint file not found: {CKPT_PATH}", file=sys.stderr)
            sys.exit(1)
        W, b_v, b_h = load_rbm_params(CKPT_PATH)
        D, Q, H = W.shape
        print(f"[INFO] Parameters loaded. Model dimensions: D={D}, Q={Q}, H={H}")

        # 2. 指定された配列の貢献度を計算
        if not INPUT_SEQUENCES:
            print("[ERROR] `INPUT_SEQUENCES` list is empty.", file=sys.stderr)
            sys.exit(1)
        results = calculate_contributions(INPUT_SEQUENCES, W, b_h)

        if not results:
            print(
                "[ERROR] No results were generated. Check input sequences.",
                file=sys.stderr,
            )
            sys.exit(1)

        # 3. ロゴグラフのプロット
        plot_dir = OUT_DIR / "logo_plots"
        plot_dir.mkdir(exist_ok=True)
        print("[INFO] Plotting logo graphs for contributing units...")

        for seq_idx, res in enumerate(results):
            sequence = res["sequence"]
            scores = res["motif_scores"]
            contributions = res["contributions"]

            plot_count = 0
            for unit_idx, contrib_val in enumerate(contributions):
                print(f"  - Processing sequence {seq_idx+1}, unit {unit_idx:03d}...")
                if contrib_val > 0:
                    w_unit = W[:, :, unit_idx]
                    score_val = scores[unit_idx]
                    output_path = plot_dir / f"seq{seq_idx+1}_unit{unit_idx:03d}.png"
                    plot_logo_for_unit(
                        w_unit, sequence, unit_idx, contrib_val, score_val, output_path
                    )
                    plot_count += 1

            print(f"  - Sequence {seq_idx+1} ('{sequence[:10]}...'): Plotted {plot_count} units.")
        print(f"[INFO] Logo plots saved in -> {plot_dir.resolve()}")

        # 4. 結果をCSVに保存
        save_results_csv(results, OUT_DIR)

        # 5. 結果のプレビューをコンソールに表示
        print("\n--- Contribution Analysis Preview ---")
        for i, res in enumerate(results[:5]):
            print(f"Seq {i+1}: {res['sequence']:<{D}} | " f"h_on: {res['h_on']}/{H}")
        print("\nDone.")

    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
