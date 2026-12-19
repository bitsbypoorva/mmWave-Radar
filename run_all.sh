#!/usr/bin/env bash
# Reproduce everything from scratch (about 5 minutes on a laptop, ~1 GB download).
set -e
pip install -r requirements.txt
[ -d RadHAR ] || git clone --depth 1 https://github.com/nesl/RadHAR RadHAR
python src/parse_radhar.py RadHAR/Data data_cache
python src/train_eval.py
python src/ablation.py
python src/visualize.py
