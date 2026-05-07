#!/bin/bash
set -e

echo "=== 开始运行 ridge_forecast ==="

/home/sente/anaconda3/envs/pytorch_env/bin/python /home/sente/causal_inference/ridge_forcast.py \
  --ticker SPY \
  --start-date 2025-12-01 \
  --end-date 2026-01-01 \
  --fred-series FEDFUNDS CPIAUCSL GS10 \
  --train-size 500 \
  --output-dir outputs

echo "=== 运行完成 ==="