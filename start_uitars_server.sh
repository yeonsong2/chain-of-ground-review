#!/bin/bash
# UI-TARS-1.5-7B vLLM server (GPU 0, port 8001)
CUDA_VISIBLE_DEVICES=0 \
/nas/home/lys0426/.local/bin/vllm serve \
  /nas/home/lys0426/models/UI-TARS-1.5-7B \
  --port 8001 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --served-model-name ByteDance-Seed/UI-TARS-1.5-7B
