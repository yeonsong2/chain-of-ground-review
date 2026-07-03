#!/bin/bash
# Qwen3-VL-32B vLLM server (GPU 1-2, port 8002)
CUDA_VISIBLE_DEVICES=1,2 \
/nas/home/lys0426/.local/bin/vllm serve \
  /nas/home/lys0426/models/Qwen3-VL-32B-Instruct \
  --port 8002 \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --served-model-name qwen/qwen3-vl-32b-instruct
