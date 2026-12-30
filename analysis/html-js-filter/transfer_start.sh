#!/bin/bash
set -eu
cd /root/scan
export PYTHONPATH="/root/scan:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
exec python -m sglang.launch_server \
  --model-path /root/model --served-model-name scan --host 127.0.0.1 --port 18243 \
  --trust-remote-code --ple-offload-embedding --ple-offload-backend pinned \
  --mem-fraction-static 0.80 --disable-prefill-cuda-graph --disable-flashinfer-autotune \
  --context-length 196608 --max-running-requests 1 --chunked-prefill-size 8192 \
  --mamba-full-memory-ratio 0.5 --disable-decode-cuda-graph --disable-overlap-schedule \
  --disable-radix-cache --skip-tokenizer-init --log-level warning

