#!/bin/bash
# One-click resumption: keeps every argument, appends --resume ckpt_long
exec "$(dirname "${BASH_SOURCE[0]}")/run_cuda_linux.sh" --resume ckpt_long "$@"