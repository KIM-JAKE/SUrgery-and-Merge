#!/usr/bin/env bash
set -euo pipefail

MODEL=sum_lora exec "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_sum.sh" "$@"
