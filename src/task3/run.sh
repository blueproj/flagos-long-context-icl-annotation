#\!/usr/bin/env bash
# Run task inference. Passes all arguments to main.py.
# Usage: bash run.sh [--max_samples 20] [--quiet]
set -euo pipefail
python main.py "$@"
