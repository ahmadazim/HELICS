#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-$(dirname "$0")/example.config.yaml}"
python "$(dirname "$0")/benchmark.py" all --config "${CONFIG}"
