#!/bin/sh
# Full grid on a machine with >= 16 cores: tests, study (resumable), analysis. CPU only.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
"$PY" test_rules.py
"$PY" study.py --workers "${WORKERS:-16}" --reps "${REPS:-1000}"
"$PY" analyze.py
