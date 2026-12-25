#!/usr/bin/env bash
# Install the dependencies, run the tests and reproduce every experiment.
set -euo pipefail
cd "$(dirname "$0")"

python -m pip install -r requirements.txt
python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6
python -m exp.exp7
python -m exp.reference_check
