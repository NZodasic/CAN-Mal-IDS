#!/bin/bash
# project/experiment.sh
# Part of: new_architecture_two_distillation_methods_lcsmc_fl

# Exit on first error
set -e

# Add project root to PYTHONPATH to ensure package imports work perfectly
export PYTHONPATH="$(pwd):$PYTHONPATH"

# Locate python from virtual environment if present
if [ -d "../.venv" ]; then
    PYTHON_EXEC="../.venv/bin/python3"
elif [ -d ".venv" ]; then
    PYTHON_EXEC=".venv/bin/python3"
else
    PYTHON_EXEC="python3"
fi

echo "========================================================================="
echo "Starting FL Experiment Runner (using $PYTHON_EXEC)"
echo "========================================================================="

echo "Step 1: Running Dry-Run Verification..."
"$PYTHON_EXEC" main.py --dry-run

echo "Step 2: Running 10-Client Single Scenario FL (small/fast verification baseline)..."
"$PYTHON_EXEC" main.py --single-scenario 10 --custom-alpha 0.5 --num-rounds 2
