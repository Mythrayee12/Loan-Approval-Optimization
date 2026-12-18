#!/usr/bin/env bash
# Runner script for Loan Approval Optimization Streamlit App
set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

if [ -d "venv" ]; then
    PYTHON_EXEC="venv/bin/python"
    STREAMLIT_EXEC="venv/bin/streamlit"
else
    PYTHON_EXEC="python3"
    STREAMLIT_EXEC="streamlit"
fi

echo "=========================================================="
echo " Starting Loan Approval Optimization Streamlit Dashboard..."
echo " Using: $STREAMLIT_EXEC"
echo "=========================================================="

"$STREAMLIT_EXEC" run app.py --server.headless true --server.port 8502
