#!/usr/bin/env sh
cd "$(dirname "$0")" || exit 1
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
