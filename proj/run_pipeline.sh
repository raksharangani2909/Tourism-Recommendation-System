#!/usr/bin/env bash
# Re-runs the whole pipeline end to end (about 5 minutes on 2 CPU cores).
set -e
cd "$(dirname "$0")/src"
python3 01_data_cleaning.py
python3 02_eda.py
python3 03_models.py
python3 04_recommender.py
