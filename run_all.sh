#!/usr/bin/env bash
# Full pipeline, in order. Geo steps run in "geoenv", torch steps in "torchenv" (see README, Setup).
set -e
cd "$(dirname "$0")"
bash scripts/00_download.sh                          # Hansen, DWD, EFDA raw files
./run.sh scripts/01_target.py                        # Hansen loss fractions on the 500 m grid
./run.sh scripts/02_climate.py                       # DWD climate z-scores
./run.sh scripts/03_modis.py                         # MODIS summer NDVI/NBR/LST (Planetary Computer)
./run.sh scripts/04_static.py                        # DEM + SoilGrids
./run.sh scripts/05_grace.py                         # GRACE water storage
./run.sh scripts/06_build_dataset.py                 # yearly feature tables 2004-2026
./run.sh scripts/07_xgboost.py                       # baselines, XGBoost, ablations, SHAP, 2026 forecast
ENV=torchenv ./run.sh scripts/08_convlstm.py         # ConvLSTM hindcasts + 2026 forecast
./run.sh scripts/09_figures.py                       # ensemble, scores, figures, per-state table
./run.sh scripts/10_bootstrap.py                     # spatial block bootstrap
./run.sh scripts/11_efda.py                          # EFDA disturbances on the grid
./run.sh scripts/12_validation.py                    # independent validation against EFDA
./run.sh scripts/13_web_map.py                       # docs/ layers for the web map
