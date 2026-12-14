#!/usr/bin/env bash
# Step 0: download the raw inputs that are not read online by the scripts (about 5 GB).
#   Hansen GFC v1.13 (4 tiles x 2 layers), DWD CDC monthly/annual 1 km grids 1991-2025, EFDA v3.0 Germany.
# MODIS, Copernicus DEM and SoilGrids are streamed by steps 3-4; GRACE (COST-G GravIS TWS) is taken from the
# processed file of the companion project groundwater-drought-germany (see README).
set -e
cd "$(dirname "$0")/.."
mkdir -p data/hansen data/dwd data/efda data/geo
H=https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13
for layer in treecover2000 lossyear; do
  for tile in 60N_000E 60N_010E 50N_000E 50N_010E; do
    f=Hansen_GFC-2025-v1.13_${layer}_${tile}.tif
    [ -f data/hansen/$f ] || curl -sfL --retry 5 -o data/hansen/$f $H/$f
  done
done
while read -r u; do
  f=data/dwd/$(basename "$u")
  [ -f "$f" ] || curl -sfL --retry 5 -o "$f" "$u"
done < scripts/dwd_urls.txt
[ -f data/efda/Germany.zip ] || curl -sfL --retry 5 -C - -o data/efda/Germany.zip \
  "https://zenodo.org/records/21722408/files/Germany.zip?download=1"
echo "done"
