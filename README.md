# Where will Germany's forest die next year?

**A national one-year-ahead forecast of forest canopy loss from satellite, climate and gravimetry data, 2001–2026**

[**Interactive map**](https://ayouboihi.github.io/forest-risk-germany/) · [Paper draft](paper/manuscript.md)

Since 2018, hot droughts and the bark beetle outbreaks that followed them have killed forest across central Germany on a scale not seen in the satellite era. Most studies map this loss after it has happened. This project asks the planning question instead: **which forests are most likely to be lost next year?**

For every 500 m forest cell in Germany (≈700,000 cells), the models predict the share of the standing forest that will be lost in the coming year. They use only information available at the end of the previous year. The forecasts are tested on the outbreak years 2019–2025 with models trained before them, and compared with simple baselines that a forester could compute without any model.

![Forecast 2026](outputs/fig_forecast_2026.png)

## Key results

| Mean 2019–2025, trained on 2004–2018 | Hotspot precision (AP) | Lost area in the top-10 % risk forest |
|---|---|---|
| Persistence (last year's loss) | 0.29 | 52 % |
| ConvLSTM | 0.26 | 47 % |
| XGBoost | 0.32 | 55 % |
| **Ensemble (XGBoost + ConvLSTM)** | **0.33** | **55 %** |
| XGBoost retrained every year | 0.36 | 56 % |

*Hotspot: a cell that loses at least 5 % of its standing forest. A random forecast has an AP of about 0.06.*

- **Beats persistence.** In a spatial block bootstrap (50 km blocks, 1,000 replicates), the ensemble beat persistence in every replicate: ΔAP +0.039, 95 % interval 0.029–0.048. Retrained every year, XGBoost beat persistence in each test year.
- **Two models are better than one.** XGBoost was strongest in 2019–2021, when the outbreak grew from existing foci. The ConvLSTM was the better of the two in 2022–2023, when loss moved to new regions. Averaging them gives the most robust forecast.
- **Spread and stand condition drive the forecast, climate does not.** Last year's loss in the cell and within 1.5–7.5 km dominate the SHAP importance, consistent with bark beetle spread. Removing MODIS vegetation condition lowers skill in every year. Removing the climate anomalies *raises* it: with a single drought sequence in the record, climate z-scores mostly identify the year instead of transferring between years.
- **Validated against an independent map.** The European Forest Disturbance Atlas v3.0 (Landsat; Viana-Soto & Senf) tracks annual Hansen loss closely (r = 0.90 with wind/bark-beetle disturbance, 2001–2024). In 2019–2024 it attributes 55 % of the Hansen loss to wind/bark beetle and 30 % to harvest. The forecasts also predict EFDA wind/bark-beetle hotspots: AP 0.29 for yearly retrained XGBoost against 0.21 for persistence.
- **2026.** The highest relative risk is in **Thuringia** (1.3 % of the standing forest, mainly the Thuringian Forest, Slate Mountains and Franconian Forest). The largest area is in **Bavaria** (≈130 km²). The expected national total is ≈440 km², but totals were off by up to a factor of two in the test years. The ranking of where loss occurs is the reliable part of the forecast.

| | |
|---|---|
| ![Skill](outputs/fig_skill.png) | ![Hindcasts](outputs/fig_hindcast_maps.png) |
| ![SHAP](outputs/fig_shap.png) | ![EFDA validation](outputs/fig_efda.png) |

## Data

| Source | Use | Licence |
|---|---|---|
| [Hansen Global Forest Change v1.13](https://glad.earthengine.app/view/global-forest-change) (UMD) | target: annual loss 2001–2025, forest = tree cover 2000 ≥ 30 % | CC BY 4.0 |
| [DWD Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/grids_germany/) 1 km grids | precipitation, temperature, PET, soil moisture, hot days → z-scores vs 1991–2020 | CC BY 4.0 |
| MODIS MOD/MYD13Q1, MOD/MYD11A2 v061 ([Planetary Computer](https://planetarycomputer.microsoft.com/)) | summer NDVI, NBR, LST and their 3-year change; winter NDVI → evergreen share | public domain |
| GRACE/GRACE-FO [COST-G GravIS RL02](https://doi.org/10.5880/COST-G.GRAVIS_02_L3_TWS) (GFZ) | terrestrial water storage, Apr–Sep mean and 3-year change | CC BY 4.0 |
| Copernicus DEM GLO-90, SoilGrids 2.0 | elevation, slope, aspect, ruggedness; sand, clay, SOC | open |
| [European Forest Disturbance Atlas v3.0](https://doi.org/10.5281/zenodo.21722408) | independent validation (disturbance agents) | CC BY 4.0 |

## Method in short

- **Grid:** 500 m, ETRS89-LAEA (EPSG:3035), 1284 × 1738 cells, 699,569 forest cells.
- **Features:** 48 features describing the end of year Y−1:
  - loss history of the cell;
  - neighbourhood loss at 1.5, 3.5 and 7.5 km;
  - 17 climate anomalies;
  - 8 MODIS features;
  - 2 GRACE features;
  - 9 site features.

  Eight "oracle" features with the weather of year Y are used only in an ablation.
- **XGBoost:** logistic objective on the loss fraction, weighted by the standing forest, with recency weights (half-life 4 years).
- **ConvLSTM:** 2 layers that read 4 years of 14 dynamic fields plus 11 static fields on 32 km patches. It has a linear skip from the last year, the output bias is initialised at the base rate, and hotspot patches are oversampled. Without these three changes the network was barely better than random.
- **Evaluation:**
  - Fixed origin: trained on 2004–2018, tested on 2019–2025.
  - Rolling origin: retrained every year.
  - Metrics: AP for hotspots, share of lost area in the top-10 % risk forest, and Spearman correlation, all weighted by the standing forest.
  - Spatial block bootstrap for uncertainty.

## Reproduce

```bash
conda env create -f environment.yml      # on Windows two envs were used: geoenv + torchenv (for step 8)
bash run_all.sh                          # several hours on a laptop CPU, ≈ 9 GB of data
```

The individual steps are in `run_all.sh` (`scripts/00`–`13`). Step 5 reads the GRACE file prepared by the companion project [groundwater-drought-germany](https://github.com/ayouboihi/groundwater-drought-germany). Tests: `pytest tests`.

## Limitations

- **What Hansen "loss" measures.** Hansen loss is stand-replacing canopy loss, including salvage logging of beetle-killed stands, so the model forecasts where canopy will be *removed*.
- **No tree species map.** A national tree species map was not accessible; the winter/summer NDVI ratio is used as a proxy for conifers.
- **Resolution.** At 500 m the forecast indicates landscapes at risk, not single stands.
- **National totals.** These are poorly calibrated, so use the ranking.

## Author

Ayoub Oihi, geomatics engineer. Related projects: [Waldsterben 2.0](https://github.com/ayouboihi/forest-dieback-germany) · [Groundwater drought](https://github.com/ayouboihi/groundwater-drought-germany)

Code under the MIT licence; data under the licences of their providers.
