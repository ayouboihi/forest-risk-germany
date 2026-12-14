# Where will Germany's forest die next year? A national one-year-ahead forecast of forest canopy loss from satellite, climate and gravimetry data

**Author:** Ayoub Oihi
**Target journal:** Ecological Informatics (alternatives: Forest Ecology and Management, Forests, Remote Sensing)
**Status:** draft v0.2 — all numbers from `outputs/` (scores.csv, bootstrap.csv, efda_*.csv, scores_efda.csv).

---

## Abstract

Since 2018, a sequence of hot droughts and the bark beetle outbreaks that followed has removed forest canopy across central Germany on a scale not seen in the satellite era. Forest managers need to know *where* the next losses will occur, but most studies either map loss after it has happened or project long-term risk under climate scenarios. Here we build and evaluate a national, one-year-ahead forecast of forest canopy loss on a 500 m grid (≈700,000 forest cells). The target is the share of the standing forest lost in a year, from Hansen Global Forest Change v1.13 (2001–2025). Predictors are only information available at the end of the previous year: the loss history of the cell and its neighbourhood (1.5–7.5 km), DWD climate anomalies (precipitation, climatic water balance, temperature, heat days, soil moisture), MODIS vegetation and land-surface-temperature anomalies, GRACE/GRACE-FO terrestrial water storage, topography and soil. We compare a gradient-boosted tree model (XGBoost), a spatio-temporal deep network (ConvLSTM) and their ensemble with persistence, neighbourhood-persistence and climatology baselines, training on 2004–2018 and testing on 2019–2025, the years of the outbreak. The ensemble reached a mean average precision of 0.33 for hotspots (≥ 5 % loss; random 0.06) against 0.29 for persistence, and the 10 % of the forest it ranked most at risk contained 55 % of the area that was lost the following year; both gains over persistence were significant under a spatial block bootstrap (ΔAP +0.039, 95 % interval 0.029–0.048). Retraining every year raised the average precision of XGBoost to 0.36. Loss in the previous year and in the surrounding 1.5–7.5 km dominated the predictions, consistent with bark beetle spread, while MODIS vegetation condition and the evergreen share added skill in every test year; climate anomalies did not improve forecasts out of sample. An independent Landsat disturbance atlas (EFDA) confirmed the target: annual Hansen loss tracked EFDA wind/bark-beetle disturbance (r = 0.90, 2001–2024), and in 2019–2024, 55 % of the Hansen loss was attributed by EFDA to wind/bark beetle and 30 % to harvest. Against EFDA wind/bark-beetle hotspots, the annually retrained model was again the most skilful (AP 0.29 vs 0.21 for persistence). For 2026, the model expects about 440 km² of canopy loss (national totals were only calibrated to within a factor of about two in the test years), with the highest relative risk in Thuringia (1.3 % of its standing forest) and the largest area in Bavaria (130 km²). Code, data and an interactive map are openly available.

**Keywords:** forest disturbance; bark beetle; near-term ecological forecasting; XGBoost; ConvLSTM; Hansen Global Forest Change; Germany

---

## 1. Introduction

The hot droughts of 2018–2020 triggered the largest forest die-off recorded in Germany. Norway spruce weakened by water deficit was colonised by the European spruce bark beetle (*Ips typographus*), and outbreaks spread across the low mountain ranges of central Germany (Schuldt et al., 2020; Obladen et al., 2021). Satellite assessments estimate a canopy cover loss of about 500,000 ha between January 2018 and April 2021, more than 5 % of the national forest area (Thonfeld et al., 2022). Similar excess mortality has been linked to drought across Europe (Senf et al., 2020), and disturbances are expected to intensify under climate change (Seidl et al., 2017).

Most remote-sensing work on this crisis *maps* disturbances after they have happened (Thonfeld et al., 2022; Senf & Seidl, 2021; Viana-Soto & Senf, 2025) or *detects* infestations early within a season. Statistical and process models, on the other hand, estimate the long-term susceptibility of stands to bark beetle damage, for example for spruce in central Germany (Ehrminger et al., 2026) or for future climate scenarios. Between these two scales, there is a planning horizon that matters for forest management and that remains largely unaddressed: *which forests are most likely to be lost next year?* A one-year horizon fits salvage logging, monitoring flights, trap placement and budget allocation. Rammer & Seidl (2019) showed that deep neural networks can predict local bark beetle infestation one year ahead in a single national park; to our knowledge, no study has produced and rigorously evaluated such forecasts for a whole country.

Near-term ecological forecasts should be judged against simple benchmarks and on data that were not available when the model was fitted (Dietze et al., 2018). Forest loss is strongly autocorrelated in space and time, so random cross-validation can inflate skill (Roberts et al., 2017). We therefore (i) predict loss from information available at the end of the previous year only, (ii) test on the outbreak years 2019–2025 with models trained before them, and (iii) compare against persistence baselines that a forest manager could compute without any model.

We ask three questions:
1. How much skill do machine-learning and deep-learning forecasts add over persistence of last year's loss?
2. Which drivers — loss history and spread, vegetation condition, climate, water storage, site — carry this skill?
3. Where is the risk of canopy loss highest in 2026?

## 2. Data

All layers are brought to a common 500 m grid in ETRS89-LAEA (EPSG:3035) covering Germany (1284 × 1738 cells). We keep cells with at least 100 Hansen forest pixels (≈ 5 ha) in 2000 inside Germany, which gives 699,569 forest cells.

**Target — forest canopy loss.** Hansen Global Forest Change v1.13 (Hansen et al., 2013) gives, for every 30 m pixel, the tree cover in 2000 and the year of stand-replacing loss (2001–2025). Pixels with ≥ 30 % tree cover in 2000 count as forest. For each cell and year Y we compute the loss fraction y = loss(Y) / R(Y), where R(Y) is the forest still standing at the start of Y. Cells with fewer than 50 standing pixels are not scored. A cell is a *hotspot* when it loses ≥ 5 % of its standing forest in a year.

**Climate.** Monthly 1 km grids from the German Weather Service (DWD Climate Data Center): precipitation, mean and maximum temperature, potential evapotranspiration and soil moisture under grass, plus annual counts of hot days (Tmax ≥ 30 °C). We derive spring and summer precipitation, growing-season and 12-month climatic water balance, its 3-year sum, summer mean and maximum temperature, summer soil moisture and hot days, all expressed as z-scores against 1991–2020, plus long-term annual precipitation and temperature.

**Vegetation condition.** MODIS MOD/MYD13Q1 (NDVI) and MOD11A2 (land-surface temperature) v061, accessed through the Microsoft Planetary Computer. For each year we take the June–August median of NDVI, NBR and LST and their difference to the mean of the three previous years. The ratio of winter to summer NDVI serves as a proxy for the share of evergreen (mostly coniferous) canopy, because a national tree species map was not accessible at the time of analysis.

**Water storage.** GRACE/GRACE-FO terrestrial water storage anomalies from the COST-G GravIS RL02 product (Boergens et al., 2025; 1° grid), averaged over the available months of April–September of each year (2001 is missing; GRACE starts in 2002) and bilinearly interpolated to the grid. We use the anomaly of the previous year and its change over three years.

**Site.** Copernicus DEM GLO-90 (elevation, slope, northness, ruggedness) and SoilGrids 2.0 sand, clay and soil organic carbon in 0–30 cm (Poggio et al., 2021).

**Independent reference.** To test whether Hansen loss reflects natural disturbance rather than routine harvest, we use the European Forest Disturbance Atlas v3.0 (Viana-Soto & Senf, 2025; Landsat, 30 m, 1985–2024), which attributes every disturbance to wind/bark beetle, fire or harvest.

## 3. Methods

### 3.1 Features (48 + 8 oracle)

All features describe the state at the end of year Y−1 or earlier:

| Group | Features |
|---|---|
| Loss history (5) | standing forest share, cumulative lost share since 2001, loss fraction in Y−1, Y−2, Y−3 |
| Neighbourhood (7) | loss fraction within 1.5, 3.5 and 7.5 km in Y−1 and Y−2; forest share within 3.5 km |
| Climate (17) | eight seasonal z-scores for Y−1 and Y−2, 3-year water-balance sum |
| MODIS (8) | NDVI, NBR, LST in Y−1 and their 3-year deltas; winter NDVI; evergreen ratio |
| GRACE (2) | water-storage anomaly Y−1, 3-year change |
| Site (9) | annual precipitation and temperature, elevation, slope, northness, ruggedness, sand, clay, SOC |

Eight additional "oracle" features with the weather of the target year itself are used only in an ablation, to measure how much perfect seasonal weather forecasts could add.

### 3.2 Models

**Baselines.** *Persistence* predicts last year's loss fraction of the cell, *neighbourhood persistence* that of the surrounding 3.5 km, and *climatology* the cell's mean loss fraction over the training years.

**XGBoost.** Gradient-boosted trees (Chen & Guestrin, 2016) with a logistic objective on the loss fraction, depth 6, learning rate 0.03, 500 rounds, column subsampling 0.5, minimum child weight 200 and L2 penalty 10. Rows are weighted by the standing forest R, and by an exponential recency weight with a half-life of 4 years, so that the outbreak regime after 2018 dominates once it is observed. All cells with loss ≥ 1 % are kept and 20 % of the others are sampled (with weight ×5).

**ConvLSTM.** A two-layer convolutional LSTM (Shi et al., 2015; kernels 3 and 5, 32 hidden channels) reads four years of 14 dynamic fields (loss, standing forest, eight climate anomalies, NDVI, NBR, LST, GRACE) and 11 static fields, and predicts the loss fraction of every cell of the next year. A linear 1×1 skip connection from the most recent year makes the network start as a logistic model, and the output bias is initialised at the mean loss (1 %). The network is trained on 64 × 64-cell patches (32 km) with a weighted binary cross-entropy; half of each batch contains a hotspot. Training uses AdamW (learning rate 10⁻³, cosine schedule) for up to 30 epochs of 60 batches, with 2018 as validation year for early stopping.

**Ensemble.** The mean of the XGBoost and ConvLSTM predictions.

### 3.3 Evaluation

*Fixed origin:* models are trained on targets 2004–2018 and tested on 2019–2025 without retraining. *Rolling origin (XGBoost):* for each test year Y the model is retrained on all years up to Y−1, as it would be used operationally. The 2026 forecast uses models trained on all years to 2025.

Metrics, all weighted by the standing forest of each cell:
- **AP** — average precision for hotspots (≥ 5 % loss); the AP of a random forecast equals the hotspot share (0.03–0.09).
- **capture10** — share of next year's lost area inside the 10 % of the forest ranked most at risk; the most directly usable number for management.
- Spearman rank correlation and R².

Uncertainty is estimated with a spatial block bootstrap: 50 km × 50 km blocks are resampled with replacement (1,000 replicates; equivalently, each cell is weighted by the number of times its block is drawn), the same blocks for every test year, and the metrics are averaged over 2019–2025.

**Drivers.** Mean absolute SHAP values (Lundberg & Lee, 2017) on 20,000 cells of the 2026 forecast, and an ablation in which XGBoost is retrained (rolling origin) without one feature group at a time.

## 4. Results

### 4.1 The loss regime changed after 2018

Annual canopy loss averaged ≈ 350 km² in 2001–2017, with a peak of 930 km² after storm Kyrill (2007). It rose to 1,080 km² in 2019, 1,860 km² in 2020 and 2,020 km² in 2021, and remained above 550 km² until 2025 (Fig. 1). The test period therefore lies outside the conditions the fixed-origin models were trained on.

### 4.2 Forecast skill

Table 1 — mean skill 2019–2025 (fixed origin: trained on 2004–2018), with 95 % spatial block-bootstrap intervals (50 km blocks, 1,000 replicates) and the difference to persistence.

| Model | AP | ΔAP vs persistence | capture10 | Δcapture10 vs persistence |
|---|---|---|---|---|
| Climatology | 0.17 | — | 0.37 | — |
| Persistence | 0.29 [0.23, 0.34] | — | 0.52 [0.48, 0.55] | — |
| Neighbourhood persistence | 0.30 [0.23, 0.36] | +0.009 [−0.003, 0.019] | 0.51 [0.45, 0.55] | −0.012 [−0.029, −0.001] |
| ConvLSTM | 0.26 [0.20, 0.31] | −0.029 [−0.039, −0.016] | 0.47 [0.41, 0.50] | −0.056 [−0.073, −0.039] |
| XGBoost | 0.32 [0.26, 0.37] | +0.023 [0.014, 0.033] | 0.55 [0.50, 0.58] | +0.026 [0.015, 0.034] |
| **Ensemble** | **0.33 [0.27, 0.39]** | **+0.039 [0.029, 0.048]** | **0.55 [0.51, 0.59]** | **+0.033 [0.025, 0.039]** |
| XGBoost, rolling origin | 0.36 [0.29, 0.42] | +0.071 [0.056, 0.081] | 0.56 [0.52, 0.60] | +0.043 [0.034, 0.049] |

All models were far above a random forecast (AP 0.03–0.09). The improvement of XGBoost, the ensemble and rolling XGBoost over persistence was positive in all 1,000 bootstrap replicates, whereas neighbourhood persistence was not distinguishable from persistence. The ensemble beat persistence in AP in five of seven years; the exceptions were 2022 and 2025, the year with the fewest hotspots. XGBoost was strongest in 2019–2021, when the outbreak expanded from existing foci, while the ConvLSTM was the better of the two models in 2022–2023, when loss shifted to new regions (Fig. 2); averaging the two reduced the 2022 drop of XGBoost. Retraining every year raised XGBoost above persistence in every test year (AP 0.19–0.50 vs 0.15–0.40) — the operational setting. Hindcast maps reproduce the main foci in the Sauerland, the Harz and the Thuringian–Franconian uplands (Fig. 3).

A first version of the ConvLSTM, without the skip connection, bias initialisation and hotspot sampling, barely exceeded a random forecast (AP 0.11): with < 2 % of cells changing per year, the network spent its training budget on learning the base rate.

### 4.3 Drivers

Last year's loss (mean |SHAP| 0.41), the cumulative loss (0.24) and the loss within 1.5 km (0.23), 7.5 km (0.17) and 3.5 km (0.14) dominated the forecast, followed by summer NDVI (0.10), the evergreen ratio (0.10), the standing forest share and the three-year change in water storage (0.08) (Fig. 4). Grouped, loss history carried most of the signal (1.44), then climate (0.48), MODIS (0.31), site (0.21) and GRACE (0.13).

The ablation (Fig. 5, rolling origin) shows that this does not translate one-to-one into skill. Removing MODIS lowered AP in every year (mean 0.343 vs 0.363). Removing climate *raised* AP (0.381), and even oracle weather of the target year did not help (0.349). We interpret this as a non-stationarity problem: in a period of only 21 training years, climate anomalies act partly as year identifiers, and the drought–outbreak relationship of 2018–2020 differs from earlier droughts (e.g. 2003). Vegetation condition, which integrates the response of the stand, transfers better between years.

### 4.4 Independent validation with EFDA

EFDA v3.0 was aggregated to the same grid (30 m pixels counted in the 500 m cell that contains their centre; both products use EPSG:3035).

*Annual totals.* National Hansen loss and EFDA disturbance agreed well from year to year (Pearson r = 0.83 for all agents, 0.90 for wind/bark beetle, 2001–2024; Fig. 7a). Both show the Kyrill peak in 2007 and the 2019–2021 outbreak. EFDA records a larger and steadier harvest component (≈ 200–700 km² yr⁻¹), much of which Hansen does not register as stand-replacing loss.

*Attribution.* In 2019–2024, 86 % of the Hansen loss area lay in cells where EFDA detected a disturbance in the same year. Weighted by EFDA's agent shares, 55 % of the Hansen loss was attributed to wind/bark beetle (67 % in 2020, 66 % in 2021), 30 % to harvest and < 1 % to fire (Table 2). Before 2018 the agreement was weaker: 40 % of the Hansen loss had no EFDA disturbance in the same year (2001–2017), and the cell-level rank correlation between the two products was 0.17–0.50, against 0.54–0.69 in 2019–2024. The outbreak years, which are the test period of this study, are therefore those in which the target is best supported by an independent product.

*Forecast skill against EFDA.* We scored the same forecasts against EFDA wind/bark-beetle disturbance (hotspot: ≥ 5 % of the EFDA forest of a cell disturbed; 2019–2024; Fig. 7b). The random AP is 0.04. Persistence of Hansen loss reached AP 0.21 and persistence of EFDA disturbance 0.17. The fixed-origin XGBoost (0.23), ensemble (0.24) and neighbourhood persistence (0.25) were close, and the annually retrained XGBoost was clearly best (AP 0.29; capture10 0.65 vs 0.58 for persistence). The forecasts therefore predict natural disturbance as mapped by an independent sensor and algorithm, not only the Hansen product they were trained on.

Table 2 — Attribution of Hansen canopy loss to EFDA agents (share of Hansen loss area).

| Period | No EFDA disturbance | Wind/bark beetle | Harvest | Fire |
|---|---|---|---|---|
| 2001–2017 | 0.40 | 0.23 | 0.37 | < 0.01 |
| 2018 | 0.11 | 0.52 | 0.37 | < 0.01 |
| 2019–2024 | 0.14 | 0.55 | 0.30 | < 0.01 |

### 4.5 Forecast for 2026

The ensemble expects about 440 km² of canopy loss in 2026, below the observed 560 km² of 2025 (Fig. 6). This national total should be read with caution: in the test years the ratio of forecast to observed national loss ranged from 0.7 to 1.9 for the ensemble (0.6–1.9 for the yearly retrained XGBoost), because the models are optimised to rank cells, not to reproduce totals. The spatial ranking, on which the skill scores are based, is the robust part of the forecast. The highest relative risk is in Thuringia (1.3 % of the standing forest, 58 km²), concentrated in the Thuringian Forest, Thuringian Slate Mountains and Franconian Forest, followed by Bavaria (0.53 %; 130 km², the largest area), Brandenburg and Saarland (0.45 %), Baden-Württemberg (0.41 %) and Saxony (0.40 %). The northern states have the lowest risk (< 0.15 %).

## 5. Discussion

**Skill over persistence is real but modest.** Loss in 2019–2025 was strongly persistent: a forest manager using only last year's loss map would already find 52 % of the next year's loss in the top 10 % of the forest. The models raise this to 55–56 % and improve hotspot precision by 13–24 %. In absolute terms, with a mean loss of ≈ 1,200 km² per year in 2019–2025, the 3–4 percentage points more captured loss correspond to about 40–50 km² of lost forest per year that falls inside the priority area instead of outside it. The gain comes mainly from describing spread in space (multiple neighbourhood radii, ConvLSTM receptive field) and from stand condition (NDVI, evergreen share), not from climate.

**Why climate does not help out of sample.** Weather triggers outbreaks, but a forecast needs a *stable* relationship. With one major drought sequence in the training data, models cannot separate the drought signal from the identity of the years. Longer records, process-based predictors (e.g. beetle generation counts from degree-days) or hierarchical models with year effects are promising directions.

**Deep learning needs the right inductive bias.** A plain ConvLSTM failed on this rare-event target; residual design, base-rate initialisation and hotspot sampling were necessary. The ConvLSTM and XGBoost erred in different years, so their ensemble was the most robust choice.

**Limitations.**
1. Hansen loss includes harvest and salvage logging; in the outbreak years a large part of the "loss" is the removal of beetle-killed stands, so the forecast predicts where canopy will be removed, whatever the cause. The EFDA comparison quantifies this: in 2019–2024, 55 % of the Hansen loss was attributed to wind/bark beetle and 30 % to harvest, and harvest attributed by EFDA in these years includes salvage logging after beetle attack, which EFDA cannot always separate from planned harvest. Hansen's processing also changed over time (notably from 2011 and 2013), which may affect the training years.
2. No tree species map was used; the evergreen ratio is a proxy for spruce. A species map (e.g. Thünen Institute; Blickensdörfer et al.) would likely improve the forecasts.
3. At 500 m, forecasts indicate landscapes at risk, not individual stands.
4. Only seven test years, all in one outbreak cycle.
5. The forecasts rank cells well but do not reproduce the national total reliably (forecast/observed 0.7–1.9); a post-hoc calibration of the total (e.g. isotonic regression on past years) would be needed before using absolute areas.

**Use.** The forecast can be updated every winter once the annual loss data are released, and the top-risk areas can guide monitoring and salvage planning in the following season.

## 6. Conclusions

A national one-year-ahead forest-loss forecast for Germany is feasible with open data. An ensemble of gradient-boosted trees and a ConvLSTM beats persistence in most outbreak years and places more than half of next year's loss in one tenth of the forest. Spread from existing loss and stand condition are the most useful predictors; climate anomalies are not, out of sample. For 2026, the risk remains highest in the uplands of Thuringia and northern Bavaria.

## Data and code availability

Code: https://github.com/ayouboihi/forest-risk-germany [to be published]. All input data are open: Hansen GFC (CC BY 4.0), DWD CDC (CC BY 4.0), MODIS (NASA, public domain), GRACE/GRACE-FO COST-G GravIS (GFZ), Copernicus DEM, SoilGrids (CC BY 4.0), EFDA (CC BY 4.0).

## References

- Boergens, E., Dobslaw, H., & Dill, R. (2025). COST-G GravIS RL02 Terrestrial Water Storage Anomalies. GFZ Data Services. https://doi.org/10.5880/COST-G.GRAVIS_02_L3_TWS
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. KDD*, 785–794.
- Dietze, M. C., et al. (2018). Iterative near-term ecological forecasting: Needs, opportunities, and challenges. *PNAS*, 115(7), 1424–1432.
- Ehrminger, L., Zeppenfeld, T., Schick, J., & Sennhenn-Reulen, H. (2026). Quantifying the probability of bark beetle induced damage in central German Norway spruce forests. *Forest Ecology and Management*, 610, 123688.
- Hansen, M. C., et al. (2013). High-resolution global maps of 21st-century forest cover change. *Science*, 342(6160), 850–853.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*, 30.
- Obladen, N., et al. (2021). Tree mortality of European beech and Norway spruce induced by 2018–2019 hot droughts in central Germany. *Agricultural and Forest Meteorology*, 307, 108482.
- Poggio, L., et al. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL*, 7, 217–240.
- Rammer, W., & Seidl, R. (2019). Harnessing deep learning in ecology: An example predicting bark beetle outbreaks. *Frontiers in Plant Science*, 10, 1327.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40, 913–929.
- Schuldt, B., et al. (2020). A first assessment of the impact of the extreme 2018 summer drought on Central European forests. *Basic and Applied Ecology*, 45, 86–103.
- Seidl, R., et al. (2017). Forest disturbances under climate change. *Nature Climate Change*, 7, 395–402.
- Senf, C., & Seidl, R. (2021). Mapping the forest disturbance regimes of Europe. *Nature Sustainability*, 4, 63–70.
- Senf, C., Buras, A., Zang, C. S., Rammig, A., & Seidl, R. (2020). Excess forest mortality is consistently linked to drought across Europe. *Nature Communications*, 11, 6200.
- Shi, X., et al. (2015). Convolutional LSTM network: A machine learning approach for precipitation nowcasting. *NeurIPS*, 28.
- Thonfeld, F., et al. (2022). A first assessment of canopy cover loss in Germany's forests after the 2018–2020 drought years. *Remote Sensing*, 14(3), 562.
- Viana-Soto, A., & Senf, C. (2025). The European Forest Disturbance Atlas: a forest disturbance monitoring system using the Landsat archive. *Earth System Science Data*, 17(6), 2373–2404.

[To check before submission: exact page numbers, DWD/MODIS/Copernicus DEM dataset citations, a 2024–2026 literature update.]
