# Predicting local false starts of the Indian summer monsoon with random forests

Final project for CLIMATE/SPACE 420 (Machine Learning for Earth and Environmental Sciences), University of Michigan, Fall 2026.

**Report:** [Examining Prediction Efficacy of Random Forest Models on Local False Starts in the Indian Monsoon Season](report/final_report.pdf)

## Question

When a 5-day wet spell arrives at a 1° grid cell in India, can the large-scale conditions on that day tell whether the rains will hold, or whether a 10-day dry spell follows within 30 days (a **false start**)? Study period 1975-2022.

## Approach

1. **Labels.** IMD daily rainfall is averaged to 1° cells. In every cell and year, each wet spell (a 5-day total above the cell's normal 5-day June-September amount, after the official monsoon onset over Kerala) is labelled a false start if a 10-day dry spell (< 5 mm) follows within 30 days. The first wet spell that is not a false start is the local onset.
2. **Regions.** Cells are grouped into 4 regions by agglomerative (Ward) clustering of their year-to-year onset-date anomalies (k chosen with an elbow plot).
3. **Predictors**, all taken on the last day of the wet spell: date, place and region; large-scale indices (land-sea temperature contrast ΔTT, Webster-Yang shear, MJO RMM indices, Niño 3.4, IOD); local winds, humidity and OLR; the cell's rain over the past 30 days; and the same weather expressed as anomalies from the normal for that place and calendar day.
4. **Models.** Random forests (`RandomForestRegressor` on the 0/1 target, giving a probability), tuned with `GridSearchCV` on blocks of consecutive years. Five candidate predictor sets are compared inside the cross-validation (nested selection), and one forest per region is tried as an extension. SHAP values explain the selected model.

## Main results

Test scores over 6 folds of held-out years (each wet spell forecast once, by a model that did not see its year). r² equals the Brier skill score against the observed mean.

| Model | r² | MSE |
|---|---|---|
| Region average (no ML) | 0.105 | 0.188 |
| Cell average (no ML) | 0.250 | 0.157 |
| Forest: date + place | 0.252 | 0.157 |
| Forest: + raw weather | 0.257 | 0.156 |
| Forest: + anomalies only | 0.272 | 0.153 |
| **Forest: raw weather + anomalies (nested selection)** | **0.281** | **0.151** |
| One forest per region | 0.275 | 0.152 |

See the [report](report/final_report.pdf) for the full discussion.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                       raw downloads (not in git; made by the script)
│   └── prepared/
│       ├── project_tables.xlsx    sheets kerala_onset and large_scale_daily
│       └── imd_rain_1deg_daily_1975_2022.nc   1° daily rain and 30-day rain totals
├── notebooks/
│   └── false_start_prediction.ipynb   labels, clustering, predictors, models, results, figures
├── scripts/
│   └── data_scraping.py           downloads the raw data and compiles data/prepared/
├── results/                       result tables and figures written by the notebook
│   └── figures/
└── report/
    └── final_report.pdf
```

## How to reproduce

Python 3.10 or newer. From the repository root:

```
pip install -r requirements.txt
```

### Quick start: use the prepared data

`data/prepared/` holds everything the notebook reads except one file that is over GitHub's 100 MB limit:

1. Download `fields_daily_2p5deg_1975_2022.zip` (daily 2.5° u850, u200, q850, q700 and OLR) from the [v1.0 release](../../releases/tag/v1.0) of this repository.
2. Extract it into `data/prepared/`, so the file sits at `data/prepared/fields_daily_2p5deg_1975_2022.nc`.
3. Run the notebook top to bottom: `jupyter notebook notebooks/false_start_prediction.ipynb` (it reads and writes paths relative to `notebooks/`). It writes to `results/`. Runtime is about one hour, mostly the random-forest grid searches. The outputs saved in the notebook are from the run used for the report.

### Full rebuild from the raw data

1. Save Pai & Nair (2009) by hand as `data/raw/literature/PaiNair.pdf` (free PDF: https://www.ias.ac.in/article/fulltext/jess/118/02/0123-0135). The Kerala onset dates are read from its Table 1.
2. From the repository root, run `python scripts/data_scraping.py --download`. It downloads the raw data into `data/raw/` (several hours; files that already exist are skipped, so it can be re-run to retry) and rebuilds all of `data/prepared/`, including the fields file. Without `--download` it only compiles the files already in `data/raw/`.
3. Run the notebook as above.

## Data sources

| Data | Source |
|---|---|
| Daily gridded rainfall, 0.25° (Pai et al. 2014) | India Meteorological Department, through the [`imdlib`](https://pypi.org/project/imdlib/) package |
| Daily air temperature, zonal wind, specific humidity | NCEP/NCAR Reanalysis 1, [NOAA PSL](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html) |
| Daily outgoing longwave radiation (OLR) | NOAA Interpolated OLR, [NOAA PSL](https://psl.noaa.gov/data/gridded/data.olrcdr.interp.html) |
| MJO RMM index | [Australian Bureau of Meteorology](http://www.bom.gov.au/climate/mjo/) |
| Niño 3.4 and Dipole Mode Index | [NOAA PSL climate indices](https://psl.noaa.gov/data/timeseries/month/) |
| Monsoon onset dates over Kerala | Pai & Nair (2009), J. Earth Syst. Sci. 118:123-135 (1975-2007); IMD Pune long-range forecast document (2005-2022) |

## Use of AI tools

The code was developed with assistance from Claude (Anthropic), which drafted and revised scripts based on the course notebooks. The author made the project and analysis decisions, ran the code, and checked the code and its outputs.
