# Short-term solar output forecasting for Hanoi

Forecasting hourly PV output for a 1 MWp plant in Hanoi, using 18 years of hourly
weather data (2005–2023). Student research project, UIT Faculty of Information Systems.

The question I wanted to answer: does a hybrid model actually beat plain XGBoost on
this problem, or does the extra complexity only look good on a validation split?

## Data

Two sources, both hourly, both resampled to a common UTC index:

| Source | What it gives |
|---|---|
| PVGIS | simulated PV output (`power_W`), GHI, DNI, temperature at 2 m, wind at 10 m, precipitation |
| Open-Meteo | temperature, dewpoint, cloud cover, mean sea level pressure, wind, precipitation |

I computed relative humidity from the temperature/dewpoint pair with the Magnus
formula, and pulled the solar zenith angle for Hanoi. Everything merges into
`31_Final_Merged_Hanoi_2005_2023_hourly.csv`, about 166k rows after the windowing step.

Seven input features after correlation filtering: GHI, DNI, zenith angle, relative
humidity, temperature, cloud cover, diffuse radiation.

One caveat worth stating up front: PVGIS output is *modelled*, not measured. So the
whole exercise is self-consistent but never validated against a real inverter.

## Approach

**Split.** Chronological 70 / 15 / 15. No shuffling. Shuffling time series with weather
data leaks the future into training and inflates every metric.

**Window search.** I trained XGBoost with lookback windows from 1 to 10 hours and picked
the best on validation:

| k | RMSE_val (W) | MAE_val (W) | MAPE_raw (%) |
|---|---|---|---|
| 1 | 2155.47 | 1070.39 | 6.17 |
| 4 | 2138.71 | 1054.25 | 5.69 |
| **7** | **2113.79** | **1049.53** | **5.96** |
| 10 | 2139.05 | 1062.79 | 6.40 |

k = 7 wins, but look at the spread: 2155 down to 2113. That is a 2% improvement across
the whole search. The window length barely matters here.

**Models.**
- XGBoost, 100 trees, tuned by hand
- LSTM baseline
- BiGRU (128 units) with an attention block
- GSK (Gaining-Sharing Knowledge) used as the optimiser for the BiGRU hyperparameters
- A weighted ensemble of GSK-BiGRU and XGBoost

**Metrics.** RMSE and MAE in watts, plus two MAPE variants. `MAPE_raw` is computed only
over hours with output above 10 W, because dividing by zero at night produces garbage.
`MAPE_scaled` divides by nominal capacity (1000 kWp) instead, so it is well defined
everywhere.

## Results

XGBoost on validation: **RMSE 2113.79 W, MAE 1049.53 W, MAPE_raw 5.96%**.

Ensemble GSK-BiGRU-XGBoost on test: **RMSE 4292.20 W, MAE 2389.58 W, MAPE_raw 8.54%,
MAPE_scaled 0.24%**.

Those two numbers are not comparable. Validation is a different slice of time than test,
and the ensemble number is on the harder split. I never ran a clean head-to-head where
every model saw the same test window, which is the first thing I would fix.

I also trained four seasonal models (spring/summer/autumn/winter, about 41k samples each)
and one year-round model on 166,528 samples. Seasonal training did better on its own
season and worse everywhere else, which is what you would expect and not very useful in
practice.

## What is not good about this

- **No clean comparison.** XGBoost is evaluated on validation, the ensemble on test. A
  single table with every model on the same split would answer the actual research
  question and it is not here.
- **The raw MAPE breaks in some cells.** Scroll through the notebook and you will find
  MAPE_raw values around 1e8 or 1e9. That is division by near-zero, not a modelling
  result. I switched to the scaled version for those runs but left the old output in.
- **Simulated target.** PVGIS output is a model, not a measurement. Real plants have
  soiling, inverter clipping and curtailment that this data has no idea about.
- **GSK is doing very little.** It tuned a handful of hyperparameters on a 3-layer model.
  A grid search would have found something similar and I would have spent the time on
  feature engineering instead.
- **18 years of data, one location.** The model cannot be claimed to generalise to other
  cities without retraining.

## Repo layout

```
31_Data/                     merged and cleaned hourly CSVs
31_SourceCode/
  31_Data_preprocessing.ipynb   PVGIS + Open-Meteo merge, RH, zenith
  31_Source_Code_Model.ipynb    window search, XGBoost, LSTM, BiGRU-GSK, ensemble
31_BaoCao.pdf                full write-up (Vietnamese)
31_Slide.pptx                defence slides
31_ThuyetMinhDeTai.docx      proposal
31_Summary.docx              summary
```

Team: Nguyễn Hồng Nhật Long, and see `31_DSThanhVien.txt` for the rest.

## Running it

The notebooks were written for Google Colab. Paths point at `/content/`. Drop the four
CSVs from `31_Data/` there, or edit the paths.

```
pip install pandas numpy scikit-learn xgboost tensorflow pvlib
```

Then run preprocessing first, model second. Training the BiGRU takes about 200 seconds
per seasonal run on a free Colab GPU.
