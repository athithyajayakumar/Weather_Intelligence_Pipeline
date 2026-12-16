# Weather Intelligence Pipeline

## 1. Project Overview

The Weather Intelligence Pipeline is a machine learning project developed as part of the Quambase Innovations Pvt. Ltd. internship technical assignment.

The project uses historical hourly weather data from two locations to develop three major components:

1. **Part A – Anomaly Detection:** Identifies unusual weather observations using statistical and machine learning techniques.
2. **Part B – Normal Weather Forecasting:** Forecasts temperature and relative humidity for the next 24 hours.
3. **Part C – Extreme Weather Prediction:** Predicts whether extreme heat, heavy rain, or high wind will occur within the next 24 hours.

The objective is to build a complete weather intelligence workflow that can detect unusual conditions, forecast normal weather patterns, and provide early warnings for extreme weather events.

---

## 2. Dataset Description

The project uses the TimeSeries Weather Dataset specified in the assignment.

**Dataset details:**

- Total records: 603,648
- Number of locations: 2
- Location 1 records: 389,496
- Location 2 records: 214,152
- Time period: January 1980 – June 2024
- Data frequency: Hourly

**Important weather variables include:**

- Temperature
- Relative Humidity
- Dew Point
- Precipitation
- Rainfall
- Snowfall
- Atmospheric Pressure
- Cloud Cover
- Wind Speed
- Wind Direction
- Vapour Pressure Deficit

The dataset was explored, cleaned, processed, and divided into chronological training, validation, and testing datasets.

---

## 3. Project Structure

```text
Weather_Intelligence_Pipeline/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── cleaned_weather_data.csv
│       ├── combined_weather_data.csv
│       ├── train_data.csv
│       ├── validation_data.csv
│       └── test_data.csv
│
├── notebooks/
│   ├── Data_Exploration.ipynb
│   ├── Data_Cleaning.ipynb
│   ├── data_splitting.ipynb
│   ├── Anomaly_Detection.ipynb
│   ├── final_anomaly_pipeline.ipynb
│   ├── Weather_Forecasting.ipynb
│   └── Extreme_Prediction.ipynb
│
├── outputs/
│   ├── plots/
│   ├── predictions/
│   ├── anomalies.csv
│   ├── anomaly_forecasting_errors.csv
│   ├── baseline_comparison.csv
│   ├── extreme_event_examples.csv
│   ├── extreme_predictions.csv
│   ├── forecasts.csv.gz
│   ├── monthly_forecasting_errors.csv
│   ├── test_baseline_comparison.csv
│   ├── test_location_metrics.csv
│   ├── test_metrics.csv
│   ├── validation_location_metrics.csv
│   ├── validation_metrics.csv
│   └── worst_forecasting_months.csv
│
├── reports/
│
├── src/
│   ├── anomaly_detection/
│   ├── extreme_prediction/
│   ├── forecasting/
│   
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## 5. Project Methodology

### Part A – Anomaly Detection

The anomaly detection component identifies unusual weather observations using two approaches.

**1. Rolling Z-Score**

- Uses a rolling historical window of 24 hours.
- Calculates the statistical deviation of weather observations.
- Uses a threshold of absolute Z-score greater than 3.
- Applied to temperature, relative humidity, dew point, pressure, and wind speed.
- Uses shifted rolling statistics to prevent current-observation leakage.

**2. Isolation Forest**

- Uses multivariate weather observations.
- Uses a historical 365-day baseline for each location.
- Scores the following 30-day block.
- Uses a threshold based on the 5th percentile of historical baseline decision scores.

**Final anomaly results:**

- Normal observations: 531,829
- Weather anomalies: 71,819
- Overall anomaly rate: 11.90%

Generated output: `outputs/anomalies.csv`

---

### Part B – Normal Weather Forecasting

The forecasting component predicts two weather variables:

- Temperature
- Relative Humidity

**Forecasting horizons:**

1 hour, 2 hours, 3 hours, continuing through 24 hours.

**Feature Engineering:**

- 1-hour lag
- 6-hour lag
- 12-hour lag
- 24-hour lag
- Hour
- Day of week
- Month

**Machine Learning Model:**

Random Forest Regressor with:

- 100 estimators
- Maximum depth: 15
- Random state: 42

**Baseline Models:**

- Persistence
- Seasonal Naive

**Evaluation Metrics:**

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The models were evaluated using validation and test datasets. Additional analysis was performed by location, month, forecast horizon, and anomaly condition.

Generated output: `outputs/forecasts.csv`

---

### Part C – Extreme Weather Prediction

The extreme-event prediction component identifies whether an extreme weather condition will occur within the next 24 hours.

**Extreme event definitions:**

1. Extreme Heat – Temperature above the 99th percentile for each location and month.
2. Heavy Rain – Precipitation above the 99th percentile of wet hours for each location.
3. High Wind – Wind speed above the 99th percentile for each location.

All thresholds are calculated using training data only.

**Machine Learning Model:**

Random Forest Classifier.

**Model Features:**

- Weather variables
- Anomaly scores
- Anomaly flags

The model was evaluated with and without anomaly features to understand their contribution.

**Test Results:**

| Metric | Score |
|---|---:|
| Precision | 0.5837 |
| Recall | 0.5808 |
| F1-Score | 0.5822 |
| PR-AUC | 0.6358 |

**Confusion Matrix:**

- True Negatives: 39,484
- False Positives: 6,030
- False Negatives: 6,103
- True Positives: 8,455

Generated output: `outputs/extreme_predictions.csv`

---

## 6. Chronological Data Splitting

To prevent future information from influencing model training, the dataset was divided chronologically.

| Dataset | Period |
|---|---|
| Training | 1980 – 2016 |
| Validation | 2017 – 2020 |
| Testing | 2021 – June 2024 |

Important practices:

- No random shuffling was used.
- Training data was used to fit models and calculate thresholds.
- Validation data was used for model selection and threshold selection.
- Test data was reserved for final evaluation.
- Forecast features use only information available at the forecast origin.

---

## 7. Generated Outputs

The project generates the following main output files:

| File | Description |
|---|---|
| anomalies.csv | Weather anomaly scores and classifications |
| forecasts.csv | Temperature and humidity forecasts for 24 horizons |
| extreme_predictions.csv | Extreme-event probabilities and actual labels |
| extreme_event_examples.csv | Selected true-positive, false-negative, and false-positive examples |
| test_metrics.csv | Final forecasting evaluation |
| validation_metrics.csv | Validation forecasting evaluation |
| monthly_forecasting_errors.csv | Monthly forecasting error analysis |
| worst_forecasting_months.csv | Highest-error months |
| anomaly_forecasting_errors.csv | Forecasting errors during normal and anomalous conditions |

---

## 8. Extreme Event Examples

Three real test-period examples were selected to understand the classifier's predictions.

| Example | Forecast Origin | Probability | Actual | Predicted |
|---|---|---:|---:|---:|
| True Positive | 18 Jan 2021, 09:00 | 0.5223 | 1 | 1 |
| False Negative | 18 Jan 2021, 11:00 | 0.4030 | 1 | 0 |
| False Positive | 20 Jan 2021, 08:00 | 0.5470 | 0 | 1 |

The true-positive and false-negative examples involved an extreme heat event. The false-positive example did not cross any of the three defined extreme-event thresholds.

---

## 9. Installation and Execution

**Prerequisites:**

- Python 3.10 or later
- Jupyter Notebook
- VS Code (optional)

**Step 1 – Clone the repository**

```bash
git clone <your-github-repository-url>
```

**Step 2 – Navigate to the project folder**

```bash
cd Weather_Intelligence_Pipeline
```

**Step 3 – Create a virtual environment**

```bash
python -m venv venv
```

**Step 4 – Activate the environment**

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

**Step 5 – Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 6 – Start Jupyter Notebook**

```bash
jupyter notebook
```

Download the original dataset separately and place the source CSV files in `data/raw/` before executing the notebooks.

---

## 10. Notebook Execution Order

Execute the notebooks in the following order:

1. `01_Data_Exploration.ipynb`
2. `02_Data_Cleaning.ipynb`
3. `03_Feature_Engineering.ipynb`
4. `data_splitting.ipynb`
5. `04_Anomaly_Detection.ipynb`
6. `final_anomaly_pipeline.ipynb`
7. `05_Weather_Forecasting.ipynb`
8. `06_Extreme_Prediction.ipynb`

Run the notebooks from a clean kernel and ensure that the required intermediate files are generated before moving to the next notebook.

---

## 11. Limitations and Future Improvements

- Improve data-quality anomaly detection using physical-range and sensor flat-line checks.
- Explore additional forecasting features to improve performance.
- Develop location-specific forecasting models.
- Investigate different alert thresholds based on the cost of missed events and false alarms.
- Monitor model performance when new hourly weather observations become available.
- Explore advanced forecasting models for improved long-term prediction.

---

## 12. Conclusion

The Weather Intelligence Pipeline demonstrates an integrated approach to hourly weather analytics using statistical methods and machine learning.

The project combines anomaly detection, multi-horizon weather forecasting, and extreme-event prediction into a structured workflow.

The results highlight differences in forecasting performance between locations and show that anomalous weather conditions are associated with higher forecasting errors.

The pipeline provides a foundation for weather monitoring, predictive analysis, and early warning applications.