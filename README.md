# 🚀 SpaceX Launch Analytics & Prediction

A complete end-to-end Machine Learning web application designed to fetch, analyze, and predict SpaceX rocket launches. 

This project demonstrates a full data science lifecycle, from gathering raw telemetry and launch data, performing Exploratory Data Analysis (EDA), to deploying a predictive model wrapped in a web API.

## 🌟 Project Pipeline
1. **Data Ingestion**: Automated scripts (`data_fetch.py`) to gather real-time or historical SpaceX launch data.
2. **Exploratory Data Analysis**: Deep dive into the data to uncover trends and feature correlations (`eda.py`).
3. **Machine Learning Model**: A predictive algorithm trained to forecast launch success or landing probabilities (`ml_model.py`).
4. **Web Application**: A Flask/FastAPI interface (`api.py`, `app.py`) serving the model to a frontend interface.

## 🛠️ Built With
- Python
- Scikit-Learn (Machine Learning)
- Pandas / Matplotlib (EDA & Data Processing)
- Web API Framework (Flask/FastAPI)
