import pandas as pd
import requests
import numpy as np
from datetime import datetime
import os

def fetch_spacex_data():
    """Fetch launch data from SpaceX API."""
    url = "https://api.spacexdata.com/v5/launches"
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception("Failed to fetch SpaceX data")
    data = response.json()
    
    # Extract relevant fields
    launches = []
    for launch in data:
        launches.append({
            'flight_number': launch.get('flight_number'),
            'date': launch.get('date_utc'),
            'rocket': launch.get('rocket', {}).get('name', 'Unknown'),
            'launch_site': launch.get('launchpad', {}).get('name', 'Unknown'),
            'payload_mass': launch.get('payloads', [{}])[0].get('mass_kg', np.nan),
            'success': 1 if launch.get('success') else 0,
            'orbit': launch.get('payloads', [{}])[0].get('orbit', 'Unknown'),
        })
    df = pd.DataFrame(launches)
    return df

def fetch_weather_data(dates):
    """Mock weather data fetching (replace with real API if available)."""
    # Simulate weather data (temperature in Celsius, wind speed in m/s)
    weather = []
    for date in dates:
        weather.append({
            'date': date,
            'temperature': np.random.uniform(10, 30),  # Random temp
            'wind_speed': np.random.uniform(0, 15),   # Random wind speed
            'precipitation': np.random.choice([0, 1])  # 0: No rain, 1: Rain
        })
    return pd.DataFrame(weather)

def preprocess_data():
    """Preprocess SpaceX and weather data."""
    # Fetch data
    df_spacex = fetch_spacex_data()
    df_weather = fetch_weather_data(df_spacex['date'])
    
    # Merge datasets
    df_spacex['date'] = pd.to_datetime(df_spacex['date']).dt.date
    df_weather['date'] = pd.to_datetime(df_weather['date']).dt.date
    df = pd.merge(df_spacex, df_weather, on='date', how='left')
    
    # Handle missing values
    df['payload_mass'] = df['payload_mass'].fillna(df['payload_mass'].mean())
    df['rocket'] = df['rocket'].fillna('Unknown')
    df['launch_site'] = df['launch_site'].fillna('Unknown')
    df['orbit'] = df['orbit'].fillna('Unknown')
    
    # Encode categorical variables
    df = pd.get_dummies(df, columns=['rocket', 'launch_site', 'orbit'], drop_first=True)
    
    # Save preprocessed data
    if not os.path.exists('data'):
        os.makedirs('data')
    df.to_csv('data/processed_launches.csv', index=False)
    return df

if __name__ == "__main__":
    df = preprocess_data()
    print("Data fetched and preprocessed. Saved to data/processed_launches.csv")