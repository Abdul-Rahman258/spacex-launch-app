import streamlit as st
import pandas as pd
import requests
import folium
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
import seaborn as sns

st.title("SpaceX Launch Dashboard")

# Fetch data
@st.cache_data
def load_data():
    response = requests.get("http://localhost:8000/data")
    return pd.DataFrame(response.json())

df = load_data()

# Filters
st.sidebar.header("Filters")
year = st.sidebar.slider("Select Year", int(df['date'].str[:4].min()), int(df['date'].str[:4].max()), value=2020)
launch_site = st.sidebar.multiselect("Select Launch Site", df['launch_site'].unique(), default=df['launch_site'].unique())
filtered_df = df[(df['date'].str[:4].astype(int) == year) & (df['launch_site'].isin(launch_site))]

# Historical data
st.subheader("Historical Launch Data")
st.dataframe(filtered_df)

# EDA Plots
st.subheader("Exploratory Data Analysis")
plot_options = ['success_by_site.png', 'correlation_heatmap.png', 'payload_vs_success.png']
selected_plot = st.selectbox("Select Plot", plot_options)
response = requests.get(f"http://localhost:8000/plots/{selected_plot}")
if response.status_code == 200:
    st.image(response.content)
else:
    st.error("Failed to load plot")

# Geospatial Map
st.subheader("Launch Sites Map")
launch_sites = {
    'CCAFS SLC 40': [28.562302, -80.577356],
    'KSC LC 39A': [28.608058, -80.604033],
    'VAFB SLC 4E': [34.632093, -120.610829]
}
m = folium.Map(location=[28.5, -80.5], zoom_start=5)
for site, coords in launch_sites.items():
    site_df = filtered_df[filtered_df['launch_site'] == site]
    success_rate = site_df['success'].mean() * 100 if not site_df.empty else 0
    folium.Marker(
        location=coords,
        popup=f"{site}: {success_rate:.2f}% Success",
        icon=folium.Icon(color='green' if success_rate > 50 else 'red')
    ).add_to(m)
st_folium(m, width=700)

# Prediction Tool
st.subheader("Predict Launch Success")
payload_mass = st.number_input("Payload Mass (kg)", min_value=0.0, value=5000.0)
temperature = st.number_input("Temperature (°C)", min_value=-30.0, max_value=50.0, value=20.0)
wind_speed = st.number_input("Wind Speed (m/s)", min_value=0.0, max_value=30.0, value=5.0)
precipitation = st.selectbox("Precipitation", [0, 1], format_func=lambda x: "No Rain" if x == 0 else "Rain")
rocket = st.selectbox("Rocket", df['rocket'].unique())
launch_site_input = st.selectbox("Launch Site", df['launch_site'].unique())
orbit = st.selectbox("Orbit", df['orbit'].unique())

if st.button("Predict"):
    input_data = {
        "payload_mass": payload_mass,
        "temperature": temperature,
        "wind_speed": wind_speed,
        "precipitation": precipitation,
        "rocket": rocket,
        "launch_site": launch_site_input,
        "orbit": orbit
    }
    response = requests.post("http://localhost:8000/predict", json=input_data)
    if response.status_code == 200:
        prob = response.json()['success_probability']
        st.write(f"Predicted Success Probability: {prob:.2%}")
    else:
        st.error("Prediction failed")

if __name__ == "__main__":
    st.write("Run with: streamlit run app.py")