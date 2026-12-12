# Streamlit dashboard for exploring crime clusters and patrol plans.
# Member: Dhruv Gosavi (AD3162)
# Train the models with python train_all.py before starting this app.

from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from joblib import load
from src.pca_and_patrol import allocate_patrol_units


ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "outputs" / "plots"
CITY_COORDS = {
    "Mumbai": (19.0760, 72.8777), "Delhi": (28.6139, 77.2090),
    "Bangalore": (12.9716, 77.5946), "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707), "Kolkata": (22.5726, 88.3639),
    "Pune": (18.5204, 73.8567), "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462), "Ahmedabad": (23.0225, 72.5714),
    "Surat": (21.1702, 72.8311), "Indore": (22.7196, 75.8577),
    "Patna": (25.5941, 85.1376), "Nagpur": (21.1458, 79.0882),
    "Bhopal": (23.2599, 77.4126), "Agra": (27.1767, 78.0081),
    "Faridabad": (28.4089, 77.3178), "Ghaziabad": (28.6692, 77.4538),
    "Kalyan": (19.2437, 73.1355), "Kanpur": (26.4499, 80.3319),
    "Ludhiana": (30.900965, 75.857277), "Meerut": (28.9845, 77.7064),
    "Nashik": (19.9975, 73.7898), "Rajkot": (22.3039, 70.8022),
    "Srinagar": (34.0837, 74.7973), "Thane": (19.2183, 72.9781),
    "Varanasi": (25.3176, 82.9739), "Vasai": (19.3919, 72.8397),
    "Visakhapatnam": (17.6868, 83.2185),
}


@st.cache_data
def read_data():
    return pd.read_csv(ROOT / "data" / "clustered_crimes.csv")


@st.cache_data
def read_profiles():
    return pd.read_json(ROOT / "models" / "cluster_profiles.json")


@st.cache_resource
def read_model():
    return load(ROOT / "models" / "kmeans_pipeline.joblib")


@st.cache_resource
def read_pca_model():
    return load(ROOT / "models" / "pca_model.joblib")


st.set_page_config(page_title="Crime Hotspot Identification", layout="wide")
st.title("Crime Hotspot Identification in Indian Cities")
try:
    crimes = read_data()
    profiles = read_profiles()
    model = read_model()
    pca_model = read_pca_model()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Project files are not ready. Run python train_all.py first. Details: {exc}")
    st.stop()

t_overview, t_map, t_clusters, t_patrol = st.tabs([
    "Overview & EDA", "Hotspot Map", "Clustering & PCA", "Live Patrol Planner"])

with t_overview:
    a, b, c = st.columns(3)
    a.metric("Incidents", f"{len(crimes):,}")
    b.metric("Cities", crimes.City.nunique())
    c.metric("Clusters", crimes.cluster.nunique())
    chart_cols = st.columns(2)
    for col, name, title in zip(chart_cols, ["top_cities.png", "time_of_day.png"],
                                ["Top cities", "Incidents by time"]):
        path = PLOTS / name
        if path.exists():
            col.image(str(path), caption=title, width="stretch")
    for name, title in [("crime_types.png", "Crime types"), ("city_time_heatmap.png", "City and time")]:
        if (PLOTS / name).exists():
            st.image(str(PLOTS / name), caption=title, width="stretch")
    st.dataframe(profiles, width="stretch")

with t_map:
    slots = ["All"] + sorted(crimes.time_of_day.dropna().unique().tolist())
    chosen_slot = st.selectbox("Time of day", slots, key="map_slot")
    view = crimes if chosen_slot == "All" else crimes[crimes.time_of_day == chosen_slot]
    city_counts = view.groupby(["City", "cluster"]).size().reset_index(name="incidents")
    city_counts = city_counts.sort_values("incidents", ascending=False).drop_duplicates("City")
    tier_map = profiles.set_index("cluster").risk_tier.to_dict()
    city_counts["risk_tier"] = city_counts.cluster.map(tier_map)
    city_counts["lat"] = city_counts.City.map(lambda x: CITY_COORDS.get(x, (None, None))[0])
    city_counts["lon"] = city_counts.City.map(lambda x: CITY_COORDS.get(x, (None, None))[1])
    city_counts = city_counts.dropna(subset=["lat", "lon"])
    fig = px.scatter_geo(city_counts, lat="lat", lon="lon", color="risk_tier", size="incidents",
                         hover_name="City", hover_data={"incidents": True, "cluster": True},
                         scope="asia", projection="natural earth", title="City level crime hotspots")
    fig.update_geos(lataxis_range=[5, 38], lonaxis_range=[67, 98])
    st.plotly_chart(fig, width="stretch")

with t_clusters:
    elbow = PLOTS / "elbow_silhouette.png"
    if elbow.exists():
        st.image(str(elbow), caption="K selection checks", width="stretch")
    pca_view = crimes.dropna(subset=["pca_1", "pca_2"])
    fig = px.scatter(pca_view.sample(min(len(pca_view), 1800), random_state=42), x="pca_1", y="pca_2",
                     color=pca_view.sample(min(len(pca_view), 1800), random_state=42).cluster.astype(str),
                     hover_data=["City", "time_of_day", "crime_type"], title="PCA view of incidents")
    st.plotly_chart(fig, width="stretch")

with t_patrol:
    city = st.selectbox("City", sorted(crimes.City.unique()))
    time_slot = st.selectbox("Time of Day", sorted(crimes.time_of_day.unique()))
    crime_type = st.selectbox("Crime Type", sorted(crimes.crime_type.unique()))
    hour_for_slot = {"Late Night": 2, "Morning": 9, "Afternoon": 14, "Evening": 20}.get(time_slot, 12)
    sample = pd.DataFrame([{"City": city, "time_of_day": time_slot, "crime_type": crime_type,
                            "hour_sin": np.sin(2 * np.pi * hour_for_slot / 24),
                            "hour_cos": np.cos(2 * np.pi * hour_for_slot / 24)}])
    predicted = int(model.predict(sample)[0])
    tier = tier_map.get(predicted, "Unranked")
    st.metric("Predicted cluster", predicted)
    st.write(f"Suggested priority: **{tier}**")
    encoded_sample = model.named_steps["preprocessor"].transform(sample)
    if hasattr(encoded_sample, "toarray"):
        encoded_sample = encoded_sample.toarray()
    pca_sample = pca_model.transform(encoded_sample)[0]
    st.caption(f"PCA position for this example: {pca_sample[0]:.2f}, {pca_sample[1]:.2f}")
    vans = st.slider("Total patrol vans", 1, 100, 20)
    summary = allocate_patrol_units(profiles, vans)
    st.dataframe(summary[["cluster", "risk_tier", "crime_count", "recommended_vans", "top_cities"]],
                 width="stretch")
