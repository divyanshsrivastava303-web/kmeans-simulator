import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans

st.title("K-Means Simulator 🤖")
st.subheader("Interactive 2D Machine Learning Clustering Visualizer")

k = st.slider("Select Cluster Count (K)", 2, 8, 4)
points_count = st.slider("Number of Data Points", 50, 400, 200)

@st.cache_data
def generate_points(n):
    np.random.seed(42)
    return np.random.rand(n, 2) * 100

data = generate_points(points_count)
df = pd.DataFrame(data, columns=["X", "Y"])

# Run K-Means
kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
df["Cluster"] = kmeans.fit_predict(df).astype(str)

fig = px.scatter(df, x="X", y="Y", color="Cluster", title=f"K-Means Clustering (K={k})")
st.plotly_chart(fig, use_container_width=True)
