import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Title
st.title("Customer Segmentation Dashboard")

# Load Dataset
df = pd.read_csv(r"C:\Users\91984\Downloads\archive (9)\Mall_Customers.csv")

# Display Dataset
st.subheader("Dataset Preview")
st.write(df.head())

# Select Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# K-Means Model
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

df['Cluster'] = kmeans.fit_predict(X)

# Cluster Counts
st.subheader("Customer Segments")

st.write(df['Cluster'].value_counts())

# Visualization
fig, ax = plt.subplots(figsize=(8,5))

scatter = ax.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=df['Cluster']
)

ax.set_title("Customer Segmentation")
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")

st.pyplot(fig)
