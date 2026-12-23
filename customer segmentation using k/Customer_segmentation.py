# CUSTOMER SEGMENTATION USING K-MEANS

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load Customer Dataset
df = pd.read_csv(r'C:\Machine Learning Skill\week 3\Mall_Customers.csv')

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# Step 2: Select Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

print("\nSelected Features:")
print(X[:5])
# Step 3: Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Feature Scaling Completed")
print(X_scaled[:5])
# Step 4: Train K-Means Algorithm
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

# Step 5: Group Customers
df['Cluster'] = kmeans.fit_predict(X_scaled)

print("\nCustomer Clusters:")
print(df[['Annual Income (k$)',
          'Spending Score (1-100)', 'Cluster']].head(10))
# Step 6: Evaluate Clusters
from sklearn.metrics import silhouette_score

score = silhouette_score(X_scaled, df['Cluster'])

print("\nSilhouette Score:", score)
# Step 7: Visualize Customer Clusters

plt.figure(figsize=(8, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=df['Cluster'],
    cmap='rainbow'
)

plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segmentation using K-Means')

plt.show()