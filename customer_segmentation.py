# Customer Segmentation using KMeans
# This script performs clustering and saves the plots as image files

import matplotlib
matplotlib.use('Agg')  # forces background rendering (fixes VS Code plot issue)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# --------------------------------
# 1. Load Dataset
# --------------------------------

df = pd.read_csv("data/shopping_trends.csv")

print("First 5 rows:")
print(df.head())


# --------------------------------
# 2. Select Features
# --------------------------------

features = df[['Purchase Amount (USD)',
               'Previous Purchases',
               'Review Rating']]

print("\nSelected Features:")
print(features.head())


# --------------------------------
# 3. Scale Data
# --------------------------------

scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

print("\nScaling Completed")


# --------------------------------
# 4. Elbow Method
# --------------------------------

inertia = []

for i in range(1, 8):
    model = KMeans(n_clusters=i, random_state=42, n_init=10)
    model.fit(scaled_data)
    inertia.append(model.inertia_)

plt.figure()
plt.plot(range(1, 8), inertia)
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal Clusters")
plt.savefig("elbow.png")   # saves elbow graph
plt.close()

print("Elbow graph saved as elbow.png")


# --------------------------------
# 5. Apply KMeans (K=3)
# --------------------------------

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(scaled_data)

print("\nCluster Assignment Sample:")
print(df[['Purchase Amount (USD)',
          'Previous Purchases',
          'Review Rating',
          'Cluster']].head())


# --------------------------------
# 6. Cluster Summary
# --------------------------------

cluster_summary = df.groupby('Cluster')[[
    'Purchase Amount (USD)',
    'Previous Purchases',
    'Review Rating'
]].mean()

print("\nCluster Summary:")
print(cluster_summary)


# --------------------------------
# 7. Cluster Visualization
# --------------------------------

plt.figure()
plt.scatter(df['Previous Purchases'],
            df['Purchase Amount (USD)'],
            c=df['Cluster'])

plt.xlabel("Previous Purchases")
plt.ylabel("Purchase Amount (USD)")
plt.title("Customer Segmentation using KMeans")
plt.savefig("clusters.png")   # saves cluster graph
plt.close()

print("Cluster graph saved as clusters.png")


print("\nProject executed successfully.")
