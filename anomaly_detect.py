# Detect unusual transactions or activities

#K-Means Based Detection
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Transaction Data
# [Amount, Time, Balance]
X = np.array([
    [100, 10, 5000],
    [150, 12, 5200],
    [200, 15, 4800],
    [120, 11, 5100],
    [180, 14, 4900],
    [10000, 2, 300]   # Suspicious
])

# Scale data (VERY IMPORTANT)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply KMeans
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_scaled)

labels = kmeans.labels_

print("Cluster Labels:", labels)

# Detect Unusual Transactions
# Distance from centroid
distances = kmeans.transform(X_scaled)

# Take minimum distance to any cluster
min_distance = np.min(distances, axis=1)

# Set threshold (example: top 20% farthest points)
threshold = np.percentile(min_distance, 80)

anomalies = min_distance > threshold

for i, is_anomaly in enumerate(anomalies):
    if is_anomaly:
        print(f"Transaction {i+1} is Unusual")

# Visualize
plt.scatter(X[:,0], X[:,2], c=labels)
plt.xlabel("Amount")
plt.ylabel("Balance")
plt.title("Transaction Clusters")
plt.show()