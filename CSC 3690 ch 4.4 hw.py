import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("Credit Card Customer Data.csv")
print(df.head(10))
print(df.describe())

X = df.drop(columns=["Sl_No", "Customer Key"])
X_scaled = StandardScaler().fit_transform(X)

inertias = []
for k in range(1, 11):
    inertias.append(KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled).inertia_)

plt.plot(range(1, 11), inertias, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.show()

k = 3
kmeans = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)

scaler = StandardScaler().fit(X)
centers = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=X.columns)
print(centers.round(2))