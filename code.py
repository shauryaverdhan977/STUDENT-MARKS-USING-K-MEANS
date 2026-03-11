import pandas as pd
from sklearn.cluster import KMeans

# Sample dataset
data = {
    "Marks": [35, 40, 45, 50, 55, 60, 65, 70, 80, 90]
}

df = pd.DataFrame(data)

# K-Means model (3 groups: Low, Medium, High)
kmeans = KMeans(n_clusters=3, random_state=42)

# Fit model
df["Cluster"] = kmeans.fit_predict(df[["Marks"]])

print(df)