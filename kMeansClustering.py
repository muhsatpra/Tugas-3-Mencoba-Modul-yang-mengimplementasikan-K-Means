#%%
# Import necessary libraries
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import seaborn as sns
from sklearn.metrics import accuracy_score

#%%
# Load the dataset
data = pd.read_csv('go_track_tracks.csv')
data.head()

#%%
# Check for missing values and data types
data.info()

#%%
# Drop the 'linha' column as it is not needed for clustering
data = data.drop(["linha"], axis=1)
data.head()

# %%
# menentukan variabel yang akan digunakan untuk clustering
data_x = data.iloc[:, 1:3]
data_x.head()

#%%
# visualisasi data sebelum clustering
plt.scatter(data.distance, data.speed, s =10, c = "red", marker = "o", alpha = 0.5)
plt.title("Data Sebelum Clustering")
plt.show()

#%%
# mengubah variabel frame menjadi array
x_array = np.array(data_x)
print(x_array)

#%%
# normalisasi data menggunakan MinMaxScaler
scaler = MinMaxScaler()
x_scaled = scaler.fit_transform(x_array)
print(x_scaled)

#%%
#membuat model KMeans dengan jumlah cluster yang diinginkan
kmeans = KMeans(n_clusters=3, random_state=42)

#%%
#melatih model KMeans dengan data 
kmeans.fit(data)

#%%
#menamukan label cluster untuk setiap data
print(kmeans.labels_)

#%%
#menambahkan label cluster ke dalam dataset
data['cluster'] = kmeans.labels_

#%%
#menampilkan dataset dengan label cluster
print(data.head())

#%%
#plot hasil clustering
plt.figure(figsize=(10, 6))
plt.scatter(
    data['id_android'],
    data['speed'],
    c=data['cluster'],
    cmap='viridis'
)

# Titik centroid
plt.scatter(
    kmeans.cluster_centers_[:, 1],   # Frequency
    kmeans.cluster_centers_[:, 2],   # Monetary
    s=200,
    c='red',
    marker='X',
    label='Centroid'
)

plt.xlabel('Frequency')
plt.ylabel('Monetary')
plt.title('K-Means Clustering')
plt.legend()

plt.show()

# %%
