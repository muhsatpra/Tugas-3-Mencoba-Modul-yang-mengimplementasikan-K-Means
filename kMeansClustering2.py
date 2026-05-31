#%%
# Import necessary libraries
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

#%%
# Load the dataset
data = pd.read_csv('Country-data.csv')
data.head()

#%%
# Check for missing values and data types
data.info()

# %%
# menentukan variabel yang akan digunakan untuk clustering
data_x = data[['income','gdpp']]
data_x.head()

#%%
# visualisasi data sebelum clustering
plt.scatter(data_x.iloc[:, 0], data_x.iloc[:, 1])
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
kmeans.fit(x_scaled)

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
    data_x.iloc[:, 0],
    data_x.iloc[:, 1],
    c=data['cluster'],
    cmap='viridis'
)

# Titik centroid
centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)
plt.scatter(
    centroids[:, 0],   # Income
    centroids[:, 1],   # GDP per capita
    s=200,
    c='red',
    marker='X',
    label='Centroid'
)

plt.xlabel('Income')
plt.ylabel('GDP per capita')
plt.title('K-Means Clustering')
plt.legend()

plt.show()

# %%
# cek jumlah cluster yang optimal menggunakan metode Elbow
print(np.unique(kmeans.labels_))

# %%
