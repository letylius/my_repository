import pandas as pd
df = pd.read_csv("sample_dataset.csv")
X = df.iloc[:, 0:3]
#Normalization 0 to 1
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled)

#Standarization median aprox=0, var=1
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled)

#Robust scaling median=0 (when we have outliers)
from sklearn.preprocessing import robust_scale
scaler = robust_scale()
X_scaled = scaler.fit_transform(X)
print(X_scaled)
