import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
df = pd.read_csv("sample_dataset.csv")
X = df.iloc[:, 0:10].dropna()
pca = PCA()
X_red = pca.fit_transform(X)
X_red.shape
X.shape

#dimensionality reduction
pca = PCA(n_components=5)
X_red = pca.fit_transform(X)
X_red.shape
np.corrcoef(X_red, rowvar=False)

#dimensionality reduction by variance filter
pca = PCA(n_components=0.9)
X_red = pca.fit_transform(X)
X_red.shape
np.corrcoef(X_red, rowvar=False)

#selecting the best number of components
pca = PCA()
pca.fit(X)
x = range(1, len(pca.explained_variance_ratio_ ) + 1  )
y = pca.explained_variance_ratio_
plt.bar(x,y)
plt.yscale('log')
plt.show()