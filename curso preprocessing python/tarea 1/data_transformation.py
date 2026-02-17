from sklearn.preprocessing import PowerTransformer
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv('sample_dataset.csv').iloc[:, 0:5].dropna()
df['mean texture'].hist()
plt.show()

#vamos a hacerla simétrica
#Yeo-Jonson power transform
power = PowerTransformer()
t = power.fit_transform(df)
plt.hist(t[:,0])
plt.show()

#without standardization
power = PowerTransformer(standardize=False)
t = power.fit_transform(df)
plt.hist(t[:,0])
plt.show()

#box cox trabsformation
#only with positive features
power = PowerTransformer(method='box-cox')
t = power.fit_transform(df)
plt.hist(t[:,0])
plt.show()


#bining transform numerical to categorical
from sklearn.preprocessing import KBinsDiscretizer
print(df.head())
binner = KBinsDiscretizer(strategy='uniform', n_bins=3)
binner.fit_transform(df)
binner = KBinsDiscretizer(strategy='uniform', n_bins=5, encode='onehot-dense')
binner.fit_transform(df)
binner = KBinsDiscretizer(strategy='uniform', n_bins=5, encode='ordinal')
binner.fit_transform(df)
binner = KBinsDiscretizer(strategy='quantile', n_bins=5, encode='ordinal')
binner.fit_transform(df)
binner = KBinsDiscretizer(strategy='kmeans', n_bins=5, encode='ordinal')
binner.fit_transform(df)

#binarizer
from sklearn.preprocessing import Binarizer
import pandas as pd
converter = Binarizer(threshold=12)
converter.fit_transform(df)

#arbitary transformations with FunctionTransformer
from sklearn.preprocessing import FunctionTransformer
df = pd.read_csv('sample_dataset.csv').iloc[:, 0:3].dropna()
transformer = FunctionTransformer(np.log)
transformer.fit_transform(df)
# 2 dimensional array
transformer = FunctionTransformer(np.log, validate=True)
transformer.fit_transform(df)
#personal function
transformer = FunctionTransformer(lambda x: x*3, validate=True)
transformer.fit_transform(df)
transformer = FunctionTransformer(lambda x: x*a, validate=True, kw_args={'a':4})
transformer.fit_transform(df)

def f(x,a):
    return x*a  
transformer = FunctionTransformer(f, validate=True, kw_args={'a':4})