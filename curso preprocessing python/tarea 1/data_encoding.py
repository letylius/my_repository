import numpy as np
from sklearn.preprocessing import OneHotEncoder

X = np.array([["A"],["A"],["B"],["C"]])
print(X)
enc = OneHotEncoder()
enc.fit_transform(X).todense()

#output with dense matrix
enc = OneHotEncoder(sparse_output=False)
enc.fit_transform(X)

#removing one dummy variable
enc = OneHotEncoder(sparse_output=False, drop='first')
enc.fit_transform(X)


X = np.array([["A"],["A"],["A"],["C"]])
enc = OneHotEncoder(sparse_output=False, drop='if_binary')
enc.fit_transform(X)

#error handling
X = np.array([["A"],["A"],["A"],["C"]])
enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
enc.fit_transform(X)
Y = np.array([["A"],["A"],["b"],["C"]])
enc.transform(Y)

X = np.array([["A","X"],["B","Y"],["C","Z"]])
enc = OneHotEncoder(sparse_output=False, categories=[["A","B","C","hola"],["Y","Z","X"]])
enc.fit_transform(X)
Y = [["hola","Z"]]
enc.transform(Y)

#Ordinal encoding
from sklearn.preprocessing import OrdinalEncoder
X = np.array([["cold"],["hot"],["hot"],["warm"]])
enc = OrdinalEncoder()
enc.fit_transform(X)

enc = OrdinalEncoder(categories=[["cold","warm","hot"]])
enc.fit_transform(X)

X = np.array([["cold","A"],["hot","B"],["hot","C"],["warm","B"]])
enc = OrdinalEncoder(categories=[["cold","warm","hot"],["A","B","C"]])
enc.fit_transform(X)

#labels incoding
from sklearn.preprocessing import LabelEncoder
y = np.array(["cold","hot","hot","warm"])
enc = LabelEncoder()
enc.fit_transform(y)
enc.inverse_transform(enc.fit_transform(y))
