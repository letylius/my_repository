import pandas as pd
from sklearn.impute import KNNImputer
df= pd.read_csv("sample_dataset.csv")
X = df.iloc[:,0:3]
print(X)
cleaner = KNNImputer(n_neighbors=5)
cleaner.fit_transform(X)

#KKN imputer with weights
cleaner = KNNImputer(n_neighbors=10, weights='distance')
cleaner.fit_transform(X)

#column transformer

from sklearn.compose import ColumnTransformer
numerical = df.select_dtypes(exclude = ["object", "string"]).columns
categorical = df.select_dtypes(include=["object", "string"]).columns
categorical
numerical

#using column transformer to clean data

cleaner = ColumnTransformer([
    (' numerical transforer', SimpleImputer(strategy='mean'), numerical),
     ('categorical transformer', SimpleImputer(strategy='most_frequent'), categorical)
])
cleaner.fit_transform(df)


cleaner = ColumnTransformer([
    (' numerical transforer', SimpleImputer(strategy='mean'), [0,1,2]),
     ('categorical transformer', SimpleImputer(strategy='most_frequent'), categorical)
], remainder='drop')
cleaner.fit_transform(df)

#make column selector

from sklearn.compose import make_column_selector

cleaner = ColumnTransformer([
    (' numerical transforer', SimpleImputer(strategy='mean'), make_column_selector(dtype_exclude = ["object", "string"])),
     ('categorical transformer', SimpleImputer(strategy='most_frequent'), make_column_selector(dtype_include = ["object", "string"]))
], remainder='drop')
cleaner.fit_transform(df)

cleaner = ColumnTransformer([
    (' numerical transforer', KNNImputer(n_neighbors=10, weights='distance'), make_column_selector(dtype_include = ["float64"])),
     ('categorical transformer', SimpleImputer(strategy='most_frequent'), make_column_selector(dtype_exclude = ["float64"]))
], remainder='drop')
cleaner.fit_transform(df)