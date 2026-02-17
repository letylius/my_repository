import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer

X = [[1], [2], [np.nan], [3]]
cleaner = SimpleImputer()
power = PowerTransformer()

X_clean = SimpleImputer().fit_transform(X)
X_final = PowerTransformer().fit_transform(X_clean)  
X_clean
X_final

#Pipeline object
from sklearn.pipeline import make_pipeline, Pipeline
pipeline = make_pipeline(
    SimpleImputer(),
    PowerTransformer()
)
pipeline.fit_transform(X)
pipeline = Pipeline([
    ('cleaning', SimpleImputer()),
    ('power', PowerTransformer())
])
pipeline.fit_transform(X)
#changing parameters in the pipeline
pipeline.set_params(cleaning__strategy='median')
pipeline.fit_transform(X)

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder
transformer = ColumnTransformer([
    ('numerical', SimpleImputer(strategy='mean'), make_column_selector(dtype_exclude=['object'])),
    ('categorical', Pipeline([
        ('cleaner', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(sparse_output=False))
    ]), make_column_selector(dtype_include=['object']))
 ])
transformer.fit_transform(df)

cat_pipe = Pipeline([
        ('cleaner', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(sparse_output=False))
    ])

transformer = ColumnTransformer([
    ('numerical', SimpleImputer(strategy='mean'), make_column_selector(dtype_exclude=['object'])),
    ('categorical', cat_pipe, make_column_selector(dtype_include=['object']))
 ])
transformer.fit_transform(df)
transformer.set_params(numerical__strategy='constant', numerical__fill_value=0)
transformer.set_params(categorical__cleaner__strategy='', categorical__cleaner__fill_value='N')
transformer.fit_transform(df)