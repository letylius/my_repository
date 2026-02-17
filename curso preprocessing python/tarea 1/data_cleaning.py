# pip install -U scikit-learn
# pip install -U imbalanced-learn
#pip install pandas
# pip install numpy
import pandas as pd
from sklearn.impute import SimpleImputer
df= pd.read_csv("sample_dataset.csv")
#print(df.head())
print(df.columns)

print(df['area error'].value_counts())
categorical_variables = df.select_dtypes(include=['object','category','bool']).columns
numerical_variables = df.select_dtypes(exclude=['object','category','bool']).columns
print("Categorical Variables:", categorical_variables)
print("Numerical Variables:", numerical_variables)

X = df.iloc[:,0:3]
print(X)
X['mean radius'].mean()
#replace blancks with mean value
cleaner = SimpleImputer(strategy='mean')
cleaner.fit_transform(X)

cleaner = SimpleImputer(strategy='constant', fill_value=0)
cleaner.fit_transform(X)

df['area error'].isnull().sum()
X = df[['area error']]
print(X)
print(X.head())
X.value_counts()
#cleaning using the mos probable value
cleaner = SimpleImputer(strategy='most_frequent')
cleaner.fit_transform(X)


cleaner = SimpleImputer(strategy='constant', fill_value='Undefined')
cleaner.fit_transform(X)


