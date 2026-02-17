#Numerical feature selection module, numerical target
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression, f_classif,mutual_info_classif, mutual_info_regression,chi2

df = pd.read_csv("sample_dataset.csv")
X = df.iloc[:, 0:11].dropna()

X_features = X.iloc[:, 0:10]
y_target = X.iloc[:, 10]

print(X_features.head)
print(y_target.head())

#correlation using F statistic
selector = SelectKBest(score_func=f_regression, k=5)
selector.fit(X_features, y_target)
selector.transform(X_features)

selector.get_support()
X_features.columns[selector.get_support()]

#correlation using Mutual information
selector = SelectKBest(score_func=mutual_info_regression, k=5)
selector.fit(X_features, y_target)
selector.transform(X_features)

selector.get_support()
X_features.columns[selector.get_support()]

#ANOVA Numerical feature selection module, cateogrical target
selector = SelectKBest(score_func=f_classif, k=5)
selector.fit(X_features, y_target)
selector.transform(X_features)

selector.get_support()
X_features.columns[selector.get_support()]
#mutual information Numerical feature selection module, cateogrical target
selector = SelectKBest(score_func=mutual_info_classif, k=5)
df = df.loc[:, ['mean radius','mean texture','mean perimeter',
                'mean area','mean smoothness','mean compactness',
                'mean concavity','mean concave points',
                'mean symmetry','mean fractal dimension','target']].dropna()
                    
X_features = df.iloc[:, 0:10]
y_target = df.iloc[:, 10]

selector.fit(X_features, y_target)
selector.transform(X_features)

selector.get_support()
X_features.columns[selector.get_support()]

# Categorial feature selection module, categorical target
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
df = pd.read_csv("sample_dataset_bins.csv")
df

df['radius error'] = pd.cut(df['radius error'], 10)
                
X_features = df.iloc[:, 0:10]
y_target = df.iloc[:, -1]

X = OrdinalEncoder().fit_transform(X_features)
X
y = LabelEncoder().fit_transform(y_target)
y
selector = SelectKBest(lambda X,y: mutual_info_regression(X,y, discrete_features=True), k=5)  
selector.fit_transform(X, y_target)


# Categorial feature selection module, Categorical target
from sklearn.preprocessing import OrdinalEncoder
df = pd.read_csv("sample_dataset_bins.csv")
df
                
X_features = df.iloc[:, 0:10]
y = df['radius error']

X = OrdinalEncoder().fit_transform(X_features)
X
y= LabelEncoder().fit_transform(y)
y
selector = SelectKBest(lambda X,y: mutual_info_regression(X,y, discrete_features=True), k=5)  
selector.fit_transform(X, y)

#Chi square categorical feature and categorical target
selector = SelectKBest(chi2, k=5)  
selector.fit_transform(X, y)4

#Feature important according to model
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import  RandomForestClassifier



df = pd.read_csv("sample_dataset.csv")
df.columns
df = df.loc[:, ['mean radius', 'mean texture', 'mean perimeter', 'mean area',
       'mean smoothness', 'mean compactness', 'mean concavity',
       'mean concave points', 'mean symmetry', 'mean fractal dimension',
       'target']].dropna()
  
X = df.iloc[:, 0:10].dropna()
y_target = df.iloc[:, -1]

model = RandomForestClassifier(random_state=0)
selector = SelectFromModel(model)
selector.fit_transform(X, y_target)
selector.estimator_.feature_importances_

selector = SelectFromModel(model, threshold='mean')
selector.fit_transform(X, y_target)
selector.estimator_.feature_importances_
