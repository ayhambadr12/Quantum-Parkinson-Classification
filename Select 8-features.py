import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
df = pd.read_csv(url)
X = df.drop(['name', 'status'], axis=1)
y = df['status']

selector = SelectKBest(score_func=f_classif, k=8)
selector.fit(X, y)

selected_features = X.columns[selector.get_support()]
print("The 8 selected features are:", list(selected_features))