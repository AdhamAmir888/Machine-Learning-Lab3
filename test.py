from utils import Boosting, RandomForest, Bagging
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load the data
df = pd.read_csv("D:\\HANDASA\\TERM 8\\Machine learning\\Assignments\\Lab3\\new_data.csv")
scaler_minmax = MinMaxScaler()
scaler_robust = RobustScaler()
df['waist_norm'] = scaler_minmax.fit_transform(df[['waist(cm)']])
df['triglyceride_norm'] = scaler_minmax.fit_transform(df[['triglyceride']])
df['HDL_norm'] = scaler_robust.fit_transform(df[['HDL']])
df['waist-triglyceride'] = (df['waist_norm'] + df['triglyceride_norm']) / 2





X = df[['waist-triglyceride', 'HDL_norm']]
y = df['smoking']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_sklearn = RandomForestClassifier(n_estimators=100)
rf_sklearn.fit(X_train, y_train)
pred_2 = rf_sklearn.predict(X_test)
print(f"Sklearn RF accuracy: {accuracy_score(y_test, pred_2)}")

rf = RandomForest(n_trees=100)
rf.fit(X_train, y_train)
pred_1 = rf.predict(X_test)
print(f"Custom RF accuracy: {accuracy_score(y_test, pred_1)}")


bagging_sklearn = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100)
bagging_sklearn.fit(X_train, y_train)
pred_4 = bagging_sklearn.predict(X_test)
print(f"Sklearn Bagging accuracy: {accuracy_score(y_test, pred_4)}")

bagging = Bagging(n_estimators=100)
bagging.fit(X_train, y_train)
pred_3 = bagging.predict(X_test)
print(f"Custom Bagging accuracy: {accuracy_score(y_test, pred_3)}")

boosting_sklearn = GradientBoostingClassifier(learning_rate=0.1, n_estimators=100, max_depth=3)
boosting_sklearn.fit(X_train, y_train)
pred_5 = boosting_sklearn.predict(X_test)
print(f"Sklearn Boosting accuracy: {accuracy_score(y_test, pred_5)}")

boosting =Boosting(max_depth=3,n_estimators=100)
boosting.fit(X_train, y_train)
pred_6 = boosting.predict(X_test)
print(f"Custom Boosting accuracy: {accuracy_score(y_test, pred_6)}")
