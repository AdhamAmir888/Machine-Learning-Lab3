from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, clone
import numpy as np


class RandomForest(BaseEstimator, ClassifierMixin):
    def __init__(self, base_model=DecisionTreeClassifier(), n_trees=100):
        self.base_model = base_model
        self.n_trees = n_trees
        self.trees = []

    def bootstrap(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X.iloc[indices], y.iloc[indices]

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        for _ in range(self.n_trees):
            X_sample, y_sample = self.bootstrap(X, y)
            tree = clone(self.base_model)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
        return self

    def predict(self, X):
        predictions = np.zeros((self.n_trees, X.shape[0]))
        for i, tree in enumerate(self.trees):
            predictions[i] = tree.predict(X)
        
        final_predictions = np.apply_along_axis(
            lambda x: np.bincount(x.astype(int)).argmax(), axis=0, arr=predictions
        )
        return final_predictions

            
    def get_params(self, deep=True):
        return {
            "base_model": self.base_model,
            "n_trees": self.n_trees}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
    

class Bagging(BaseEstimator, ClassifierMixin):
    def __init__(self, base_model=DecisionTreeClassifier(), n_estimators=100, max_samples=0.8, max_features=0.5):
        self.base_model = base_model
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features

    def bootstrap(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, int(self.max_samples * n_samples), replace=True)
        return X.iloc[indices], y.iloc[indices]
    
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = []
        for _ in range(self.n_estimators):
            X_sample, y_sample = self.bootstrap(X, y)
            model = clone(self.base_model)
            model.fit(X_sample, y_sample)
            self.models_.append(model)
        return self

    def predict(self, X):
        predictions = np.zeros((self.n_estimators, X.shape[0]))
        for i, model in enumerate(self.models_):
            predictions[i] = model.predict(X)

        final_predictions = np.apply_along_axis(
            lambda x: np.bincount(x.astype(int)).argmax(), axis=0, arr=predictions
        )
        return final_predictions

    def get_params(self, deep=True):
        return {"base_model": self.base_model, "n_estimators": self.n_estimators, "max_samples": self.max_samples, "max_features": self.max_features}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self        

class Boosting(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.models = []
        self.init_prediction = None
    
    def fit(self, X, y):

        self.classes_ = np.unique(y)
        y = np.array(y)
        y = (y > 0).astype(int)

        p = np.mean(y)
        self.init_prediction = np.log(p / (1 - p))
        y_pred = np.full(y.shape, self.init_prediction)
        
        for _ in range(self.n_estimators):
            residuals = y - 1 / (1 + np.exp(-y_pred))
            model = DecisionTreeRegressor(max_depth=self.max_depth)
            model.fit(X, residuals)
            predictions = model.predict(X)
            y_pred += self.learning_rate * predictions
            
            self.models.append(model)
        return self


    def predict_proba(self, X):

        y_pred = np.full(X.shape[0], self.init_prediction)
        for model in self.models:
            y_pred += self.learning_rate * model.predict(X)
        proba = 1 / (1 + np.exp(-y_pred))
        return np.vstack([1 - proba, proba]).T
    
    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] > 0.5).astype(int)
    
    def get_params(self, deep = True):
        return {"n_estimators": self.n_estimators, "learning_rate": self.learning_rate, "max_depth": self.max_depth}
    
    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self