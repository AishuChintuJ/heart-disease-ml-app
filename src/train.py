
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

def get_models():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(probability=True)
    }
    return models

def train_model(model, X_train, y_train):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    return pipeline

def tune_random_forest(X_train, y_train):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier())
    ])

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 5, 10]
    }

    grid = GridSearchCV(pipeline, param_grid, cv=5)
    grid.fit(X_train, y_train)

    return grid
