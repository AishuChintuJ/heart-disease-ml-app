
import joblib
from src.preprocess import load_data, split_data
from src.train import get_models, train_model, tune_random_forest
from src.evaluate import evaluate_model, plot_roc

def main():
    data = load_data("data/heart.csv")
    X_train, X_test, y_train, y_test = split_data(data)

    models = get_models()
    trained_models = {}

    for name, model in models.items():
        trained_model = train_model(model, X_train, y_train)
        evaluate_model(trained_model, X_test, y_test, name)
        trained_models[name] = trained_model

    print("\nTuning Random Forest...")
    best_model = tune_random_forest(X_train, y_train)

    print("Best Parameters:", best_model.best_params_)
    evaluate_model(best_model, X_test, y_test, "Tuned Random Forest")
    plot_roc(best_model, X_test, y_test)

    joblib.dump(best_model.best_estimator_, "model/heart_model.pkl")
    print("\nModel saved successfully!")

if __name__ == "__main__":
    main()
