from datetime import datetime
import os

import yaml
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from notebooks.load_data import load_data
from notebooks.model import build_model
from notebooks.results import save_run
from notebooks.preprocessing import split_features_target
def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    df_clean = load_data(config["data"]["path"])
    target = config["data"]["target"]
    if target not in df_clean.columns:
        raise ValueError(
            f"Configured target column {target!r} is missing from "
            f"{config['data']['path']!r}."
        )
    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])

    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)

    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = train_test_split(
        X, y, extras,  test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"], 
    )
    
    
    pipeline = Pipeline([
        ("model", build_model(config["model"])),
    ])

    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                        random_state=cv_config.get("random_state") if shuffle else None)
    scoring = cv_config.get("scoring", "accuracy")

    # fold scores + out-of-fold predictions (each row predicted by the fold model that did NOT train on it)
    

    pipeline.fit(X_dev, y_dev)
    report = ""
    refit = f"Final model: {config['model']['type']} refit on all {len(X_dev)} development rows."
    print(refit)
    report += "\n" + refit + "\n"

    results_dir = config.get("output", {}).get("results_dir", "results")
    predictions = pipeline.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions)
    os.makedirs(results_dir, exist_ok=True)
    prediction_path = os.path.join(
        results_dir,
        f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    predictions_df = pd.DataFrame(
        {
            "actual": y_test,
            "predicted": pd.Series(predictions, index=y_test.index),
        },
        index=y_test.index,
    )
    predictions_df.index.name = "data_row_index"
    predictions_df.to_csv(prediction_path)

    test_report = (
        f"Held-out test set: {len(X_test)} rows; excluded from training.\n"
        f"Test accuracy: {test_accuracy:.4f}\n"
        f"Predictions saved to: {prediction_path}"
    )
    print(test_report)
    print("First 10 predictions (actual, predicted):")
    print(predictions_df.head(10).to_string())
    report += "\n" + test_report + "\n"

    path = save_run(results_dir, config, report)
    print(f"Full results saved to {path}")



if __name__ == "__main__":
    main()