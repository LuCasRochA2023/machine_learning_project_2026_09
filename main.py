import yaml
from sklearn.pipeline import Pipeline
from notebooks.load_data import load_data

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    df_raw = load_data(config["data"]["path"])


if __name__ == "__main__":
    main()