"""Usage: python predict.py sample_input.csv"""
import sys
import joblib
import pandas as pd
import features  # needed so the saved pipeline can find add_features

def predict(df: pd.DataFrame) -> pd.DataFrame:
    art = joblib.load("models/credit_model.joblib")
    p = art["model"].predict_proba(df[art["columns"]])[:, 1]
    return pd.DataFrame({"default_probability": p.round(4),
                         "flag_high_risk": p >= art["threshold"]}, index=df.index)

if __name__ == "__main__":
    print(predict(pd.read_csv(sys.argv[1])).to_string())
