# src/data_cleaning.py
import re
import pandas as pd

def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower()
    return text

def load_and_clean_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.dropna(subset=["text", "label"], inplace=True)
    df["clean_text"] = df["text"].apply(clean_text)
    return df
