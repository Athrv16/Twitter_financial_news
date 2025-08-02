# main.py
from src.data_cleaning import load_and_clean_data
from src.eda import plot_label_distribution, generate_wordcloud
from src.vectorization import vectorize_text
from src.model_train import train_model
from src.evaluation import evaluate_model

def main():
    # Step 1: Load & Clean
    df = load_and_clean_data("data/train_data.csv")

    # Step 2: EDA
    plot_label_distribution(df)
    generate_wordcloud(df)

    # Step 3: Vectorize
    X, y, vectorizer = vectorize_text(df)

    # Step 4: Train
    model, X_train, X_test, y_train, y_test = train_model(X, y)

    # Step 5: Evaluate
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()
