# src/eda.py
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

def plot_label_distribution(df):
    sns.countplot(x='label', data=df)
    plt.title("Label Distribution")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()

def generate_wordcloud(df):
    text = " ".join(df["clean_text"])
    wc = WordCloud(background_color='white', width=800, height=400).generate(text)
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title("Word Cloud of Financial Tweets")
    plt.show()
