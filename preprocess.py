import re
import pandas as pd
#updated code to make sure all the dependencies align with each other 

def clean_text(text: str) -> str:
    """
    Clean a single tweet string.
    Steps: lowercase, remove URLs, mentions, hashtag symbols,
    non-alphabetic chars, and extra whitespace.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)       # remove URLs
    text = re.sub(r"@\w+", "", text)                  # remove @mentions
    text = re.sub(r"#", "", text)                     # strip # but keep word
    text = re.sub(r"[^a-z\s]", "", text)              # keep only letters
    text = re.sub(r"\s+", " ", text).strip()          # collapse whitespace
    return text


def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load a CSV, clean the text column, fill missing keyword/location,
    and return the cleaned DataFrame.
    """
    df = pd.read_csv(path)

    # Fill missing optional columns
    df["keyword"] = df["keyword"].fillna("")
    df["location"] = df["location"].fillna("")

    # Clean tweet text
    df["cleaned_text"] = df["text"].apply(clean_text)

    # Extra features
    df["text_length"] = df["cleaned_text"].apply(len)
    df["has_keyword"] = df["keyword"].apply(lambda k: 1 if k != "" else 0)

    return df


if __name__ == "__main__":
    # Quick sanity check
    df = load_and_clean("train.csv")
    print(df[["text", "cleaned_text", "target"]].head(10))
    print(f"\nShape: {df.shape}")
    print(f"Nulls in cleaned_text: {df['cleaned_text'].isna().sum()}")
    print(f"Class balance:\n{df['target'].value_counts()}")