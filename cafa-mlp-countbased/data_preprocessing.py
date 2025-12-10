import numpy as np
import pandas as pd
from Bio import SeqIO

import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter

train_path = '../data/Train'

def create_seq_df(data_folder: str, seq_type: str = "list"):
    train_seq_path = f'{data_folder}/Train/train_sequences.fasta'
    print(f"Read {train_seq_path}")
    train_seq = pd.DataFrame([
        {"ID": record.id.split("|")[1], "Sequence": list(record.seq) if seq_type=="list" else str(record.seq)}
        for record in SeqIO.parse(train_seq_path, format='fasta')
    ])

    print(f"Loaded Training sequence size: {len(train_seq)}")

    return train_seq

def create_term_df(data_folder):
    term_path = f'{data_folder}/Train/train_terms.tsv'
    print(f'Read {term_path}')

    train_term_df = pd.read_csv(term_path, sep='\t')
    train_term = train_term_df.groupby("EntryID", as_index=False)['term'].apply(list)

    print(f"Loaded Training sequence size: {len(train_term)}")

    return train_term

def create_train_df(seq_df: pd.DataFrame, term_df: pd.DataFrame):
    train_df = seq_df.merge(term_df, how="inner", left_on="ID", right_on="EntryID", right_index=False)
    train_df = train_df.drop(columns=["EntryID"])

    if train_df.isnull().values.any():
        print("WARNING: Data contains NaN values after merging!")
    
    print("Training dataframe size:", len(train_df))
    print(train_df.head(3))
    
    return train_df

"""
Data Analysis
1. Sequence Length Distribution - Remove statistical outliers
2. Number of GO term / Protein - Filter term with presenting threshold
"""
def seq_len_dist(seq_df: pd.DataFrame):
    seq_lengths = [len(seq) for seq in seq_df["Sequence"].to_list()]
    sns.histplot(seq_lengths, bins=50)
    plt.xlabel("Sequence Length")
    plt.ylabel("Count")
    plt.title("Distribution of Protein Sequence Lengths")
    plt.show()

def remove_seq_outliers(seq_df: pd.DataFrame, prob_keep: int = 99):
    seq_lengths = seq_df["Sequence"].apply(len)
    cutoff = np.percentile(seq_lengths, prob_keep)
    
    print(f"Removing sequences longer than {cutoff} (Top {100-prob_keep}%)")

    filtered_seq_df = seq_df[seq_lengths < cutoff].copy()

    sns.histplot(filtered_seq_df["Sequence"].apply(len), bins=100)
    plt.xlabel(f"Sequence Length (< {prob_keep}% quantile)")
    plt.ylabel("Count")
    plt.title("Protein Sequence Lengths (Outliers Removed)")
    plt.show()

    print(f"Original size: {len(seq_df)}, New size: {len(filtered_seq_df)}")
    
    return filtered_seq_df

def term_freq_dist(term_df: pd.DataFrame):
    # Number of terms that a protein have in dataset
    term_per_protein = term_df["term"].apply(len)

    allterms = [t for sub_term in term_df["term"] for t in sub_term]
    cnt = Counter(allterms)
    
    term_freq = list(cnt.values())
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sns.histplot(term_per_protein, kde=True, bins=50, ax=axes[0])
    axes[0].set_xlabel("Number of GO terms per protein")
    axes[0].set_ylabel("Count")
    axes[0].set_title("GO Terms per Protein Distribution")

    sns.histplot(term_freq, bins=100, ax=axes[1], log_scale=True)
    axes[1].set_xlabel("Frequency of GO term")
    axes[1].set_ylabel("Count")
    axes[1].set_title("GO Term Frequency Distribution")

    plt.tight_layout()
    plt.show()


def remove_term_by_freq(term_df: pd.DataFrame, freq_threshold: int = 10):
    print(f"--- Filtering terms with frequency <= {freq_threshold} ---")

    allterms = [t for sub_term in term_df["term"] for t in sub_term]
    cnt = Counter(allterms)

    valid_terms = set([l for l,count in cnt.items() if count > freq_threshold])
    print("Unique terms decrease from:", len(cnt), "to", len(valid_terms))  

    # Filtering
    def filter_row(term_list):
        return [t for t in term_list if t in valid_terms]

    filtered_term = term_df.copy()
    filtered_term["term"] = filtered_term["term"].apply(filter_row)

    n_original_proteins = len(filtered_term)
    filtered_term = filtered_term[filtered_term['term'].map(len) > 0]
    n_remaining_proteins = len(filtered_term)

    print(f"Removed {n_original_proteins - n_remaining_proteins} proteins that became empty after filtering.")
    print(f"Final DataFrame shape: {filtered_term.shape}")

    return filtered_term

"""
Preparing train-test set for MLP model
    1. For input (sequence) -> Count-based statistics
    2. For output-label (Terms) -> Binary vector
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split


def x_train_init(train_df: pd.DataFrame, char_dict: list | None):
    x_train_raw = train_df["Sequence"]
    vec = CountVectorizer(analyzer='char')

    if char_dict:
        vec.fit(char_dict)
    else:
        vec.fit(x_train_raw)

    x_train = vec.transform(x_train_raw)
    return x_train

def y_train_init(train_df: pd.DataFrame):
    y_train_raw = train_df["term"]

    labels = set([l for subl in y_train_raw for l in subl])
    mlb = MultiLabelBinarizer(classes=sorted(labels))
    y_train = mlb.fit_transform(y_train_raw)

    return y_train

def train_test_init(train_df: pd.DataFrame, test_size: float):
    X_train = x_train_init(train_df)
    Y_train = y_train_init(train_df)

    X_train_split, X_test, y_train_split, y_test = train_test_split(X_train, Y_train, test_size=test_size, random_state=42)

    print(f"Training shape: {X_train_split.shape} - {y_train_split.shape}")
    print(f"Testing shape:  {X_test.shape} - {y_test.shape}")

    return X_train_split, X_test, y_train_split, y_test


