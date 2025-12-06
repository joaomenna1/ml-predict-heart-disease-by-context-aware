import os
import pickle
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample

# ============================================================
# 1. FUNÇÕES AUXILIARES
# ============================================================

def load_pickle(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            return pickle.load(f, encoding="latin1")


def bandpass_filter(signal, low, high, fs, order=3):
    b, a = butter(order, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, signal)


# ============================================================
# 2. WESAD — organizar e extrair apenas PPG
# ============================================================

def load_wesad(base_path):
    subjects = []
    for root, _, files in os.walk(base_path):
        for f in files:
            if f.endswith(".pkl"):
                path = os.path.join(root, f)
                print("Carregando WESAD:", path)
                subjects.append(load_pickle(path))
    return subjects


def wesad_to_df(subj):
    ppg = subj["signal"]["wrist"]["BVP"].flatten()
    labels = subj["label"]

    N = len(ppg)
    labels = resample(labels, N)
    labels = np.round(labels).astype(int)

    ppg_filt = bandpass_filter(ppg, 0.5, 5, 64)

    df = pd.DataFrame({
        "subject": subj["subject"],
        "ppg": ppg_filt,
        "label": labels,
    })
    return df


def map_wesad(df):
    df = df[df["label"].isin([1,2])]
    df["class"] = df["label"].map({
        1: "repouso",
        2: "estresse"
    })
    return df


# ============================================================
# 3. DaLiA — organizar apenas PPG
# ============================================================

def load_dalia(base_path):
    subjects = []
    for root, _, files in os.walk(base_path):
        for f in files:
            if f.endswith(".pkl"):
                path = os.path.join(root, f)
                print("Carregando DaLiA:", path)
                subjects.append(load_pickle(path))
    return subjects


def dalia_to_df(subj):
    ppg = subj["signal"]["wrist"]["BVP"].flatten()
    labels = subj["label"]
    N = len(ppg)

    labels = resample(labels, N)
    labels = np.round(labels).astype(int)

    ppg_filt = bandpass_filter(ppg, 0.5, 5, 64)

    df = pd.DataFrame({
        "subject": subj["subject"],
        "ppg": ppg_filt,
        "label": labels,
    })
    return df


def map_dalia(df):
    df = df[df["label"] != 0]
    df["class"] = df["label"].map({
        1: "repouso", 2: "repouso", 3: "repouso",
        4: "atividade_fisica",
        5: "atividade_fisica",
        6: "atividade_fisica",
        7: "atividade_fisica",
    })
    return df


# ============================================================
# 4. EXECUTAR
# ============================================================

path_wesad = "wesad/"        # coloque o caminho da pasta WESAD
path_dalia = "dalia/"        # coloque o caminho da pasta DaLiA

wesad_raw = load_wesad(path_wesad)
dalia_raw = load_dalia(path_dalia)

wesad_df = pd.concat([map_wesad(wesad_to_df(s)) for s in wesad_raw], ignore_index=True)
dalia_df = pd.concat([map_dalia(dalia_to_df(s)) for s in dalia_raw], ignore_index=True)

# Dataset final (somente PPG)
df_all = pd.concat([
    wesad_df[["subject","ppg","class"]],
    dalia_df[["subject","ppg","class"]]
], ignore_index=True)

print(df_all.head())
print(df_all["class"].value_counts())
