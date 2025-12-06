import os
import pickle
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample
from scipy.signal import find_peaks, welch
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# ============================================================
#  FUNÇÕES AUXILIARES PARA ORGANIZAR O DATASET (WESAD-DaLiA)
#  DaLiA — organizar apenas PPG
#  WESAD — organizar e extrair apenas PPG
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
#  EXECUTAR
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


# ============================================================
#  FUNÇÕES — PARA EXTRARIR FEATURES 
# ============================================================
FS = 64  # Hz
def compute_bpm(ppg_window, fs=FS):
    peaks, _ = find_peaks(ppg_window, distance=fs*0.4)
    if len(peaks) < 2:
        return 0.0
    rr = np.diff(peaks) / fs
    if np.mean(rr) == 0:
        return 0.0
    return 60 / np.mean(rr)


def compute_hrv(ppg_window, fs=FS):
    peaks, _ = find_peaks(ppg_window, distance=fs*0.4)
    if len(peaks) < 3:
        return 0.0, 0.0
    rr = np.diff(peaks) / fs
    sdnn = np.std(rr)
    rmssd = np.sqrt(np.mean(np.diff(rr)**2)) if len(rr) > 1 else 0
    return float(sdnn), float(rmssd)


def compute_pi(ppg_window):
    return float(np.ptp(ppg_window))


def compute_fft_features(ppg_window, fs=FS):
    # garantir nperseg >= 32 e <= len(ppg_window)
    nperseg = max(32, len(ppg_window)//2)
    nperseg = min(nperseg, len(ppg_window)) if len(ppg_window) > 0 else 32

    try:
        f, Pxx = welch(ppg_window, fs=fs, nperseg=nperseg)
    except Exception:
        return 0.0, 0.0, 0.0

    # máscaras para bandas
    mask_lf = (f >= 0.04) & (f <= 0.15)
    mask_hf = (f >= 0.15) & (f <= 0.4)

    # usar np.nanmean com fallback para arrays vazios
    if np.any(mask_lf):
        band1_vals = Pxx[mask_lf]
        band1 = np.nanmean(band1_vals) if band1_vals.size > 0 else 0.0
    else:
        band1 = 0.0

    if np.any(mask_hf):
        band2_vals = Pxx[mask_hf]
        band2 = np.nanmean(band2_vals) if band2_vals.size > 0 else 0.0
    else:
        band2 = 0.0

    ratio = band1 / band2 if (band2 and not np.isnan(band2)) else 0.0

    # converter pra float puro (evita objetos numpy que podem gerar avisos em algumas libs)
    return float(band1), float(band2), float(ratio)



def extract_features(ppg_window):
    # Caso a janela seja plana ou inválida
    if np.std(ppg_window) == 0 or len(ppg_window) < 10:
        return {k: 0.0 for k in 
                ["mean","std","min","max","skew","kurtosis","bpm","hrv_sdnn",
                 "hrv_rmssd","pi","lf","hf","lf_hf"]}

    hrv_sdnn, hrv_rmssd = compute_hrv(ppg_window)
    lf, hf, lf_hf = compute_fft_features(ppg_window)

    return {
        "mean": float(np.mean(ppg_window)),
        "std": float(np.std(ppg_window)),
        "min": float(np.min(ppg_window)),
        "max": float(np.max(ppg_window)),
        "skew": float(skew(ppg_window)),
        "kurtosis": float(kurtosis(ppg_window)),
        "bpm": float(compute_bpm(ppg_window)),
        "hrv_sdnn": hrv_sdnn,
        "hrv_rmssd": hrv_rmssd,
        "pi": float(compute_pi(ppg_window)),
        "lf": lf,
        "hf": hf,
        "lf_hf": lf_hf
    }


# ============================================================
# SEGMENTAÇÃO
# ============================================================

WINDOW = FS * 10  # 10s
STEP = FS * 5     # 50% overlap

def segment_signal(signal, window=WINDOW, step=STEP):
    """
    Agora retorna lista de tuplas (start_index, window_array)
    Isso facilita obter o rótulo correto para cada janela.
    """
    windows = []
    if len(signal) < window:
        return windows

    start = 0
    while start + window <= len(signal):
        windows.append((start, signal[start:start + window]))
        start += step

    # opcional: incluir última janela se sobrar menos que 'window' (completa com zeros)
    if start < len(signal) and (len(signal) - start) >= (window // 2):
        last_win = signal[-window:]
        windows.append((len(signal) - window, last_win))

    return windows

# ============================================================
# CRIAÇÃO DO DATASET
# ============================================================

def build_feature_dataset(df_all):
    features_list = []
    labels_list = []

    for subj in df_all["subject"].unique():
        df_sub = df_all[df_all["subject"] == subj]

        ppg = df_sub["ppg"].values
        labels = df_sub["class"].values

        windows = segment_signal(ppg)  # agora é lista de (start, window)

        for start, w in windows:
            feats = extract_features(w)

            # slice de rótulos usando índices absolutos (start ... start+WINDOW)
            start_idx = start
            end_idx = start + WINDOW
            label_segment = labels[start_idx:end_idx]

            if len(label_segment) == 0:
                # não há rótulo — pular
                continue

            # pegar modo (rótulo mais frequente)
            window_label = pd.Series(label_segment).mode()[0]

            features_list.append(feats)
            labels_list.append(window_label)

    X = pd.DataFrame(features_list)
    y = pd.Series(labels_list, name="class")

    # Não remover janelas por completo: preencher NaNs com 0 (seguro para a maioria dos algoritmos)
    X = X.fillna(0)

    return X, y


# ============================================================
# GERAR FEATURES
# ============================================================
# print("Dataset final:", X.shape)
# print(y.value_counts())

X, y = build_feature_dataset(df_all)

# ============================================================
# 5. TREINAR MODELO
# ============================================================
sm = SMOTE()
X_bal, y_bal = sm.fit_resample(X, y)

scaler = StandardScaler()
X_bal = scaler.fit_transform(X_bal)

X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=0.2, random_state=42, stratify=y_bal
)

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=20,
    class_weight="balanced_subsample",
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42
)

rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
