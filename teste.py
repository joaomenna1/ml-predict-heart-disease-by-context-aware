# ================================================
# PRE-PROCESSAMENTO DO FRAMINGHAM (como você enviou)
# ================================================
import pandas as pd
import numpy as np
from scipy.stats.mstats import winsorize
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import pickle

# -------------------------------------------------------
# 1. Carregar dados
# -------------------------------------------------------
df = pd.read_csv("framingham/framingham.csv")
print("Shape inicial:", df.shape)

# -------------------------------------------------------
# 2. Remover variáveis fracas
# -------------------------------------------------------
df = df.drop(columns=["education", "BPMeds", "prevalentStroke"])
print("Após remover colunas fracas:", df.shape)

# -------------------------------------------------------
# 3. Imputação de Missing
# -------------------------------------------------------

df["age_group"] = pd.cut(df["age"], bins=[20,40,50,60,80],
                         labels=["20-40","40-50","50-60","60-80"])

df["glucose"] = (
    df.groupby("age_group", observed=False)["glucose"]
      .transform(lambda x: x.fillna(x.median()))
)

for col in ["cigsPerDay", "totChol", "BMI", "heartRate"]:
    df[col] = df[col].fillna(df[col].median())

df = df.drop(columns=["age_group"])

# -------------------------------------------------------
# 4. Winsorize para reduzir outliers extremos
# -------------------------------------------------------
cols_continuous = ["cigsPerDay","totChol","sysBP","diaBP",
                   "BMI","heartRate","glucose"]

for c in cols_continuous:
    df[c] = winsorize(df[c], limits=[0.01, 0.01])

# -------------------------------------------------------
# 5. Inserir coluna do Modelo 1 (placeholder)
#    Aqui, no futuro, você vai substituir pelas previsões reais:
#    df["physiological_state"] = classify_ppg(ppg)
# -------------------------------------------------------
df["physiological_state"] = np.random.choice(
    ["repouso","atividade_fisica","estresse"],
    size=len(df),
    p=[0.6,0.3,0.1]   # apenas distribuição aproximada
)

state_map = {"repouso":0, "atividade_fisica":1, "estresse":2}
df["physiological_state"] = df["physiological_state"].map(state_map)

# -------------------------------------------------------
# 6. Confirmar dataset pronto
# -------------------------------------------------------
print("Shape final:", df.shape)
print(df.head())

# ================================================
# TREINAR 3 MODELOS (um por estado fisiológico)
# ================================================

TARGET = "TenYearCHD"

# dicionário onde os modelos serão armazenados
models_dict = {}

for state in [0, 1, 2]:   # 0=repouso, 1=atividade, 2=estresse
    print("\n====================================")
    print(f"Treinando Modelo 2 para estado = {state}")
    print("====================================")

    df_state = df[df["physiological_state"] == state].copy()

    # separar X / y
    X = df_state.drop(columns=[TARGET])
    y = df_state[TARGET]

    # normalização
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # modelo XGBoost
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        scale_pos_weight=(len(y) - sum(y)) / sum(y)  # ajusta desbalanceamento
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred))

    # salvar modelo + scaler no dicionário
    models_dict[state] = {
        "model": model,
        "scaler": scaler,
        "state_code": state
    }

# ================================================
# SALVAR TODOS OS MODELOS EM UM ÚNICO PKL
# ================================================

with open("modelo2_all_states.pkl", "wb") as f:
    pickle.dump(models_dict, f)

print("\nModelos 2 salvos com sucesso!")
