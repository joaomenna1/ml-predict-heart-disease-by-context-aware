# =========================================================
# 1. CARREGAR DATASET
# =========================================================
df = pd.read_csv("framingham/framingham.csv")
print("Shape inicial:", df.shape)
# print(df.head())
# print(df.isna().sum())


# =========================================================
# 2. REMOVER COLUNAS POUCO ÚTEIS
# =========================================================
df_clean = df.copy()
df_clean = df_clean.drop(columns=["education", "glucose"], errors="ignore")


# =========================================================
# 3. PREENCHER VARIÁVEIS BINÁRIAS COM 0
# =========================================================
binary_cols = ["BPMeds"]
df_clean[binary_cols] = df_clean[binary_cols].fillna(0)


# =========================================================
# 4. CORRIGIR VALORES DE FUMANTES
# =========================================================

# Não fumantes → 0 cigarros
df_clean.loc[df_clean["currentSmoker"] == 0, "cigsPerDay"] = \
    df_clean.loc[df_clean["currentSmoker"] == 0, "cigsPerDay"].fillna(0)

# Fumantes com NA → média dos fumantes
mean_cigs = df_clean.loc[df_clean["currentSmoker"] == 1, "cigsPerDay"].mean()
df_clean.loc[df_clean["currentSmoker"] == 1, "cigsPerDay"] = \
    df_clean.loc[df_clean["currentSmoker"] == 1, "cigsPerDay"].fillna(mean_cigs)


# =========================================================
# 5. REMOVER LINHAS CLÍNICAS IMPORTANTES COM NA
# =========================================================
df_clean = df_clean.dropna(subset=["totChol", "BMI", "heartRate"])


# =========================================================
# 6. REMOVER OUTLIERS FISIOLÓGICOS
# =========================================================
df_clean = df_clean[
    (df_clean["sysBP"] >= 70) & (df_clean["sysBP"] <= 250) &
    (df_clean["diaBP"] >= 40) & (df_clean["diaBP"] <= 150) &
    (df_clean["BMI"] >= 10) & (df_clean["BMI"] <= 70) &
    (df_clean["heartRate"] >= 30) & (df_clean["heartRate"] <= 200)
]


# =========================================================
# 7. MOSTRAR RESULTADO FINAL
# =========================================================
print("Shape final:", df_clean.shape)
print(df_clean.head())
print(df_clean.isna().sum())


# =========================================================
# 8. SALVAR DATASET LIMPO
# =========================================================
df_clean.to_csv("framingham/framingham_clean.csv", index=False)
print("Arquivo salvo em framingham/framingham_clean.csv")
