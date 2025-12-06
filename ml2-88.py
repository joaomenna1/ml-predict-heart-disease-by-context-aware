from scipy.stats.mstats import winsorize

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
import seaborn as sns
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

df["glucose"] = df.groupby("age_group", observed=False)["glucose"]\
                  .transform(lambda x: x.fillna(x.median()))

for col in ["cigsPerDay", "totChol", "BMI", "heartRate"]:
    df[col] = df[col].fillna(df[col].median())

df = df.drop(columns=["age_group"])

# -------------------------------------------------------
# 4. Winsorize (outliers)
# -------------------------------------------------------
cols_continuous = ["cigsPerDay","totChol","sysBP","diaBP","BMI","heartRate","glucose"]

for c in cols_continuous:
    df[c] = winsorize(df[c], limits=[0.01, 0.01])

# -------------------------------------------------------
# 5. Criar variável do Modelo 1 (Ex.: 0=repouso, 1=estresse, 2=atividade)
# -------------------------------------------------------
df["physiological_state"] = np.random.choice([0,1,2], size=len(df), p=[0.6,0.2,0.2])

# -------------------------------------------------------
# 6. Separar target
# -------------------------------------------------------
TARGET = "TenYearCHD"

# -------------------------------------------------------
# 7. Função para treinar modelo por estado fisiológico
# -------------------------------------------------------
def train_model_for_state(state_value):

    print("\n====================================")
    print(f"Treinando Modelo 2 para estado = {state_value}")
    print("====================================")

    df_state = df[df["physiological_state"] == state_value]

    X = df_state.drop(columns=[TARGET])
    y = df_state[TARGET]

    # Aplicar SMOTE na classe minoritária
    sm = SMOTE()
    X_res, y_res = sm.fit_resample(X, y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )

    # Modelo XGBoost
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        random_state=42
    )

    # Treinar
    model.fit(X_train, y_train)

    # Previsão
    y_pred = model.predict(X_test)

    # Relatório
    print(classification_report(y_test, y_pred))

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Matriz de Confusão – Estado {state_value}")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.show()

    return model

# -------------------------------------------------------
# 8. Treinar os 3 modelos
# -------------------------------------------------------
model_rest = train_model_for_state(0)
model_stress = train_model_for_state(1)
model_exercise = train_model_for_state(2)