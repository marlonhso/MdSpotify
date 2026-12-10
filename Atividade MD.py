import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, roc_auc_score, average_precision_score, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.inspection import permutation_importance

# Reprodutibilidade
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")

# Carregar a base completa do Kaggle
df_raw = pd.read_csv("dataset.csv")  # Ajuste o caminho se necessário
if "Unnamed: 0" in df_raw.columns:
    df_raw = df_raw.drop(columns=["Unnamed: 0"])

# Filtrar os 5 gêneros escolhidos
GENEROS = ["pagode", "samba", "sertanejo", "reggaeton", "electro"]
df = df_raw[df_raw["track_genre"].isin(GENEROS)].copy()

print(f"Base completa: {df_raw.shape} | Base filtrada (5 gêneros): {df.shape}")
print(df["track_genre"].value_counts())

# 1. Valores ausentes e estatísticas descritivas
print("Valores ausentes:\n", df.isnull().sum()[df.isnull().sum() > 0])
display(df.describe().T[["mean", "std", "min", "50%", "max"]])

# 2. Investigação da armadilha: faixas duplicadas (mesmo track_id)
duplicadas_total = df["track_id"].duplicated().sum()
generos_por_track = df.groupby("track_id")["track_genre"].nunique()
em_multiplos_generos = (generos_por_track > 1).sum()

print(f"Linhas com track_id repetido: {duplicadas_total}")
print(f"Músicas que aparecem em mais de 1 dos 5 gêneros: {em_multiplos_generos}")

# 3. Visualizações obrigatórias (exemplos de 4 gráficos ricos)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Gráfico 1: Distribuição de acousticness por gênero (separa samba/pagode de electro)
sns.boxplot(data=df, x="track_genre", y="acousticness", ax=axes[0, 0])
axes[0, 0].set_title("Acousticness por Gênero")

# Gráfico 2: Distribuição de danceability vs energy (dispersão por gênero)
sns.scatterplot(data=df.sample(min(1500, len(df)), random_state=RANDOM_STATE),
                x="danceability", y="energy", hue="track_genre", alpha=0.6, ax=axes[0, 1])
axes[0, 1].set_title("Danceability vs. Energy")

# Gráfico 3: Distribuição de popularidade (justificativa do corte da Tarefa B)
sns.histplot(data=df, x="popularity", bins=30, kde=True, ax=axes[1, 0])
axes[1, 0].axvline(70, color="red", linestyle="--", label="Corte Hit (70)")
axes[1, 0].set_title("Distribuição de Popularidade")
axes[1, 0].legend()

# Gráfico 4: Mapa de correlação das variáveis numéricas
num_cols_eda = ["danceability", "energy", "loudness", "speechiness",
                "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "popularity"]
sns.heatmap(df[num_cols_eda].corr(), cmap="coolwarm", center=0, ax=axes[1, 1])
axes[1, 1].set_title("Correlação entre Características de Áudio")

plt.tight_layout()
plt.show()