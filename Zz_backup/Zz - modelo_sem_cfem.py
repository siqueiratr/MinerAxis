import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    classification_report
)

from catboost import CatBoostClassifier
import joblib

from config_paths import CAMINHO_MODEL

# ============================================================
# ARQUIVOS
# ============================================================

ARQUIVO_FEATURES_FINAIS = CAMINHO_MODEL / "features_final_model.parquet"
ARQUIVO_TOP_FEATURES = CAMINHO_MODEL / "melhores_features.pkl"

# ============================================================
# LISTA DE REMOÇÃO CFEM (CRÍTICA)
# ============================================================

COLUNAS_CFEM = [
    "cfem_mun_sub_total",
    "cfem_ri_sub_total",
    "cfem_uf_sub_total",
    "cfem_br_sub_total",
    "cfem_mun_sub_anos",
    "cfem_ri_sub_anos",
    "cfem_rint_sub_anos",
    "cfem_rint_sub_total",
    "cfem_ri_sub_tendencia",
    "cfem_mun_sub_ult_ano",
    "cfem_mun_sub_media_3anos",
    "cfem_mun_sub_total",
    "cfem_mun_sub_tendencia",
    "log_cfem_mun_sub_total",
    "score_cluster_mineral",
    "ratio_mun_vs_ri",
    "ratio_ri_vs_uf"
]

# ============================================================
# 1. CARREGAMENTO
# ============================================================

def carregar_features():
    print("[1/6] Carregando dados...")
    df = pd.read_parquet(ARQUIVO_FEATURES_FINAIS)

    y = df["target"]
    X = df.drop(columns=["target"])

    return X, y

# ============================================================
# 2. SPLIT TEMPORAL
# ============================================================

def split_temporal(X, y):

    print("[2/6] Criando split temporal...")

    df = X.copy()
    df["target"] = y

    # garantir tipo numérico
    df["NRAnoProcesso"] = pd.to_numeric(df["NRAnoProcesso"], errors="coerce")
    df = df[df["NRAnoProcesso"].notna()]

    df_train = df[df["NRAnoProcesso"] <= 2015].copy()
    df_test  = df[df["NRAnoProcesso"] > 2015].copy()

    X_train = df_train.drop(columns=["target"])
    y_train = df_train["target"]

    X_test = df_test.drop(columns=["target"])
    y_test  = df_test["target"]

    print(f"- Train: {len(X_train):,}")
    print(f"- Test: {len(X_test):,}")

    return X_train, X_test, y_train, y_test

# ============================================================
# 3. TREINAMENTO
# ============================================================

def treinar_modelo(X, y):

    print("[3/6] Selecionando features...")
    melhores = joblib.load(ARQUIVO_TOP_FEATURES)

    # manter só as existentes e remover CFEM
    melhores = [
        f for f in melhores
        if f in X.columns and f not in COLUNAS_CFEM
    ]

    print(f"Features finais usadas: {len(melhores)}")

    X = X[melhores]

    X_train, X_test, y_train, y_test = split_temporal(X, y)

    # identificar categóricas
    cat_features = [
        i for i, col in enumerate(X.columns)
        if X[col].dtype == "string"
    ]

    print("[4/6] Treinando CatBoost...")

    model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.03,
        depth=8,
        eval_metric="AUC",
        loss_function="Logloss",
        auto_class_weights="Balanced",
        verbose=200
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test)
    )

    print("[5/6] Avaliação...")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    resultados = {
        "AUC": roc_auc_score(y_test, y_prob),
        "F1": f1_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "ConfusionMatrix": confusion_matrix(y_test, y_pred).tolist(),
        "ClassificationReport": classification_report(y_test, y_pred)
    }

    print("\n===== RESULTADOS (SEM CFEM) =====")
    for k, v in resultados.items():
        if k != "ClassificationReport":
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    print("\nRelatório completo:\n")
    print(resultados["ClassificationReport"])

    # salvar modelo
    print("\n[6/6] Salvando modelo...")

    CAMINHO_MODEL.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CAMINHO_MODEL / "modelo_sem_cfem.pkl")

    print("✅ Modelo SEM CFEM salvo!")

    return model, resultados

# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":

    X, y = carregar_features()
    treinar_modelo(X, y)
    roc_auc_score,
    f1_score,
    recall_score,
