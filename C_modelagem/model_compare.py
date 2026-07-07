# model_compare.py

import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from pandas.api.types import CategoricalDtype
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from config_paths import CAMINHO_MODEL, CAMINHO_TABELAS

# ============================================================
# 0. ENTRADAS E SAÍDAS
# ============================================================

# Entradas
ARQUIVO_FEATURES_FINAIS = CAMINHO_MODEL / "features_final_model.parquet"

# Saidas do treinamento e comparação
ARQUIVO_MODELOS_COMPARACAO = CAMINHO_MODEL / "modelos_comparacao.pkl"

# Tabelas de saidas
ARQUIVO_METRICAS = CAMINHO_TABELAS / "comparacao_modelos_metricas.parquet"
ARQUIVO_RANKING = CAMINHO_TABELAS / "comparacao_modelos_ranking_auc.parquet"
ARQUIVO_MATRIZ_CONFUSAO = CAMINHO_TABELAS / "comparacao_modelos_matriz_confusao.parquet"
ARQUIVO_PREDICOES = CAMINHO_TABELAS / "comparacao_modelos_predicoes.parquet"
ARQUIVO_IMPORTANCIAS = CAMINHO_TABELAS / "comparacao_modelos_importancia_features.parquet"
ARQUIVO_CALIBRACAO = CAMINHO_TABELAS / "comparacao_modelos_curva_calibracao.parquet"

# Parametros
TEST_SIZE = 0.20
CALIB_SIZE = 0.20
RANDOM_STATE = 42

COLUNAS_REMOVER = [
    "NRAnoProcesso",
    "IDFaseProcesso",
    "flag_disponibilidade"
]

N_BINS_CALIBRACAO = 10
METODO_CALIBRACAO = "isotonic"


# ============================================================
# 1. FUNÇÕES AUXILIARES
# ============================================================

def preparar_X_para_modelo(X):
    X = X.copy()

    for col in X.columns:

        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[col] = X[col].astype("int64")
            X[col] = X[col].replace(-9223372036854775808, np.nan)
            X[col] = X[col] / 10**9

        elif pd.api.types.is_timedelta64_dtype(X[col]):
            X[col] = X[col].dt.total_seconds()

        elif (
            pd.api.types.is_object_dtype(X[col])
            or pd.api.types.is_string_dtype(X[col])
            or isinstance(X[col].dtype, CategoricalDtype)
        ):
            X[col] = (
                X[col]
                .astype("string")
                .replace(["NaT", "None", "nan", "<NA>"], pd.NA)
                .fillna("NA")
            )

        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    num_cols = X.select_dtypes(include=["number"]).columns

    for col in num_cols:
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)

        if X[col].isna().any():
            mediana = X[col].median()

            if pd.isna(mediana):
                mediana = 0

            X[col] = X[col].fillna(mediana)

    return X


def corrigir_tipos_para_parquet(df):
    df = df.copy()

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string")

    return df


def encontrar_melhor_threshold(y_true, y_prob):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    if len(thresholds) == 0:
        return 0.5

    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores[:-1])

    return float(thresholds[best_idx])


def encode_categoricals_train_test_com_mapa(X_train, X_test):
    X_train_enc = X_train.copy()
    X_test_enc = X_test.copy()

    cat_maps = {}

    cat_cols = X_train_enc.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    for col in cat_cols:
        categorias = (
            X_train_enc[col]
            .astype("string")
            .fillna("NA")
            .astype("category")
        )

        mapa = {cat: code for code, cat in enumerate(categorias.cat.categories)}
        cat_maps[col] = mapa

        X_train_enc[col] = (
            X_train_enc[col]
            .astype("string")
            .fillna("NA")
            .map(mapa)
            .astype("int")
        )

        X_test_enc[col] = (
            X_test_enc[col]
            .astype("string")
            .fillna("NA")
            .map(mapa)
            .fillna(-1)
            .astype("int")
        )

    return X_train_enc, X_test_enc, cat_maps


def calcular_curva_calibracao(nome_modelo, y_true, y_prob, n_bins=10):
    df = pd.DataFrame({
        "target_real": np.asarray(y_true),
        "probabilidade": np.asarray(y_prob)
    })

    df["bin"] = pd.cut(
        df["probabilidade"],
        bins=np.linspace(0, 1, n_bins + 1),
        include_lowest=True,
        labels=False
    )

    curva = (
        df
        .groupby("bin", observed=True)
        .agg(
            prob_pred_media=("probabilidade", "mean"),
            frac_positivos=("target_real", "mean"),
            qtd_observacoes=("target_real", "size"),
            prob_min=("probabilidade", "min"),
            prob_max=("probabilidade", "max")
        )
        .reset_index()
    )

    curva["modelo"] = nome_modelo
    curva["bin"] = curva["bin"].astype(int)

    return curva[
        [
            "modelo",
            "bin",
            "prob_min",
            "prob_max",
            "prob_pred_media",
            "frac_positivos",
            "qtd_observacoes"
        ]
    ]


def criar_calibrador_prefit(modelo_base):
    if FrozenEstimator is not None:
        return CalibratedClassifierCV(
            estimator=FrozenEstimator(modelo_base),
            method=METODO_CALIBRACAO
        )

    try:
        return CalibratedClassifierCV(
            estimator=modelo_base,
            method=METODO_CALIBRACAO,
            cv="prefit"
        )
    except TypeError:
        return CalibratedClassifierCV(
            base_estimator=modelo_base,
            method=METODO_CALIBRACAO,
            cv="prefit"
        )


# ============================================================
# 2. CARREGAMENTO
# ============================================================

def carregar_features():
    print("[1/5] Carregando dados ...")

    df = pd.read_parquet(ARQUIVO_FEATURES_FINAIS)

    y = df["target"]
    X = df.drop(columns=["target"])

    X = X.drop(columns=COLUNAS_REMOVER, errors="ignore")
    X = preparar_X_para_modelo(X)

    print(f"- Features usadas: {X.shape[1]}")
    print(f"- Registros: {len(X):,}")

    return X, y


# ============================================================
# 3. SPLIT
# ============================================================

def split_aleatorio(X, y):
    print("[2/5] Criando split aleatório ...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"- Train total: {len(X_train):,}")
    print(f"- Teste final: {len(X_test):,}")

    return X_train, X_test, y_train, y_test


def split_treino_calibracao(X_train, y_train):
    X_fit, X_calib, y_fit, y_calib = train_test_split(
        X_train,
        y_train,
        test_size=CALIB_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    print(f"- Treino modelo base: {len(X_fit):,}")
    print(f"- Calibração/threshold: {len(X_calib):,}")

    return X_fit, X_calib, y_fit, y_calib


# ============================================================
# 4. AVALIAÇÃO
# ============================================================

def avaliar_modelo(
    nome_modelo,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    cat_features=None
):
    X_fit, X_calib, y_fit, y_calib = split_treino_calibracao(X_train, y_train)

    if nome_modelo == "CatBoost":
        model.fit(
            X_fit,
            y_fit,
            cat_features=cat_features,
            verbose=200
        )
    else:
        model.fit(X_fit, y_fit)

    modelo_base = model

    modelo_calibrado = criar_calibrador_prefit(modelo_base)
    modelo_calibrado.fit(X_calib, y_calib)

    y_prob_calib = modelo_calibrado.predict_proba(X_calib)[:, 1]
    best_threshold = encontrar_melhor_threshold(y_calib, y_prob_calib)

    y_prob_test = modelo_calibrado.predict_proba(X_test)[:, 1]
    y_pred_test = (y_prob_test >= best_threshold).astype(int)

    metricas = {
        "modelo": nome_modelo,
        "AUC": roc_auc_score(y_test, y_prob_test),
        "F1": f1_score(y_test, y_pred_test),
        "Recall": recall_score(y_test, y_pred_test),
        "Precision": precision_score(y_test, y_pred_test),
        "threshold": best_threshold
    }

    cm = confusion_matrix(y_test, y_pred_test)

    df_predicoes = X_test.copy()
    df_predicoes["modelo"] = nome_modelo
    df_predicoes["target_real"] = y_test.values
    df_predicoes["target_pred"] = y_pred_test
    df_predicoes["probabilidade"] = y_prob_test

    df_calibracao = calcular_curva_calibracao(
        nome_modelo=nome_modelo,
        y_true=y_test,
        y_prob=y_prob_test,
        n_bins=N_BINS_CALIBRACAO
    )

    return modelo_base, modelo_calibrado, metricas, cm, df_predicoes, df_calibracao


# ============================================================
# 5. EXPORTAÇÃO
# ============================================================

def exportar_resultados_comparacao(
    metricas,
    matrizes,
    predicoes,
    importancias,
    curvas_calibracao
):
    CAMINHO_TABELAS.mkdir(parents=True, exist_ok=True)

    df_metricas = corrigir_tipos_para_parquet(pd.DataFrame(metricas))
    df_metricas.to_parquet(ARQUIVO_METRICAS, index=False)

    df_ranking = (
        df_metricas
        .sort_values("AUC", ascending=False)
        .reset_index(drop=True)
    )
    df_ranking["ranking_auc"] = df_ranking.index + 1
    df_ranking = corrigir_tipos_para_parquet(df_ranking)
    df_ranking.to_parquet(ARQUIVO_RANKING, index=False)

    linhas_cm = []

    for modelo, cm in matrizes.items():
        linhas_cm.append({
            "modelo": modelo,
            "classe_real": 0,
            "pred_0": cm[0, 0],
            "pred_1": cm[0, 1]
        })
        linhas_cm.append({
            "modelo": modelo,
            "classe_real": 1,
            "pred_0": cm[1, 0],
            "pred_1": cm[1, 1]
        })

    df_cm = corrigir_tipos_para_parquet(pd.DataFrame(linhas_cm))
    df_cm.to_parquet(ARQUIVO_MATRIZ_CONFUSAO, index=False)

    df_predicoes = corrigir_tipos_para_parquet(
        pd.concat(predicoes, ignore_index=True)
    )
    df_predicoes.to_parquet(ARQUIVO_PREDICOES, index=False)

    if importancias:
        df_importancias = corrigir_tipos_para_parquet(
            pd.concat(importancias, ignore_index=True)
        )
        df_importancias.to_parquet(ARQUIVO_IMPORTANCIAS, index=False)

    if curvas_calibracao:
        df_calibracao = corrigir_tipos_para_parquet(
            pd.concat(curvas_calibracao, ignore_index=True)
        )
        df_calibracao.to_parquet(ARQUIVO_CALIBRACAO, index=False)

    print("✅ Tabelas exportadas com sucesso!")


# ============================================================
# 6. COMPARAÇÃO
# ============================================================

def comparar_modelos():
    X, y = carregar_features()

    X_train, X_test, y_train, y_test = split_aleatorio(X, y)

    X_train = preparar_X_para_modelo(X_train)
    X_test = preparar_X_para_modelo(X_test)

    print("[3/5] Preparando modelos ...")

    cat_features = [
        i for i, col in enumerate(X_train.columns)
        if (
            isinstance(X_train[col].dtype, CategoricalDtype)
            or pd.api.types.is_string_dtype(X_train[col])
            or pd.api.types.is_object_dtype(X_train[col])
        )
    ]

    modelos = {
        "CatBoost": CatBoostClassifier(
            iterations=1500,
            learning_rate=0.03,
            depth=8,
            eval_metric="AUC",
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=200
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            class_weight="balanced",
            num_leaves=64,
            max_depth=-1,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=800,
            class_weight="balanced_subsample",
            max_depth=None,
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }

    metricas = []
    matrizes = {}
    predicoes = []
    importancias = []
    curvas_calibracao = []

    modelos_treinados = {}

    print("[4/5] Treinando, calibrando e avaliando modelos ...")

    for nome, modelo in modelos.items():
        print(f"\n - Avaliando {nome} ...")

        cat_maps = None

        if nome in ["LightGBM", "RandomForest"]:
            X_train_model, X_test_model, cat_maps = encode_categoricals_train_test_com_mapa(
                X_train,
                X_test
            )
            cat_features_model = None

        else:
            X_train_model = X_train.copy()
            X_test_model = X_test.copy()
            cat_features_model = cat_features

        modelo_base, modelo_calibrado, met, cm, df_pred, df_calib = avaliar_modelo(
            nome_modelo=nome,
            model=modelo,
            X_train=X_train_model,
            X_test=X_test_model,
            y_train=y_train,
            y_test=y_test,
            cat_features=cat_features_model
        )

        metricas.append(met)
        matrizes[nome] = cm
        predicoes.append(df_pred)
        curvas_calibracao.append(df_calib)

        modelos_treinados[nome] = {
            "modelo": modelo_calibrado,
            "modelo_base": modelo_base,
            "threshold": met["threshold"],
            "features": list(X_train_model.columns),
            "cat_maps": cat_maps,
            "cat_features": cat_features_model,
            "tipo_modelo": nome
        }

        if hasattr(modelo_base, "feature_importances_"):
            imp = pd.DataFrame({
                "modelo": nome,
                "feature": X_train_model.columns,
                "importancia": modelo_base.feature_importances_
            })
            importancias.append(imp)

        elif nome == "CatBoost":
            imp = pd.DataFrame({
                "modelo": nome,
                "feature": X_train_model.columns,
                "importancia": modelo_base.get_feature_importance()
            })
            importancias.append(imp)

    print("\n[5/5] Comparação final:\n")

    df_resultados = pd.DataFrame(metricas)
    print(df_resultados)

    print("\nRanking por AUC:")
    print(df_resultados.sort_values("AUC", ascending=False))

    exportar_resultados_comparacao(
        metricas=metricas,
        matrizes=matrizes,
        predicoes=predicoes,
        importancias=importancias,
        curvas_calibracao=curvas_calibracao
    )

    CAMINHO_MODEL.mkdir(parents=True, exist_ok=True)

    joblib.dump(modelos_treinados, ARQUIVO_MODELOS_COMPARACAO)

    print(f"✅ Modelos treinados salvos em: {ARQUIVO_MODELOS_COMPARACAO}")

    return df_resultados


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    comparar_modelos()
