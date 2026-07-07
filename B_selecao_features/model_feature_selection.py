import pandas as pd
import numpy as np
import joblib

from catboost import CatBoostClassifier

from config_paths import CAMINHO_GOLD, CAMINHO_MODEL


# ============================================================
# ARQUIVOS
# ============================================================

ARQUIVO_FEATURES = CAMINHO_GOLD / "features_final.parquet"

ARQUIVO_TOP_FEATURES = CAMINHO_MODEL / "melhores_features.pkl"
ARQUIVO_FEATURES_TREINO = CAMINHO_MODEL / "features_final_model.parquet"
ARQUIVO_FEATURES_PRED = CAMINHO_MODEL / "features_predicao.parquet"
ARQ_RANK_FEATURES = CAMINHO_MODEL / "ranking_features.parquet"


# ============================================================
# CONFIG
# ============================================================

TARGET = "teve_sucesso_evento"
COL_ROTULAVEL = "sucesso_rotulavel"
COL_ATIVO = "BTAtivo"

TOP_N_FEATURES = 50
RANDOM_STATE = 42

COLUNAS_CATEGORICAS = [
    "id_top1_mun", "id_top2_mun", "id_top3_mun",
    "id_top1_sub", "id_top2_sub", "id_top3_sub", "id_top4_sub", "id_top5_sub",
    "id_top1_sub_grupo", "id_top2_sub_grupo", "id_top3_sub_grupo",
    "IDFaseProcesso",
    "solo_1", "solo_2", "solo_3",
    "Titular_Requerente",
    "id_regiao_imediata", "id_regiao_intermediaria",
    "uf",
]

COLUNAS_REMOVER = [
    "BTAtivo",

    # leakage de sucesso
    "sucesso_lavrado",
    "sucesso_em_producao",
    "sucesso_fracasso",
    "sucesso_renunciado",
    "sucesso_estado_final",

    # datas / cortes
    "dt_inicio_lavra",
    "ano_corte",
    "data_corte",

    # licenciamento
    "licenca_ambiental_instalacao",
    "licenca_ambiental_operacao",
    "licenca_ambiental",

    # Indicadao do modelo
    "NRAnoProcesso",
    "IDFaseProcesso",
    "flag_disponibilidade",

    # possíveis leakages
    "suspensao_lavra",
    'qt_suspensoes_lavra',
    'prorrogacao_inicio_lavra',
    "tem_cfem_mun_sub",
    # "tem_cfem_ri_sub",
    # "tem_cfem_uf_sub",
]


# ============================================================
# 1. CARGA
# ============================================================

def carregar_dados():
    print("[1] Carregando arquivo de features...")
    return pd.read_parquet(ARQUIVO_FEATURES)


# ============================================================
# 2. LIMPEZA BASE
# ============================================================

def filtrar_rotulaveis(df):
    print("[2] Filtrando apenas linhas com valor 1...")
    return df[df[COL_ROTULAVEL] == 1].copy()


def remover_targets_desnecessarios(df):
    cols = [c for c in COLUNAS_REMOVER if c in df.columns]
    return df.drop(columns=cols, errors="ignore")


def separar_features_target(df):
    if TARGET not in df.columns:
        raise ValueError(f"Coluna target não encontrada: {TARGET}")

    y = df[TARGET].astype(int)

    X = df.drop(
        columns=[
            TARGET,
            COL_ROTULAVEL,
            "DSProcesso",
        ],
        errors="ignore"
    )

    return X, y


# ============================================================
# 3. PREPROCESSAMENTO
# ============================================================

def tratar_tipos(df):
    df = df.copy()

    for col in COLUNAS_CATEGORICAS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype("category")

    return df


def preparar_categoricas(X):
    X = X.copy()

    cat_cols = X.select_dtypes(
        include=["category", "object", "string"]
    ).columns.tolist()

    for col in cat_cols:
        X[col] = X[col].astype("string").fillna("NA")

    return X


def preparar_numericos(X):
    X = X.copy()

    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()

    for col in num_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)

        mediana = X[col].median()

        if pd.isna(mediana):
            mediana = 0

        X[col] = X[col].fillna(mediana)

    return X


def limpar_extremos(X):
    X = X.copy()

    LIMITE = 1e15
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    for col in num_cols:
        X.loc[X[col] > LIMITE, col] = np.nan
        X.loc[X[col] < -LIMITE, col] = np.nan

        mediana = X[col].median()

        if pd.isna(mediana):
            mediana = 0

        X[col] = X[col].fillna(mediana)

    return X


def pipeline_processamento(X):
    X = tratar_tipos(X)
    X = preparar_categoricas(X)
    X = preparar_numericos(X)
    X = limpar_extremos(X)

    return X


# ============================================================
# 4. SELEÇÃO DE FEATURES
# ============================================================

def obter_colunas_categoricas_modelo(X):
    cat_cols = X.select_dtypes(
        include=["category", "object", "string"]
    ).columns.tolist()

    return cat_cols


def selecionar_melhores_features(X, y):
    print("[3] Treinando CatBoost para ranking de features...")

    cat_cols = obter_colunas_categoricas_modelo(X)

    modelo = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False
    )

    modelo.fit(
        X,
        y,
        cat_features=cat_cols
    )

    importancias = modelo.get_feature_importance()

    ranking = pd.DataFrame({
        "feature": X.columns,
        "importancia_catboost": importancias
    })

    ranking = ranking.sort_values(
        by="importancia_catboost",
        ascending=False
    ).reset_index(drop=True)

    ranking["rank"] = ranking.index + 1

    n_features = min(TOP_N_FEATURES, len(ranking))

    melhores = ranking.head(n_features)["feature"].tolist()

    print(f"[4] Selecionadas TOP {n_features} features.")

    return melhores, ranking


# ============================================================
# 5. SALVAR SAÍDAS
# ============================================================

def salvar_ranking_features(ranking):
    ranking.to_parquet(ARQ_RANK_FEATURES, index=False)
    print(f"✅ Ranking salvo em: {ARQ_RANK_FEATURES}")


def salvar_melhores_features(melhores):
    joblib.dump(melhores, ARQUIVO_TOP_FEATURES)
    print(f"✅ Melhores features salvas em: {ARQUIVO_TOP_FEATURES}")


def salvar_features_treino(X, y, melhores):
    print("[5] Salvando base de treino...")

    df_treino = X[melhores].copy()
    df_treino["target"] = y.values

    df_treino.to_parquet(ARQUIVO_FEATURES_TREINO, index=False)

    print(f"✅ Features de treino salvas em: {ARQUIVO_FEATURES_TREINO}")
    print(f"   Linhas: {df_treino.shape[0]}")
    print(f"   Colunas: {df_treino.shape[1]}")


def salvar_features_predicao(df_original, melhores):
    print("[6] Preparando base de predição...")

    if COL_ATIVO not in df_original.columns:
        raise ValueError(f"Coluna obrigatória não encontrada: {COL_ATIVO}")

    print("[PRED] Filtrando BTAtivo == 'S'...")
    df_pred = df_original[df_original[COL_ATIVO] == "S"].copy()

    print("[PRED] Removendo targets e leakage...")
    df_pred = remover_targets_desnecessarios(df_pred)

    # --------------------------
    # ✅ SALVAR COLUNAS AUXILIARES
    # --------------------------
    print("[PRED] Separando colunas auxiliares...")
    col_aux = df_original.loc[df_pred.index, ["DSProcesso", TARGET]].copy()

    print("[PRED] Removendo colunas auxiliares do X...")
    X_pred = df_pred.drop(
        columns=[
            COL_ROTULAVEL,
            "DSProcesso",   # remove antes do pipeline
            TARGET          # remove antes do pipeline
        ],
        errors="ignore"
    )

    print("[PRED] Aplicando pipeline...")
    X_pred = pipeline_processamento(X_pred)

    print("[PRED] Garantindo mesmas colunas do treino...")
    X_pred = X_pred.reindex(columns=melhores, fill_value=0)

    # --------------------------
    # ✅ JUNTAR DE VOLTA
    # --------------------------
    print("[PRED] Juntando colunas auxiliares...")
    df_final = pd.concat([col_aux, X_pred], axis=1)

    df_final.to_parquet(ARQUIVO_FEATURES_PRED, index=False)

    print(f"✅ Features de predição salvas em: {ARQUIVO_FEATURES_PRED}")
    print(f"   Linhas: {df_final.shape[0]}")
    print(f"   Colunas: {df_final.shape[1]}")


# ============================================================
# 6. EXECUÇÃO
# ============================================================

if __name__ == "__main__":

    CAMINHO_MODEL.mkdir(parents=True, exist_ok=True)

    df_original = carregar_dados()

    # --------------------------
    # TREINO
    # --------------------------

    df_treino = filtrar_rotulaveis(df_original.copy())

    print("[TREINO] Removendo targets desnecessários e leakages...")
    df_treino = remover_targets_desnecessarios(df_treino)

    print("[TREINO] Separando X e y...")
    X, y = separar_features_target(df_treino)

    print("[TREINO] Aplicando pipeline...")
    X_proc = pipeline_processamento(X)

    melhores, ranking = selecionar_melhores_features(X_proc, y)

    salvar_ranking_features(ranking)
    salvar_melhores_features(melhores)
    salvar_features_treino(X_proc, y, melhores)

    # --------------------------
    # PREDIÇÃO
    # --------------------------

    salvar_features_predicao(df_original, melhores)

    print("\n✅ Processo finalizado com sucesso!")