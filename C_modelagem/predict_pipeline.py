# predict_pipeline.py

import joblib
from datetime import datetime
import pandas as pd
import numpy as np

from config_paths import CAMINHO_MODEL, CAMINHO_TABELAS, CAMINHO_OUTPUT


# ============================================================
# 0. ENTRADAS E SAÍDAS
# ============================================================

ARQUIVO_INPUT = CAMINHO_MODEL / "features_predicao.parquet"
ARQUIVO_MODELOS = CAMINHO_MODEL / "modelos_comparacao.pkl"

# base final deve ir para CAMINHO_OUTPUT
ARQUIVO_BASE_COMPLETA = CAMINHO_OUTPUT / "predicoes_base_completa.parquet"

# tabelas analíticas para gráficos
ARQUIVO_RESUMO_GERAL = CAMINHO_TABELAS / "predicoes_resumo_geral.parquet"
ARQUIVO_RESUMO_MODELOS = CAMINHO_TABELAS / "predicoes_resumo_modelos.parquet"
ARQUIVO_RESUMO_ENSEMBLE = CAMINHO_TABELAS / "predicoes_resumo_ensemble.parquet"
ARQUIVO_FAIXAS_PROB = CAMINHO_TABELAS / "predicoes_faixas_probabilidade.parquet"
ARQUIVO_CRUZAMENTO = CAMINHO_TABELAS / "predicoes_cruzamento_target_ensemble.parquet"
ARQUIVO_STATS_PROB = CAMINHO_TABELAS / "predicoes_estatisticas_probabilidades.parquet"


# ============================================================
# 1. CARREGAR MODELOS
# ============================================================

def carregar_modelos():
    print("[1/6] Carregando modelos...")
    return joblib.load(ARQUIVO_MODELOS)


# ============================================================
# 2. PRÉ-PROCESSAMENTO
# ============================================================

def preprocessar_para_modelo(df, artefato):
    df = df.copy()

    features = artefato["features"]
    cat_maps = artefato["cat_maps"]
    tipo_modelo = artefato["tipo_modelo"]

    for col in features:
        if col not in df.columns:
            df[col] = None

    X = df[features].copy()

    for col in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[col] = X[col].astype("int64")
            X[col] = X[col].replace(-9223372036854775808, np.nan)
            X[col] = X[col] / 10**9

        elif pd.api.types.is_timedelta64_dtype(X[col]):
            X[col] = X[col].dt.total_seconds()

    if tipo_modelo in ["LightGBM", "RandomForest"]:

        if cat_maps:
            for col, mapa in cat_maps.items():
                if col in X.columns:
                    X[col] = (
                        X[col]
                        .astype("string")
                        .fillna("NA")
                        .map(mapa)
                        .fillna(-1)
                        .astype("int")
                    )

        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            X[col] = X[col].replace([np.inf, -np.inf], np.nan)

            if X[col].isna().any():
                mediana = X[col].median()
                if pd.isna(mediana):
                    mediana = 0
                X[col] = X[col].fillna(mediana)

    else:  # CatBoost
        cat_cols = X.select_dtypes(
            include=["object", "string", "category"]
        ).columns

        for col in cat_cols:
            X[col] = (
                X[col]
                .astype("string")
                .replace(["NaT", "None", "nan", "<NA>"], pd.NA)
                .fillna("NA")
            )

        num_cols = X.select_dtypes(include=["number"]).columns

        for col in num_cols:
            X[col] = X[col].replace([np.inf, -np.inf], np.nan)

            if X[col].isna().any():
                mediana = X[col].median()
                if pd.isna(mediana):
                    mediana = 0
                X[col] = X[col].fillna(mediana)

    return X


# ============================================================
# 3. PREVISÃO
# ============================================================

def prever_com_todos_modelos(df_novos):
    modelos = carregar_modelos()

    df_saida = df_novos.copy()

    for nome, artefato in modelos.items():
        print(f"[2/6] Prevendo com {nome}...")

        modelo = artefato["modelo"]
        threshold = artefato["threshold"]

        X = preprocessar_para_modelo(df_novos, artefato)

        prob = modelo.predict_proba(X)[:, 1]
        pred = (prob >= threshold).astype(int)

        nome_fmt = nome.lower().replace(" ", "_")

        df_saida[f"prob_{nome_fmt}"] = prob
        df_saida[f"classe_{nome_fmt}"] = pred

    return df_saida


# ============================================================
# 4. ENSEMBLE
# ============================================================

def adicionar_ensemble(df):
    df = df.copy()

    prob_cols = [
        c for c in df.columns
        if c.startswith("prob_") and c != "prob_media"
    ]

    classe_cols = [
        c for c in df.columns
        if c.startswith("classe_") and c != "classe_ensemble"
    ]

    df["prob_media"] = df[prob_cols].mean(axis=1)
    df["votos"] = df[classe_cols].sum(axis=1)
    df["classe_ensemble"] = (df["votos"] >= 2).astype(int)

    return df


# ============================================================
# 5. TABELAS ANALÍTICAS
# ============================================================

def gerar_tabelas_analiticas(df):
    df = df.copy()

    prob_cols = [
        c for c in df.columns
        if c.startswith("prob_")
    ]

    classe_cols = [
        c for c in df.columns
        if c.startswith("classe_")
    ]

    # ----------------------------
    # resumo geral
    # ----------------------------
    resumo_geral = pd.DataFrame({
        "metrica": [
            "total_registros",
            "total_ja_sucesso_target_1",
            "total_elegiveis_predicao_target_0",
            "total_previstos_modelo",
            "total_nao_previstos_modelo",
            "total_classe_ensemble_1",
            "total_classe_ensemble_0",
            "media_prob_ensemble",
            "mediana_prob_ensemble",
            "max_prob_ensemble",
            "min_prob_ensemble",
        ],
        "valor": [
            len(df),
            int((df["target"] == 1).sum()),
            int((df["target"] == 0).sum()),
            int((df["foi_previsto"] == 1).sum()),
            int((df["foi_previsto"] == 0).sum()),
            int((df["classe_ensemble"] == 1).sum()),
            int((df["classe_ensemble"] == 0).sum()),
            df["prob_media"].mean(),
            df["prob_media"].median(),
            df["prob_media"].max(),
            df["prob_media"].min(),
        ]
    })

    # ----------------------------
    # resumo por modelo
    # ----------------------------
    linhas_modelos = []

    for classe_col in classe_cols:
        modelo = classe_col.replace("classe_", "")
        prob_col = f"prob_{modelo}"

        if prob_col not in df.columns:
            continue

        base_modelo = df[df["foi_previsto"] == 1].copy()

        linhas_modelos.append({
            "modelo": modelo,
            "classe_0": int((base_modelo[classe_col] == 0).sum()),
            "classe_1": int((base_modelo[classe_col] == 1).sum()),
            "percentual_classe_1": float((base_modelo[classe_col] == 1).mean()),
            "prob_media": float(base_modelo[prob_col].mean()),
            "prob_mediana": float(base_modelo[prob_col].median()),
            "prob_min": float(base_modelo[prob_col].min()),
            "prob_max": float(base_modelo[prob_col].max()),
        })

    resumo_modelos = pd.DataFrame(linhas_modelos)

    # ----------------------------
    # resumo ensemble
    # ----------------------------
    resumo_ensemble = (
        df[df["foi_previsto"] == 1]
        .groupby(["classe_ensemble", "votos"], dropna=False)
        .agg(
            quantidade=("classe_ensemble", "size"),
            prob_media=("prob_media", "mean"),
            prob_mediana=("prob_media", "median"),
            prob_min=("prob_media", "min"),
            prob_max=("prob_media", "max"),
        )
        .reset_index()
    )

    # ----------------------------
    # faixas de probabilidade
    # ----------------------------
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]

    df["faixa_prob_media"] = pd.cut(
        df["prob_media"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    faixas_prob = (
        df[df["foi_previsto"] == 1]
        .groupby(["faixa_prob_media", "classe_ensemble"], dropna=False)
        .agg(
            quantidade=("prob_media", "size"),
            prob_media=("prob_media", "mean")
        )
        .reset_index()
    )

    # ----------------------------
    # cruzamento target x previsão
    # ----------------------------
    cruzamento = (
        df.groupby(["target", "foi_previsto", "classe_ensemble"], dropna=False)
        .agg(
            quantidade=("target", "size"),
            prob_media=("prob_media", "mean"),
            votos_media=("votos", "mean"),
        )
        .reset_index()
    )

    # ----------------------------
    # estatísticas das probabilidades
    # ----------------------------
    stats_prob = []

    for col in prob_cols:
        modelo = col.replace("prob_", "")

        base = df[df["foi_previsto"] == 1]

        stats_prob.append({
            "modelo": modelo,
            "media": base[col].mean(),
            "mediana": base[col].median(),
            "desvio_padrao": base[col].std(),
            "min": base[col].min(),
            "p25": base[col].quantile(0.25),
            "p50": base[col].quantile(0.50),
            "p75": base[col].quantile(0.75),
            "max": base[col].max(),
        })

    stats_prob = pd.DataFrame(stats_prob)

    return {
        "resumo_geral": resumo_geral,
        "resumo_modelos": resumo_modelos,
        "resumo_ensemble": resumo_ensemble,
        "faixas_prob": faixas_prob,
        "cruzamento": cruzamento,
        "stats_prob": stats_prob,
    }


# ============================================================
# 6. EXPORTAÇÃO
# ============================================================

def exportar(df):
    print("[5/6] Exportando resultados...")

    CAMINHO_OUTPUT.mkdir(parents=True, exist_ok=True)
    CAMINHO_TABELAS.mkdir(parents=True, exist_ok=True)

    # base final no CAMINHO_OUTPUT
    df.to_parquet(ARQUIVO_BASE_COMPLETA, index=False)

    tabelas = gerar_tabelas_analiticas(df)

    tabelas["resumo_geral"].to_parquet(
        ARQUIVO_RESUMO_GERAL,
        index=False
    )

    tabelas["resumo_modelos"].to_parquet(
        ARQUIVO_RESUMO_MODELOS,
        index=False
    )

    tabelas["resumo_ensemble"].to_parquet(
        ARQUIVO_RESUMO_ENSEMBLE,
        index=False
    )

    tabelas["faixas_prob"].to_parquet(
        ARQUIVO_FAIXAS_PROB,
        index=False
    )

    tabelas["cruzamento"].to_parquet(
        ARQUIVO_CRUZAMENTO,
        index=False
    )

    tabelas["stats_prob"].to_parquet(
        ARQUIVO_STATS_PROB,
        index=False
    )

    print("✅ Exportação concluída!")
    print(f"Base completa salva em: {ARQUIVO_BASE_COMPLETA}")


# ============================================================
# 7. EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    print("Carregando dataset...")

    df = pd.read_parquet(ARQUIVO_INPUT)

    df["target"] = pd.to_numeric(
        df["teve_sucesso_evento"],
        errors="coerce"
    )

    print("Separando base...")

    df_predizer = df[df["target"] == 0].copy()
    df_ja_sucesso = df[df["target"] == 1].copy()

    print(f"Processos para prever: {len(df_predizer)}")
    print(f"Já com sucesso: {len(df_ja_sucesso)}")

    df_previsto = prever_com_todos_modelos(df_predizer)
    df_previsto = adicionar_ensemble(df_previsto)

    df_previsto["foi_previsto"] = 1
    df_ja_sucesso["foi_previsto"] = 0

    # preencher colunas de previsão na base já sucesso
    colunas_pred = [
        c for c in df_previsto.columns
        if c.startswith("prob_")
        or c.startswith("classe_")
        or c in ["votos", "prob_media", "classe_ensemble"]
    ]

    for col in colunas_pred:
        if col not in df_ja_sucesso.columns:
            df_ja_sucesso[col] = np.nan

    df_final = pd.concat(
        [df_previsto, df_ja_sucesso],
        ignore_index=True
    )

    exportar(df_final)

    print("[6/6] Pipeline finalizado!")

    colunas_exemplo = [
        c for c in [
            "DSProcesso",
            "target",
            "prob_catboost",
            "classe_catboost",
            "prob_lightgbm",
            "classe_lightgbm",
            "prob_randomforest",
            "classe_randomforest",
            "prob_media",
            "votos",
            "classe_ensemble",
            "foi_previsto",
        ]
        if c in df_final.columns
    ]

    print("\nExemplo:")
    print(df_final[colunas_exemplo].head())