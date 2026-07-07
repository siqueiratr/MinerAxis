# analise_features_dissertacao.py
# ============================================================
# Arquivo 1/2: executa análises pesadas e salva tabelas/resultados.
# Não gera gráficos. Use graficos_features_dissertacao.py para figuras.
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from catboost import CatBoostClassifier, Pool
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import chi2, f_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import resample

from config_paths import CAMINHO_GOLD, CAMINHO_MODEL, CAMINHO_TABELAS


# ============================================================
# CONFIGURAÇÕES
# ============================================================

ARQUIVO_FEATURES = CAMINHO_GOLD / "features_final.parquet"

CAMINHO_TABELAS_FEATURES = CAMINHO_TABELAS / "analise_features"
CAMINHO_TABELAS_FEATURES.mkdir(parents=True, exist_ok=True)
CAMINHO_MODEL.mkdir(parents=True, exist_ok=True)

TOP_N = 50
TOP_GRAFICO = 25
N_BOOTSTRAPS = 30
N_PERMUTATION_REPEATS = 10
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


# ============================================================
# 1. PIPELINE DE DADOS
# ============================================================

def carregar_dados():
    return pd.read_parquet(ARQUIVO_FEATURES)


def filtrar_rotulaveis(df):
    return df[df["teve_sucesso_evento"].isin([0, 1])].copy()


def remover_targets_desnecessarios(df):
    colunas_remover = [
        "BTAtivo",
        "sucesso_lavrado", "sucesso_em_producao", "sucesso_fracasso",
        "sucesso_renunciado", "sucesso_estado_final",
        "dt_inicio_lavra", "ano_corte",
        "tem_cfem_mun_sub", "tem_cfem_ri_sub", "tem_cfem_uf_sub",
    ]
    return df.drop(columns=[c for c in colunas_remover if c in df.columns], errors="ignore")


def tratar_tipos(df):
    df = df.copy()

    for col in COLUNAS_CATEGORICAS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype("category")

    for col in df.columns:
        if str(df[col].dtype) == "category":
            continue

        valores = df[col].dropna().values
        try:
            if len(valores) > 0 and set(pd.Series(valores).astype(int)) <= {0, 1}:
                df[col] = df[col].fillna(0).astype(int)
        except Exception:
            continue

    return df


def separar_features_target(df):
    y = df["teve_sucesso_evento"].copy()
    X = df.drop(
        columns=["teve_sucesso_evento", "sucesso_rotulavel", "DSProcesso"],
        errors="ignore",
    )
    return X, y


def preparar_categoricas(X):
    X = X.copy()
    cols = X.select_dtypes(include=["category", "object", "string"]).columns
    for col in cols:
        X[col] = X[col].astype("string").fillna("NA")
    return X


def preparar_numericos(X):
    X = X.copy()
    num_cols = X.select_dtypes(include=["int", "float", "number"]).columns
    for col in num_cols:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    return X


def limpar_extremos(X):
    X = X.copy()
    num_cols = X.select_dtypes(include=["int", "float", "number"]).columns
    limite = 1e15

    for col in num_cols:
        X.loc[X[col] == float("inf"), col] = pd.NA
        X.loc[X[col] == float("-inf"), col] = pd.NA
        X.loc[X[col] > limite, col] = pd.NA
        X.loc[X[col] < -limite, col] = pd.NA

        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())

    return X


def executar_pipeline():
    print("[1/9] Carregando dados...")
    df = carregar_dados()

    print("[2/9] Filtrando registros rotuláveis...")
    df = filtrar_rotulaveis(df)

    print("[3/9] Removendo targets e variáveis com leakage...")
    df = remover_targets_desnecessarios(df)

    print("[4/9] Tratando tipos...")
    df = tratar_tipos(df)

    print("[5/9] Separando X e y...")
    X, y = separar_features_target(df)

    print("[6/9] Preparando categóricas, numéricas e extremos...")
    X = preparar_categoricas(X)
    X = preparar_numericos(X)
    X = limpar_extremos(X)

    return X, y


def obter_cat_features(X):
    return [i for i, col in enumerate(X.columns) if X[col].dtype == "string"]


# ============================================================
# 2. MODELO BASE
# ============================================================

def treinar_modelo(X, y, cat_features):
    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=8,
        eval_metric="AUC",
        verbose=False,
        random_seed=RANDOM_STATE,
    )
    model.fit(X, y, cat_features=cat_features)
    return model


# ============================================================
# 3. IMPORTÂNCIA CATBOOST + ESTATÍSTICA
# ============================================================

def importancia_catboost(model, X):
    return pd.DataFrame({
        "feature": X.columns,
        "importance_catboost": model.get_feature_importance(),
    }).sort_values("importance_catboost", ascending=False)


def importancia_estatistica(X, y):
    X_num = X.select_dtypes(include=["int", "float", "number"])
    X_cat = X.select_dtypes(include=["string"])
    resultados = []

    if not X_num.empty:
        scores, pvalues = f_classif(X_num, y)
        for col, s, p in zip(X_num.columns, scores, pvalues):
            resultados.append({
                "feature": col,
                "score_estatistico": s,
                "p_value": p,
                "tipo_teste": "ANOVA/F-test",
            })

    if not X_cat.empty:
        scaler = MinMaxScaler()
        encoded = X_cat.apply(lambda x: x.astype("category").cat.codes)
        encoded = scaler.fit_transform(encoded)
        scores, pvalues = chi2(encoded, y)
        for col, s, p in zip(X_cat.columns, scores, pvalues):
            resultados.append({
                "feature": col,
                "score_estatistico": s,
                "p_value": p,
                "tipo_teste": "Qui-quadrado",
            })

    return pd.DataFrame(resultados)


def gerar_ranking(X, y, model):
    imp_cb = importancia_catboost(model, X)
    imp_st = importancia_estatistica(X, y)

    max_cb = imp_cb["importance_catboost"].max()
    imp_cb["score_cb_norm"] = imp_cb["importance_catboost"] / max_cb if max_cb else 0

    if not imp_st.empty:
        max_st = imp_st["score_estatistico"].max()
        imp_st["score_st_norm"] = imp_st["score_estatistico"] / max_st if max_st else 0
    else:
        imp_st = pd.DataFrame(columns=["feature", "score_estatistico", "p_value", "tipo_teste", "score_st_norm"])

    ranking = imp_cb.merge(imp_st, on="feature", how="left")
    ranking["score_st_norm"] = ranking["score_st_norm"].fillna(0)
    ranking["score_estatistico"] = ranking["score_estatistico"].fillna(0)
    ranking["tipo_teste"] = ranking["tipo_teste"].fillna("Não aplicado")

    ranking["score_final"] = 0.7 * ranking["score_cb_norm"] + 0.3 * ranking["score_st_norm"]
    ranking = ranking.sort_values("score_final", ascending=False).reset_index(drop=True)
    ranking["rank_final"] = np.arange(1, len(ranking) + 1)

    ranking.to_csv(CAMINHO_TABELAS_FEATURES / "ranking_features_completo.csv", index=False, encoding="utf-8-sig")
    ranking.to_parquet(CAMINHO_TABELAS_FEATURES / "ranking_features_completo.parquet", index=False)
    return ranking


# ============================================================
# 4. SHAP VALUES
# ============================================================

def analise_shap(model, X, y, cat_features):
    print("[SHAP] Calculando valores SHAP...")
    pool = Pool(X, y, cat_features=cat_features)
    shap_values = model.get_feature_importance(pool, type="ShapValues")
    shap_matrix = shap_values[:, :-1]

    shap_df = pd.DataFrame(shap_matrix, columns=X.columns, index=X.index)
    shap_abs = shap_df.abs().mean().sort_values(ascending=False)

    tabela_shap = pd.DataFrame({
        "feature": shap_abs.index,
        "mean_abs_shap": shap_abs.values,
    })
    tabela_shap["rank_shap"] = np.arange(1, len(tabela_shap) + 1)

    tabela_shap.to_csv(CAMINHO_TABELAS_FEATURES / "shap_importance_global.csv", index=False, encoding="utf-8-sig")
    shap_df.to_parquet(CAMINHO_TABELAS_FEATURES / "shap_values_completo.parquet", index=True)

    top_features = tabela_shap.head(TOP_GRAFICO)["feature"].tolist()
    shap_long = shap_df[top_features].melt(var_name="feature", value_name="shap_value")
    shap_long.to_csv(CAMINHO_TABELAS_FEATURES / "shap_valores_top_features_long.csv", index=False, encoding="utf-8-sig")

    return shap_df, tabela_shap


# ============================================================
# 5. IMPORTÂNCIA POR CLASSE VIA SHAP
# ============================================================

def importancia_por_classe_shap(shap_df, y):
    print("[Classe] Calculando importância por classe...")
    dados = []

    for classe in sorted(y.unique()):
        idx = y[y == classe].index
        shap_classe = shap_df.loc[idx].abs().mean().sort_values(ascending=False)

        for rank, (feature, valor) in enumerate(shap_classe.items(), start=1):
            dados.append({
                "classe": classe,
                "feature": feature,
                "mean_abs_shap_classe": valor,
                "rank_classe": rank,
            })

    tabela = pd.DataFrame(dados)
    tabela.to_csv(CAMINHO_TABELAS_FEATURES / "importancia_por_classe_shap.csv", index=False, encoding="utf-8-sig")
    return tabela


# ============================================================
# 6. PERMUTATION IMPORTANCE
# ============================================================

def analise_permutation_importance(model, X, y):
    print("[Permutation] Calculando permutation importance...")
    resultado = permutation_importance(
        model,
        X,
        y,
        n_repeats=N_PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )

    tabela = pd.DataFrame({
        "feature": X.columns,
        "permutation_mean": resultado.importances_mean,
        "permutation_std": resultado.importances_std,
    }).sort_values("permutation_mean", ascending=False).reset_index(drop=True)

    tabela["rank_permutation"] = np.arange(1, len(tabela) + 1)
    tabela.to_csv(CAMINHO_TABELAS_FEATURES / "permutation_importance.csv", index=False, encoding="utf-8-sig")
    return tabela


# ============================================================
# 7. STABILITY SELECTION COM BOOTSTRAP
# ============================================================

def stability_selection_bootstrap(X, y, cat_features, top_n=TOP_N):
    print("[Bootstrap] Executando stability selection...")
    registros = []

    for b in range(N_BOOTSTRAPS):
        print(f"Bootstrap {b + 1}/{N_BOOTSTRAPS}")
        X_b, y_b = resample(
            X,
            y,
            replace=True,
            random_state=RANDOM_STATE + b,
            stratify=y,
        )

        model_b = CatBoostClassifier(
            iterations=200,
            learning_rate=0.05,
            depth=8,
            eval_metric="AUC",
            verbose=False,
            random_seed=RANDOM_STATE + b,
        )
        model_b.fit(X_b, y_b, cat_features=cat_features)

        imp = pd.DataFrame({
            "feature": X.columns,
            "importance": model_b.get_feature_importance(),
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        imp["rank_bootstrap"] = np.arange(1, len(imp) + 1)
        imp["bootstrap"] = b + 1
        imp["selecionada_top_n"] = imp["rank_bootstrap"] <= top_n
        registros.append(imp)

    boot_df = pd.concat(registros, ignore_index=True)

    estabilidade = (
        boot_df.groupby("feature")
        .agg(
            frequencia_selecao=("selecionada_top_n", "mean"),
            importancia_media=("importance", "mean"),
            importancia_dp=("importance", "std"),
            rank_medio=("rank_bootstrap", "mean"),
        )
        .reset_index()
        .sort_values(["frequencia_selecao", "importancia_media"], ascending=False)
        .reset_index(drop=True)
    )
    estabilidade["rank_estabilidade"] = np.arange(1, len(estabilidade) + 1)

    boot_df.to_csv(CAMINHO_TABELAS_FEATURES / "bootstrap_importancias_todas_iteracoes.csv", index=False, encoding="utf-8-sig")
    estabilidade.to_csv(CAMINHO_TABELAS_FEATURES / "stability_selection_bootstrap.csv", index=False, encoding="utf-8-sig")

    return estabilidade, boot_df


# ============================================================
# 8. TABELAS DERIVADAS PARA GRÁFICOS
# ============================================================

def gerar_tabela_ganho_acumulado(ranking):
    ranking_aux = ranking.sort_values("score_final", ascending=False).copy()
    ranking_aux["score_acumulado"] = ranking_aux["score_final"].cumsum()
    soma = ranking_aux["score_final"].sum()
    ranking_aux["score_acumulado_norm"] = ranking_aux["score_acumulado"] / soma if soma else 0

    saida = ranking_aux[["rank_final", "feature", "score_final", "score_acumulado_norm"]]
    saida.to_csv(CAMINHO_TABELAS_FEATURES / "ganho_acumulado_features.csv", index=False, encoding="utf-8-sig")
    return saida


# ============================================================
# 9. TABELA FINAL CONSOLIDADA
# ============================================================

def consolidar_tabelas(ranking, shap_global, permutation_df, estabilidade_df):
    tabela = ranking.merge(
        shap_global[["feature", "mean_abs_shap", "rank_shap"]],
        on="feature",
        how="left",
    )
    tabela = tabela.merge(
        permutation_df[["feature", "permutation_mean", "permutation_std", "rank_permutation"]],
        on="feature",
        how="left",
    )
    tabela = tabela.merge(
        estabilidade_df[["feature", "frequencia_selecao", "importancia_media", "importancia_dp", "rank_medio", "rank_estabilidade"]],
        on="feature",
        how="left",
    )

    tabela.to_csv(CAMINHO_TABELAS_FEATURES / "tabela_consolidada_feature_selection.csv", index=False, encoding="utf-8-sig")
    tabela.to_excel(CAMINHO_TABELAS_FEATURES / "tabela_consolidada_feature_selection.xlsx", index=False)
    tabela.to_parquet(CAMINHO_TABELAS_FEATURES / "tabela_consolidada_feature_selection.parquet", index=False)
    return tabela


# ============================================================
# EXECUÇÃO
# ============================================================

def main():
    X, y = executar_pipeline()
    cat_features = obter_cat_features(X)

    print("[7/9] Treinando modelo base...")
    model = treinar_modelo(X, y, cat_features)

    print("[8/9] Gerando ranking base...")
    ranking = gerar_ranking(X, y, model)

    melhores = ranking.head(TOP_N)["feature"].tolist()
    joblib.dump(melhores, CAMINHO_MODEL / "melhores_features_analise_dissertacao.pkl")

    shap_df, shap_global = analise_shap(model, X, y, cat_features)
    importancia_classe = importancia_por_classe_shap(shap_df, y)
    permutation_df = analise_permutation_importance(model, X, y)
    estabilidade_df, boot_df = stability_selection_bootstrap(X, y, cat_features, top_n=TOP_N)

    ganho = gerar_tabela_ganho_acumulado(ranking)
    tabela_final = consolidar_tabelas(ranking, shap_global, permutation_df, estabilidade_df)

    print("\n✅ Análise de seleção de features concluída!")
    print(f"Tabelas salvas em: {CAMINHO_TABELAS_FEATURES}")
    print("✅ Agora rode: python graficos_features_dissertacao.py")

    return {
        "ranking": ranking,
        "shap_global": shap_global,
        "importancia_classe": importancia_classe,
        "permutation": permutation_df,
        "estabilidade": estabilidade_df,
        "bootstrap": boot_df,
        "ganho_acumulado": ganho,
        "tabela_final": tabela_final,
    }


if __name__ == "__main__":
    resultados = main()
