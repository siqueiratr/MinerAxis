import numpy as np
import pandas as pd
from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER

# ============================================================
# Arquivos de entrada
# ============================================================

ARQ_CFEM = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"
ARQ_MUNICIPIOS = CAMINHO_BRONZE / "municipios.parquet"
ARQ_SUBSTANCIAS = CAMINHO_BRONZE / "substancia.parquet"


# ============================================================
# Arquivos de saída
# ============================================================

ARQ_SAIDA_MAPA_SUB = CAMINHO_SILVER / "substancia_mapa_grupo.parquet"
ARQ_SAIDA_DIM_SUB_GRUPO = CAMINHO_SILVER / "dim_substancia_grupo.parquet"
ARQ_SAIDA_MUN_SUB = CAMINHO_SILVER / "cfem_feat_mun_sub.parquet"
ARQ_SAIDA_MUN = CAMINHO_SILVER / "cfem_feat_mun.parquet"
ARQ_SAIDA_GEO_SUB = CAMINHO_SILVER / "cfem_feat_geo_sub.parquet"


# ============================================================
# Utilitários
# ============================================================

def log_etapa(atual: int, total: int, descricao: str) -> None:
    print(f"[{atual}/{total}] {descricao} ...")


def validar_colunas(df: pd.DataFrame, colunas_obrigatorias: list[str], nome_arquivo: str) -> None:
    faltantes = [col for col in colunas_obrigatorias if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"No arquivo '{nome_arquivo}' faltam as colunas obrigatórias: {faltantes}"
        )


def converter_int_nullable(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    for col in colunas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def converter_float(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    for col in colunas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def salvar_parquet(df: pd.DataFrame, caminho) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(caminho, index=False)


def calcular_tendencia_serie(
    grupo: pd.DataFrame,
    col_ano: str = "ano",
    col_valor: str = "cfem",
) -> float:
    base = grupo[[col_ano, col_valor]].dropna().sort_values(col_ano)

    if len(base) < 2:
        return np.nan

    x = base[col_ano].to_numpy(dtype=float)
    y = base[col_valor].to_numpy(dtype=float)

    if np.allclose(y, y[0]):
        return 0.0

    return float(np.polyfit(x, y, 1)[0])


def calcular_media_ultimos_3_anos(
    grupo: pd.DataFrame,
    col_ano: str = "ano",
    col_valor: str = "cfem",
) -> float:
    base = grupo[[col_ano, col_valor]].dropna().sort_values(col_ano)
    if base.empty:
        return np.nan
    return float(base.tail(3)[col_valor].mean())


def calcular_valor_ultimo_ano(
    grupo: pd.DataFrame,
    col_ano: str = "ano",
    col_valor: str = "cfem",
) -> float:
    base = grupo[[col_ano, col_valor]].dropna().sort_values(col_ano)
    if base.empty:
        return np.nan
    return float(base.iloc[-1][col_valor])


def calcular_indice_shannon(valores: pd.Series) -> float:
    s = pd.to_numeric(valores, errors="coerce").fillna(0)
    total = s.sum()

    if total <= 0:
        return 0.0

    p = s[s > 0] / total
    if p.empty:
        return 0.0

    return float(-(p * np.log(p)).sum())


def preencher_zero_colunas(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    for col in colunas:
        if col in df.columns:
            if pd.api.types.is_integer_dtype(df[col]):
                df[col] = df[col].fillna(0).astype("Int64")
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def garantir_chave_unica(df: pd.DataFrame, colunas_chave: list[str], nome_df: str) -> None:
    qtd_linhas = len(df)
    qtd_unicas = df[colunas_chave].drop_duplicates().shape[0]
    if qtd_linhas != qtd_unicas:
        raise ValueError(
            f"O dataframe '{nome_df}' não está único na chave {colunas_chave}. "
            f"Linhas: {qtd_linhas:,} | chaves únicas: {qtd_unicas:,}"
        )


# ============================================================
# Padronização
# ============================================================

def padronizar_cfem(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Município_Código": "id_mun",
        "Ano": "ano",
        "Substância": "nm_substancia",
        "IDSubstancia": "id_sub",
        "TipoDistribuição": "tipo_distribuicao",
        "TipoAfetamento": "tipo_afetamento",
        "CFEM_Distribuido": "cfem",
    }

    cols_para_renomear = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=cols_para_renomear)

    df = converter_int_nullable(df, ["id_mun", "ano", "id_sub"])
    df = converter_float(df, ["cfem"])

    if "nm_substancia" in df.columns:
        df["nm_substancia"] = df["nm_substancia"].astype("string").str.strip()

    if "tipo_distribuicao" in df.columns:
        df["tipo_distribuicao"] = df["tipo_distribuicao"].astype("string").str.strip()

    if "tipo_afetamento" in df.columns:
        df["tipo_afetamento"] = df["tipo_afetamento"].astype("string").str.strip()

    return df


def padronizar_municipios(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Município_Código": "id_mun",
        "Município_Nome": "nm_municipio",
        "Regiao_Imediata_Código": "id_regiao_imediata",
        "Regiao_Imediata_Nome": "nm_regiao_imediata",
        "Regiao_Intermediaria_Código": "id_regiao_intermediaria",
        "Regiao_Intermediaria_Nome": "nm_regiao_intermediaria",
        "UF": "uf",
        "UF_Nome": "nm_uf",
        "Regiao_Brasil": "regiao_brasil",
        "Regiao_Brasil_Sigla": "regiao_brasil_sigla",
    }

    cols_para_renomear = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=cols_para_renomear)

    df = converter_int_nullable(
        df, ["id_mun", "id_regiao_imediata", "id_regiao_intermediaria"]
    )

    if "uf" in df.columns:
        df["uf"] = df["uf"].astype("string").str.strip()

    return df


def padronizar_substancias(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "IDSubstancia": "id_sub",
        "NMSubstancia": "nm_substancia",
    }

    cols_para_renomear = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=cols_para_renomear)

    df = converter_int_nullable(df, ["id_sub"])

    if "nm_substancia" in df.columns:
        df["nm_substancia"] = df["nm_substancia"].astype("string").str.strip()

    return df


# ============================================================
# Leitura
# ============================================================

def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_cfem = pd.read_parquet(ARQ_CFEM)
    df_municipios = pd.read_parquet(ARQ_MUNICIPIOS)
    df_substancias = pd.read_parquet(ARQ_SUBSTANCIAS)

    df_cfem = padronizar_cfem(df_cfem)
    df_municipios = padronizar_municipios(df_municipios)
    df_substancias = padronizar_substancias(df_substancias)

    validar_colunas(df_cfem, ["id_mun", "ano", "id_sub", "cfem"], ARQ_CFEM.name)
    validar_colunas(
        df_municipios,
        ["id_mun", "id_regiao_imediata", "id_regiao_intermediaria", "uf"],
        ARQ_MUNICIPIOS.name,
    )
    validar_colunas(df_substancias, ["id_sub", "nm_substancia"], ARQ_SUBSTANCIAS.name)

    return df_cfem, df_municipios, df_substancias


# ============================================================
# Mapa de substâncias -> grupo ANM
# ============================================================

def construir_mapa_substancias(df_substancias: pd.DataFrame) -> pd.DataFrame:
    """
    Regra ANM adotada:
    - código do grupo termina em 00
    - variações são 01, 02, 03, ...
    Ex.: 100401, 100402, 100403 -> grupo 100400
    """
    df = (
        df_substancias[["id_sub", "nm_substancia"]]
        .dropna(subset=["id_sub"])
        .drop_duplicates(subset=["id_sub"])
        .copy()
    )

    df["id_sub"] = pd.to_numeric(df["id_sub"], errors="coerce").astype("Int64")
    df["sufixo_sub"] = (df["id_sub"] % 100).astype("Int64")
    df["id_sub_grupo_calc"] = ((df["id_sub"] // 100) * 100).astype("Int64")

    grupos = (
        df[df["sufixo_sub"] == 0][["id_sub", "nm_substancia"]]
        .rename(columns={
            "id_sub": "id_sub_grupo_calc",
            "nm_substancia": "nm_substancia_grupo",
        })
        .copy()
    )

    mapa = df.merge(grupos, on="id_sub_grupo_calc", how="left")

    # fallback: se não existir a linha xx00 no catálogo,
    # a própria substância vira seu grupo
    mask_sem_grupo = mapa["nm_substancia_grupo"].isna()
    mapa.loc[mask_sem_grupo, "id_sub_grupo_calc"] = mapa.loc[mask_sem_grupo, "id_sub"]
    mapa.loc[mask_sem_grupo, "nm_substancia_grupo"] = mapa.loc[mask_sem_grupo, "nm_substancia"]

    mapa = mapa.rename(columns={"id_sub_grupo_calc": "id_sub_grupo"})

    mapa["flag_eh_grupo"] = (mapa["sufixo_sub"] == 0).astype("int8")
    mapa["flag_variacao_do_grupo"] = (mapa["id_sub"] != mapa["id_sub_grupo"]).astype("int8")

    mapa = mapa[
        [
            "id_sub",
            "nm_substancia",
            "id_sub_grupo",
            "nm_substancia_grupo",
            "flag_eh_grupo",
            "flag_variacao_do_grupo",
        ]
    ].copy()

    mapa = converter_int_nullable(mapa, ["id_sub", "id_sub_grupo"])
    garantir_chave_unica(mapa, ["id_sub"], "mapa_substancias")

    return mapa.sort_values(["id_sub"]).reset_index(drop=True)


def criar_dim_substancia_grupo(mapa_substancias: pd.DataFrame) -> pd.DataFrame:
    df = (
        mapa_substancias[["id_sub_grupo", "nm_substancia_grupo"]]
        .drop_duplicates()
        .rename(columns={
            "id_sub_grupo": "id_sub_grupo",
            "nm_substancia_grupo": "nm_substancia_grupo",
        })
        .copy()
    )

    df = converter_int_nullable(df, ["id_sub_grupo"])
    garantir_chave_unica(df, ["id_sub_grupo"], "dim_substancia_grupo")

    return df.sort_values(["id_sub_grupo"]).reset_index(drop=True)


# ============================================================
# Padronização da CFEM para grupo
# ============================================================

def padronizar_cfem_para_grupo(
    df_cfem: pd.DataFrame,
    mapa_substancias: pd.DataFrame,
) -> pd.DataFrame:
    """
    Mantém:
    - id_sub = substância original
    Cria:
    - id_sub_grupo = grupo ANM
    - nm_substancia_grupo = nome do grupo
    """
    df = df_cfem.copy()

    if "nm_substancia" not in df.columns:
        df["nm_substancia"] = pd.NA

    mapa_merge = mapa_substancias[
        ["id_sub", "id_sub_grupo", "nm_substancia_grupo"]
    ].copy()

    df = df.merge(mapa_merge, on="id_sub", how="left")

    # fallback se alguma substância da CFEM não estiver no catálogo
    df["id_sub_grupo"] = df["id_sub_grupo"].fillna(
        ((pd.to_numeric(df["id_sub"], errors="coerce") // 100) * 100)
    )
    df["id_sub_grupo"] = pd.to_numeric(df["id_sub_grupo"], errors="coerce").astype("Int64")

    df["nm_substancia_grupo"] = df["nm_substancia_grupo"].fillna(df["nm_substancia"])

    df = converter_int_nullable(df, ["id_sub", "id_sub_grupo"])

    if "nm_substancia" in df.columns:
        df["nm_substancia"] = df["nm_substancia"].astype("string").str.strip()

    if "nm_substancia_grupo" in df.columns:
        df["nm_substancia_grupo"] = df["nm_substancia_grupo"].astype("string").str.strip()

    return df


def consolidar_cfem_grupo(df_cfem: pd.DataFrame) -> pd.DataFrame:
    """
    Consolida a CFEM no nível do grupo:
    1 linha por (id_mun, ano, id_sub_grupo)
    """
    base = (
        df_cfem
        .groupby(["id_mun", "ano", "id_sub_grupo"], as_index=False, dropna=False)
        .agg(
            cfem=("cfem", "sum"),
            nm_substancia_grupo=("nm_substancia_grupo", "first"),
        )
        .copy()
    )

    base = converter_int_nullable(base, ["id_mun", "ano", "id_sub_grupo"])
    base = converter_float(base, ["cfem"])

    if "nm_substancia_grupo" in base.columns:
        base["nm_substancia_grupo"] = base["nm_substancia_grupo"].astype("string").str.strip()

    return base


# ============================================================
# Base enriquecida com geografia
# ============================================================

def construir_cfem_geo(df_cfem: pd.DataFrame, df_municipios: pd.DataFrame) -> pd.DataFrame:
    colunas_geo = ["id_mun", "id_regiao_imediata", "id_regiao_intermediaria", "uf"]

    df_geo = df_municipios[colunas_geo].drop_duplicates(subset=["id_mun"]).copy()

    df_cfem_geo = df_cfem.merge(df_geo, on="id_mun", how="left")
    df_cfem_geo = df_cfem_geo.dropna(subset=["id_mun", "ano", "id_sub_grupo"]).copy()
    df_cfem_geo["cfem"] = pd.to_numeric(df_cfem_geo["cfem"], errors="coerce").astype("float64")

    return df_cfem_geo


# ============================================================
# Features município + grupo de substância
# ============================================================

def criar_feat_mun_sub(df_cfem_geo: pd.DataFrame) -> pd.DataFrame:
    df_mun_sub_ano = (
        df_cfem_geo
        .groupby(["id_mun", "id_sub_grupo", "ano"], as_index=False, dropna=False)["cfem"]
        .sum()
    )

    positivos = df_mun_sub_ano[df_mun_sub_ano["cfem"] > 0].copy()

    feat_mun_sub = (
        df_mun_sub_ano
        .groupby(["id_mun", "id_sub_grupo"], as_index=False, dropna=False)
        .agg(
            val_hist_tot_cfem_mun_sub=("cfem", "sum"),
            val_max_ano_cfem_mun_sub=("cfem", "max"),
        )
    )

    feat_mun_sub_pos = (
        positivos
        .groupby(["id_mun", "id_sub_grupo"], as_index=False, dropna=False)
        .agg(
            n_anos_pos_cfem_mun_sub=("ano", "nunique"),
            ano_ini_cfem_mun_sub=("ano", "min"),
            ano_fim_cfem_mun_sub=("ano", "max"),
        )
    )

    feat_mun_sub_extra = (
        df_mun_sub_ano
        .groupby(["id_mun", "id_sub_grupo"], dropna=False)
        .apply(
            lambda g: pd.Series({
                "val_ult_ano_cfem_mun_sub": calcular_valor_ultimo_ano(g),
                "med_ult_3a_cfem_mun_sub": calcular_media_ultimos_3_anos(g),
                "tend_hist_cfem_mun_sub": calcular_tendencia_serie(g),
            })
        )
        .reset_index()
    )

    rank_base = (
        df_cfem_geo
        .groupby(["id_mun", "id_sub_grupo"], as_index=False, dropna=False)
        .agg(val_hist_cfem_mun_sub=("cfem", "sum"))
        .sort_values(
            ["id_mun", "val_hist_cfem_mun_sub", "id_sub_grupo"],
            ascending=[True, False, True],
        )
        .copy()
    )

    rank_base["rank_sub_mun"] = (
        rank_base
        .groupby("id_mun", dropna=False)["val_hist_cfem_mun_sub"]
        .rank(method="first", ascending=False)
        .astype("Int64")
    )

    rank_base["flag_sub_top5_mun"] = (rank_base["rank_sub_mun"] <= 5).astype("int8")

    feat_rel_sub_mun = rank_base[
        ["id_mun", "id_sub_grupo", "flag_sub_top5_mun", "rank_sub_mun"]
    ].copy()

    df_feat = (
        feat_mun_sub
        .merge(feat_mun_sub_pos, on=["id_mun", "id_sub_grupo"], how="left")
        .merge(feat_mun_sub_extra, on=["id_mun", "id_sub_grupo"], how="left")
        .merge(feat_rel_sub_mun, on=["id_mun", "id_sub_grupo"], how="left")
    )

    df_feat = converter_int_nullable(
        df_feat,
        [
            "id_mun",
            "id_sub_grupo",
            "n_anos_pos_cfem_mun_sub",
            "ano_ini_cfem_mun_sub",
            "ano_fim_cfem_mun_sub",
            "rank_sub_mun",
        ],
    )

    df_feat = converter_float(
        df_feat,
        [
            "val_hist_tot_cfem_mun_sub",
            "val_max_ano_cfem_mun_sub",
            "val_ult_ano_cfem_mun_sub",
            "med_ult_3a_cfem_mun_sub",
            "tend_hist_cfem_mun_sub",
        ],
    )

    df_feat["flag_sub_top5_mun"] = (
        pd.to_numeric(df_feat["flag_sub_top5_mun"], errors="coerce")
        .fillna(0)
        .astype("int8")
    )

    df_feat["tp_substancia_nivel"] = "GRUPO_ANM"

    garantir_chave_unica(df_feat, ["id_mun", "id_sub_grupo"], "feat_mun_sub")

    return df_feat


# ============================================================
# Features município (todos os municípios, inclusive zerados)
# ============================================================

def criar_feat_mun(df_cfem_geo: pd.DataFrame, df_municipios: pd.DataFrame) -> pd.DataFrame:
    todos_muns = df_municipios[["id_mun"]].drop_duplicates().copy()

    df_mun_ano = (
        df_cfem_geo
        .groupby(["id_mun", "ano"], as_index=False, dropna=False)["cfem"]
        .sum()
    )

    positivos_mun_ano = df_mun_ano[df_mun_ano["cfem"] > 0].copy()

    feat_mun = (
        df_cfem_geo
        .groupby("id_mun", as_index=False, dropna=False)
        .agg(val_hist_tot_cfem_mun=("cfem", "sum"))
    )

    feat_n_subs = (
        df_cfem_geo[df_cfem_geo["cfem"] > 0]
        .groupby("id_mun", as_index=False, dropna=False)
        .agg(n_subs_cfem_mun=("id_sub_grupo", "nunique"))
    )

    feat_n_anos = (
        positivos_mun_ano
        .groupby("id_mun", as_index=False, dropna=False)
        .agg(n_anos_pos_cfem_mun=("ano", "nunique"))
    )

    hist_mun_sub = (
        df_cfem_geo
        .groupby(["id_mun", "id_sub_grupo"], as_index=False, dropna=False)
        .agg(cfem_hist=("cfem", "sum"))
    )

    feat_div = (
        hist_mun_sub
        .groupby("id_mun", dropna=False)
        .apply(lambda g: pd.Series({"idx_div_subs_cfem_mun": calcular_indice_shannon(g["cfem_hist"])}))
        .reset_index()
    )

    top5_base = hist_mun_sub.sort_values(
        ["id_mun", "cfem_hist", "id_sub_grupo"],
        ascending=[True, False, True],
    ).copy()

    top5_base["rank_sub_mun"] = (
        top5_base
        .groupby("id_mun", dropna=False)["cfem_hist"]
        .rank(method="first", ascending=False)
        .astype("Int64")
    )

    top5 = top5_base[top5_base["rank_sub_mun"] <= 5].copy()
    top5["rank_str"] = top5["rank_sub_mun"].astype("string")

    pivot_id = (
        top5
        .pivot(index="id_mun", columns="rank_str", values="id_sub_grupo")
        .rename(columns={
            "1": "id_top1_sub_grupo_mun",
            "2": "id_top2_sub_grupo_mun",
            "3": "id_top3_sub_grupo_mun",
            "4": "id_top4_sub_grupo_mun",
            "5": "id_top5_sub_grupo_mun",
        })
        .reset_index()
    )

    pivot_val = (
        top5
        .pivot(index="id_mun", columns="rank_str", values="cfem_hist")
        .rename(columns={
            "1": "val_top1_cfem_mun",
            "2": "val_top2_cfem_mun",
            "3": "val_top3_cfem_mun",
            "4": "val_top4_cfem_mun",
            "5": "val_top5_cfem_mun",
        })
        .reset_index()
    )

    feat_top5 = pivot_id.merge(pivot_val, on="id_mun", how="outer")

    df_feat = (
        todos_muns
        .merge(feat_mun, on="id_mun", how="left")
        .merge(feat_n_subs, on="id_mun", how="left")
        .merge(feat_n_anos, on="id_mun", how="left")
        .merge(feat_div, on="id_mun", how="left")
        .merge(feat_top5, on="id_mun", how="left")
    )

    df_feat = converter_int_nullable(
        df_feat,
        [
            "id_mun",
            "n_subs_cfem_mun",
            "n_anos_pos_cfem_mun",
            "id_top1_sub_grupo_mun",
            "id_top2_sub_grupo_mun",
            "id_top3_sub_grupo_mun",
            "id_top4_sub_grupo_mun",
            "id_top5_sub_grupo_mun",
        ],
    )

    df_feat = converter_float(
        df_feat,
        [
            "val_hist_tot_cfem_mun",
            "idx_div_subs_cfem_mun",
            "val_top1_cfem_mun",
            "val_top2_cfem_mun",
            "val_top3_cfem_mun",
            "val_top4_cfem_mun",
            "val_top5_cfem_mun",
        ],
    )

    df_feat = preencher_zero_colunas(
        df_feat,
        [
            "val_hist_tot_cfem_mun",
            "n_subs_cfem_mun",
            "n_anos_pos_cfem_mun",
            "idx_div_subs_cfem_mun",
        ],
    )

    garantir_chave_unica(df_feat, ["id_mun"], "feat_mun")

    return df_feat


# ============================================================
# Agregadores geo + grupo de substância (observados)
# ============================================================

def agregar_geo_sub_observado(df_cfem_geo: pd.DataFrame, col_geo: str) -> pd.DataFrame:
    geo_sub_ano = (
        df_cfem_geo
        .groupby([col_geo, "id_sub_grupo", "ano"], as_index=False, dropna=False)["cfem"]
        .sum()
    )

    hist = (
        geo_sub_ano
        .groupby([col_geo, "id_sub_grupo"], as_index=False, dropna=False)
        .agg(val_hist_tot_cfem=("cfem", "sum"))
    )

    positivos_mun = df_cfem_geo[df_cfem_geo["cfem"] > 0].copy()
    n_muns = (
        positivos_mun
        .groupby([col_geo, "id_sub_grupo"], as_index=False, dropna=False)
        .agg(n_muns_pos_cfem=("id_mun", "nunique"))
    )

    extras = (
        geo_sub_ano
        .groupby([col_geo, "id_sub_grupo"], dropna=False)
        .apply(
            lambda g: pd.Series({
                "n_anos_pos_cfem": int((g["cfem"] > 0).sum()),
                "val_ult_ano_cfem": calcular_valor_ultimo_ano(g),
                "med_ult_3a_cfem": calcular_media_ultimos_3_anos(g),
                "tend_hist_cfem": calcular_tendencia_serie(g),
            })
        )
        .reset_index()
    )

    df = (
        hist
        .merge(n_muns, on=[col_geo, "id_sub_grupo"], how="left")
        .merge(extras, on=[col_geo, "id_sub_grupo"], how="left")
    )

    return df


def agregar_br_sub(df_cfem_geo: pd.DataFrame) -> pd.DataFrame:
    br_sub_ano = (
        df_cfem_geo
        .groupby(["id_sub_grupo", "ano"], as_index=False, dropna=False)["cfem"]
        .sum()
    )

    hist_mun = (
        df_cfem_geo
        .groupby(["id_sub_grupo", "id_mun"], as_index=False, dropna=False)
        .agg(cfem_hist=("cfem", "sum"))
    )

    val_hist = (
        br_sub_ano
        .groupby("id_sub_grupo", as_index=False, dropna=False)
        .agg(val_hist_tot_cfem_br_sub=("cfem", "sum"))
    )

    n_muns = (
        hist_mun[hist_mun["cfem_hist"] > 0]
        .groupby("id_sub_grupo", as_index=False, dropna=False)
        .agg(n_muns_pos_cfem_br_sub=("id_mun", "nunique"))
    )

    med_cfem = (
        hist_mun[hist_mun["cfem_hist"] > 0]
        .groupby("id_sub_grupo", as_index=False, dropna=False)
        .agg(med_cfem_mun_br_sub=("cfem_hist", "mean"))
    )

    extras = (
        br_sub_ano
        .groupby("id_sub_grupo", dropna=False)
        .apply(
            lambda g: pd.Series({
                "n_anos_pos_cfem_br_sub": int((g["cfem"] > 0).sum()),
                "val_ult_ano_cfem_br_sub": calcular_valor_ultimo_ano(g),
                "med_ult_3a_cfem_br_sub": calcular_media_ultimos_3_anos(g),
                "tend_hist_cfem_br_sub": calcular_tendencia_serie(g),
            })
        )
        .reset_index()
    )

    df = (
        val_hist
        .merge(n_muns, on="id_sub_grupo", how="left")
        .merge(med_cfem, on="id_sub_grupo", how="left")
        .merge(extras, on="id_sub_grupo", how="left")
    )

    return df


# ============================================================
# Features geografia/grupo propagadas por hierarquia
# ============================================================

def criar_feat_geo_sub(df_cfem_geo: pd.DataFrame, df_municipios: pd.DataFrame) -> pd.DataFrame:
    """
    1 linha por (id_mun, id_sub_grupo) para TODOS os municípios x todos os grupos
    observados no BR.

    Aqui a chave analítica é id_sub_grupo.
    """
    muns = (
        df_municipios[
            ["id_mun", "id_regiao_imediata", "id_regiao_intermediaria", "uf"]
        ]
        .drop_duplicates(subset=["id_mun"])
        .copy()
    )

    subs = df_cfem_geo[["id_sub_grupo"]].drop_duplicates().copy()

    muns["_k"] = 1
    subs["_k"] = 1
    base = muns.merge(subs, on="_k", how="inner").drop(columns=["_k"]).copy()

    mun_obs = agregar_geo_sub_observado(df_cfem_geo, "id_mun").rename(columns={
        "val_hist_tot_cfem": "val_hist_tot_cfem_mun_sub",
        "n_muns_pos_cfem": "n_muns_pos_cfem_mun_sub",
        "n_anos_pos_cfem": "n_anos_pos_cfem_mun_sub",
        "val_ult_ano_cfem": "val_ult_ano_cfem_mun_sub",
        "med_ult_3a_cfem": "med_ult_3a_cfem_mun_sub",
        "tend_hist_cfem": "tend_hist_cfem_mun_sub",
    })

    ri_obs = agregar_geo_sub_observado(df_cfem_geo, "id_regiao_imediata").rename(columns={
        "val_hist_tot_cfem": "val_hist_tot_cfem_ri_sub",
        "n_muns_pos_cfem": "n_muns_pos_cfem_ri_sub",
        "n_anos_pos_cfem": "n_anos_pos_cfem_ri_sub",
        "val_ult_ano_cfem": "val_ult_ano_cfem_ri_sub",
        "med_ult_3a_cfem": "med_ult_3a_cfem_ri_sub",
        "tend_hist_cfem": "tend_hist_cfem_ri_sub",
    })

    rint_obs = agregar_geo_sub_observado(df_cfem_geo, "id_regiao_intermediaria").rename(columns={
        "val_hist_tot_cfem": "val_hist_tot_cfem_rint_sub",
        "n_muns_pos_cfem": "n_muns_pos_cfem_rint_sub",
        "n_anos_pos_cfem": "n_anos_pos_cfem_rint_sub",
        "val_ult_ano_cfem": "val_ult_ano_cfem_rint_sub",
        "med_ult_3a_cfem": "med_ult_3a_cfem_rint_sub",
        "tend_hist_cfem": "tend_hist_cfem_rint_sub",
    })

    uf_obs = agregar_geo_sub_observado(df_cfem_geo, "uf").rename(columns={
        "val_hist_tot_cfem": "val_hist_tot_cfem_uf_sub",
        "n_muns_pos_cfem": "n_muns_pos_cfem_uf_sub",
        "n_anos_pos_cfem": "n_anos_pos_cfem_uf_sub",
        "val_ult_ano_cfem": "val_ult_ano_cfem_uf_sub",
        "med_ult_3a_cfem": "med_ult_3a_cfem_uf_sub",
        "tend_hist_cfem": "tend_hist_cfem_uf_sub",
    })

    br_obs = agregar_br_sub(df_cfem_geo)

    df_final = (
        base
        .merge(mun_obs, on=["id_mun", "id_sub_grupo"], how="left")
        .merge(ri_obs, on=["id_regiao_imediata", "id_sub_grupo"], how="left")
        .merge(rint_obs, on=["id_regiao_intermediaria", "id_sub_grupo"], how="left")
        .merge(uf_obs, on=["uf", "id_sub_grupo"], how="left")
        .merge(br_obs, on=["id_sub_grupo"], how="left")
    )

    colunas_ordenadas = [
        "id_mun",
        "id_regiao_imediata",
        "id_regiao_intermediaria",
        "uf",
        "id_sub_grupo",

        # município
        "val_hist_tot_cfem_mun_sub",
        "n_muns_pos_cfem_mun_sub",
        "n_anos_pos_cfem_mun_sub",
        "val_ult_ano_cfem_mun_sub",
        "med_ult_3a_cfem_mun_sub",
        "tend_hist_cfem_mun_sub",

        # RI
        "val_hist_tot_cfem_ri_sub",
        "n_muns_pos_cfem_ri_sub",
        "n_anos_pos_cfem_ri_sub",
        "val_ult_ano_cfem_ri_sub",
        "med_ult_3a_cfem_ri_sub",
        "tend_hist_cfem_ri_sub",

        # RINT
        "val_hist_tot_cfem_rint_sub",
        "n_muns_pos_cfem_rint_sub",
        "n_anos_pos_cfem_rint_sub",
        "val_ult_ano_cfem_rint_sub",
        "med_ult_3a_cfem_rint_sub",
        "tend_hist_cfem_rint_sub",

        # UF
        "val_hist_tot_cfem_uf_sub",
        "n_muns_pos_cfem_uf_sub",
        "n_anos_pos_cfem_uf_sub",
        "val_ult_ano_cfem_uf_sub",
        "med_ult_3a_cfem_uf_sub",
        "tend_hist_cfem_uf_sub",

        # BR
        "val_hist_tot_cfem_br_sub",
        "n_muns_pos_cfem_br_sub",
        "med_cfem_mun_br_sub",
        "n_anos_pos_cfem_br_sub",
        "val_ult_ano_cfem_br_sub",
        "med_ult_3a_cfem_br_sub",
        "tend_hist_cfem_br_sub",
    ]

    for col in colunas_ordenadas:
        if col not in df_final.columns:
            df_final[col] = pd.NA

    df_final = df_final[colunas_ordenadas].copy()

    df_final = converter_int_nullable(
        df_final,
        [
            "id_mun",
            "id_regiao_imediata",
            "id_regiao_intermediaria",
            "id_sub_grupo",

            "n_muns_pos_cfem_mun_sub",
            "n_anos_pos_cfem_mun_sub",

            "n_muns_pos_cfem_ri_sub",
            "n_anos_pos_cfem_ri_sub",

            "n_muns_pos_cfem_rint_sub",
            "n_anos_pos_cfem_rint_sub",

            "n_muns_pos_cfem_uf_sub",
            "n_anos_pos_cfem_uf_sub",

            "n_muns_pos_cfem_br_sub",
            "n_anos_pos_cfem_br_sub",
        ],
    )

    colunas_float = [
        col for col in df_final.columns
        if col.startswith("val_") or col.startswith("med_") or col.startswith("tend_")
    ]
    df_final = converter_float(df_final, colunas_float)

    if "uf" in df_final.columns:
        df_final["uf"] = df_final["uf"].astype("string").str.strip()

    colunas_zero = [
        "val_hist_tot_cfem_mun_sub",
        "n_muns_pos_cfem_mun_sub",
        "n_anos_pos_cfem_mun_sub",
        "val_ult_ano_cfem_mun_sub",
        "med_ult_3a_cfem_mun_sub",
        "tend_hist_cfem_mun_sub",

        "val_hist_tot_cfem_ri_sub",
        "n_muns_pos_cfem_ri_sub",
        "n_anos_pos_cfem_ri_sub",
        "val_ult_ano_cfem_ri_sub",
        "med_ult_3a_cfem_ri_sub",
        "tend_hist_cfem_ri_sub",

        "val_hist_tot_cfem_rint_sub",
        "n_muns_pos_cfem_rint_sub",
        "n_anos_pos_cfem_rint_sub",
        "val_ult_ano_cfem_rint_sub",
        "med_ult_3a_cfem_rint_sub",
        "tend_hist_cfem_rint_sub",

        "val_hist_tot_cfem_uf_sub",
        "n_muns_pos_cfem_uf_sub",
        "n_anos_pos_cfem_uf_sub",
        "val_ult_ano_cfem_uf_sub",
        "med_ult_3a_cfem_uf_sub",
        "tend_hist_cfem_uf_sub",

        "val_hist_tot_cfem_br_sub",
        "n_muns_pos_cfem_br_sub",
        "med_cfem_mun_br_sub",
        "n_anos_pos_cfem_br_sub",
        "val_ult_ano_cfem_br_sub",
        "med_ult_3a_cfem_br_sub",
        "tend_hist_cfem_br_sub",
    ]
    df_final = preencher_zero_colunas(df_final, colunas_zero)

    garantir_chave_unica(df_final, ["id_mun", "id_sub_grupo"], "feat_geo_sub")

    df_final["tp_substancia_nivel"] = "GRUPO_ANM"

    df_final = (
        df_final.sort_values(["id_mun", "id_sub_grupo"], ascending=[True, True])
        .reset_index(drop=True)
    )

    return df_final


# ============================================================
# Resumo
# ============================================================

def exibir_resumo_saida(nome: str, df: pd.DataFrame) -> None:
    print(f"\nResumo - {nome}")
    print(f"- Linhas: {len(df):,}")
    print(f"- Colunas: {df.columns.tolist()}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    total_etapas = 13

    log_etapa(1, total_etapas, "Lendo e padronizando arquivos de entrada")
    df_cfem, df_municipios, df_substancias = carregar_dados()

    log_etapa(2, total_etapas, "Construindo mapa de substâncias por grupo ANM")
    mapa_substancias = construir_mapa_substancias(df_substancias)

    log_etapa(3, total_etapas, "Criando dimensão de grupos de substância")
    dim_sub_grupo = criar_dim_substancia_grupo(mapa_substancias)

    log_etapa(4, total_etapas, "Padronizando CFEM para grupo de substância")
    df_cfem = padronizar_cfem_para_grupo(df_cfem, mapa_substancias)

    log_etapa(5, total_etapas, "Consolidando CFEM no nível do grupo")
    df_cfem = consolidar_cfem_grupo(df_cfem)

    log_etapa(6, total_etapas, "Construindo base CFEM enriquecida com geografia")
    df_cfem_geo = construir_cfem_geo(df_cfem, df_municipios)

    log_etapa(7, total_etapas, "Gerando features município + grupo de substância")
    feat_mun_sub = criar_feat_mun_sub(df_cfem_geo)

    log_etapa(8, total_etapas, "Gerando features consolidadas por município")
    feat_mun = criar_feat_mun(df_cfem_geo, df_municipios)

    log_etapa(9, total_etapas, "Gerando features geo + grupo de substância com propagação hierárquica")
    feat_geo_sub = criar_feat_geo_sub(df_cfem_geo, df_municipios)

    log_etapa(10, total_etapas, f"Validando unicidade de {ARQ_SAIDA_MUN_SUB.name}")
    garantir_chave_unica(feat_mun_sub, ["id_mun", "id_sub_grupo"], "feat_mun_sub")

    log_etapa(11, total_etapas, f"Validando unicidade de {ARQ_SAIDA_MUN.name}")
    garantir_chave_unica(feat_mun, ["id_mun"], "feat_mun")

    log_etapa(12, total_etapas, f"Validando unicidade de {ARQ_SAIDA_GEO_SUB.name}")
    garantir_chave_unica(feat_geo_sub, ["id_mun", "id_sub_grupo"], "feat_geo_sub")

    log_etapa(13, total_etapas, "Salvando parquets")
    salvar_parquet(mapa_substancias, ARQ_SAIDA_MAPA_SUB)
    salvar_parquet(dim_sub_grupo, ARQ_SAIDA_DIM_SUB_GRUPO)
    salvar_parquet(feat_mun_sub, ARQ_SAIDA_MUN_SUB)
    salvar_parquet(feat_mun, ARQ_SAIDA_MUN)
    salvar_parquet(feat_geo_sub, ARQ_SAIDA_GEO_SUB)

    exibir_resumo_saida("mapa_substancias", mapa_substancias)
    exibir_resumo_saida("dim_sub_grupo", dim_sub_grupo)
    exibir_resumo_saida("feat_mun_sub", feat_mun_sub)
    exibir_resumo_saida("feat_mun", feat_mun)
    exibir_resumo_saida("feat_geo_sub", feat_geo_sub)

    print("\nArquivos salvos em:")
    print(f"- {ARQ_SAIDA_MAPA_SUB}")
    print(f"- {ARQ_SAIDA_DIM_SUB_GRUPO}")
    print(f"- {ARQ_SAIDA_MUN_SUB}")
    print(f"- {ARQ_SAIDA_MUN}")
    print(f"- {ARQ_SAIDA_GEO_SUB}")


if __name__ == "__main__":
    main()
import pandas as pd

