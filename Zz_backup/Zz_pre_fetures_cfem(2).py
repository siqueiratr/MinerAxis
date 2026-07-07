from pathlib import Path
import re
import unicodedata
import numpy as np
import pandas as pd

from config_paths import CAMINHO_BRONZE, CAMINHO_GOLD, CAMINHO_SILVER


# =========================================================
# ARQUIVOS
# =========================================================
ARQ_BASE_PROCESSOS = CAMINHO_BRONZE / "processo.parquet"
ARQ_CFEM_MUNICIPIOS = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"
ARQ_MUNICIPIOS = CAMINHO_BRONZE / "municipios.parquet"
ARQ_INTERSECAO_MUN_PRO = CAMINHO_SILVER / "processo_municipio_intersecao.parquet"
ARQ_MUNICIPIO_SUBSTANCIA = CAMINHO_SILVER / "processo_substancia.parquet"
ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"

ARQ_SAIDA = CAMINHO_GOLD / "teste.parquet"  # "features_processo_cfem.parquet"

ANOS_VALIDOS = list(range(2007, 2024))
ANOS_RECENTES = [2021, 2022, 2023]


# =========================================================
# HELPERS
# =========================================================
def normalizar_colunas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df


def ler_parquet(path: Path, columns=None) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=columns)
    return normalizar_colunas(df)


def normalizar_texto(valor):
    """
    Normaliza string para melhorar o match entre substâncias:
    - upper
    - remove acentos
    - remove espaços duplicados
    - remove parte de pontuação
    """
    if pd.isna(valor):
        return pd.NA

    s = str(valor).strip().upper()

    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def calcular_slope(df: pd.DataFrame, group_cols, year_col="ano", value_col="cfem", output_col="tendencia"):
    """
    Inclinação da regressão linear simples y ~ x de forma vetorizada.
    """
    tmp = df[group_cols + [year_col, value_col]].copy()
    tmp = tmp.dropna(subset=[year_col, value_col])

    if tmp.empty:
        return pd.DataFrame(columns=group_cols + [output_col])

    tmp["x"] = tmp[year_col].astype("float64")
    tmp["y"] = tmp[value_col].astype("float64")
    tmp["x2"] = tmp["x"] * tmp["x"]
    tmp["xy"] = tmp["x"] * tmp["y"]

    agg = (
        tmp.groupby(group_cols, observed=True, sort=False)
        .agg(
            n=("x", "size"),
            sx=("x", "sum"),
            sy=("y", "sum"),
            sxx=("x2", "sum"),
            sxy=("xy", "sum"),
        )
        .reset_index()
    )

    denom = (agg["n"] * agg["sxx"] - agg["sx"] * agg["sx"])
    agg[output_col] = np.where(
        denom != 0,
        (agg["n"] * agg["sxy"] - agg["sx"] * agg["sy"]) / denom,
        np.nan
    )

    return agg[group_cols + [output_col]]


def calcular_primeiro_ultimo_ano_positivo(df, group_cols, year_col="ano", value_col="cfem"):
    pos = df.loc[df[value_col] > 0, group_cols + [year_col]].copy()

    if pos.empty:
        return pd.DataFrame(columns=group_cols + [
            "qtd_anos_positivos", "primeiro_ano", "ultimo_ano"
        ])

    out = (
        pos.groupby(group_cols, observed=True, sort=False)
        .agg(
            qtd_anos_positivos=(year_col, "nunique"),
            primeiro_ano=(year_col, "min"),
            ultimo_ano=(year_col, "max"),
        )
        .reset_index()
    )
    return out


def diversidade_shannon(df, group_col, item_col, value_col, output_col):
    """
    Índice de Shannon normalizado para [0,1].
    """
    tmp = df.loc[df[value_col] > 0, [group_col, item_col, value_col]].copy()

    if tmp.empty:
        return pd.DataFrame(columns=[group_col, output_col])

    soma_grupo = tmp.groupby(group_col, observed=True, sort=False)[value_col].transform("sum")
    tmp["p"] = tmp[value_col] / soma_grupo
    tmp["h_comp"] = -(tmp["p"] * np.log(tmp["p"]))

    h = (
        tmp.groupby(group_col, observed=True, sort=False)
        .agg(
            H=("h_comp", "sum"),
            n_items=(item_col, "nunique")
        )
        .reset_index()
    )

    h[output_col] = np.where(
        h["n_items"] > 1,
        h["H"] / np.log(h["n_items"]),
        0.0
    )

    return h[[group_col, output_col]]


def gerar_top_n_substancias(df_totais: pd.DataFrame, n=5):
    """
    Espera colunas:
      - id_municipio
      - substancia_cfem_norm
      - cfem_total

    Retorna:
      - top wide por município
      - ranking completo por município/substância
    """
    tmp = df_totais.copy()
    tmp = tmp.sort_values(
        ["id_municipio", "cfem_total", "substancia_cfem_norm"],
        ascending=[True, False, True]
    )

    tmp["rank_substancia_no_municipio"] = (
        tmp.groupby("id_municipio", observed=True, sort=False)
        .cumcount() + 1
    )

    top = tmp.loc[tmp["rank_substancia_no_municipio"] <= n].copy()

    top_nome = top.pivot(
        index="id_municipio",
        columns="rank_substancia_no_municipio",
        values="substancia_cfem_norm"
    )
    top_nome.columns = [f"substancia_top_{c}" for c in top_nome.columns]

    top_valor = top.pivot(
        index="id_municipio",
        columns="rank_substancia_no_municipio",
        values="cfem_total"
    )
    top_valor.columns = [f"valor_cfem_substancia_top_{c}" for c in top_valor.columns]

    top_wide = pd.concat([top_nome, top_valor], axis=1).reset_index()
    rank_map = tmp[["id_municipio", "substancia_cfem_norm", "rank_substancia_no_municipio"]].copy()

    return top_wide, rank_map


def escolher_municipio_principal(df_intersecao: pd.DataFrame) -> pd.DataFrame:
    """
    Regra adotada:
    município principal = município com maior área de interseção.
    """
    partes = []
    for i in range(1, 11):
        c_m = f"municipio_{i}"
        c_a = f"area_ha_{i}"

        if c_m not in df_intersecao.columns or c_a not in df_intersecao.columns:
            continue

        tmp = df_intersecao[["id_processo", c_m, c_a]].copy()
        tmp.columns = ["id_processo", "id_municipio", "area_ha"]

        tmp["id_municipio"] = pd.to_numeric(tmp["id_municipio"], errors="coerce").astype("Int64")
        tmp["area_ha"] = pd.to_numeric(tmp["area_ha"], errors="coerce").astype("float32")

        partes.append(tmp)

    long_df = pd.concat(partes, ignore_index=True)
    long_df = long_df.dropna(subset=["id_municipio", "area_ha"])

    principal = (
        long_df
        .sort_values(["id_processo", "area_ha"], ascending=[True, False])
        .drop_duplicates(subset=["id_processo"], keep="first")
        [["id_processo", "id_municipio"]]
        .rename(columns={"id_municipio": "id_municipio_principal_processo"})
    )

    principal["id_municipio_principal_processo"] = principal["id_municipio_principal_processo"].astype("Int64")
    return principal


# =========================================================
# 1) LEITURA DAS TABELAS
# =========================================================
print("1) Lendo tabelas...")

processo = ler_parquet(
    ARQ_BASE_PROCESSOS,
    columns=["DSProcesso"]
).rename(columns={"DSProcesso": "id_processo"}).drop_duplicates()

processo_substancia = ler_parquet(
    ARQ_MUNICIPIO_SUBSTANCIA,
    columns=["DSProcesso", "substancia_principal"]
).rename(columns={
    "DSProcesso": "id_processo",
    "substancia_principal": "id_substancia_principal_processo"
})

processo_substancia["id_substancia_principal_processo"] = pd.to_numeric(
    processo_substancia["id_substancia_principal_processo"], errors="coerce"
).astype("Int64")

substancia = ler_parquet(
    ARQ_SUBSTANCIA,
    columns=["IDSubstancia", "NMSubstancia"]
).rename(columns={
    "IDSubstancia": "id_substancia_principal_processo",
    "NMSubstancia": "nm_substancia"
})

substancia["id_substancia_principal_processo"] = pd.to_numeric(
    substancia["id_substancia_principal_processo"], errors="coerce"
).astype("Int64")
substancia["nm_substancia_norm"] = substancia["nm_substancia"].map(normalizar_texto)

intersecao = ler_parquet(ARQ_INTERSECAO_MUN_PRO)
intersecao = intersecao.rename(columns={"DSProcesso": "id_processo"})

municipios = ler_parquet(
    ARQ_MUNICIPIOS,
    columns=[
        "Município_Código",
        "Regiao_Imediata_Código",
        "Regiao_Intermediaria_Código",
        "UF"
    ]
).rename(columns={
    "Município_Código": "id_municipio",
    "Regiao_Imediata_Código": "id_regiao_imediata",
    "Regiao_Intermediaria_Código": "id_regiao_intermediaria",
    "UF": "uf"
})

municipios["id_municipio"] = pd.to_numeric(municipios["id_municipio"], errors="coerce").astype("Int64")
municipios["id_regiao_imediata"] = pd.to_numeric(municipios["id_regiao_imediata"], errors="coerce").astype("Int64")
municipios["id_regiao_intermediaria"] = pd.to_numeric(municipios["id_regiao_intermediaria"], errors="coerce").astype("Int64")
municipios["uf"] = municipios["uf"].astype("category")

cfem = ler_parquet(
    ARQ_CFEM_MUNICIPIOS,
    columns=[
        "Município_Código",
        "Ano",
        "Substância",
        "CFEM_Distribuido"
    ]
).rename(columns={
    "Município_Código": "id_municipio",
    "Ano": "ano",
    "Substância": "substancia_cfem",
    "CFEM_Distribuido": "cfem"
})

cfem["id_municipio"] = pd.to_numeric(cfem["id_municipio"], errors="coerce").astype("Int64")
cfem["ano"] = pd.to_numeric(cfem["ano"], errors="coerce").astype("Int16")
cfem["cfem"] = pd.to_numeric(cfem["cfem"], errors="coerce").astype("float32")
cfem["substancia_cfem"] = cfem["substancia_cfem"].astype("string")
cfem["substancia_cfem_norm"] = cfem["substancia_cfem"].map(normalizar_texto)

cfem = cfem.loc[
    cfem["ano"].between(2007, 2023, inclusive="both") &
    cfem["id_municipio"].notna() &
    cfem["substancia_cfem_norm"].notna()
].copy()

print(f"   processo: {processo.shape}")
print(f"   processo_substancia: {processo_substancia.shape}")
print(f"   substancia: {substancia.shape}")
print(f"   intersecao: {intersecao.shape}")
print(f"   municipios: {municipios.shape}")
print(f"   cfem: {cfem.shape}")


# =========================================================
# 2) MUNICÍPIO PRINCIPAL DO PROCESSO
# =========================================================
print("2) Definindo município principal do processo...")
processo_municipio_principal = escolher_municipio_principal(intersecao)


# =========================================================
# 3) BASE CENTRAL DO PROCESSO
# =========================================================
print("3) Montando base central de processo...")

base = (
    processo
    .merge(processo_substancia, on="id_processo", how="left")
    .merge(substancia[["id_substancia_principal_processo", "nm_substancia", "nm_substancia_norm"]],
           on="id_substancia_principal_processo", how="left")
    .merge(processo_municipio_principal, on="id_processo", how="left")
    .merge(
        municipios.rename(columns={"id_municipio": "id_municipio_principal_processo"}),
        on="id_municipio_principal_processo",
        how="left"
    )
)

# nome normalizado da substância do processo para casar com CFEM
base["substancia_processo_norm"] = base["nm_substancia_norm"]


# =========================================================
# 4) PRÉ-AGREGAÇÕES CFEM
# =========================================================
print("4) Pré-agregando CFEM...")

# município + substância + ano
cfem_mun_sub_ano = (
    cfem.groupby(["id_municipio", "substancia_cfem_norm", "ano"], observed=True, sort=False)["cfem"]
    .sum()
    .reset_index()
)

# município + ano
cfem_mun_ano = (
    cfem_mun_sub_ano.groupby(["id_municipio", "ano"], observed=True, sort=False)["cfem"]
    .sum()
    .reset_index()
)

# município + substância total
cfem_mun_sub_total = (
    cfem_mun_sub_ano.groupby(["id_municipio", "substancia_cfem_norm"], observed=True, sort=False)["cfem"]
    .sum()
    .reset_index(name="cfem_total")
)

# substância + ano (todos municípios)
cfem_sub_ano = (
    cfem_mun_sub_ano.groupby(["substancia_cfem_norm", "ano"], observed=True, sort=False)["cfem"]
    .sum()
    .reset_index()
)

# acrescenta geografia
cfem_geo = cfem_mun_sub_ano.merge(
    municipios,
    on="id_municipio",
    how="left"
)


# =========================================================
# 5) FEATURE: MUNICÍPIO + SUBSTÂNCIA DO PROCESSO
# =========================================================
print("5) Gerando features município + substância...")

f_mun_sub = (
    cfem_mun_sub_ano.groupby(["id_municipio", "substancia_cfem_norm"], observed=True, sort=False)
    .agg(
        cfem_mun_sub_total_2007_2023=("cfem", "sum"),
        cfem_mun_sub_max_anual=("cfem", "max"),
    )
    .reset_index()
)

aux_pos = calcular_primeiro_ultimo_ano_positivo(
    cfem_mun_sub_ano,
    group_cols=["id_municipio", "substancia_cfem_norm"],
    year_col="ano",
    value_col="cfem"
).rename(columns={
    "qtd_anos_positivos": "cfem_mun_sub_qtd_anos_positivos",
    "primeiro_ano": "cfem_mun_sub_primeiro_ano",
    "ultimo_ano": "cfem_mun_sub_ultimo_ano",
})

aux_2023 = (
    cfem_mun_sub_ano.loc[cfem_mun_sub_ano["ano"] == 2023,
                         ["id_municipio", "substancia_cfem_norm", "cfem"]]
    .rename(columns={"cfem": "cfem_mun_sub_valor_2023"})
)

aux_media_2123 = (
    cfem_mun_sub_ano.loc[cfem_mun_sub_ano["ano"].isin(ANOS_RECENTES)]
    .groupby(["id_municipio", "substancia_cfem_norm"], observed=True, sort=False)["cfem"]
    .mean()
    .reset_index(name="cfem_mun_sub_media_2021_2023")
)

aux_tend = calcular_slope(
    cfem_mun_sub_ano,
    group_cols=["id_municipio", "substancia_cfem_norm"],
    year_col="ano",
    value_col="cfem",
    output_col="cfem_mun_sub_tendencia_2007_2023"
)

f_mun_sub = (
    f_mun_sub
    .merge(aux_pos, on=["id_municipio", "substancia_cfem_norm"], how="left")
    .merge(aux_2023, on=["id_municipio", "substancia_cfem_norm"], how="left")
    .merge(aux_media_2123, on=["id_municipio", "substancia_cfem_norm"], how="left")
    .merge(aux_tend, on=["id_municipio", "substancia_cfem_norm"], how="left")
)


# =========================================================
# 6) FEATURE: MUNICÍPIO GERAL
# =========================================================
print("6) Gerando features município geral...")

f_municipio = (
    cfem_mun_ano.groupby("id_municipio", observed=True, sort=False)["cfem"]
    .sum()
    .reset_index(name="cfem_mun_total_2007_2023")
)

qtd_substancias = (
    cfem_mun_sub_total.loc[cfem_mun_sub_total["cfem_total"] > 0]
    .groupby("id_municipio", observed=True, sort=False)["substancia_cfem_norm"]
    .nunique()
    .reset_index(name="cfem_mun_qtd_substancias")
)

qtd_anos_cfem = (
    cfem_mun_ano.loc[cfem_mun_ano["cfem"] > 0]
    .groupby("id_municipio", observed=True, sort=False)["ano"]
    .nunique()
    .reset_index(name="cfem_mun_qtd_anos_com_cfem")
)

diversidade = diversidade_shannon(
    df=cfem_mun_sub_total.rename(columns={"cfem_total": "cfem_val"}),
    group_col="id_municipio",
    item_col="substancia_cfem_norm",
    value_col="cfem_val",
    output_col="cfem_mun_diversidade_substancias"
)

f_municipio = (
    f_municipio
    .merge(qtd_substancias, on="id_municipio", how="left")
    .merge(qtd_anos_cfem, on="id_municipio", how="left")
    .merge(diversidade, on="id_municipio", how="left")
)


# =========================================================
# 7) TOP 5 SUBSTÂNCIAS DO MUNICÍPIO
# =========================================================
print("7) Gerando top 5 substâncias do município...")

top5_municipio, rank_substancia_municipio = gerar_top_n_substancias(cfem_mun_sub_total, n=5)


# =========================================================
# 8) FEATURE: SUBSTÂNCIA GERAL
# =========================================================
print("8) Gerando features substância geral...")

f_substancia = (
    cfem_sub_ano.groupby("substancia_cfem_norm", observed=True, sort=False)["cfem"]
    .sum()
    .reset_index(name="cfem_sub_total_2007_2023")
)

sub_qtd_municipios = (
    cfem_mun_sub_total.loc[cfem_mun_sub_total["cfem_total"] > 0]
    .groupby("substancia_cfem_norm", observed=True, sort=False)["id_municipio"]
    .nunique()
    .reset_index(name="cfem_sub_qtd_municipios")
)

sub_qtd_anos_pos = (
    cfem_sub_ano.loc[cfem_sub_ano["cfem"] > 0]
    .groupby("substancia_cfem_norm", observed=True, sort=False)["ano"]
    .nunique()
    .reset_index(name="cfem_sub_qtd_anos_positivos")
)

f_substancia = (
    f_substancia
    .merge(sub_qtd_municipios, on="substancia_cfem_norm", how="left")
    .merge(sub_qtd_anos_pos, on="substancia_cfem_norm", how="left")
)

f_substancia["cfem_sub_media_por_municipio"] = (
    f_substancia["cfem_sub_total_2007_2023"] / f_substancia["cfem_sub_qtd_municipios"]
)


# =========================================================
# 9) REGIÃO IMEDIATA + SUBSTÂNCIA
# =========================================================
print("9) Gerando features região imediata + substância...")

cfem_reg_imed_sub_ano = (
    cfem_geo.groupby(["id_regiao_imediata", "substancia_cfem_norm", "ano"], observed=True, sort=False)["cfem"]
    .sum()
    .reset_index()
)

f_reg_imed = (
    cfem_reg_imed_sub_ano.groupby(["id_regiao_imediata", "substancia_cfem_norm"], observed=True, sort=False)
    .agg(
        cfem_reg_imed_sub_total_2007_2023=("cfem", "sum")
    )
    .reset_index()
)

reg_imed_qtd_mun = (
    cfem_geo.loc[cfem_geo["cfem"] > 0]
    .groupby(["id_regiao_imediata", "substancia_cfem_norm"], observed=True, sort=False)["id_municipio"]
    .nunique()
    .reset_index(name="cfem_reg_imed_sub_qtd_municipios_positivos")
)

reg_imed_qtd_anos = (
    cfem_reg_imed_sub_ano.loc[cfem_reg_imed_sub_ano["cfem"] > 0]
    .groupby(["id_regiao_imediata", "substancia_cfem_norm"], observed=True, sort=False)["ano"]
    .nunique()
    .reset_index(name="cfem_reg_imed_sub_qtd_anos_positivos")
)

reg_imed_2023 = (
    cfem_reg_imed_sub_ano.loc[cfem_reg_imed_sub_ano["ano"] == 2023,
                              ["id_regiao_imediata", "substancia_cfem_norm", "cfem"]]
    .rename(columns={"cfem": "cfem_reg_imed_sub_valor_2023"})
)

reg_imed_media = (
    cfem_reg_imed_sub_ano.loc[cfem_reg_imed_sub_ano["ano"].isin(ANOS_RECENTES)]
    .groupby(["id_regiao_imediata", "substancia_cfem_norm"], observed=True, sort=False)["cfem"]
    .mean()
    .reset_index(name="cfem_reg_imed_sub_media_2021_2023")
)

f_reg_imed = (
    f_reg_imed
    .merge(reg_imed_qtd_mun, on=["id_regiao_imediata", "substancia_cfem_norm"], how="left")
    .merge(reg_imed_qtd_anos, on=["id_regiao_imediata", "substancia_cfem_norm"], how="left")
    .merge(reg_imed_2023, on=["id_regiao_imediata", "substancia_cfem_norm"], how="left")
    .merge(reg_imed_media, on=["id_regiao_imediata", "substancia_cfem_norm"], how="left")
)


# =========================================================
# 10) REGIÃO INTERMEDIÁRIA + SUBSTÂNCIA
# =========================================================
print("10) Gerando features região intermediária + substância...")

cfem_reg_inter_sub_ano = (
    cfem_geo.groupby(["id_regiao_intermediaria", "substancia_cfem_norm", "ano"], observed=True, sort=False)["cfem"]
    .sum()
    .reset_index()
)

f_reg_inter = (
    cfem_reg_inter_sub_ano.groupby(["id_regiao_intermediaria", "substancia_cfem_norm"], observed=True, sort=False)
    .agg(
        cfem_reg_inter_sub_total_2007_2023=("cfem", "sum")
    )
    .reset_index()
)

reg_inter_qtd_mun = (
    cfem_geo.loc[cfem_geo["cfem"] > 0]
    .groupby(["id_regiao_intermediaria", "substancia_cfem_norm"], observed=True, sort=False)["id_municipio"]
    .nunique()
    .reset_index(name="cfem_reg_inter_sub_qtd_municipios_positivos")
)

reg_inter_media = (
    cfem_reg_inter_sub_ano.loc[cfem_reg_inter_sub_ano["ano"].isin(ANOS_RECENTES)]
    .groupby(["id_regiao_intermediaria", "substancia_cfem_norm"], observed=True, sort=False)["cfem"]
    .mean()
    .reset_index(name="cfem_reg_inter_sub_media_2021_2023")
)

f_reg_inter = (
    f_reg_inter
    .merge(reg_inter_qtd_mun, on=["id_regiao_intermediaria", "substancia_cfem_norm"], how="left")
    .merge(reg_inter_media, on=["id_regiao_intermediaria", "substancia_cfem_norm"], how="left")
)


# =========================================================
# 11) UF + SUBSTÂNCIA
# =========================================================
print("11) Gerando features UF + substância...")

cfem_uf_sub_ano = (
    cfem_geo.groupby(["uf", "substancia_cfem_norm", "ano"], observed=True, sort=False)["cfem"]
    .sum()
    .reset_index()
)

f_uf = (
    cfem_uf_sub_ano.groupby(["uf", "substancia_cfem_norm"], observed=True, sort=False)
    .agg(
        cfem_uf_sub_total_2007_2023=("cfem", "sum")
    )
    .reset_index()
)

uf_qtd_mun = (
    cfem_geo.loc[cfem_geo["cfem"] > 0]
    .groupby(["uf", "substancia_cfem_norm"], observed=True, sort=False)["id_municipio"]
    .nunique()
    .reset_index(name="cfem_uf_sub_qtd_municipios_positivos")
)

uf_media = (
    cfem_uf_sub_ano.loc[cfem_uf_sub_ano["ano"].isin(ANOS_RECENTES)]
    .groupby(["uf", "substancia_cfem_norm"], observed=True, sort=False)["cfem"]
    .mean()
    .reset_index(name="cfem_uf_sub_media_2021_2023")
)

uf_tend = calcular_slope(
    cfem_uf_sub_ano,
    group_cols=["uf", "substancia_cfem_norm"],
    year_col="ano",
    value_col="cfem",
    output_col="cfem_uf_sub_tendencia_2007_2023"
)

f_uf = (
    f_uf
    .merge(uf_qtd_mun, on=["uf", "substancia_cfem_norm"], how="left")
    .merge(uf_media, on=["uf", "substancia_cfem_norm"], how="left")
    .merge(uf_tend, on=["uf", "substancia_cfem_norm"], how="left")
)


# =========================================================
# 12) CONSOLIDAÇÃO FINAL POR PROCESSO
# =========================================================
print("12) Consolidando features por processo...")

features = base.copy()

# limpeza preventiva caso tenha sobrado alguma coluna de tentativas anteriores
cols_lixo = [
    "substancia_cfem_norm",
    "substancia_cfem_norm_x",
    "substancia_cfem_norm_y"
]
features = features.drop(columns=[c for c in cols_lixo if c in features.columns], errors="ignore")


# ---------------------------------------------------------
# município + substância do processo
# ---------------------------------------------------------
f_mun_sub_tmp = f_mun_sub.rename(columns={
    "id_municipio": "id_municipio_principal_processo",
    "substancia_cfem_norm": "substancia_cfem_norm_mun_sub"
})

features = features.merge(
    f_mun_sub_tmp,
    left_on=["id_municipio_principal_processo", "substancia_processo_norm"],
    right_on=["id_municipio_principal_processo", "substancia_cfem_norm_mun_sub"],
    how="left"
)

features = features.drop(columns=["substancia_cfem_norm_mun_sub"], errors="ignore")


# ---------------------------------------------------------
# município geral
# ---------------------------------------------------------
f_municipio_tmp = f_municipio.rename(columns={
    "id_municipio": "id_municipio_principal_processo"
})

features = features.merge(
    f_municipio_tmp,
    on="id_municipio_principal_processo",
    how="left"
)


# ---------------------------------------------------------
# top5 município
# ---------------------------------------------------------
top5_municipio_tmp = top5_municipio.rename(columns={
    "id_municipio": "id_municipio_principal_processo"
})

features = features.merge(
    top5_municipio_tmp,
    on="id_municipio_principal_processo",
    how="left"
)


# ---------------------------------------------------------
# ranking da substância do processo no município
# ---------------------------------------------------------
rank_substancia_municipio_tmp = rank_substancia_municipio.rename(columns={
    "id_municipio": "id_municipio_principal_processo",
    "substancia_cfem_norm": "substancia_cfem_norm_rank"
})

features = features.merge(
    rank_substancia_municipio_tmp,
    left_on=["id_municipio_principal_processo", "substancia_processo_norm"],
    right_on=["id_municipio_principal_processo", "substancia_cfem_norm_rank"],
    how="left"
)

features = features.rename(columns={
    "rank_substancia_no_municipio": "rank_substancia_processo_no_municipio"
})

features = features.drop(columns=["substancia_cfem_norm_rank"], errors="ignore")


# ---------------------------------------------------------
# flag top5
# ---------------------------------------------------------
features["substancia_processo_esta_no_top5_municipio"] = (
    features["rank_substancia_processo_no_municipio"]
    .between(1, 5, inclusive="both")
    .fillna(False)
    .astype("int8")
)


# ---------------------------------------------------------
# substância geral
# ---------------------------------------------------------
f_substancia_tmp = f_substancia.rename(columns={
    "substancia_cfem_norm": "substancia_cfem_norm_sub"
})

features = features.merge(
    f_substancia_tmp,
    left_on="substancia_processo_norm",
    right_on="substancia_cfem_norm_sub",
    how="left"
)

features = features.drop(columns=["substancia_cfem_norm_sub"], errors="ignore")


# ---------------------------------------------------------
# região imediata + substância
# ---------------------------------------------------------
f_reg_imed_tmp = f_reg_imed.rename(columns={
    "substancia_cfem_norm": "substancia_cfem_norm_reg_imed"
})

features = features.merge(
    f_reg_imed_tmp,
    left_on=["id_regiao_imediata", "substancia_processo_norm"],
    right_on=["id_regiao_imediata", "substancia_cfem_norm_reg_imed"],
    how="left"
)

features = features.drop(columns=["substancia_cfem_norm_reg_imed"], errors="ignore")


# ---------------------------------------------------------
# região intermediária + substância
# ---------------------------------------------------------
f_reg_inter_tmp = f_reg_inter.rename(columns={
    "substancia_cfem_norm": "substancia_cfem_norm_reg_inter"
})

features = features.merge(
    f_reg_inter_tmp,
    left_on=["id_regiao_intermediaria", "substancia_processo_norm"],
    right_on=["id_regiao_intermediaria", "substancia_cfem_norm_reg_inter"],
    how="left"
)

features = features.drop(columns=["substancia_cfem_norm_reg_inter"], errors="ignore")


# ---------------------------------------------------------
# uf + substância
# ---------------------------------------------------------
f_uf_tmp = f_uf.rename(columns={
    "substancia_cfem_norm": "substancia_cfem_norm_uf"
})

features = features.merge(
    f_uf_tmp,
    left_on=["uf", "substancia_processo_norm"],
    right_on=["uf", "substancia_cfem_norm_uf"],
    how="left"
)

features = features.drop(columns=["substancia_cfem_norm_uf"], errors="ignore")

# =========================================================
# 13) LIMPEZA FINAL
# =========================================================
print("13) Ajustando saída final...")

# remove colunas auxiliares duplicadas geradas pelos merges
cols_drop = [c for c in features.columns if c.endswith("_x") or c.endswith("_y")]
if cols_drop:
    features = features.drop(columns=cols_drop)

# colunas auxiliares de normalização que podem ser mantidas ou removidas
# Aqui vou manter nm_substancia e substancia_processo_norm para debug/rastreabilidade.
# Se quiser produção enxuta, remova depois.

# garantir unicidade por processo
features = features.drop_duplicates(subset=["id_processo"], keep="first")

# ordenar colunas: identificação primeiro
cols_front = [
    "id_processo",
    "id_municipio_principal_processo",
    "id_substancia_principal_processo",
    "nm_substancia",
    "substancia_processo_norm",
    "id_regiao_imediata",
    "id_regiao_intermediaria",
    "uf",
]

cols_front = [c for c in cols_front if c in features.columns]
demais = [c for c in features.columns if c not in cols_front]
features = features[cols_front + demais]


# =========================================================
# 14) DIAGNÓSTICOS DE COBERTURA
# =========================================================
print("14) Diagnósticos rápidos...")

total_processos = len(features)
com_substancia = features["id_substancia_principal_processo"].notna().sum()
com_nome_substancia = features["nm_substancia"].notna().sum()
com_match_mun_sub = features["cfem_mun_sub_total_2007_2023"].notna().sum()

print(f"   Total de processos: {total_processos:,}")
print(f"   Processos com código de substância: {com_substancia:,} ({com_substancia / max(total_processos,1):.2%})")
print(f"   Processos com nome de substância mapeado: {com_nome_substancia:,} ({com_nome_substancia / max(total_processos,1):.2%})")
print(f"   Processos com match em município+substância na CFEM: {com_match_mun_sub:,} ({com_match_mun_sub / max(total_processos,1):.2%})")

missing_top = (
    features.isna().mean()
    .sort_values(ascending=False)
    .head(20)
)

print("\n   Top 20 colunas com maior percentual de nulos:")
print(missing_top)


# =========================================================
# 15) SALVAR
# =========================================================
print("15) Salvando arquivo final...")
ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)
features.to_parquet(ARQ_SAIDA, index=False)

print(f"\nArquivo gerado com sucesso em:\n{ARQ_SAIDA}")
print(f"Shape final: {features.shape}")
print("Concluído.")



## ==============================
## AUDITORIA

auditoria = features.copy()

auditoria["flag_sem_municipio_principal"] = auditoria["id_municipio_principal_processo"].isna().astype("int8")
auditoria["flag_sem_substancia_principal"] = auditoria["id_substancia_principal_processo"].isna().astype("int8")
auditoria["flag_sem_nome_substancia"] = auditoria["nm_substancia"].isna().astype("int8")
auditoria["flag_sem_match_cfem_mun_sub"] = auditoria["cfem_mun_sub_total_2007_2023"].isna().astype("int8")

print("\nDistribuição geral dos problemas:")
print(auditoria[
    [
        "flag_sem_municipio_principal",
        "flag_sem_substancia_principal",
        "flag_sem_nome_substancia",
        "flag_sem_match_cfem_mun_sub"
    ]
].mean().sort_values(ascending=False))

print("\nTop substâncias sem match:")
print(
    auditoria.loc[auditoria["flag_sem_match_cfem_mun_sub"] == 1, "nm_substancia"]
    .value_counts(dropna=False)
    .head(30)
)

print("\nTop municípios sem match:")
print(
    auditoria.loc[auditoria["flag_sem_match_cfem_mun_sub"] == 1, "id_municipio_principal_processo"]
    .value_counts(dropna=False)
    .head(30)
)
