# macroclusters_territoriais.py

import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from config_paths import CAMINHO_OUTPUT, CAMINHO_BRONZE, CAMINHO_RAW, CAMINHO_SILVER


# ============================================================
# CAMINHOS
# ============================================================

ARQ_PREDICOES = CAMINHO_OUTPUT / "predicoes_base_completa.parquet"
ARQ_MUNICIPIOS_INFO = CAMINHO_BRONZE / "municipios.parquet"
ARQ_MUNICIPIOS_GEO = CAMINHO_RAW / "municipios_geo.geojson"
ARQ_BRASIL_GEO = CAMINHO_RAW / "brasil_geo.geojson"

ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"
ARQ_CFEM_SUB = CAMINHO_SILVER / "cfem_por_processo.parquet"

PASTA_SAIDA = CAMINHO_OUTPUT / "macroclusters_territoriais"
PASTA_MAPAS = PASTA_SAIDA / "mapas"

PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
PASTA_MAPAS.mkdir(parents=True, exist_ok=True)


# ============================================================
# PARÂMETROS
# ============================================================

CRS_METRICO = "EPSG:5880"
CRS_MAPA = "EPSG:4326"

TOP_N_SUBSTANCIAS_CFEM = 50 # as 50 primeiras substâncias na ordem de importância
MIN_DMS_PREVISTOS_MUNICIPIO = 1 # mínimo de dms previstos para um município ser considerado
MIN_DMS_CLUSTER = 2 # mínimo de dms previstos para um cluster ser considerado
MIN_MUNICIPIOS_CLUSTER = 1 # mínimo de municípios para um cluster ser considerado
QUANTIL_SCORE_MUNICIPAL = 0.80 # quantil para definir o score municipal, por exemplo: 0.80 significa que o município precisa estar entre os 20% melhores para aquela substância
MIN_LQ = 1.0 # mínimo de LQ para um município ser considerado, por exemplo: 1.0 significa que o município precisa ter pelo menos a média nacional de concentração para aquela substância
SUAVIZAR_CLUSTER_KM = 15 # distância em km para suavizar os clusters


# ============================================================
# UF E CAPITAIS
# ============================================================

MAPA_UF_IBGE = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA",
    "16": "AP", "17": "TO", "21": "MA", "22": "PI", "23": "CE",
    "24": "RN", "25": "PB", "26": "PE", "27": "AL", "28": "SE",
    "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP",
    "41": "PR", "42": "SC", "43": "RS", "50": "MS", "51": "MT",
    "52": "GO", "53": "DF",
}

CAPITAIS_UF = {
    "AC": "Rio Branco", "AL": "Maceió", "AP": "Macapá", "AM": "Manaus",
    "BA": "Salvador", "CE": "Fortaleza", "DF": "Brasília", "ES": "Vitória",
    "GO": "Goiânia", "MA": "São Luís", "MT": "Cuiabá",
    "MS": "Campo Grande", "MG": "Belo Horizonte", "PA": "Belém",
    "PB": "João Pessoa", "PR": "Curitiba", "PE": "Recife",
    "PI": "Teresina", "RJ": "Rio de Janeiro", "RN": "Natal",
    "RS": "Porto Alegre", "RO": "Porto Velho", "RR": "Boa Vista",
    "SC": "Florianópolis", "SP": "São Paulo", "SE": "Aracaju",
    "TO": "Palmas",
}


# ============================================================
# FUNÇÕES
# ============================================================

def preparar_brasil_geo(gdf):
    gdf = gdf.copy()
    gdf["codarea"] = gdf["codarea"].astype(str).str.zfill(2)
    gdf["UF"] = gdf["codarea"].map(MAPA_UF_IBGE)
    return gdf


def limpar_nome_arquivo(txt):
    txt = str(txt)
    trocas = {
        "/": "_", "\\": "_", " ": "_",
        "ã": "a", "á": "a", "à": "a", "â": "a",
        "é": "e", "ê": "e", "í": "i",
        "ó": "o", "ô": "o", "ú": "u", "ç": "c",
        "Ã": "A", "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U", "Ç": "C"
    }
    for a, b in trocas.items():
        txt = txt.replace(a, b)
    return txt


def formatar_substancia(nome):
    if pd.isna(nome):
        return "Substância não informada"
    return str(nome).strip().lower().capitalize()


def bbox_expandido(gdf, margem=0.08):
    minx, miny, maxx, maxy = gdf.total_bounds
    dx = maxx - minx
    dy = maxy - miny

    if dx == 0:
        dx = 0.5
    if dy == 0:
        dy = 0.5

    return (
        minx - dx * margem,
        maxx + dx * margem,
        miny - dy * margem,
        maxy + dy * margem
    )



# ============================================================
# LEITURA
# ============================================================

df = pd.read_parquet(ARQ_PREDICOES)
mun_info = pd.read_parquet(ARQ_MUNICIPIOS_INFO)
subst = pd.read_parquet(ARQ_SUBSTANCIA)
cfem = pd.read_parquet(ARQ_CFEM_SUB)

mun_geo = gpd.read_file(ARQ_MUNICIPIOS_GEO)
brasil_geo = gpd.read_file(ARQ_BRASIL_GEO)


# ============================================================
# PADRONIZAÇÕES
# ============================================================

df["id_top1_mun"] = df["id_top1_mun"].astype(str)
df["id_top1_sub_grupo"] = df["id_top1_sub_grupo"].astype(str)

mun_info = mun_info.rename(columns={"Município_Código": "id_top1_mun"})
mun_info["id_top1_mun"] = mun_info["id_top1_mun"].astype(str)

subst = subst.rename(columns={
    "IDSubstancia": "id_top1_sub_grupo",
    "NMSubstancia": "nome_substancia"
})
subst["id_top1_sub_grupo"] = subst["id_top1_sub_grupo"].astype(str)

cfem = cfem.rename(columns={"id_sub_grupo": "id_top1_sub_grupo"})
cfem["id_top1_sub_grupo"] = cfem["id_top1_sub_grupo"].astype(str)

mun_geo = mun_geo.rename(columns={"codarea": "id_top1_mun"})
mun_geo["id_top1_mun"] = mun_geo["id_top1_mun"].astype(str)

if mun_geo.crs is None:
    mun_geo = mun_geo.set_crs("EPSG:4674", allow_override=True)

if brasil_geo.crs is None:
    brasil_geo = brasil_geo.set_crs("EPSG:4674", allow_override=True)

brasil_geo = preparar_brasil_geo(brasil_geo)

mun_geo = mun_geo.to_crs(CRS_METRICO)
brasil_geo = brasil_geo.to_crs(CRS_METRICO)


# ============================================================
# ENRIQUECER BASE
# ============================================================

df = df.merge(mun_info, on="id_top1_mun", how="left")
df = df.merge(subst, on="id_top1_sub_grupo", how="left")
df = df.merge(cfem, on="id_top1_sub_grupo", how="left")

df["ordem_importancia"] = df["ordem_importancia"].fillna(9999)
df["cfem (M R$)"] = df["cfem (M R$)"].fillna(0)


# ============================================================
# BASE FUTURA
# ============================================================

df_futuro = df[
    (df["teve_sucesso_evento"] == 0) &
    (df["foi_previsto"] == 1)
].copy()

df_futuro["sucesso_futuro_previsto"] = (
    df_futuro["classe_ensemble"] == 1
).astype(int)

df_futuro["valor_substancia"] = (
    1 / df_futuro["ordem_importancia"].clip(lower=1)
)

df_futuro["potencial_dm"] = (
    df_futuro["prob_media"] *
    df_futuro["sucesso_futuro_previsto"] *
    df_futuro["valor_substancia"]
)


# ============================================================
# MUNICÍPIO X SUBSTÂNCIA
# ============================================================

mun_sub = (
    df_futuro
    .groupby(["id_top1_mun", "id_top1_sub_grupo"])
    .agg(
        municipio=("Município_Nome", "first"),
        uf=("UF", "first"),
        uf_nome=("UF_Nome", "first"),
        regiao_brasil=("Regiao_Brasil", "first"),
        regiao_imediata=("Regiao_Imediata_Nome", "first"),
        regiao_intermediaria=("Regiao_Intermediaria_Nome", "first"),
        nome_substancia=("nome_substancia", "first"),
        ordem_importancia=("ordem_importancia", "first"),
        cfem_total_sub=("cfem (M R$)", "first"),
        qtd_dms_futuros=("DSProcesso", "count"),
        qtd_previstos_sucesso=("sucesso_futuro_previsto", "sum"),
        prob_media=("prob_media", "mean"),
        prob_mediana=("prob_media", "median"),
        soma_probabilidade=("prob_media", "sum"),
        potencial_ponderado=("potencial_dm", "sum")
    )
    .reset_index()
)

mun_sub["perc_sucesso_previsto"] = (
    mun_sub["qtd_previstos_sucesso"] /
    mun_sub["qtd_dms_futuros"]
)

mun_sub["score_municipal"] = (
    mun_sub["potencial_ponderado"] *
    np.log1p(mun_sub["qtd_previstos_sucesso"])
)


# ============================================================
# LOCATION QUOTIENT
# ============================================================

total_mun = (
    mun_sub
    .groupby("id_top1_mun")["qtd_previstos_sucesso"]
    .sum()
    .rename("total_previsto_municipio")
    .reset_index()
)

total_sub = (
    mun_sub
    .groupby("id_top1_sub_grupo")["qtd_previstos_sucesso"]
    .sum()
    .rename("total_previsto_substancia")
    .reset_index()
)

total_brasil = mun_sub["qtd_previstos_sucesso"].sum()

mun_sub = mun_sub.merge(total_mun, on="id_top1_mun", how="left")
mun_sub = mun_sub.merge(total_sub, on="id_top1_sub_grupo", how="left")

mun_sub["share_local_substancia"] = (
    mun_sub["qtd_previstos_sucesso"] /
    mun_sub["total_previsto_municipio"]
)

mun_sub["share_nacional_substancia"] = (
    mun_sub["total_previsto_substancia"] /
    total_brasil
)

mun_sub["LQ"] = (
    mun_sub["share_local_substancia"] /
    mun_sub["share_nacional_substancia"]
)

mun_sub = mun_sub.replace([np.inf, -np.inf], np.nan)
mun_sub["LQ"] = mun_sub["LQ"].fillna(0)


# ============================================================
# CANDIDATOS
# ============================================================

mun_sub["limiar_score_substancia"] = (
    mun_sub
    .groupby("id_top1_sub_grupo")["score_municipal"]
    .transform(lambda x: x.quantile(QUANTIL_SCORE_MUNICIPAL))
)

candidatos = mun_sub[
    (mun_sub["ordem_importancia"] <= TOP_N_SUBSTANCIAS_CFEM) &
    (mun_sub["qtd_previstos_sucesso"] >= MIN_DMS_PREVISTOS_MUNICIPIO) &
    (mun_sub["score_municipal"] >= mun_sub["limiar_score_substancia"]) &
    (mun_sub["LQ"] >= MIN_LQ)
].copy()


# ============================================================
# GEOMETRIA DOS CANDIDATOS
# ============================================================

gdf_cand = mun_geo.merge(
    candidatos,
    on="id_top1_mun",
    how="inner"
).to_crs(CRS_METRICO)


# ============================================================
# MACROCLUSTERS
# ============================================================

def gerar_macroclusters_contiguos(gdf):
    resultados = []
    cluster_global = 1

    for sub, base in gdf.groupby("id_top1_sub_grupo"):

        base = base.copy().reset_index(drop=True)

        if len(base) < MIN_MUNICIPIOS_CLUSTER:
            continue

        sindex = base.sindex
        G = nx.Graph()
        G.add_nodes_from(base.index)

        for i, geom in enumerate(base.geometry):
            possiveis = list(sindex.intersection(geom.bounds))

            for j in possiveis:
                if i >= j:
                    continue

                if geom.touches(base.geometry.iloc[j]) or geom.intersects(base.geometry.iloc[j]):
                    G.add_edge(i, j)

        for comp in nx.connected_components(G):
            idx = list(comp)
            pedaco = base.iloc[idx].copy()

            qtd_mun = pedaco["id_top1_mun"].nunique()
            qtd_dms = pedaco["qtd_previstos_sucesso"].sum()

            if qtd_mun < MIN_MUNICIPIOS_CLUSTER:
                continue

            if qtd_dms < MIN_DMS_CLUSTER:
                continue

            geom_cluster = pedaco.geometry.union_all()

            buffer_m = SUAVIZAR_CLUSTER_KM * 1000
            geom_cluster_suave = geom_cluster.buffer(buffer_m).buffer(-buffer_m * 0.6)

            resumo = {
                "macrocluster_id": cluster_global,
                "id_top1_sub_grupo": sub,
                "nome_substancia": pedaco["nome_substancia"].iloc[0],
                "ordem_importancia": pedaco["ordem_importancia"].iloc[0],
                "cfem_total_sub": pedaco["cfem_total_sub"].iloc[0],
                "qtd_municipios": qtd_mun,
                "qtd_dms_futuros": pedaco["qtd_dms_futuros"].sum(),
                "qtd_previstos_sucesso": qtd_dms,
                "prob_media_cluster": np.average(
                    pedaco["prob_media"],
                    weights=pedaco["qtd_dms_futuros"]
                ),
                "soma_probabilidade": pedaco["soma_probabilidade"].sum(),
                "potencial_ponderado": pedaco["potencial_ponderado"].sum(),
                "LQ_medio": pedaco["LQ"].mean(),
                "uf_principal": pedaco["uf"].mode().iloc[0],
                "regiao_intermediaria_principal": pedaco["regiao_intermediaria"].mode().iloc[0],
                "municipios_ids": "|".join(
                    pedaco["id_top1_mun"].astype(str).unique().tolist()
                ),
                "municipios": ", ".join(
                    pedaco
                    .sort_values("score_municipal", ascending=False)["municipio"]
                    .dropna()
                    .head(5)
                    .astype(str)
                    .tolist()
                ),
                "geometry": geom_cluster_suave
            }

            resultados.append(resumo)
            cluster_global += 1

    if not resultados:
        return gpd.GeoDataFrame(
            columns=["geometry"],
            geometry="geometry",
            crs=CRS_METRICO
        )

    return gpd.GeoDataFrame(
        resultados,
        geometry="geometry",
        crs=CRS_METRICO
    )


macroclusters = gerar_macroclusters_contiguos(gdf_cand)


# ============================================================
# SCORE FINAL
# ============================================================

if len(macroclusters) > 0:
    macroclusters["score_prioridade"] = (
        macroclusters["potencial_ponderado"] *
        np.log1p(macroclusters["qtd_previstos_sucesso"]) *
        np.log1p(macroclusters["qtd_municipios"]) *
        macroclusters["LQ_medio"]
    )

    macroclusters = macroclusters.sort_values(
        "score_prioridade",
        ascending=False
    )


# ============================================================
# EXPORTAR
# ============================================================

mun_sub.to_parquet(
    PASTA_SAIDA / "base_municipio_substancia_completa.parquet",
    index=False
)

candidatos.to_parquet(
    PASTA_SAIDA / "municipios_candidatos_macrocluster.parquet",
    index=False
)

if len(macroclusters) > 0:

    macroclusters.to_parquet(
        PASTA_SAIDA / "macroclusters_territoriais.parquet",
        index=False
    )

    macroclusters.drop(columns="geometry").to_csv(
        PASTA_SAIDA / "resumo_macroclusters_territoriais.csv",
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )

    macroclusters.to_crs(CRS_MAPA).to_file(
        PASTA_SAIDA / "macroclusters_territoriais.geojson",
        driver="GeoJSON"
    )

# ============================================================
# MACROCLUSTERS ATUAIS — PROCESSOS COM SUCESSO JÁ OBSERVADO
# ============================================================

df_atual = df[
    df["teve_sucesso_evento"] == 1
].copy()

df_atual["sucesso_futuro_previsto"] = 1

df_atual["valor_substancia"] = (
    1 / df_atual["ordem_importancia"].clip(lower=1)
)

df_atual["potencial_dm"] = (
    df_atual["valor_substancia"]
)

mun_sub_atual = (
    df_atual
    .groupby(["id_top1_mun", "id_top1_sub_grupo"])
    .agg(
        municipio=("Município_Nome", "first"),
        uf=("UF", "first"),
        uf_nome=("UF_Nome", "first"),
        regiao_brasil=("Regiao_Brasil", "first"),
        regiao_imediata=("Regiao_Imediata_Nome", "first"),
        regiao_intermediaria=("Regiao_Intermediaria_Nome", "first"),
        nome_substancia=("nome_substancia", "first"),
        ordem_importancia=("ordem_importancia", "first"),
        cfem_total_sub=("cfem (M R$)", "first"),
        qtd_dms_futuros=("DSProcesso", "count"),
        qtd_previstos_sucesso=("sucesso_futuro_previsto", "sum"),
        prob_media=("prob_media", "mean"),
        prob_mediana=("prob_media", "median"),
        soma_probabilidade=("prob_media", "sum"),
        potencial_ponderado=("potencial_dm", "sum"),
    )
    .reset_index()
)

mun_sub_atual["perc_sucesso_previsto"] = 1.0

mun_sub_atual["score_municipal"] = (
    mun_sub_atual["potencial_ponderado"] *
    np.log1p(mun_sub_atual["qtd_previstos_sucesso"])
)

total_mun_atual = (
    mun_sub_atual
    .groupby("id_top1_mun")["qtd_previstos_sucesso"]
    .sum()
    .rename("total_previsto_municipio")
    .reset_index()
)

total_sub_atual = (
    mun_sub_atual
    .groupby("id_top1_sub_grupo")["qtd_previstos_sucesso"]
    .sum()
    .rename("total_previsto_substancia")
    .reset_index()
)

total_brasil_atual = mun_sub_atual["qtd_previstos_sucesso"].sum()

mun_sub_atual = mun_sub_atual.merge(total_mun_atual, on="id_top1_mun", how="left")
mun_sub_atual = mun_sub_atual.merge(total_sub_atual, on="id_top1_sub_grupo", how="left")

mun_sub_atual["share_local_substancia"] = (
    mun_sub_atual["qtd_previstos_sucesso"] /
    mun_sub_atual["total_previsto_municipio"]
)

mun_sub_atual["share_nacional_substancia"] = (
    mun_sub_atual["total_previsto_substancia"] /
    total_brasil_atual
)

mun_sub_atual["LQ"] = (
    mun_sub_atual["share_local_substancia"] /
    mun_sub_atual["share_nacional_substancia"]
)

mun_sub_atual = mun_sub_atual.replace([np.inf, -np.inf], np.nan)
mun_sub_atual["LQ"] = mun_sub_atual["LQ"].fillna(0)

mun_sub_atual["limiar_score_substancia"] = (
    mun_sub_atual
    .groupby("id_top1_sub_grupo")["score_municipal"]
    .transform(lambda x: x.quantile(QUANTIL_SCORE_MUNICIPAL))
)

candidatos_atual = mun_sub_atual[
    (mun_sub_atual["ordem_importancia"] <= TOP_N_SUBSTANCIAS_CFEM) &
    (mun_sub_atual["qtd_previstos_sucesso"] >= MIN_DMS_PREVISTOS_MUNICIPIO) &
    (mun_sub_atual["score_municipal"] >= mun_sub_atual["limiar_score_substancia"]) &
    (mun_sub_atual["LQ"] >= MIN_LQ)
].copy()

gdf_cand_atual = mun_geo.merge(
    candidatos_atual,
    on="id_top1_mun",
    how="inner"
).to_crs(CRS_METRICO)

macroclusters_atuais = gerar_macroclusters_contiguos(gdf_cand_atual)

if len(macroclusters_atuais) > 0:
    macroclusters_atuais["score_prioridade"] = (
        macroclusters_atuais["potencial_ponderado"] *
        np.log1p(macroclusters_atuais["qtd_previstos_sucesso"]) *
        np.log1p(macroclusters_atuais["qtd_municipios"]) *
        macroclusters_atuais["LQ_medio"]
    )

    macroclusters_atuais = macroclusters_atuais.sort_values(
        "score_prioridade",
        ascending=False
    )

    macroclusters_atuais.to_parquet(
        PASTA_SAIDA / "macroclusters_territoriais_atuais.parquet",
        index=False
    )

    macroclusters_atuais.drop(columns="geometry").to_csv(
        PASTA_SAIDA / "resumo_macroclusters_territoriais_atuais.csv",
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )

    macroclusters_atuais.to_crs(CRS_MAPA).to_file(
        PASTA_SAIDA / "macroclusters_territoriais_atuais.geojson",
        driver="GeoJSON"
    )

# ============================================================
# MAPA NACIONAL
# ============================================================

if len(macroclusters) > 0:

    macroclusters["nome_substancia_legenda"] = (
        macroclusters["nome_substancia"]
        .apply(formatar_substancia)
    )

    municipios_map = mun_geo.to_crs(CRS_MAPA)
    brasil_map = brasil_geo.to_crs(CRS_MAPA)
    macro_map = macroclusters.to_crs(CRS_MAPA)

    contorno_brasil = brasil_map.dissolve()

    brasil_rotulos = brasil_map.copy()
    brasil_rotulos["ponto_rotulo"] = brasil_rotulos.geometry.representative_point()

    fig, ax = plt.subplots(figsize=(6.3, 6.3))

    municipios_map.boundary.plot(
        ax=ax,
        linewidth=0.03,
        color="#eeeeee"
    )

    brasil_map.boundary.plot(
        ax=ax,
        linewidth=0.5,
        color="#555555"
    )

    macro_map.plot(
        ax=ax,
        column="nome_substancia_legenda",
        categorical=True,
        legend=True,
        alpha=0.68,
        edgecolor="black",
        cmap="tab20",   # <- paleta
        linewidth=0.3
    )

    contorno_brasil.boundary.plot(
        ax=ax,
        linewidth=0.8,
        color="black"
    )

    for _, row in brasil_rotulos.iterrows():
        p = row["ponto_rotulo"]

        ax.text(
            p.x,
            p.y,
            row["UF"],
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            color="black",
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.70,
                boxstyle="round,pad=0.15"
            )
        )

    ax.set_title(
        "Macroclusters territoriais de potencial mineral futuro por substância",
        fontsize=10
    )

    ax.set_axis_off()
    plt.tight_layout()

    plt.savefig(
        PASTA_MAPAS / "01_macroclusters_brasil_substancia_com_ufs.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



# ============================================================
# MAPAS POR UF
# ============================================================

if len(macroclusters) > 0:

    macro_m = macroclusters.to_crs(CRS_METRICO)
    mun_m = mun_geo.to_crs(CRS_METRICO)
    brasil_m = brasil_geo.to_crs(CRS_METRICO)

    top_ufs = (
        macro_m
        .sort_values("score_prioridade", ascending=False)
        ["uf_principal"]
        .dropna()
        .drop_duplicates()
        .head(12)
        .tolist()
    )

    for uf in top_ufs:

        macro_uf = macro_m[macro_m["uf_principal"] == uf].copy()

        if macro_uf.empty:
            continue

        uf_gdf = brasil_m[brasil_m["UF"] == uf].copy()

        if uf_gdf.empty:
            municipios_uf_ids = mun_info[
                mun_info["UF"] == uf
            ]["id_top1_mun"].astype(str).unique()

            uf_gdf = mun_m[
                mun_m["id_top1_mun"].astype(str).isin(municipios_uf_ids)
            ].copy()

        municipios_uf = mun_m[
            mun_m.intersects(uf_gdf.union_all())
        ].copy()

        minx, maxx, miny, maxy = bbox_expandido(uf_gdf, margem=0.08)

        # Municípios dos clusters
        ids_municipios_cluster = []

        for ids in macro_uf["municipios_ids"].dropna():
            ids_municipios_cluster.extend(str(ids).split("|"))

        ids_municipios_cluster = list(set(ids_municipios_cluster))

        municipios_cluster = mun_m[
            mun_m["id_top1_mun"].astype(str).isin(ids_municipios_cluster)
        ].copy()

        municipios_cluster["ponto_municipio"] = municipios_cluster.geometry.representative_point()
        pontos_municipios = municipios_cluster.set_geometry("ponto_municipio")

        # Capital do estado
        nome_capital = CAPITAIS_UF.get(uf)

        capital_gdf = gpd.GeoDataFrame(
            columns=municipios_uf.columns,
            geometry="geometry",
            crs=municipios_uf.crs
        )

        if nome_capital is not None:
            capital_ids = mun_info[
                (mun_info["UF"] == uf) &
                (mun_info["Município_Nome"].str.lower() == nome_capital.lower())
            ]["id_top1_mun"].astype(str)

            capital_gdf = municipios_uf[
                municipios_uf["id_top1_mun"].astype(str).isin(capital_ids)
            ].copy()

        if len(capital_gdf) > 0:
            capital_gdf["ponto_capital"] = capital_gdf.geometry.representative_point()
            capital_ponto = capital_gdf.set_geometry("ponto_capital")
        else:
            capital_ponto = gpd.GeoDataFrame(
                columns=["geometry"],
                geometry="geometry",
                crs=municipios_uf.crs
            )

        fig, ax = plt.subplots(figsize=(6.3, 6.3))

        municipios_uf.plot(
            ax=ax,
            color="#f5f5f5",
            edgecolor="#d9d9d9",
            linewidth=0.25
        )

        uf_gdf.boundary.plot(
            ax=ax,
            color="#555555",
            linewidth=1.1
        )

        macro_uf.plot(
            ax=ax,
            column="nome_substancia_legenda",
            categorical=True,
            legend=True,
            alpha=0.72,
            edgecolor="black",
            linewidth=0.7
        )

        if len(pontos_municipios) > 0:
            pontos_municipios.plot(
                ax=ax,
                color="#333333",
                markersize=14,
                alpha=0.9,
                label="Centro/sede municipal"
            )

        if len(capital_ponto) > 0:
            # círculo externo
            capital_ponto.plot(
                ax=ax,
                marker="o",
                markersize=85,
                facecolor="white",
                edgecolor="#222222",
                linewidth=1.3,
                zorder=20
            )

            # ponto interno
            capital_ponto.plot(
                ax=ax,
                marker="o",
                markersize=30,
                color="#222222",
                zorder=21
            )

        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)

        # Rótulo da capital
        if len(capital_ponto) > 0:
            ponto_cap = capital_ponto.geometry.iloc[0]

            ax.text(
                ponto_cap.x + (maxx - minx) * 0.015,
                ponto_cap.y + (maxy - miny) * 0.015,
                nome_capital,
                fontsize=8,
                fontweight="bold",
                color="#343434",
                ha="left",
                va="bottom",
                zorder=22
            )

        # ============================================================
        # RÓTULOS DOS CLUSTERS
        # ============================================================

        offsets = [
            (0.05,  0.04),   # nordeste
            (-0.05, 0.04),   # noroeste
            (0.05, -0.04),   # sudeste
            (-0.05, -0.04),  # sudoeste
        ]

        for i, (_, row_cluster) in enumerate(macro_uf.iterrows()):

            ponto = row_cluster.geometry.representative_point()

            dx, dy = offsets[i % len(offsets)]

            x_offset = (maxx - minx) * dx
            y_offset = (maxy - miny) * dy

            ha = "left" if dx > 0 else "right"

            nome_sub = formatar_substancia(
                row_cluster["nome_substancia"]
            )

            municipio_principal = (
                str(row_cluster["municipios"])
                .split(",")[0]
                .strip()
            )

            texto = (
                rf"$\bf{{{nome_sub}}}$"
                "\n"
                f"{row_cluster["municipios"]}\n"
                f"{int(row_cluster['qtd_previstos_sucesso'])} DMs | "
                f"P={row_cluster['prob_media_cluster']:.2f}"
            )

            ax.annotate(
                texto,
                xy=(ponto.x, ponto.y),
                xytext=(ponto.x + x_offset, ponto.y + y_offset),
                fontsize=8,
                color="#222222",
                ha=ha,
                va="center",
                bbox=dict(
                    facecolor="white",
                    edgecolor="#777777",
                    alpha=0.88,
                    boxstyle="round,pad=0.25"
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color="#777777",
                    lw=0.8
                ),
                zorder=30
            )

        # escala_km = definir_escala_por_tamanho(uf_gdf)
        # adicionar_rosa_dos_ventos(ax, cor="#666666")
        # adicionar_escala_km(ax, comprimento_km=escala_km, cor="#666666")

        qtd_clusters = macro_uf["macrocluster_id"].nunique()
        qtd_dms = int(macro_uf["qtd_previstos_sucesso"].sum())

        prob_media = np.average(
            macro_uf["prob_media_cluster"],
            weights=macro_uf["qtd_previstos_sucesso"]
        )

        ax.set_title(
            f"Macroclusters territoriais de potencial mineral futuro — {uf}\n"
            f"{qtd_clusters} macrocluster(s) | "
            f"{qtd_dms} DMs previstos | "
            f"Prob. média ponderada: {prob_media:.2f}",
            fontsize=9
        )

        ax.set_axis_off()
        plt.tight_layout()

        plt.savefig(
            PASTA_MAPAS / f"02_macroclusters_{uf}_zoom_estado.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# ============================================================
# MAPA NACIONAL — MACROCLUSTERS ATUAIS
# ============================================================

if len(macroclusters_atuais) > 0:

    macroclusters_atuais["nome_substancia_legenda"] = (
        macroclusters_atuais["nome_substancia"]
        .apply(formatar_substancia)
    )

    municipios_map = mun_geo.to_crs(CRS_MAPA)
    brasil_map = brasil_geo.to_crs(CRS_MAPA)
    macro_atual_map = macroclusters_atuais.to_crs(CRS_MAPA)

    contorno_brasil = brasil_map.dissolve()

    brasil_rotulos = brasil_map.copy()
    brasil_rotulos["ponto_rotulo"] = brasil_rotulos.geometry.representative_point()

    fig, ax = plt.subplots(figsize=(6.3, 6.3))

    municipios_map.boundary.plot(
        ax=ax,
        linewidth=0.03,
        color="#eeeeee"
    )

    brasil_map.boundary.plot(
        ax=ax,
        linewidth=0.5,
        color="#555555"
    )

    macro_atual_map.plot(
        ax=ax,
        column="nome_substancia_legenda",
        categorical=True,
        legend=True,
        alpha=0.68,
        
        edgecolor="black",
        linewidth=0.3
    )

    contorno_brasil.boundary.plot(
        ax=ax,
        linewidth=1.4,
        color="black"
    )

    for _, row in brasil_rotulos.iterrows():
        p = row["ponto_rotulo"]

        ax.text(
            p.x,
            p.y,
            row["UF"],
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            color="black",
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.70,
                boxstyle="round,pad=0.15"
            )
        )

    ax.set_title(
        "Macroclusters territoriais atuais — processos com sucesso observado",
        fontsize=10
    )

    ax.set_axis_off()
    plt.tight_layout()

    plt.savefig(
        PASTA_MAPAS / "03_macroclusters_brasil_sucesso_atual_com_ufs.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# TRANSCRIÇÃO DOS DADOS DOS MAPAS EM TXT
# ============================================================

ARQ_TRANSCRICAO = PASTA_SAIDA / "transcricao_dados_mapas_macroclusters.txt"


def escrever_transcricao_mapas():
    linhas = []

    linhas.append("=" * 80)
    linhas.append("TRANSCRIÇÃO DOS DADOS DOS MAPAS — MACROCLUSTERS TERRITORIAIS")
    linhas.append("=" * 80)
    linhas.append("")
    linhas.append(f"Pasta de saída: {PASTA_SAIDA}")
    linhas.append(f"Pasta dos mapas: {PASTA_MAPAS}")
    linhas.append("")

    linhas.append("=" * 80)
    linhas.append("PARÂMETROS UTILIZADOS")
    linhas.append("=" * 80)
    linhas.append(f"TOP_N_SUBSTANCIAS_CFEM: {TOP_N_SUBSTANCIAS_CFEM}")
    linhas.append(f"MIN_DMS_PREVISTOS_MUNICIPIO: {MIN_DMS_PREVISTOS_MUNICIPIO}")
    linhas.append(f"MIN_DMS_CLUSTER: {MIN_DMS_CLUSTER}")
    linhas.append(f"MIN_MUNICIPIOS_CLUSTER: {MIN_MUNICIPIOS_CLUSTER}")
    linhas.append(f"QUANTIL_SCORE_MUNICIPAL: {QUANTIL_SCORE_MUNICIPAL}")
    linhas.append(f"MIN_LQ: {MIN_LQ}")
    linhas.append(f"SUAVIZAR_CLUSTER_KM: {SUAVIZAR_CLUSTER_KM}")
    linhas.append("")

    linhas.append("=" * 80)
    linhas.append("RESUMO GERAL")
    linhas.append("=" * 80)
    linhas.append(f"Total de registros município-substância: {len(mun_sub):,}")
    linhas.append(f"Total de municípios candidatos: {candidatos['id_top1_mun'].nunique():,}")
    linhas.append(f"Total de combinações candidatas município-substância: {len(candidatos):,}")
    linhas.append(f"Total de macroclusters gerados: {len(macroclusters):,}")
    linhas.append("")

    if len(macroclusters) == 0:
        linhas.append("Nenhum macrocluster foi gerado com os parâmetros atuais.")
        linhas.append("")
    else:
        total_dms = int(macroclusters["qtd_previstos_sucesso"].sum())
        total_municipios = int(macroclusters["qtd_municipios"].sum())
        total_substancias = macroclusters["id_top1_sub_grupo"].nunique()

        prob_media_pond = np.average(
            macroclusters["prob_media_cluster"],
            weights=macroclusters["qtd_previstos_sucesso"]
        )

        linhas.append(f"Total de DMs previstos como sucesso nos macroclusters: {total_dms:,}")
        linhas.append(f"Soma de municípios nos macroclusters: {total_municipios:,}")
        linhas.append(f"Total de substâncias distintas nos macroclusters: {total_substancias:,}")
        linhas.append(f"Probabilidade média ponderada geral: {prob_media_pond:.4f}")
        linhas.append("")

        linhas.append("=" * 80)
        linhas.append("MAPA NACIONAL")
        linhas.append("=" * 80)
        linhas.append("Arquivo gerado:")
        linhas.append("01_macroclusters_brasil_substancia_com_ufs.png")
        linhas.append("")
        linhas.append("Descrição:")
        linhas.append(
            "Mapa nacional com os macroclusters territoriais de potencial mineral "
            "futuro, classificados por substância."
        )
        linhas.append("")

        linhas.append("Resumo por substância:")
        linhas.append("-" * 80)

        resumo_sub = (
            macroclusters
            .groupby("nome_substancia")
            .agg(
                qtd_macroclusters=("macrocluster_id", "count"),
                qtd_municipios=("qtd_municipios", "sum"),
                qtd_dms_previstos=("qtd_previstos_sucesso", "sum"),
                prob_media=("prob_media_cluster", "mean"),
                soma_probabilidade=("soma_probabilidade", "sum"),
                potencial_ponderado=("potencial_ponderado", "sum"),
                LQ_medio=("LQ_medio", "mean"),
                score_prioridade=("score_prioridade", "sum"),
            )
            .reset_index()
            .sort_values("score_prioridade", ascending=False)
        )

        for _, row in resumo_sub.iterrows():
            linhas.append(f"Substância: {formatar_substancia(row['nome_substancia'])}")
            linhas.append(f"  Macroclusters: {int(row['qtd_macroclusters'])}")
            linhas.append(f"  Municípios: {int(row['qtd_municipios'])}")
            linhas.append(f"  DMs previstos como sucesso: {int(row['qtd_dms_previstos'])}")
            linhas.append(f"  Probabilidade média: {row['prob_media']:.4f}")
            linhas.append(f"  Soma de probabilidade: {row['soma_probabilidade']:.4f}")
            linhas.append(f"  Potencial ponderado: {row['potencial_ponderado']:.6f}")
            linhas.append(f"  LQ médio: {row['LQ_medio']:.4f}")
            linhas.append(f"  Score de prioridade: {row['score_prioridade']:.6f}")
            linhas.append("")

        linhas.append("=" * 80)
        linhas.append("MACROCLUSTERS DETALHADOS")
        linhas.append("=" * 80)
        linhas.append("")

        macro_ord = macroclusters.sort_values(
            "score_prioridade",
            ascending=False
        ).copy()

        for _, row in macro_ord.iterrows():
            linhas.append("-" * 80)
            linhas.append(f"Macrocluster ID: {row['macrocluster_id']}")
            linhas.append(f"Substância: {formatar_substancia(row['nome_substancia'])}")
            linhas.append(f"UF principal: {row['uf_principal']}")
            linhas.append(f"Região intermediária principal: {row['regiao_intermediaria_principal']}")
            linhas.append(f"Municípios principais: {row['municipios']}")
            linhas.append(f"Quantidade de municípios: {int(row['qtd_municipios'])}")
            linhas.append(f"DMs futuros: {int(row['qtd_dms_futuros'])}")
            linhas.append(f"DMs previstos como sucesso: {int(row['qtd_previstos_sucesso'])}")
            linhas.append(f"Probabilidade média do cluster: {row['prob_media_cluster']:.4f}")
            linhas.append(f"Soma de probabilidade: {row['soma_probabilidade']:.4f}")
            linhas.append(f"Potencial ponderado: {row['potencial_ponderado']:.6f}")
            linhas.append(f"LQ médio: {row['LQ_medio']:.4f}")
            linhas.append(f"CFEM total da substância, em M R$: {row['cfem_total_sub']:.4f}")
            linhas.append(f"Ordem de importância da substância: {row['ordem_importancia']}")
            linhas.append(f"Score de prioridade: {row['score_prioridade']:.6f}")
            linhas.append("")

        linhas.append("=" * 80)
        linhas.append("MAPAS POR UF")
        linhas.append("=" * 80)
        linhas.append("")

        if "uf_principal" in macroclusters.columns:
            resumo_uf = (
                macroclusters
                .groupby("uf_principal")
                .agg(
                    qtd_macroclusters=("macrocluster_id", "count"),
                    qtd_municipios=("qtd_municipios", "sum"),
                    qtd_dms_previstos=("qtd_previstos_sucesso", "sum"),
                    prob_media=("prob_media_cluster", "mean"),
                    soma_probabilidade=("soma_probabilidade", "sum"),
                    potencial_ponderado=("potencial_ponderado", "sum"),
                    LQ_medio=("LQ_medio", "mean"),
                    score_prioridade=("score_prioridade", "sum"),
                )
                .reset_index()
                .sort_values("score_prioridade", ascending=False)
            )

            for _, row in resumo_uf.iterrows():
                uf = row["uf_principal"]

                linhas.append("-" * 80)
                linhas.append(f"UF: {uf}")
                linhas.append(f"Arquivo do mapa: 02_macroclusters_{uf}_zoom_estado.png")
                linhas.append(f"Macroclusters: {int(row['qtd_macroclusters'])}")
                linhas.append(f"Municípios nos macroclusters: {int(row['qtd_municipios'])}")
                linhas.append(f"DMs previstos como sucesso: {int(row['qtd_dms_previstos'])}")
                linhas.append(f"Probabilidade média: {row['prob_media']:.4f}")
                linhas.append(f"Soma de probabilidade: {row['soma_probabilidade']:.4f}")
                linhas.append(f"Potencial ponderado: {row['potencial_ponderado']:.6f}")
                linhas.append(f"LQ médio: {row['LQ_medio']:.4f}")
                linhas.append(f"Score de prioridade: {row['score_prioridade']:.6f}")
                linhas.append("")

                macro_uf_txt = macroclusters[
                    macroclusters["uf_principal"] == uf
                ].sort_values("score_prioridade", ascending=False)

                linhas.append("Macroclusters desta UF:")

                for _, m in macro_uf_txt.iterrows():
                    linhas.append(
                        f"  - ID {m['macrocluster_id']} | "
                        f"{formatar_substancia(m['nome_substancia'])} | "
                        f"{int(m['qtd_previstos_sucesso'])} DMs | "
                        f"P={m['prob_media_cluster']:.4f} | "
                        f"Municípios: {m['municipios']}"
                    )

                linhas.append("")

    with open(ARQ_TRANSCRICAO, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))

    print("[OK] Transcrição dos dados dos mapas gerada:")
    print(ARQ_TRANSCRICAO)


escrever_transcricao_mapas()

print("[OK] Macroclusters territoriais gerados.")
print(f"Saída: {PASTA_SAIDA}")