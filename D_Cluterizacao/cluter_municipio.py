# gerar_clusters_municipios_e_mapas_processos.py

import pandas as pd
import geopandas as gpd
import numpy as np

from pathlib import Path
from sklearn.cluster import DBSCAN
from config_paths import CAMINHO_OUTPUT, CAMINHO_BRONZE, CAMINHO_RAW


# ============================================================
# 1. ARQUIVOS
# ============================================================

ARQ_PREDICOES = CAMINHO_OUTPUT / "predicoes_base_completa.parquet"
ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"

ARQ_MUN_GEOJSON = CAMINHO_RAW / "municipios_geo.geojson"
ARQ_MUN_PARQUET = CAMINHO_BRONZE / "municipios_geo.parquet"

ARQ_POLIGONAIS = CAMINHO_BRONZE / "processos_poligonais.parquet"

PASTA_SAIDA = CAMINHO_OUTPUT / "clusters_municipios_processos"
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PARÂMETROS
# ============================================================

CRS_METRICO = "EPSG:5880"

EPS_KM = 150
MIN_SAMPLES = 3


# ============================================================
# 3. CARREGAR BASES
# ============================================================

df = pd.read_parquet(ARQ_PREDICOES)
subst = pd.read_parquet(ARQ_SUBSTANCIA)

df["id_top1_mun"] = df["id_top1_mun"].astype(str)
df["id_top1_sub_grupo"] = df["id_top1_sub_grupo"].astype(str)

subst["IDSubstancia"] = subst["IDSubstancia"].astype(str)

subst = subst.rename(columns={
    "IDSubstancia": "id_top1_sub_grupo",
    "NMSubstancia": "nome_substancia"
})


# ============================================================
# 4. CARREGAR MUNICÍPIOS
# ============================================================

if ARQ_MUN_GEOJSON.exists():
    mun = gpd.read_file(ARQ_MUN_GEOJSON)

    mun = mun.rename(columns={
        "codarea": "id_top1_mun"
    })

    mun["id_top1_mun"] = mun["id_top1_mun"].astype(str)

    if mun.crs is None:
        mun = mun.set_crs("EPSG:4674", allow_override=True)

    mun = mun.to_crs(CRS_METRICO)

else:
    mun_df = pd.read_parquet(ARQ_MUN_PARQUET)

    mun_df = mun_df.rename(columns={
        "Município_Código": "id_top1_mun"
    })

    mun_df["id_top1_mun"] = mun_df["id_top1_mun"].astype(str)

    mun = gpd.GeoDataFrame(
        mun_df,
        geometry=gpd.points_from_xy(mun_df["longitude"], mun_df["latitude"]),
        crs="EPSG:4326"
    ).to_crs(CRS_METRICO)


# Centroides municipais para cluster
mun_centroides = mun.copy()
mun_centroides["geometry_cluster"] = mun_centroides.geometry.centroid
mun_centroides = mun_centroides.set_geometry("geometry_cluster")


# ============================================================
# 5. RESUMO POR MUNICÍPIO E SUBSTÂNCIA
# ============================================================

df = df.merge(
    subst[["id_top1_sub_grupo", "nome_substancia"]],
    on="id_top1_sub_grupo",
    how="left"
)

resumo_mun_sub = (
    df
    .groupby(["id_top1_mun", "id_top1_sub_grupo"])
    .agg(
        nome_substancia=("nome_substancia", "first"),
        uf=("uf", lambda x: x.mode().iloc[0] if not x.mode().empty else None),
        qtd_dms=("DSProcesso", "count"),
        qtd_sucesso_hoje=("teve_sucesso_evento", "sum"),
        qtd_previstos_sucesso=("classe_ensemble", "sum"),
        prob_media=("prob_media", "mean"),
        prob_mediana=("prob_media", "median"),
        soma_probabilidade=("prob_media", "sum"),
        qtd_prob_maior_070=("prob_media", lambda x: (x >= 0.70).sum()),
        qtd_prob_maior_080=("prob_media", lambda x: (x >= 0.80).sum()),
        qtd_prob_maior_090=("prob_media", lambda x: (x >= 0.90).sum())
    )
    .reset_index()
)

# Considerar previsão futura apenas para DMs ainda sem sucesso observado
df_futuro = df[
    (df["teve_sucesso_evento"] == 0) &
    (df["foi_previsto"] == 1)
].copy()

resumo_futuro_mun_sub = (
    df_futuro
    .groupby(["id_top1_mun", "id_top1_sub_grupo"])
    .agg(
        nome_substancia=("nome_substancia", "first"),
        uf=("uf", lambda x: x.mode().iloc[0] if not x.mode().empty else None),
        qtd_dms_sem_sucesso=("DSProcesso", "count"),
        qtd_futuro_previsto_sucesso=("classe_ensemble", "sum"),
        prob_media_futuro=("prob_media", "mean"),
        prob_mediana_futuro=("prob_media", "median"),
        soma_probabilidade_futuro=("prob_media", "sum"),
        qtd_prob_maior_070=("prob_media", lambda x: (x >= 0.70).sum()),
        qtd_prob_maior_080=("prob_media", lambda x: (x >= 0.80).sum()),
        qtd_prob_maior_090=("prob_media", lambda x: (x >= 0.90).sum())
    )
    .reset_index()
)


# ============================================================
# 6. JUNTAR RESUMO COM MUNICÍPIOS
# ============================================================

gdf_mun_sub = mun_centroides.merge(
    resumo_futuro_mun_sub,
    on="id_top1_mun",
    how="inner"
)

gdf_mun_sub = gpd.GeoDataFrame(
    gdf_mun_sub,
    geometry="geometry_cluster",
    crs=CRS_METRICO
)


# ============================================================
# 7. FUNÇÃO DE CLUSTER POR MUNICÍPIO E SUBSTÂNCIA
# ============================================================

def gerar_cluster_municipal_por_substancia(
    gdf,
    eps_km=150,
    min_samples=3
):
    gdf = gdf.copy()
    gdf["cluster_id"] = -1

    eps_metros = eps_km * 1000
    contador_cluster = 0

    for subgrupo, dados in gdf.groupby("id_top1_sub_grupo"):

        if len(dados) < min_samples:
            continue

        coords = np.column_stack([
            dados.geometry.x,
            dados.geometry.y
        ])

        modelo = DBSCAN(
            eps=eps_metros,
            min_samples=min_samples,
            metric="euclidean"
        )

        labels = modelo.fit_predict(coords)

        for label in sorted(set(labels)):
            if label == -1:
                continue

            idx = dados.index[labels == label]
            gdf.loc[idx, "cluster_id"] = contador_cluster
            contador_cluster += 1

    return gdf


gdf_clusters_municipios = gerar_cluster_municipal_por_substancia(
    gdf_mun_sub,
    eps_km=EPS_KM,
    min_samples=MIN_SAMPLES
)


# ============================================================
# 8. RESUMO DOS CLUSTERS MUNICIPAIS
# ============================================================

base_clusters = gdf_clusters_municipios[
    gdf_clusters_municipios["cluster_id"] != -1
].copy()

resumo_clusters_municipios = (
    base_clusters
    .groupby(["cluster_id", "id_top1_sub_grupo"])
    .agg(
        nome_substancia=("nome_substancia", "first"),
        uf_dominante=("uf", lambda x: x.mode().iloc[0] if not x.mode().empty else None),
        qtd_municipios=("id_top1_mun", "nunique"),
        qtd_dms_sem_sucesso=("qtd_dms_sem_sucesso", "sum"),
        qtd_futuro_previsto_sucesso=("qtd_futuro_previsto_sucesso", "sum"),
        prob_media_cluster=("prob_media_futuro", "mean"),
        soma_probabilidade_cluster=("soma_probabilidade_futuro", "sum"),
        qtd_prob_maior_070=("qtd_prob_maior_070", "sum"),
        qtd_prob_maior_080=("qtd_prob_maior_080", "sum"),
        qtd_prob_maior_090=("qtd_prob_maior_090", "sum")
    )
    .reset_index()
)

resumo_clusters_municipios["score_prioridade"] = (
    resumo_clusters_municipios["soma_probabilidade_cluster"] *
    np.log1p(resumo_clusters_municipios["qtd_futuro_previsto_sucesso"])
)

resumo_clusters_municipios = resumo_clusters_municipios.sort_values(
    ["score_prioridade", "prob_media_cluster"],
    ascending=False
)


# ============================================================
# 9. MAPA DOS PROCESSOS COM SUCESSO USANDO POLIGONAIS
# ============================================================

pol = gpd.read_parquet(ARQ_POLIGONAIS)

if pol.crs is None:
    pol = pol.set_crs(CRS_METRICO, allow_override=True)

pol = pol.to_crs(CRS_METRICO)

df_processos = df[[
    "DSProcesso",
    "teve_sucesso_evento",
    "foi_previsto",
    "classe_ensemble",
    "prob_media",
    "id_top1_sub_grupo",
    "nome_substancia",
    "id_top1_mun",
    "uf"
]].copy()

gdf_processos = pol.merge(
    df_processos,
    on="DSProcesso",
    how="inner"
)

gdf_processos_sucesso_hoje = gdf_processos[
    gdf_processos["teve_sucesso_evento"] == 1
].copy()

gdf_processos_futuro_sucesso = gdf_processos[
    (gdf_processos["teve_sucesso_evento"] == 0) &
    (gdf_processos["foi_previsto"] == 1) &
    (gdf_processos["classe_ensemble"] == 1)
].copy()


# ============================================================
# 10. EXPORTAR RESULTADOS
# ============================================================

resumo_mun_sub.to_parquet(
    PASTA_SAIDA / "resumo_municipio_substancia_geral.parquet",
    index=False
)

resumo_futuro_mun_sub.to_parquet(
    PASTA_SAIDA / "resumo_municipio_substancia_futuro.parquet",
    index=False
)

resumo_clusters_municipios.to_parquet(
    PASTA_SAIDA / "resumo_clusters_municipios.parquet",
    index=False
)

resumo_clusters_municipios.to_csv(
    PASTA_SAIDA / "resumo_clusters_municipios.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)

gdf_clusters_municipios.to_parquet(
    PASTA_SAIDA / "clusters_municipios.parquet",
    index=False
)

# ============================================================
# EXPORTAR CLUSTERS MUNICIPAIS EM GEOJSON
# Mantém apenas a geometria do centroide municipal
# ============================================================

gdf_clusters_municipios_export = gdf_clusters_municipios.copy()

# Define geometry_cluster como geometria ativa
gdf_clusters_municipios_export = gdf_clusters_municipios_export.set_geometry("geometry_cluster")

# Remove outras colunas geométricas, se existirem
for col in gdf_clusters_municipios_export.columns:
    if col != gdf_clusters_municipios_export.geometry.name:
        if str(gdf_clusters_municipios_export[col].dtype) == "geometry":
            gdf_clusters_municipios_export = gdf_clusters_municipios_export.drop(columns=[col])

# Exporta GeoJSON
gdf_clusters_municipios_export.to_crs("EPSG:4326").to_file(
    PASTA_SAIDA / "clusters_municipios.geojson",
    driver="GeoJSON"
)

gdf_processos_sucesso_hoje.to_parquet(
    PASTA_SAIDA / "processos_sucesso_hoje.parquet",
    index=False
)

gdf_processos_sucesso_hoje.to_crs("EPSG:4326").to_file(
    PASTA_SAIDA / "processos_sucesso_hoje.geojson",
    driver="GeoJSON"
)

gdf_processos_futuro_sucesso.to_parquet(
    PASTA_SAIDA / "processos_futuro_previsto_sucesso.parquet",
    index=False
)

gdf_processos_futuro_sucesso.to_crs("EPSG:4326").to_file(
    PASTA_SAIDA / "processos_futuro_previsto_sucesso.geojson",
    driver="GeoJSON"
)


# ============================================================
# 11. PRINT FINAL
# ============================================================

print("[OK] Processamento concluído.")
print(f"Municípios com cluster: {gdf_clusters_municipios[gdf_clusters_municipios['cluster_id'] != -1]['id_top1_mun'].nunique():,}")
print(f"Clusters municipais encontrados: {resumo_clusters_municipios['cluster_id'].nunique():,}")
print(f"Processos com sucesso hoje: {len(gdf_processos_sucesso_hoje):,}")
print(f"Processos futuros previstos com sucesso: {len(gdf_processos_futuro_sucesso):,}")
print(f"Arquivos salvos em: {PASTA_SAIDA}")