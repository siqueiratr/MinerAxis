# mapas_avancados_clusters.py

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import unicodedata

from scipy.ndimage import gaussian_filter
from matplotlib.colors import LogNorm, Normalize, LinearSegmentedColormap
from pathlib import Path

from config_paths import CAMINHO_OUTPUT, CAMINHO_BRONZE, CAMINHO_RAW

# ============================================================
# CAMINHOS
# ============================================================

PASTA_CLUSTERS = CAMINHO_OUTPUT / "clusters_municipios_processos"
PASTA_MAPAS = PASTA_CLUSTERS / "mapas_avancados"
PASTA_MAPAS.mkdir(parents=True, exist_ok=True)

ARQ_PREDICOES = CAMINHO_OUTPUT / "predicoes_base_completa.parquet"
ARQ_MUNICIPIOS_INFO = CAMINHO_BRONZE / "municipios.parquet"
ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"

ARQ_BRASIL_GEO = CAMINHO_RAW / "brasil_geo.geojson"
ARQ_MUN_GEO = CAMINHO_RAW / "municipios_geo.geojson"

ARQ_CLUSTERS_MUN = PASTA_CLUSTERS / "clusters_municipios.parquet"
ARQ_PROCESSOS_SUCESSO = PASTA_CLUSTERS / "processos_sucesso_hoje.parquet"
ARQ_PROCESSOS_FUTURO = PASTA_CLUSTERS / "processos_futuro_previsto_sucesso.parquet"

CRS_MAPA = "EPSG:4326"


# ============================================================
# MAPA CÓDIGO IBGE UF -> SIGLA
# ============================================================

MAPA_UF_IBGE = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA",
    "16": "AP", "17": "TO", "21": "MA", "22": "PI", "23": "CE",
    "24": "RN", "25": "PB", "26": "PE", "27": "AL", "28": "SE",
    "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP",
    "41": "PR", "42": "SC", "43": "RS", "50": "MS", "51": "MT",
    "52": "GO", "53": "DF",
}


# ============================================================
# COLORMAPS
# ============================================================

CMAP_PROB_MEDIA = LinearSegmentedColormap.from_list(
    "prob_media",
    [
        "#ffffff",  # 0.00
        "#deebf7",
        "#9ecae1",
        "#6baed6",
        "#74c476",
        "#fed976",
        "#fd8d3c",
        "#e31a1c",  # 1.00
    ],
)

CMAP_PROB_MEDIA.set_bad("#ffffff")


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def preparar_brasil_geo(brasil_geo):
    brasil_geo = brasil_geo.copy()

    brasil_geo["codarea"] = brasil_geo["codarea"].astype(str).str.zfill(2)
    brasil_geo["UF"] = brasil_geo["codarea"].map(MAPA_UF_IBGE)

    if brasil_geo["UF"].isna().any():
        print("[AVISO] Alguns códigos de UF não foram reconhecidos:")
        print(brasil_geo[brasil_geo["UF"].isna()]["codarea"].unique())

    return brasil_geo


def limpar_nome(txt):
    txt = str(txt)
    txt = unicodedata.normalize("NFKD", txt).encode("ASCII", "ignore").decode("ASCII")
    txt = txt.replace("/", "_").replace("\\", "_").replace(" ", "_")
    return txt


def salvar_mapa(fig, nome):
    fig.savefig(PASTA_MAPAS / nome, dpi=300, bbox_inches="tight")
    plt.close(fig)


def preparar_clusters(gdf):
    gdf = gdf.copy()

    if "geometry_cluster" in gdf.columns:
        gdf = gdf.set_geometry("geometry_cluster")

    for col in list(gdf.columns):
        if col != gdf.geometry.name and str(gdf[col].dtype) == "geometry":
            gdf = gdf.drop(columns=[col])

    return gdf.to_crs(CRS_MAPA)


def desenhar_base_brasil(ax):
    brasil_geo.boundary.plot(
        ax=ax,
        linewidth=0.35,
        color="#555555",
    )

    contorno_brasil.boundary.plot(
        ax=ax,
        linewidth=1.2,
        color="black",
    )

    for _, row in brasil_rotulos.iterrows():
        p = row["centroide"]

        ax.text(
            p.x,
            p.y,
            str(row[COL_UF_BRASIL]),
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            color="black",
        )


# ============================================================
# CARREGAR BASES
# ============================================================

df = pd.read_parquet(ARQ_PREDICOES)
mun_info = pd.read_parquet(ARQ_MUNICIPIOS_INFO)
subst = pd.read_parquet(ARQ_SUBSTANCIA)

mun_geo = gpd.read_file(ARQ_MUN_GEO)
brasil_geo = gpd.read_file(ARQ_BRASIL_GEO)

clusters = gpd.read_parquet(ARQ_CLUSTERS_MUN)
proc_sucesso = gpd.read_parquet(ARQ_PROCESSOS_SUCESSO)
proc_futuro = gpd.read_parquet(ARQ_PROCESSOS_FUTURO)


# ============================================================
# PADRONIZAR CRS
# ============================================================

for nome, gdf in {
    "municipios_geo": mun_geo,
    "brasil_geo": brasil_geo,
}.items():
    if gdf.crs is None:
        gdf.set_crs("EPSG:4674", allow_override=True, inplace=True)

mun_geo = mun_geo.to_crs(CRS_MAPA)
brasil_geo = brasil_geo.to_crs(CRS_MAPA)

proc_sucesso = proc_sucesso.to_crs(CRS_MAPA)
proc_futuro = proc_futuro.to_crs(CRS_MAPA)
clusters = preparar_clusters(clusters)


# ============================================================
# PADRONIZAR CHAVES
# ============================================================

mun_geo = mun_geo.rename(columns={"codarea": "id_top1_mun"})
mun_geo["id_top1_mun"] = mun_geo["id_top1_mun"].astype(str)

mun_info = mun_info.rename(columns={"Município_Código": "id_top1_mun"})
mun_info["id_top1_mun"] = mun_info["id_top1_mun"].astype(str)

subst = subst.rename(
    columns={
        "IDSubstancia": "id_top1_sub_grupo",
        "NMSubstancia": "nome_substancia",
    }
)
subst["id_top1_sub_grupo"] = subst["id_top1_sub_grupo"].astype(str)

df["id_top1_mun"] = df["id_top1_mun"].astype(str)
df["id_top1_sub_grupo"] = df["id_top1_sub_grupo"].astype(str)

df = df.merge(mun_info, on="id_top1_mun", how="left")
df = df.merge(subst, on="id_top1_sub_grupo", how="left")

brasil_geo = preparar_brasil_geo(brasil_geo)
COL_UF_BRASIL = "UF"


# ============================================================
# BASE FUTURA
# ============================================================

df_futuro = df[
    (df["teve_sucesso_evento"] == 0)
    & (df["foi_previsto"] == 1)
].copy()

df_futuro_sucesso = df_futuro[
    df_futuro["classe_ensemble"] == 1
].copy()


# ============================================================
# RESUMO MUNICIPAL
# ============================================================

resumo_mun = (
    df_futuro
    .groupby("id_top1_mun")
    .agg(
        municipio=("Município_Nome", "first"),
        uf=("UF", "first"),
        uf_nome=("UF_Nome", "first"),
        regiao_brasil=("Regiao_Brasil", "first"),
        regiao_imediata=("Regiao_Imediata_Nome", "first"),
        regiao_intermediaria=("Regiao_Intermediaria_Nome", "first"),

        qtd_dms_futuros=("DSProcesso", "count"),
        qtd_previstos_sucesso=("classe_ensemble", "sum"),

        prob_media=("prob_media", "mean"),
        prob_mediana=("prob_media", "median"),
        soma_probabilidade=("prob_media", "sum"),

        qtd_prob_080=("prob_media", lambda x: (x >= 0.80).sum()),
    )
    .reset_index()
)

resumo_mun["perc_previsto_sucesso"] = (
    resumo_mun["qtd_previstos_sucesso"]
    / resumo_mun["qtd_dms_futuros"]
)

gdf_mun = mun_geo.merge(
    resumo_mun,
    on="id_top1_mun",
    how="left",
)

for col in [
    "qtd_dms_futuros",
    "qtd_previstos_sucesso",
    "prob_media",
    "prob_mediana",
    "soma_probabilidade",
    "qtd_prob_080",
    "perc_previsto_sucesso",
]:
    gdf_mun[col] = gdf_mun[col].fillna(0)


# ============================================================
# CENTRÓIDES PARA HEATMAP
# ============================================================

centroides = gdf_mun.copy()
centroides["geometry"] = centroides.geometry.representative_point()
centroides["x"] = centroides.geometry.x
centroides["y"] = centroides.geometry.y


# ============================================================
# CONTORNO DO BRASIL E RÓTULOS DAS UFS
# ============================================================

contorno_brasil = brasil_geo.dissolve()

brasil_rotulos = brasil_geo.copy()
brasil_rotulos["centroide"] = brasil_rotulos.geometry.representative_point()


# ============================================================
# MAPA 1 — HEATMAP HISTOGRAM2D + GAUSSIAN
# ============================================================

def gerar_heatmap_soma_probabilidade(
    ax,
    coluna="soma_probabilidade",
    titulo="Heatmap nacional — potencial acumulado de sucesso futuro",
    cmap="YlOrRd",
    bins=900,
    sigma=3,
):
    base = centroides[
        centroides[coluna] > 0
    ].copy()

    if len(base) < 5:
        ax.set_title(
            f"{titulo}\nDados insuficientes",
            fontsize=14,
        )
        ax.set_axis_off()
        return

    x = base["x"].to_numpy()
    y = base["y"].to_numpy()

    # Menos agressivo que log1p para evitar espalhamento artificial
    pesos = np.sqrt(base[coluna].to_numpy())

    xmin, ymin, xmax, ymax = brasil_geo.total_bounds

    hist, _, _ = np.histogram2d(
        x,
        y,
        bins=bins,
        range=[[xmin, xmax], [ymin, ymax]],
        weights=pesos,
    )

    heat = gaussian_filter(
        hist,
        sigma=sigma,
    )

    valores = heat[heat > 0]

    if len(valores) == 0:
        ax.set_title(
            f"{titulo}\nSem valores positivos",
            fontsize=14,
        )
        ax.set_axis_off()
        return

    # Remove a névoa fraca espalhada pelo mapa
    corte_minimo = np.percentile(valores, 75)

    heat = np.ma.masked_where(
        heat <= corte_minimo,
        heat,
    )

    valores_visiveis = heat.compressed()

    vmin = max(
        np.percentile(valores_visiveis, 10),
        1e-8,
    )

    vmax = np.percentile(
        valores_visiveis,
        98,
    )

    if vmax <= vmin:
        vmax = valores_visiveis.max()

    norm = LogNorm(
        vmin=vmin,
        vmax=vmax,
    )

    img = ax.imshow(
        heat.T,
        origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        cmap=cmap,
        norm=norm,
        interpolation="bilinear",
        alpha=0.82,
    )

    cbar = plt.colorbar(
        img,
        ax=ax,
        fraction=0.03,
        pad=0.02,
    )

    cbar.set_label(
        "Intensidade relativa do potencial acumulado",
        fontsize=9,
    )

    desenhar_base_brasil(ax)

    ax.set_title(
        titulo,
        fontsize=15,
    )

    ax.set_axis_off()


# ============================================================
# MAPA 2 — CHOROPLETH PROBABILIDADE MÉDIA
# ============================================================

def gerar_mapa_probabilidade_media(
    ax,
    titulo="Probabilidade média de sucesso futuro por município",
):
    dados = gdf_mun["prob_media"].replace([np.inf, -np.inf], np.nan)

    valores_validos = dados[
        dados.notna() & (dados > 0)
    ]

    if len(valores_validos) == 0:
        vmax = 1
    else:
        vmax = np.percentile(valores_validos, 98)

        # margem visual para não cortar o topo
        vmax = vmax * 1.20

        # evita escala muito pequena ou inválida
        if vmax <= 0:
            vmax = valores_validos.max()

    print(f"[INFO] Escala personalizada prob_media: 0 até {vmax:.4f}")

    gdf_mun.plot(
        ax=ax,
        column="prob_media",
        cmap=CMAP_PROB_MEDIA,
        linewidth=0,
        legend=True,
        vmin=0,
        vmax=vmax,
        missing_kwds={
            "color": "#ffffff",
            "label": "Sem dados",
        },
        legend_kwds={
            "label": f"Probabilidade média 0 a {vmax:.3f}",
            "shrink": 0.72,
        },
    )

    brasil_geo.boundary.plot(
        ax=ax,
        linewidth=0.25,
        color="#999999",
    )

    contorno_brasil.boundary.plot(
        ax=ax,
        linewidth=1.2,
        color="black",
    )

    for _, row in brasil_rotulos.iterrows():
        p = row["centroide"]

        ax.text(
            p.x,
            p.y,
            str(row[COL_UF_BRASIL]),
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            color="black",
        )

    ax.set_title(
        titulo,
        fontsize=15,
    )

    ax.set_axis_off()


# ============================================================
# GERAR MAPA 1
# ============================================================

fig, ax = plt.subplots(figsize=(13, 13))

gerar_heatmap_soma_probabilidade(
    ax=ax,
    coluna="soma_probabilidade",
    titulo="Heatmap nacional — potencial acumulado de sucesso futuro",
    cmap="YlOrRd",
    bins=700,
    sigma=6,
)

salvar_mapa(
    fig,
    "01_heatmap_brasil_soma_probabilidade.png",
)


# ============================================================
# GERAR MAPA 2
# ============================================================

fig, ax = plt.subplots(figsize=(13, 13))

gerar_mapa_probabilidade_media(
    ax=ax,
    titulo="Probabilidade média de sucesso futuro por município",
)

salvar_mapa(
    fig,
    "02_mapa_brasil_probabilidade_media_municipal.png",
)


print("[OK] Mapas avançados gerados em:")
print(PASTA_MAPAS)