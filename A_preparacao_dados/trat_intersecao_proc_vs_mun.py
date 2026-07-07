# 2.1 trat_intersecao_proc_vs_mun.py | Interseção espacial entre processos e municípios

""" DOCUMENTAÇÃO

Resumo:
- Carrega poligonais dos processos (Bronze)
- Carrega malha municipal completa (Raw)
- Reprojeta ambos para CRS métrico (EPSG:5880)
- Realiza interseção espacial entre processos e municípios
- Calcula área da interseção em km²
- Seleciona os municípios mais relevantes por área
- Gera base intermediária para alimentar features_processos.py

Etapa do pipeline:
- Bronze → Tratamento Intermediário → Features

Entradas:
- processos_poligonais.parquet (Bronze)
- municipios_geo.geojson (Raw)

Saída:
- processo_municipio_intersecao.parquet (Intermediário)

Granularidade:
- 1 linha por processo
- Até 5 municípios ordenados por área de interseção

Colunas geradas:
- DSProcesso
- municipio_1 ... municipio_5
- area_1_km2 ... area_5_km2

Observações:
- CRS original dos shapefiles é EPSG:4674 (geográfico)
- Reprojeção para EPSG:5880 é obrigatória para cálculo de área
- Dissolve já foi realizado no Bronze (loader_poligonais_processos.py)
"""

import geopandas as gpd
import pandas as pd
from tqdm import tqdm
import time
from config_paths import CAMINHO_RAW, CAMINHO_BRONZE, CAMINHO_SILVER

# Arquivos de entrada
ARQUIVO_POLIGONAIS = CAMINHO_BRONZE / "processos_poligonais.parquet"
ARQUIVO_MUNICIPIOS = CAMINHO_RAW / "municipios_geo.geojson"

# Arquivo de saída intermediária
ARQ_INTERSECAO_MUN_PRO = CAMINHO_SILVER / "processo_municipio_intersecao.parquet"


# 1. Carregar poligonais dos processos (Bronze)
def carregar_poligonais() -> gpd.GeoDataFrame:
    """
    Carrega poligonais dos processos já dissolvidas e reprojetadas (Bronze).
    """
    gdf = gpd.read_parquet(ARQUIVO_POLIGONAIS)
    return gdf


# 2. Carregar malha municipal completa (Raw)
def carregar_municipios() -> gpd.GeoDataFrame:
    """
    Carrega malha municipal completa do IBGE e reprojeta para CRS métrico.
    """
    gdf = gpd.read_file(ARQUIVO_MUNICIPIOS)

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4674, allow_override=True)

    gdf = gdf.to_crs(epsg=5880)

    gdf["Município_Código"] = pd.to_numeric(gdf["codarea"], errors="coerce").astype("Int64")
    gdf = gdf.dropna(subset=["Município_Código"]).copy()


    return gdf[["Município_Código", "geometry"]]


# 3. Interseção espacial e cálculo de área
def calcular_intersecoes(gdf_proc, gdf_mun):
    print("Executando overlay...")

    #  cruza os dois conjuntos espaciais e retorna apenas as áreas onde o processo e município se sobrepõem
    inter = gpd.overlay(gdf_proc, gdf_mun, how="intersection")
    
    # retorna a área em m² (porque o CRS foi reprojetado para métrico) e dividindo por 10_000, o resultado fica em hectares (ha).
    inter["area_ha"] = inter.geometry.area / 10_000
    inter = inter[inter["area_ha"] > 0].copy()

    # Ordenação por processo e área
    inter = inter.sort_values(["DSProcesso", "area_ha"], ascending=[True, False])
    inter["ordem"] = inter.groupby("DSProcesso").cumcount() + 1

    return inter



# 4. Pivot e geração da base intermediária
def gerar_intermediario(inter: pd.DataFrame) -> pd.DataFrame:
    """
    Converte interseções em formato wide (1 linha por processo),
    com até 5 municípios ordenados por área.
    """
    inter_top = inter[inter["ordem"] <= 10].copy()

    pivot_cod = (
        inter_top.pivot(index="DSProcesso", columns="ordem", values="Município_Código")
        .reset_index()
    )
    pivot_cod.columns = ["DSProcesso"] + [f"id_top{i}_mun" for i in range(1, len(pivot_cod.columns))]

    pivot_area = (
        inter_top.pivot(index="DSProcesso", columns="ordem", values="area_ha")
        .reset_index()
    )
    pivot_area.columns = ["DSProcesso"] + [f"ha_top{i}_mun" for i in range(1, len(pivot_area.columns))]

    df_final = pivot_cod.merge(pivot_area, on="DSProcesso", how="left")

    # --- GARANTIR QUE TODOS OS PROCESSOS TENHAM PELO MENOS 1 MUNICÍPIO ---
    df_final = df_final.dropna(subset=["id_top1_mun"]).copy()

    df_final.to_parquet(
        ARQ_INTERSECAO_MUN_PRO,
        index=False,
        compression="snappy"
    )

    return df_final


# -------------------------------------------------------------------------
# 5. Função principal
# -------------------------------------------------------------------------
def gerar_processo_municipio_intersecao():
    print("[1/4] Carregando poligonais...")
    gdf_proc = carregar_poligonais()

    print("[2/4] Carregando municípios...")
    gdf_mun = carregar_municipios()

    print("[3/4] Calculando interseções...")
    inter = calcular_intersecoes(gdf_proc, gdf_mun)

    print("[4/4] Gerando base intermediária...")
    df_final = gerar_intermediario(inter)

    print(f"[OK] Base intermediária salva em: {ARQ_INTERSECAO_MUN_PRO}")
    return df_final


if __name__ == "__main__":
    gerar_processo_municipio_intersecao()
