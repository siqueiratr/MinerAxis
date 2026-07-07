# loader_malhas_geojson.py


from io import StringIO
from typing import Iterable, Optional

import geopandas as gpd
import pandas as pd
import requests

from config_paths import CAMINHO_RAW, CAMINHO_BRONZE, URL_MALHAS

# Definição dos caminhos dos arquivos

ARQ_ENTRADA = CAMINHO_RAW / "municipios_geo.geojson"
ARQ_SAIDA = CAMINHO_BRONZE / "municipios_geo.parquet"

# A função de download faz a chamada à API do IBGE e salva o GeoJSON bruto em /0_raw/ para registro da fonte
def baixar_malha_municipios() -> str:
    print("[API] Baixando malha geográfica dos municípios...")

    resp = requests.get(URL_MALHAS, timeout=120)
    resp.raise_for_status()

    geojson_texto = resp.text

    with open(ARQ_ENTRADA, "w", encoding="utf-8") as f:
        f.write(geojson_texto)

    print(f"[OK] raw salvo em: {ARQ_ENTRADA}")

    return geojson_texto

# A função de estruturação converte o GeoJSON bruto em um DataFrame com as coordenadas centrais dos municípios
def carregar_geojson_bruto(geojson_texto: str) -> gpd.GeoDataFrame:
    """
    Converte o texto GeoJSON em GeoDataFrame.
    """
    gdf = gpd.read_file(StringIO(geojson_texto))
    return gdf

# A função de preparação reprojeta as geometrias, calcula o centróide e extrai latitude/longitude
def preparar_geometrias(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Prepara as geometrias e extrai latitude/longitude do centróide de cada município.

    Etapas:
    - define o CRS original, se necessário
    - reprojeta para sistema métrico
    - calcula o centróide
    - retorna para sistema geográfico
    - extrai latitude e longitude
    """
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4674, allow_override=True)

    # Reprojeção para cálculo geométrico adequado do centróide
    gdf_proj = gdf.to_crs(epsg=6933)

    gdf_proj["centroid"] = gdf_proj.geometry.centroid

    # Volta para coordenadas geográficas
    gdf_centroid = gdf_proj.set_geometry("centroid").to_crs(epsg=4674)

    geo = pd.DataFrame({
        "Município_Código": pd.to_numeric(gdf["codarea"], errors="coerce").astype("Int64"),
        "longitude": gdf_centroid.geometry.x,
        "latitude": gdf_centroid.geometry.y
    })

    geo = geo.dropna(subset=["Município_Código"]).copy()
    geo["Município_Código"] = geo["Município_Código"].astype(int)

    # Como a granularidade esperada é 1 linha por município, remove duplicidades, se houver
    geo = geo.drop_duplicates(subset=["Município_Código"])

    return geo

# Função principal para carregar a base geográfica dos municípios, utilizando parquet como cache
def carregar_municipios_geo(
    columns: Optional[Iterable[str]] = None,
    force_refresh: bool = False
) -> pd.DataFrame:
    """
    Carrega a base geográfica dos municípios usando parquet como cache.

    Fluxo:
    - se o parquet já existir e force_refresh=False, lê do cache
    - caso contrário, faz nova chamada à API, salva raw e recria o parquet
    - permite leitura seletiva de colunas
    """
    if ARQ_SAIDA.exists() and not force_refresh:
        print("[CACHE] municipios_geo")
        return pd.read_parquet(ARQ_SAIDA, columns=columns)

    geojson_texto = baixar_malha_municipios()
    gdf = carregar_geojson_bruto(geojson_texto)
    df_geo = preparar_geometrias(gdf)

    df_geo.to_parquet(
        ARQ_SAIDA,
        index=False,
        compression="snappy"
    )

    print(f"[OK] cache criado: {ARQ_SAIDA}")

    if columns is not None:
        return df_geo[list(columns)]

    return df_geo


if __name__ == "__main__":
    municipios_geo = carregar_municipios_geo()

    print(municipios_geo.head())
    print("Total de municípios com coordenadas:", len(municipios_geo))