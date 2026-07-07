#loader_poligonais_processos.py 

import geopandas as gpd
import pandas as pd
from pathlib import Path
from config_paths import CAMINHO_RAW, CAMINHO_BRONZE


# ARQUIVOS DE ENTRADA
CAMINHO_SHP_ATIVOS = Path(
    r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Base de Dados - Mineracao\0_raw\Shapes\PROCESSOS_ATIVOS"
)
CAMINHO_SHP_INATIVOS = Path(
    r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Base de Dados - Mineracao\0_raw\Shapes\PROCESSOS_INATIVOS"
)

# Arquivo de saída
ARQ_SAIDA = CAMINHO_BRONZE / "processos_poligonais.parquet"


def carregar_e_preparar_shapefiles():
    shp_ativos = CAMINHO_SHP_ATIVOS / "BRASIL.shp"
    shp_inativos = CAMINHO_SHP_INATIVOS / "PROCESSOS_INATIVOS.shp"

    gdf_ativos = gpd.read_file(shp_ativos)
    gdf_inativos = gpd.read_file(shp_inativos)

    # Garantir CRS compatível
    if gdf_ativos.crs != gdf_inativos.crs:
        gdf_inativos = gdf_inativos.to_crs(gdf_ativos.crs)

    print("[2/4] Concatenando DMs ativos e inativos...")
    # Concat preservando GeoDataFrame
    gdf = gpd.GeoDataFrame(
        pd.concat([gdf_ativos, gdf_inativos], ignore_index=True),
        geometry="geometry",
        crs=gdf_ativos.crs
    )

    if "DSProcesso" not in gdf.columns:
        raise ValueError("Coluna DSProcesso não encontrada")

    gdf = gdf[["DSProcesso", "geometry"]].copy()

    # Garantir CRS
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4674, allow_override=True)

    print("[3/4] Corrigindo geometrias...")
    # Corrigir geometrias
    gdf.geometry = gdf.geometry.buffer(0)

    # Dissolver
    gdf = gdf.dissolve(by="DSProcesso", as_index=False)

    print("[4/4] Reprojetando geometrias...")
    # Reprojetar
    gdf = gdf.to_crs(epsg=5880)

    return gdf


def gerar_bronze_poligonais():
    print("[1/4] Preparando poligonais dos processos...")

    gdf = carregar_e_preparar_shapefiles()

    gdf.to_parquet(
        ARQ_SAIDA,
        index=False,
        compression="snappy"
    )

    print(f"[OK] Arquico salvo em: {ARQ_SAIDA}")
    return gdf


if __name__ == "__main__":
    gerar_bronze_poligonais()
