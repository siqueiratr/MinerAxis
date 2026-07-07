# Etapa 03 _ Integrar os dados consolidados com os shapefiles de processos ativos e inativos, e exportar para GeoPackage

import geopandas as gpd
import pandas as pd
import os

# Caminhos de entrada
CAMINHO_PARQUET = r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Output _ DATASET\processos_consolidados.parquet"

CAMINHO_SHP_ATIVOS = r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Base de Dados - Mineracao\0_raw\Shapes\PROCESSOS_ATIVOS"
CAMINHO_SHP_INATIVOS = r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Base de Dados - Mineracao\0_raw\Shapes\PROCESSOS_INATIVOS"

# Caminho de saída
CAMINHO_GPKG = r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Arquivos.PY\Output _ GEOPACKAGE"


# 1) Função para converter processos antigos → modernos
def converter_processo_antigo(processo: str) -> str:
    """
    Converte processos antigos (ex: 1261/1935) para o formato moderno (001.261/1935).
    """
    if not isinstance(processo, str) or "/" not in processo:
        return processo

    numero, ano = processo.split("/")

    # Remove caracteres não numéricos
    numero = "".join(filter(str.isdigit, numero))

    # Preenche com zeros até 6 dígitos
    numero = numero.zfill(6)

    # Formata ###.###
    numero_formatado = numero[:3] + "." + numero[3:]

    return f"{numero_formatado}/{ano}"


# 2) Carregar consolidado
def carregar_consolidado(caminho: str = CAMINHO_PARQUET) -> pd.DataFrame:
    print("Carregando consolidado...")
    df = pd.read_parquet(caminho)
    print(f"Consolidado carregado com {len(df)} linhas.")
    return df


# 3) Integrar shapefile com consolidado
def integrar_shapefile(shp_path: str, consolidado: pd.DataFrame, nome_layer: str) -> gpd.GeoDataFrame:
    print(f"\nLendo shapefile: {shp_path}")
    gdf = gpd.read_file(shp_path)
    gdf.columns = [c.strip() for c in gdf.columns]

    # Detectar automaticamente a coluna do processo
    col_processo = None
    for col in gdf.columns:
        if col.lower() in ["dsprocesso", "processoanm", "processo", "num_processo"]:
            col_processo = col
            break

    if col_processo is None:
        raise ValueError(f"Não encontrei coluna de processo no shapefile {shp_path}")

    print(f"Coluna de processo detectada: {col_processo}")

    # Se já existir DSProcesso, remover antes de renomear
    if "DSProcesso" in gdf.columns and col_processo != "DSProcesso":
        print("Removendo coluna DSProcesso duplicada do shapefile...")
        gdf = gdf.drop(columns=["DSProcesso"])

    # Renomear para padronizar
    gdf = gdf.rename(columns={col_processo: "DSProcesso"})

    # Converter processos antigos → modernos
    print("Convertendo processos antigos para o formato moderno...")
    gdf["DSProcesso"] = gdf["DSProcesso"].apply(converter_processo_antigo)

    # Remover colunas duplicadas
    gdf = gdf.loc[:, ~gdf.columns.duplicated()]

    # Prefixar colunas do consolidado para evitar conflitos
    consolidado_pref = consolidado.add_prefix("SCM_")

    # Renomear a chave de volta
    consolidado_pref = consolidado_pref.rename(columns={"SCM_DSProcesso": "DSProcesso"})

    print("Integrando shapefile com consolidado...")
    gdf_merged = gdf.merge(consolidado_pref, on="DSProcesso", how="left")

    # Relatório de correspondência
    if "SCM_Substancias" in gdf_merged.columns:
        encontrados = gdf_merged["SCM_Substancias"].notna().sum()
    else:
        encontrados = 0

    nao_encontrados = len(gdf_merged) - encontrados

    print(f"Processos encontrados no consolidado: {encontrados}")
    print(f"Processos NÃO encontrados: {nao_encontrados}")

    if nao_encontrados > 0:
        print("Atenção: existem processos no shapefile que não estão no consolidado.")

    return gdf_merged


# 4) Salvar GPKG final
def salvar_gpkg(gdf_ativos: gpd.GeoDataFrame, gdf_inativos: gpd.GeoDataFrame, caminho: str = CAMINHO_GPKG):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)

    print("\nConvertendo colunas para string (exceto geometria)...")

    def preparar(gdf):
        for col in gdf.columns:
            if col != gdf.geometry.name:
                gdf[col] = gdf[col].astype(str)
        return gdf

    gdf_ativos = preparar(gdf_ativos)
    gdf_inativos = preparar(gdf_inativos)

    print(f"\nSalvando GPKG final em:\n{caminho}")
    gdf_ativos.to_file(caminho, layer="processos_ativos", driver="GPKG")
    gdf_inativos.to_file(caminho, layer="processos_inativos", driver="GPKG")

    print("GPKG salvo com sucesso.")
    print(f"Ativos: {len(gdf_ativos)} registros")
    print(f"Inativos: {len(gdf_inativos)} registros")


# 5) Execução principal
if __name__ == "__main__":
    consolidado = carregar_consolidado()

    gdf_ativos = integrar_shapefile(CAMINHO_SHP_ATIVOS, consolidado, "processos_ativos")
    gdf_inativos = integrar_shapefile(CAMINHO_SHP_INATIVOS, consolidado, "processos_inativos")

    salvar_gpkg(gdf_ativos, gdf_inativos)
