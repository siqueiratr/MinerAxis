# trat_municipios_base.py | Consolida dados territoriais, geográficos e financeiros por município
# Base para ser utilziada na clusterização

""" DOCUMENTAÇÃO

Resumo:
- Consolida a base territorial dos municípios com dados geográficos e CFEM
- Integra diferentes fontes em um único dataset analítico
- Gera uma base consolidada por município pronta para análise ou modelagem

Etapa do pipeline:
- Silver (dataset consolidado por município)

Entradas:
- municipios.parquet (IBGE)
- municipios_geo.parquet (latitude/longitude)
- cfem_arrecadacao.parquet
- cfem_distribuicao.parquet

Saída:
- Arquivo:
    - municipios_base.parquet
- Local:
    - /2_silver/

Granularidade:
- 1 linha por município

Colunas principais:
- Município_Código
- Município_Nome
- UF
- Regiao_Brasil
- latitude
- longitude
- CFEM_Arrecadado_Total
- CFEM_Distribuido_Total

Observações:
- CFEM é agregada por município (soma total)
- Dados ausentes são preenchidos com 0 para valores numéricos
- Este dataset serve como base para análises e modelos futuros
"""

import pandas as pd

from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER


ARQUIVO_MUNICIPIOS = CAMINHO_BRONZE / "municipios.parquet"
ARQUIVO_GEO = CAMINHO_BRONZE / "municipios_geo.parquet"

ARQUIVO_CFEM_ARRECADACAO = CAMINHO_SILVER / "cfem_arrecadacao_processos.parquet"
ARQUIVO_CFEM_DISTRIBUICAO = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"

ARQUIVO_SAIDA = CAMINHO_SILVER / "municipios_base.parquet"


def carregar_bases() -> tuple:
    """
    Carrega todas as bases necessárias.
    """
    municipios = pd.read_parquet(ARQUIVO_MUNICIPIOS)
    geo = pd.read_parquet(ARQUIVO_GEO)
    cfem_arrec = pd.read_parquet(ARQUIVO_CFEM_ARRECADACAO)
    cfem_dist = pd.read_parquet(ARQUIVO_CFEM_DISTRIBUICAO)

    return municipios, geo, cfem_arrec, cfem_dist


def preparar_cfem(cfem_arrec: pd.DataFrame, cfem_dist: pd.DataFrame):
    """
    Agrega CFEM por município.
    """
    arrec = (
        cfem_arrec.groupby("Município_Código", as_index=False)
        .agg({"CFEM_Arrecadado": "sum"})
        .rename(columns={"CFEM_Arrecadado": "CFEM_Arrecadado_Total"})
    )

    dist = (
        cfem_dist.groupby("Município_Código", as_index=False)
        .agg({"CFEM_Distribuido": "sum"})
        .rename(columns={"CFEM_Distribuido": "CFEM_Distribuido_Total"})
    )

    return arrec, dist


def gerar_municipios_base() -> pd.DataFrame:
    """
    Gera a base consolidada por município.
    """
    municipios, geo, cfem_arrec, cfem_dist = carregar_bases()

    # Base territorial
    base = municipios.copy()

    # Junção com geografia
    base = base.merge(
        geo,
        on="Município_Código",
        how="left"
    )

    # Preparar CFEM agregada
    arrec, dist = preparar_cfem(cfem_arrec, cfem_dist)

    # Merge CFEM arrecadação
    base = base.merge(
        arrec,
        on="Município_Código",
        how="left"
    )

    # Merge CFEM distribuição
    base = base.merge(
        dist,
        on="Município_Código",
        how="left"
    )

    # Preencher valores ausentes
    base["CFEM_Arrecadado_Total"] = base["CFEM_Arrecadado_Total"].fillna(0)
    base["CFEM_Distribuido_Total"] = base["CFEM_Distribuido_Total"].fillna(0)

    return base


def salvar_base(df: pd.DataFrame):
    """
    Salva o dataset final em parquet.
    """
    df.to_parquet(
        ARQUIVO_SAIDA,
        index=False,
        compression="snappy"
    )

    print(f"[OK] base salva em: {ARQUIVO_SAIDA}")


if __name__ == "__main__":
    df_base = gerar_municipios_base()

    salvar_base(df_base)

    print(df_base.head())
    print("Total de municípios:", len(df_base))