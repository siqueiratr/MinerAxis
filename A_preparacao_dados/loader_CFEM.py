# loader_CFEM.py

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from config_paths import CAMINHO_RAW, CAMINHO_BRONZE, CAMINHO_SILVER


ARQ_ENTRADA_ARRECADACAO = CAMINHO_RAW / "CFEM_Arrecadacao.csv"
ARQ_ENTRADA_DISTRIBUICAO = CAMINHO_RAW / "CFEM_Distribuicao.csv"
ARQ_ENTRADA_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"

ARQ_SAIDA_ARRECADACAO = CAMINHO_BRONZE / "cfem_arrecadacao.parquet"
ARQ_SAIDA_DISTRIBUICAO = CAMINHO_BRONZE / "cfem_distribuicao.parquet"

ARQ_SAIDA_ARRECADACAO_PROCESSOS = CAMINHO_SILVER / "cfem_arrecadacao_processos.parquet"
ARQ_SAIDA_DISTRIBUICAO_MUNICIPIOS = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"

# Função para verificar se o cache em parquet está atualizado em relação ao CSV original
def _cache_valido(arquivo_fonte: Path, arquivo_cache: Path) -> bool:
    if not arquivo_fonte.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {arquivo_fonte}")

    if not arquivo_cache.exists():
        return False

    return arquivo_cache.stat().st_mtime >= arquivo_fonte.stat().st_mtime

# Função para ler o CSV original e criar o parquet na camada bronze, com opção de leitura seletiva de colunas
def _ler_csv_com_cache(
    caminho_csv: Path,
    caminho_parquet: Path,
    columns: Optional[Iterable[str]] = None,
    force_refresh: bool = False,
    **read_csv_kwargs
) -> pd.DataFrame:
    if _cache_valido(caminho_csv, caminho_parquet) and not force_refresh:
        print(f"[CACHE] {caminho_parquet.stem}")
        return pd.read_parquet(caminho_parquet, columns=columns)

    print(f"[LOAD] {caminho_csv.name}")

    df = pd.read_csv(caminho_csv, **read_csv_kwargs)
    df.columns = [c.strip() for c in df.columns]

    df.to_parquet(
        caminho_parquet,
        index=False,
        compression="snappy"
    )

    print(f"[OK] cache criado: {caminho_parquet.name}")

    if columns is not None:
        return df[list(columns)]

    return df

# Carrega a tabela de substâncias com ID e nome padronizado.
def carregar_substancias() -> pd.DataFrame:
    if not ARQ_ENTRADA_SUBSTANCIA.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {ARQ_ENTRADA_SUBSTANCIA}")

    substancias = pd.read_parquet(
        ARQ_ENTRADA_SUBSTANCIA,
        columns=["IDSubstancia", "NMSubstancia"]
    ).copy()

    substancias["NMSubstancia"] = (
        substancias["NMSubstancia"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    substancias["IDSubstancia"] = pd.to_numeric(
        substancias["IDSubstancia"],
        errors="coerce"
    ).astype("Int64")

    # Evita duplicidade de nome mapeando para mais de um ID
    substancias = substancias.dropna(subset=["NMSubstancia"])
    substancias = substancias.drop_duplicates(subset=["NMSubstancia"], keep="first")

    return substancias

# Função para carregar, tratar e consolidar os dados de arrecadação da CFEM, com opção de leitura seletiva de colunas
def carregar_cfem_arrecadacao(
    columns: Optional[Iterable[str]] = None,
    force_refresh: bool = False
) -> pd.DataFrame:

    if (
        _cache_valido(ARQ_ENTRADA_ARRECADACAO, ARQ_SAIDA_ARRECADACAO_PROCESSOS)
        and _cache_valido(ARQ_ENTRADA_SUBSTANCIA, ARQ_SAIDA_ARRECADACAO_PROCESSOS)
        and not force_refresh
    ):
        print("[CACHE] cfem_arrecadacao")
        return pd.read_parquet(ARQ_SAIDA_ARRECADACAO_PROCESSOS, columns=columns)

    arrecadacao = _ler_csv_com_cache(
        caminho_csv=ARQ_ENTRADA_ARRECADACAO,
        caminho_parquet=ARQ_SAIDA_ARRECADACAO,
        force_refresh=force_refresh,
        sep=",",
        encoding="windows-1252",
        low_memory=False
    )

    # Padroniza o número do processo e cria o identificador final DSProcesso
    arrecadacao["Processo"] = (
        arrecadacao["Processo"]
        .astype(str)
        .str.replace(r"\D", "", regex=True)
        .str.zfill(6)
    )

    arrecadacao["AnoDoProcesso"] = pd.to_numeric(
        arrecadacao["AnoDoProcesso"], errors="coerce"
    ).astype("Int64")

    arrecadacao["DSProcesso"] = (
        arrecadacao["Processo"] + "/" + arrecadacao["AnoDoProcesso"].astype(str)
    )

    # Conversão do valor monetário em formato brasileiro para float
    arrecadacao["ValorRecolhido"] = (
        arrecadacao["ValorRecolhido"]
        .astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    arrecadacao["ValorRecolhido"] = pd.to_numeric(
        arrecadacao["ValorRecolhido"], errors="coerce"
    )

    arrecadacao["Ano"] = pd.to_numeric(
        arrecadacao["Ano"], errors="coerce"
    ).astype("Int64")

    arrecadacao["CodigoMunicipio"] = pd.to_numeric(
        arrecadacao["CodigoMunicipio"], errors="coerce"
    ).astype("Int64")

    # Mantém apenas colunas relevantes
    arrecadacao = arrecadacao[[
        "Ano", "DSProcesso", "Substância",
        "CodigoMunicipio", "ValorRecolhido"
    ]].copy()

    # Remove registros sem substância ou sem município válido
    arrecadacao = arrecadacao[arrecadacao["Substância"].notna()].copy()
    arrecadacao["Substância"] = (
        arrecadacao["Substância"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    arrecadacao = arrecadacao[
        arrecadacao["CodigoMunicipio"].notna() &
        (arrecadacao["CodigoMunicipio"] != 0)
    ].copy()

    # Carrega e junta o ID da substância
    substancias = carregar_substancias()

    arrecadacao = arrecadacao.merge(
        substancias,
        left_on="Substância",
        right_on="NMSubstancia",
        how="left"
    ).drop(columns=["NMSubstancia"])

    # Soma valores por município, ano, substância, id e processo
    arrecadacao_clean = arrecadacao.groupby(
        ["CodigoMunicipio", "DSProcesso", "Ano", "Substância", "IDSubstancia"],
        as_index=False
    ).agg({"ValorRecolhido": "sum"})

    arrecadacao_clean.rename(columns={
        "CodigoMunicipio": "Município_Código",
        "ValorRecolhido": "CFEM_Arrecadado"
    }, inplace=True)

    arrecadacao_clean.to_parquet(
        ARQ_SAIDA_ARRECADACAO_PROCESSOS,
        index=False,
        compression="snappy"
    )

    print(f"[OK] silver criado: {ARQ_SAIDA_ARRECADACAO_PROCESSOS.name}")

    nao_mapeadas = arrecadacao_clean["IDSubstancia"].isna().sum()
    if nao_mapeadas > 0:
        print(f"[AVISO] {nao_mapeadas} registros de arrecadação ficaram sem IDSubstancia.")

    if columns is not None:
        return arrecadacao_clean[list(columns)]

    return arrecadacao_clean

# Função para carregar, tratar e consolidar os dados de distribuição da CFEM, com opção de leitura seletiva de colunas
def carregar_cfem_distribuicao(
    columns: Optional[Iterable[str]] = None,
    force_refresh: bool = False
) -> pd.DataFrame:
    if (
        _cache_valido(ARQ_ENTRADA_DISTRIBUICAO, ARQ_SAIDA_DISTRIBUICAO_MUNICIPIOS)
        and _cache_valido(ARQ_ENTRADA_SUBSTANCIA, ARQ_SAIDA_DISTRIBUICAO_MUNICIPIOS)
        and not force_refresh
    ):
        print("[CACHE] cfem_distribuicao")
        return pd.read_parquet(ARQ_SAIDA_DISTRIBUICAO_MUNICIPIOS, columns=columns)

    distribuicao = _ler_csv_com_cache(
        caminho_csv=ARQ_ENTRADA_DISTRIBUICAO,
        caminho_parquet=ARQ_SAIDA_DISTRIBUICAO,
        force_refresh=force_refresh,
        encoding="windows-1252",
        low_memory=False
    )

    # Conversão do valor monetário
    distribuicao["Valor"] = (
        distribuicao["Valor"]
        .astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    distribuicao["Valor"] = pd.to_numeric(distribuicao["Valor"], errors="coerce")

    distribuicao["Ano"] = pd.to_numeric(
        distribuicao["Ano"], errors="coerce"
    ).astype("Int64")

    distribuicao["CodigoEnte"] = pd.to_numeric(
        distribuicao["CodigoEnte"], errors="coerce"
    ).astype("Int64")

    distribuicao = distribuicao[distribuicao["CodigoEnte"].notna()].copy()
    distribuicao = distribuicao[distribuicao["Substância"].notna()].copy()

    distribuicao["Substância"] = (
        distribuicao["Substância"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    # Carrega e junta o ID da substância
    substancias = carregar_substancias()

    distribuicao = distribuicao.merge(
        substancias,
        left_on="Substância",
        right_on="NMSubstancia",
        how="left"
    ).drop(columns=["NMSubstancia"])

    # Soma valores por município, ano, substância, id e critérios de distribuição
    distribuicao_clean = distribuicao.groupby(
        ["CodigoEnte", "Ano", "Substância", "IDSubstancia", "TipoDistribuição", "TipoAfetamento"],
        as_index=False
    ).agg({"Valor": "sum"})

    distribuicao_clean.rename(columns={
        "CodigoEnte": "Município_Código",
        "Valor": "CFEM_Distribuido"
    }, inplace=True)

    distribuicao_clean.to_parquet(
        ARQ_SAIDA_DISTRIBUICAO_MUNICIPIOS,
        index=False,
        compression="snappy"
    )

    print(f"[OK] silver criado: {ARQ_SAIDA_DISTRIBUICAO_MUNICIPIOS.name}")

    nao_mapeadas = distribuicao_clean["IDSubstancia"].isna().sum()
    if nao_mapeadas > 0:
        print(f"[AVISO] {nao_mapeadas} registros de distribuição ficaram sem IDSubstancia.")

    if columns is not None:
        return distribuicao_clean[list(columns)]

    return distribuicao_clean


if __name__ == "__main__":
    cfem_arrecadacao = carregar_cfem_arrecadacao()
    cfem_distribuicao = carregar_cfem_distribuicao()

    print(cfem_arrecadacao.head())
    print(cfem_distribuicao.head())