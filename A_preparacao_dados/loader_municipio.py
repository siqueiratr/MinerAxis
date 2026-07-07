# loader_municipio.py 


import json
from typing import Iterable, Optional

import pandas as pd
import requests

from config_paths import CAMINHO_RAW, CAMINHO_BRONZE, URL_MUNICIPIOS_IBGE

# Definição dos caminhos dos arquivos
ARQ_ENTRADA = CAMINHO_RAW / "municipios_ibge.json"
ARQ_SAIDA = CAMINHO_BRONZE / "municipios.parquet"

# A função de download faz a chamada à API do IBGE e salva o JSON bruto em /0_raw/ para registro da fonte
def baixar_municipios_ibge() -> list:
    print("[API] Baixando municípios do IBGE...")

    resp = requests.get(URL_MUNICIPIOS_IBGE, timeout=60)
    resp.raise_for_status()

    dados = resp.json()

    with open(ARQ_ENTRADA, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)

    print(f"[OK] raw salvo em: {ARQ_ENTRADA}")

    return dados

# A função de estruturação converte o JSON da API em um DataFrame organizado com a hierarquia territorial completa
def estruturar_municipios(dados: list) -> pd.DataFrame:
    registros = []

    for m in dados:
        reg_im = m["regiao-imediata"]
        reg_int = reg_im["regiao-intermediaria"]
        uf = reg_int["UF"]
        regiao = uf["regiao"]

        registros.append({
            "Município_Código": m["id"],
            "Município_Nome": m["nome"],

            "Regiao_Imediata_Código": reg_im["id"],
            "Regiao_Imediata_Nome": reg_im["nome"],

            "Regiao_Intermediaria_Código": reg_int["id"],
            "Regiao_Intermediaria_Nome": reg_int["nome"],

            "UF": uf["sigla"],
            "UF_Nome": uf["nome"],

            "Regiao_Brasil": regiao["nome"],
            "Regiao_Brasil_Sigla": regiao["sigla"]
        })

    df = pd.DataFrame(registros)

    # Limpeza leve dos nomes das colunas, mantendo o padrão adotado no projeto
    df.columns = [c.strip() for c in df.columns]

    return df

# Função principal para carregar a base de municípios, utilizando parquet como cache
def carregar_municipios_ibge(
    columns: Optional[Iterable[str]] = None,
    force_refresh: bool = False
) -> pd.DataFrame:
    """
    Carrega a base de municípios usando parquet como cache.

    Fluxo:
    - se o parquet já existir e force_refresh=False, lê do cache
    - caso contrário, faz nova chamada à API, salva raw e recria o parquet
    - permite leitura seletiva de colunas
    """
    if ARQ_SAIDA.exists() and not force_refresh:
        print("[CACHE] municipios")
        return pd.read_parquet(ARQ_SAIDA, columns=columns)

    dados = baixar_municipios_ibge()
    df = estruturar_municipios(dados)

    df.to_parquet(
        ARQ_SAIDA,
        index=False,
        compression="snappy"
    )

    print(f"[OK] cache criado: {ARQ_SAIDA}")

    if columns is not None:
        return df[list(columns)]

    return df

# 
if __name__ == "__main__":
    municipios = carregar_municipios_ibge()

    print(municipios.head())
    print("Total de municípios:", len(municipios))
