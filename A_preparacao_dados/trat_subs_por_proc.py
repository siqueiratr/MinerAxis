# 2.2 trat_subs_por_proc.py | Tratamento intermediário das substâncias por processo

""" DOCUMENTAÇÃO

Resumo:
- Carrega ProcessoSubstancia (Bronze)
- Remove colunas irrelevantes
- Filtra substâncias ativas (DTFimVigencia nula)
- Remove duplicidades por processo + substância
- Junta município principal do processo
- Calcula score/ranking das substâncias por processo usando critérios hierárquicos:
    1. Frequência da substância no município principal
    2. CFEM por substância no município (TipoDistribuição = 'Produtor')
    3. Ordem alfabética / código da substância (fallback)
- Gera saída pivotada com top1 até top5 substâncias por processo

Etapa do pipeline:
- Bronze → Tratamento Intermediário → Features

Entradas:
- processosubstancia.parquet (Bronze)
- processo_municipio_intersecao.parquet (Intermediário / Silver)
- cfem_distribuicao_municipios.parquet (Silver) [opcional]

Saída:
- processo_substancia.parquet (Intermediário / Silver)

Granularidade:
- 1 linha por processo
- até 5 substâncias ranqueadas por processo
"""

import pandas as pd
from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER


# ARQUIVOS DE ENTRADA
ARQ_ENTRADA_SUBSTANCIAS = CAMINHO_BRONZE / "processosubstancia.parquet"
ARQ_ENTRADA_MUNICIPIO = CAMINHO_SILVER / "processo_municipio_intersecao.parquet"
ARQ_ENTRADA_CFEM = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"

# ARQUIVOS DE SAIDA
ARQ_SAIDA_PROCESSO_SUBSTANCIA = CAMINHO_SILVER / "processo_substancia.parquet"


# FUNÇÕES AUXILIARES

TOP_N = 5

def validar_colunas(df: pd.DataFrame, colunas_obrigatorias: list[str], nome_base: str) -> None:
    faltantes = [c for c in colunas_obrigatorias if c not in df.columns]
    if faltantes:
        raise ValueError(
            f"A base '{nome_base}' não possui as colunas obrigatórias: {faltantes}"
        )

def padronizar_tipos_chave(df_subst: pd.DataFrame,
                           df_mun: pd.DataFrame,
                           df_cfem: pd.DataFrame | None = None):
    """
    Padroniza tipos das chaves para evitar problemas de merge.
    """
    df_subst = df_subst.copy()
    df_mun = df_mun.copy()

    df_subst["DSProcesso"] = df_subst["DSProcesso"].astype(str)
    df_subst["IDSubstancia"] = df_subst["IDSubstancia"].astype(str)

    df_mun["DSProcesso"] = df_mun["DSProcesso"].astype(str)
    df_mun["id_top1_mun"] = df_mun["id_top1_mun"].astype(str)

    if df_cfem is not None:
        df_cfem = df_cfem.copy()
        df_cfem["id_top1_mun"] = df_cfem["id_top1_mun"].astype(str)
        df_cfem["IDSubstancia"] = df_cfem["IDSubstancia"].astype(str)

    return df_subst, df_mun, df_cfem


# CARGA DAS BASES

def carregar_substancias() -> pd.DataFrame:
    df = pd.read_parquet(ARQ_ENTRADA_SUBSTANCIAS)

    colunas = ["DSProcesso", "IDSubstancia", "DTFimVigencia"]
    validar_colunas(df, colunas, "processosubstancia.parquet")

    return df[colunas].copy()

def carregar_municipio_principal() -> pd.DataFrame:
    df = pd.read_parquet(ARQ_ENTRADA_MUNICIPIO)

    colunas = ["DSProcesso", "id_top1_mun"]
    validar_colunas(df, colunas, "processo_municipio_intersecao.parquet")

    return df[colunas].copy()

def carregar_cfem() -> pd.DataFrame | None:
    if not ARQ_ENTRADA_CFEM.exists():
        print("[AVISO] Base de CFEM não encontrada. O ranking seguirá sem esse critério.")
        return None

    df = pd.read_parquet(ARQ_ENTRADA_CFEM)

    colunas = ["Município_Código", "IDSubstancia", "TipoDistribuição", "CFEM_Distribuido"]
    validar_colunas(df, colunas, "cfem_distribuicao_municipios.parquet")

    # Filtrar apenas CFEM do produtor
    df = df[df["TipoDistribuição"] == "Produtor"].copy()

    # Agregar CFEM por município + substância
    df_cfem = (
        df.groupby(["Município_Código", "IDSubstancia"], as_index=False)["CFEM_Distribuido"]
        .sum()
        .rename(columns={
            "Município_Código": "id_top1_mun",
            "CFEM_Distribuido": "cfem"
        })
    )

    return df_cfem



# 3. TRATAMENTO DAS SUBSTÂNCIAS

def filtrar_ativas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mantém apenas substâncias ativas.
    Regra: DTFimVigencia nula => ativa.
    """
    df = df[df["DTFimVigencia"].isna()].copy()
    df = df.drop(columns=["DTFimVigencia"])
    return df


def preparar_substancias(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicidade processo + substância
    e ordena para dar previsibilidade ao pipeline.
    """
    df = df.drop_duplicates(subset=["DSProcesso", "IDSubstancia"]).copy()
    df = df.sort_values(["DSProcesso", "IDSubstancia"]).reset_index(drop=True)
    return df



# 4. RANKING E PIVOT DAS TOP SUBSTÂNCIAS

def montar_base_ranqueamento(
    df_subst: pd.DataFrame,
    df_mun: pd.DataFrame,
    df_cfem: pd.DataFrame | None
) -> pd.DataFrame:
    """
    Monta base com os atributos usados no ranking.
    """
    # Junta município principal ao processo
    df = df_subst.merge(df_mun, on="DSProcesso", how="left")

    # Quantidade de substâncias ativas por processo (informativa)
    df["qtd_substancias_ativas"] = df.groupby("DSProcesso")["IDSubstancia"].transform("nunique")

    # Frequência da substância no município principal
    # Mede o quão recorrente é a substância naquele município entre os processos
    freq_municipio = (
        df.groupby(["id_top1_mun", "IDSubstancia"], dropna=False)
        .size()
        .reset_index(name="freq_municipio")
    )

    df = df.merge(freq_municipio, on=["id_top1_mun", "IDSubstancia"], how="left")

    # Junta CFEM (se existir)
    if df_cfem is not None:
        df = df.merge(
            df_cfem,
            on=["id_top1_mun", "IDSubstancia"],
            how="left"
        )
        df["cfem"] = df["cfem"].fillna(0)
    else:
        df["cfem"] = 0

    # Fallback de ordenação
    # Se IDSubstancia for um código numérico, isso funciona como desempate estável.
    # Se quiser ordem alfabética pela descrição da substância, será necessário usar outra coluna.
    df["ordem_fallback"] = df["IDSubstancia"].astype(str)

    return df


def ranquear_substancias(df_rank: pd.DataFrame) -> pd.DataFrame:
    """
    Ranqueia todas as substâncias de cada processo.
    Critérios hierárquicos:
    1. freq_municipio desc
    2. cfem desc
    3. ordem_fallback asc
    """
    df_rank = df_rank.sort_values(
        by=["DSProcesso", "freq_municipio", "cfem", "ordem_fallback"],
        ascending=[True, False, False, True]
    ).copy()

    df_rank["rank_sub"] = df_rank.groupby("DSProcesso").cumcount() + 1
    return df_rank


def pivotar_top_substancias(df_rank: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """
    Gera colunas:
    - id_top1_sub
    - id_top2_sub
    - ...
    - id_top{top_n}_sub
    """
    # Manter apenas ranks desejados
    df_top = df_rank[df_rank["rank_sub"] <= top_n].copy()

    # Pivot
    df_pivot = (
        df_top.pivot(index="DSProcesso", columns="rank_sub", values="IDSubstancia")
        .reset_index()
    )

    # Renomear colunas
    novas_colunas = ["DSProcesso"] + [f"id_top{i}_sub" for i in range(1, top_n + 1)]
    df_pivot.columns = novas_colunas[:len(df_pivot.columns)]

    # Garantir existência de todas as colunas até top_n
    for i in range(1, top_n + 1):
        col = f"id_top{i}_sub"
        if col not in df_pivot.columns:
            df_pivot[col] = pd.NA

    # Reordenar colunas
    df_pivot = df_pivot[["DSProcesso"] + [f"id_top{i}_sub" for i in range(1, top_n + 1)]]

    return df_pivot


def montar_saida_final(df_rank: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """
    Consolida saída final por processo.
    """
    df_top = pivotar_top_substancias(df_rank, top_n=top_n)

    # Opcional: levar metadados do processo
    df_meta = (
        df_rank.groupby("DSProcesso", as_index=False)
        .agg(
            qtd_substancias_ativas=("qtd_substancias_ativas", "max"),
            id_top1_mun=("id_top1_mun", "first")
        )
    )

    df_final = df_meta.merge(df_top, on="DSProcesso", how="left")
    df_final = df_final.sort_values("DSProcesso").reset_index(drop=True)

    return df_final



# 5. FUNÇÃO PRINCIPAL

def gerar_processo_substancia() -> pd.DataFrame:
    print("[1/6] Carregando substâncias...")
    df_subst = carregar_substancias()

    print("[2/6] Filtrando substâncias ativas...")
    df_subst = filtrar_ativas(df_subst)

    print("[3/6] Removendo duplicidades e ordenando...")
    df_subst = preparar_substancias(df_subst)

    print("[4/6] Carregando município principal e CFEM...")
    df_mun = carregar_municipio_principal()
    df_cfem = carregar_cfem()

    print("[5/6] Padronizando tipos e montando ranking...")
    df_subst, df_mun, df_cfem = padronizar_tipos_chave(df_subst, df_mun, df_cfem)
    df_rank = montar_base_ranqueamento(df_subst, df_mun, df_cfem)
    df_rank = ranquear_substancias(df_rank)

    print("[6/6] Pivotando top substâncias e salvando saída...")
    df_final = montar_saida_final(df_rank, top_n=TOP_N)

    df_final.to_parquet(
        ARQ_SAIDA_PROCESSO_SUBSTANCIA,
        index=False,
        compression="snappy"
    )

    print(f"[OK] Base intermediária salva em: {ARQ_SAIDA_PROCESSO_SUBSTANCIA}")
    return df_final


if __name__ == "__main__":
    gerar_processo_substancia()