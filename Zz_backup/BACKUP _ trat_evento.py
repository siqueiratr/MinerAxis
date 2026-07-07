# trat_evento_vetor.py — versão vetorizada

import polars as pl
import numpy as np
from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER

ARQ_PROCESSOEVENTO = CAMINHO_BRONZE / "processoevento.parquet"
ARQ_EVENTOS = CAMINHO_SILVER / "BACKUP_historicoeventos.parquet"

# ============================================================
# 1. DICIONÁRIO COMPLETO DE EVENTOS IMPORTANTES
# ============================================================

EVENTOS = {

    # Mudanças societárias
    "cisao": [1523,1563,1603,1643,1543,1583,1503,1623,1938],
    "fusao": [1527,1567,1607,1647,1547,1587,1507,1627,1946,1942],
    "incorporacao": [1531,1571,1611,1651,1551,1591,1511,1631,1950],

    # Transferências
    "cessao_parcial": [175,540,2255,776,601,1362,566],
    "cessao_total": [281,2199,451,2259,2260,749,595,571,331,1043],
    "arrendamento": [752,2783,1301,450],

    # Renúncias
    "renuncia_parcial": [2166,2170,2174],
    "desistencia_parcial": [2160],

    # Alvará / Pesquisa
    "alvara_renovacao": [275, 271, 272, 277],
    "prorrogacao_prazo_alvara": [324, 325, 326, 965],
    "suspensao_trabalhos_pesquisa": [219],

    # Servidão
    "servidao": [248,435,1960,1963],

    # Licenciamento ambiental
    "licenca_ambiental_instalacao": [622,2241],
    "licenca_ambiental_operacao": [621,2242],
    "licenca_ambiental": [1397,1399,2215,1401,676,1403,1405,1404,1398,1400,1396,1402],

    # Guia de Utilização
    "guia_utilizacao": [2752,2753,2754,285,1095,2755,2756,2757,2237,2758,2759,2760,625],

    # Grupamento Mineiro
    "grupamento_mineiro": [482, 1857],

    # Suspensão de lavra
    "suspensao_lavra": [441,443,445,446,439,447,437,1203,1254],

    # Prorrogações de lavra
    "prorrogacao_prazo_requerimento_lavra": [2243],
    "prorrogacao_inicio_lavra": [402, 1118],

    # Aditamento
    "aditamento_substancia": [2914,427,770,525,935],

    # Infrações
    "infracao_pesquisa_geral": [224],
    "infracao_inicio_pesquisa_nao_comunicado": [1407],
    "infracao_relatorio_nao_entregue": [638],
    "infracao_tah_nao_paga": [635],
    "infracao_direito_lavra": [2284],
    "infracao_req_lavra": [806],
    "infracao_concessao_lavra": [459,1078],
    "infracao_licenciamento": [761,1180],
    "infracao_plg": [576],
    "infracao_extracao": [2907],
}

TEMPOS_ANM = {

    # Requerimento de Pesquisa
    "tempo_analise_requerimento_pesquisa": (
        [100, 104],                       # Início: Requerimento de Pesquisa
        [176, 321, 322, 323, 964, 201]  # Fim: Alvará de Pesquisa
    ),

    # Relatório Final de Pesquisa
    "tempo_analise_relatorio_final": (
        [290, 794, 795],            # Início: Protocolo do Relatório Final
        [291, 681, 317, 318]        # Fim: Relatório analisado/aprovado/negado
    ),

    # Requerimento de Lavra
    "tempo_analise_requerimento_lavra": (
        [350],                      # Início: Requerimento de Lavra
        [2106, 1054, 682]           # Fim: PAE analisado / exigência ambiental
    ),

    # Publicação da Concessão de Lavra
    "tempo_publicacao_concessao_lavra": (
        [2132, 2611, 400],          # Início: Protocolo da Licença Ambiental
        [1398]                      # Fim: Publicação da Portaria de Lavra
    ),
}

TEMPOS_EMPRESA = {

    # Execução da Pesquisa
    "tempo_execucao_pesquisa": (
        [176, 321, 322, 323, 964, 201],  # Início: Publicação do Alvará de Pesquisa
        [290, 794]                       # Fim: Protocolo do Relatório Final
    ),

    # Elaboração do Requerimento de Lavra
    "tempo_elaboracao_requerimento_lavra": (
        [291, 681, 317, 318],  # Início: Relatório Final aprovado/analisado
        [350]                  # Fim: Protocolo do Requerimento de Lavra
    ),

    # Diligenciamento Ambiental
    "tempo_diligenciamento_ambiental": (
        [2106, 1054],  # Início: Exigência de Licença Ambiental
        [1398]         # Fim: Licença Ambiental protocolada / publicação
    ),
}

SUSPENSAO_LAVRA = [441,443,445,446,439,447,437,1203,1254]

# ============================================================
# 2. IDS IMPORTANTES
# ============================================================

def coletar_ids_importantes():
    ids = set()
    for lista in EVENTOS.values():
        ids.update(lista)
    for ini, fim in TEMPOS_ANM.values():
        ids.update(ini); ids.update(fim)
    for ini, fim in TEMPOS_EMPRESA.values():
        ids.update(ini); ids.update(fim)
    ids.update(SUSPENSAO_LAVRA)
    return list(map(int, ids))


# ============================================================
# 3. LEITURA OTIMIZADA EM POLARS
# ============================================================

def carregar_eventos_polars():
    print("[1/4] Lendo parquet com scan_parquet()...")

    ids_importantes = coletar_ids_importantes()

    df = (
        pl.scan_parquet(ARQ_PROCESSOEVENTO)
        .with_columns(
            pl.col("IDEvento").cast(pl.Int64, strict=False),
            pl.col("DTEvento").str.strptime(pl.Datetime, strict=False)
        )
        .filter(pl.col("IDEvento").is_in(ids_importantes))
        .select(["DSProcesso", "IDEvento", "DTEvento"])
        .sort(["DSProcesso", "DTEvento"])
        .collect()
    )

    return df


# ============================================================
# 4. FUNÇÃO DE TEMPO (VERSÃO CORRIGIDA)
# ============================================================

def calcular_tempo_df(df, ini_ids, fim_ids):
    """
    Calcula tempos ANM/EMPRESA por processo usando groupby e join.
    Retorna um DataFrame com DSProcesso + coluna de tempo.
    """

    # primeiro evento de início
    ini = (
        df.filter(pl.col("IDEvento").is_in(ini_ids))
          .group_by("DSProcesso")
          .agg(pl.col("DTEvento").min().alias("dt_ini"))
    )

    # primeiro evento de fim >= dt_ini
    fim = (
        df.filter(pl.col("IDEvento").is_in(fim_ids))
          .group_by("DSProcesso")
          .agg(pl.col("DTEvento").min().alias("dt_fim"))
    )

    # join
    out = ini.join(fim, on="DSProcesso", how="inner")

    # diferença em dias
    out = out.with_columns(
        (pl.col("dt_fim") - pl.col("dt_ini")).dt.total_days().alias("tempo")
    )

    return out.select(["DSProcesso", "tempo"])


# ============================================================
# 5. FEATURE ENGINEERING 100% POLARS
# ============================================================

def gerar_features_eventos():

    df = carregar_eventos_polars()

    print("[2/4] Criando flags vetorizadas...")

    for nome, ids in EVENTOS.items():
        df = df.with_columns(
            pl.col("IDEvento").is_in(ids).cast(pl.Int8).alias(nome)
        )

    df = df.with_columns(
        pl.col("IDEvento").is_in(SUSPENSAO_LAVRA).cast(pl.Int8).alias("lavra_suspensa_flag")
    )

    print("[3/4] Agregando por processo...")

    agg_list = [
        pl.len().alias("qt_eventos"),
        pl.col("IDEvento").n_unique().alias("qt_eventos_unicos"),
        pl.col("DTEvento").min().alias("dt_min"),
        pl.col("DTEvento").max().alias("dt_max"),
        pl.col("lavra_suspensa_flag").sum().alias("qt_suspensoes_lavra"),
    ]

    for nome in EVENTOS.keys():
        agg_list.append(pl.col(nome).max().alias(nome))

    base = df.group_by("DSProcesso").agg(agg_list)

    print("[4/4] Calculando tempos, riscos e métricas finais...")

    # tempos ANM
    for nome, (ini, fim) in TEMPOS_ANM.items():
        temp = calcular_tempo_df(df, ini, fim).rename({"tempo": nome})
        base = base.join(temp, on="DSProcesso", how="left")

    # tempos EMPRESA
    for nome, (ini, fim) in TEMPOS_EMPRESA.items():
        temp = calcular_tempo_df(df, ini, fim).rename({"tempo": nome})
        base = base.join(temp, on="DSProcesso", how="left")

    # duração
    base = base.with_columns(
        (pl.col("dt_max") - pl.col("dt_min")).dt.total_days().alias("duracao_dias")
    )

    # infrações
    infr_cols = [k for k in EVENTOS.keys() if k.startswith("infracao_")]

    base = base.with_columns(
        pl.sum_horizontal([pl.col(c) for c in infr_cols]).alias("qt_infracoes_total")
    )

    base = base.with_columns(
        (
            pl.col("infracao_pesquisa_geral")
            + pl.col("infracao_inicio_pesquisa_nao_comunicado")
            + pl.col("infracao_relatorio_nao_entregue")
            + pl.col("infracao_tah_nao_paga")
        ).alias("qt_infracoes_pesquisa")
    )

    # infrações por ano
    base = base.with_columns(
        (pl.col("qt_infracoes_total") / (pl.col("duracao_dias") / 365)).alias("qt_infracoes_por_ano")
    )

    # índice de comprometimento
    base = base.with_columns(
        (1 - (pl.col("qt_infracoes_total") / pl.col("qt_eventos").clip(lower_bound=1)))
        .alias("indice_comprometimento_empresa")
    )

    # riscos
    base = base.with_columns([
        (pl.col("licenca_ambiental") + pl.col("infracao_licenciamento")).alias("risco_historico_ambiental"),
        (pl.col("infracao_inicio_pesquisa_nao_comunicado") + pl.col("infracao_relatorio_nao_entregue")).alias("risco_historico_operacional"),
        (pl.col("cisao") + pl.col("fusao") + pl.col("incorporacao") + pl.col("cessao_parcial") + pl.col("cessao_total")).alias("risco_historico_societario"),
        pl.col("infracao_tah_nao_paga").alias("risco_historico_financeiro"),
    ])

    # complexidade e derivados
    base = base.with_columns([
        pl.col("qt_eventos").log1p().alias("complexidade"),
        pl.col("risco_historico_societario").alias("instabilidade"),
        pl.col("risco_historico_ambiental").alias("pressao_ambiental"),
        pl.col("qt_infracoes_total").alias("risco_regulatorio"),
    ])

    base.write_parquet(ARQ_EVENTOS)
    return base


# ============================================================
# 6. EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    gerar_features_eventos()