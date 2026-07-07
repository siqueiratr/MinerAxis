import polars as pl
from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER

ARQ_PROCESSOEVENTO = CAMINHO_BRONZE / "processoevento.parquet"
ARQ_EVENTOS = CAMINHO_SILVER / "historicoeventos.parquet"

EVENTOS_INICIO = [405, 1198, 1245, 2138]

EVENTOS = {
    "cisao": [1523,1563,1603,1643,1543,1583,1503,1623,1938],
    "fusao": [1527,1567,1607,1647,1547,1587,1507,1627,1946,1942],
    "incorporacao": [1531,1571,1611,1651,1551,1591,1511,1631,1950],

    "cessao_parcial": [175,540,2255,776,601,1362,566],
    "cessao_total": [281,2199,451,2259,2260,749,595,571,331,1043],
    "arrendamento": [752,2783,1301,450],

    "renuncia_parcial": [2166,2170,2174],
    "desistencia_parcial": [2160],

    # criadas vazias para não quebrar no max_horizontal/drop
    "renuncia_total": [],
    "desistencia_total": [],

    "alvara_renovacao": [275, 271, 272, 277],
    "prorrogacao_prazo_alvara": [324, 325, 326, 965],
    "suspensao_trabalhos_pesquisa": [219],

    "servidao": [248,435,1960,1963],

    "licenca_ambiental_instalacao": [622,2241],
    "licenca_ambiental_operacao": [621,2242],
    "licenca_ambiental": [1397,1399,2215,1401,676,1403,1405,1404,1398,1400,1396,1402],

    "guia_utilizacao": [2752,2753,2754,285,1095,2755,2756,2757,2237,2758,2759,2760,625],

    "grupamento_mineiro": [482, 1857],

    "suspensao_lavra": [441,443,445,446,439,447,437,1203,1254],

    "prorrogacao_prazo_requerimento_lavra": [2243],
    "prorrogacao_inicio_lavra": [402, 1118],

    "aditamento_substancia": [2914,427,770,525,935],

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


def coletar_ids_importantes():
    ids = set(EVENTOS_INICIO)
    for lista in EVENTOS.values():
        ids.update(lista)
    return list(map(int, ids))


def carregar_eventos():
    ids = coletar_ids_importantes()

    lf = (
        pl.scan_parquet(ARQ_PROCESSOEVENTO)
        .with_columns([
            pl.col("IDEvento").cast(pl.Int64, strict=False),
            pl.col("DTEvento").str.strptime(pl.Datetime, strict=False),
        ])
        .select(["DSProcesso", "IDEvento", "DTEvento"])
    )

    # universo com TODOS os DSProcesso
    todos_processos = lf.select("DSProcesso").unique().collect()

    # apenas eventos relevantes para criar flags
    eventos_relevantes = (
        lf.filter(pl.col("IDEvento").is_in(ids))
        .collect()
    )

    return todos_processos, eventos_relevantes


def criar_data_corte(df):
    # Somente quem tem evento de início recebe data_corte.
    # Quem não tem fica null.
    return (
        df.filter(pl.col("IDEvento").is_in(EVENTOS_INICIO))
        .group_by("DSProcesso")
        .agg(pl.col("DTEvento").min().alias("data_corte"))
        .with_columns([
            pl.lit(1).cast(pl.Int8).alias("teve_sucesso_evento"),
            pl.col("data_corte").alias("dt_inicio_lavra"),
        ])
    )


def gerar_features_eventos():

    print("[1/5] Carregando eventos...")
    todos_processos, df = carregar_eventos()

    print("[2/5] Criando data de corte...")
    df_corte = criar_data_corte(df)

    df = df.join(df_corte, on="DSProcesso", how="left")

    df = df.with_columns(
        pl.col("teve_sucesso_evento").fill_null(0).cast(pl.Int8)
    )

    # Correto:
    # - com data_corte: mantém eventos anteriores à data_corte
    # - sem data_corte: mantém todos os eventos relevantes
    df = df.filter(
        pl.col("data_corte").is_null() |
        (pl.col("DTEvento") < pl.col("data_corte"))
    )

    print("[3/5] Criando flags...")
    for nome, ids in EVENTOS.items():
        if ids:
            df = df.with_columns(
                pl.col("IDEvento").is_in(ids).cast(pl.Int8).alias(nome)
            )
        else:
            df = df.with_columns(
                pl.lit(0).cast(pl.Int8).alias(nome)
            )

    print("[4/5] Agregando...")
    base_flags = df.group_by("DSProcesso").agg([
        pl.len().alias("qt_eventos"),
        pl.col("suspensao_lavra").sum().alias("qt_suspensoes_lavra"),
        *[pl.col(nome).max().alias(nome) for nome in EVENTOS.keys()],
    ])

    # Garante que TODOS os DSProcesso únicos permaneçam no arquivo final
    base = todos_processos.join(base_flags, on="DSProcesso", how="left")

    flag_cols = list(EVENTOS.keys())

    base = base.with_columns([
        pl.col("qt_eventos").fill_null(0),
        pl.col("qt_suspensoes_lavra").fill_null(0),
        *[pl.col(c).fill_null(0).cast(pl.Int8) for c in flag_cols],
    ])

    print("[5/5] Aplicando merges de features...")

    base = base.with_columns([
        pl.max_horizontal(["cisao", "fusao", "incorporacao"])
        .alias("mudanca_societaria"),

        pl.max_horizontal(["renuncia_parcial", "desistencia_parcial"])
        .alias("renuncia_parcial_total"),

        pl.max_horizontal(["renuncia_total", "desistencia_total"])
        .alias("renuncia_total_total"),

        pl.max_horizontal([
            "infracao_concessao_lavra",
            "infracao_licenciamento",
            "infracao_plg",
        ]).alias("infracao_concessao_lavra")
    ])

    base = base.drop([
        "cisao", "fusao", "incorporacao",
        "renuncia_parcial", "desistencia_parcial",
        "renuncia_total", "desistencia_total",
        "infracao_licenciamento",
        "infracao_plg",
    ])

    base = base.join(
        df_corte.select([
            "DSProcesso",
            "teve_sucesso_evento",
            "dt_inicio_lavra",
            "data_corte",
        ]),
        on="DSProcesso",
        how="left"
    )

    base = base.with_columns([
        pl.col("teve_sucesso_evento").fill_null(0).cast(pl.Int8),
        pl.col("qt_eventos").log1p().alias("complexidade")
    ])

    base.write_parquet(ARQ_EVENTOS)

    print("[OK] Pipeline final sem leakage ✅")
    print(f"Total DSProcesso únicos no final: {base['DSProcesso'].n_unique()}")

    return base


if __name__ == "__main__":
    gerar_features_eventos()