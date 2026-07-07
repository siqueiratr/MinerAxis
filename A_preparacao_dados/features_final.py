import pandas as pd
from config_paths import CAMINHO_GOLD

ARQ_PRE_PROCESSOS = CAMINHO_GOLD / "pre_features_processos.parquet"
ARQ_CFEM = CAMINHO_GOLD / "pre_features_cfem.parquet"
ARQ_SAIDA_FINAL = CAMINHO_GOLD / "features_final.parquet"

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

COLUNAS_REMOVER = [
    "IDTipoRequerimento",
    "id_regiao_imediata_x","id_regiao_imediata_y",
    "id_regiao_intermediaria_x","id_regiao_intermediaria_y",
    "uf_x","uf_y",
    "id_mun",  # duplicada com top1
    "DTEvento",  # segurança
]

COLUNAS_CATEGORICAS = [
    "id_top1_mun","id_top2_mun","id_top3_mun",
    "id_top1_sub","id_top2_sub","id_top3_sub","id_top4_sub","id_top5_sub",
    "id_top1_sub_grupo","id_top2_sub_grupo","id_top3_sub_grupo",
    "IDFaseProcesso",
    "solo_1","solo_2","solo_3",
    "Titular_Requerente",
    "id_regiao_imediata","id_regiao_intermediaria","uf",
]

# ---------------------------------------------------------
# UTILS
# ---------------------------------------------------------

def padronizar_chave(df, nome):
    df = df.copy()
    df.columns = df.columns.str.strip()

    if "DSProcesso" not in df.columns:
        if "dsprocesso" in df.columns:
            df = df.rename(columns={"dsprocesso": "DSProcesso"})
        else:
            raise ValueError(f"{nome} sem DSProcesso")

    df["DSProcesso"] = df["DSProcesso"].astype(str).str.strip()
    df = df[df["DSProcesso"].notna() & (df["DSProcesso"] != "")]

    return df


def garantir_unicidade(df, chave, nome):
    if len(df) != df[chave].nunique():
        raise ValueError(f"{nome} não está único por {chave}")


def remover_colunas_duplicadas(df_base, df_novo, chave="DSProcesso"):
    cols = [c for c in df_novo.columns if c in df_base.columns and c != chave]
    return df_novo.drop(columns=cols, errors="ignore")


def limpar_colunas(df):
    return df.drop(columns=[c for c in COLUNAS_REMOVER if c in df.columns], errors="ignore")


def converter_categoricas(df):
    for col in COLUNAS_CATEGORICAS:
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df


def ordenar_colunas(df):
    principais = [
        "DSProcesso",
        "QTAreaHA",
        "qtd_municipios_sobrepostos",
        "qtd_substancias_ativas",
        "cfem_mun_sub_total",
        "cfem_ri_sub_total",
        "cfem_uf_sub_total",
        "cfem_br_sub_total",
        "score_cluster_mineral",
        "teve_sucesso_evento",
    ]

    inicio = [c for c in principais if c in df.columns]
    resto = [c for c in df.columns if c not in inicio]

    return df[inicio + resto]


def exibir_resumo(df):
    print("\nResumo final:")
    print(f"- Linhas: {len(df):,}")
    print(f"- DSProcesso únicos: {df['DSProcesso'].nunique():,}")
    print(f"- Colunas: {len(df.columns):,}")

    cols = [
        "cfem_mun_sub_total",
        "cfem_ri_sub_total",
        "cfem_br_sub_total",
    ]

    print("\nNulos:")
    for c in cols:
        if c in df.columns:
            print(f"- {c}: {df[c].isna().sum():,}")

# ---------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------

def gerar_features_finais():

    print("\n[1/5] Processos")
    df_proc = pd.read_parquet(ARQ_PRE_PROCESSOS)
    df_proc = padronizar_chave(df_proc, "processos")

    print("[2/5] CFEM")
    df_cfem = pd.read_parquet(ARQ_CFEM)
    df_cfem = padronizar_chave(df_cfem, "cfem")

    garantir_unicidade(df_proc, "DSProcesso", "proc")
    garantir_unicidade(df_cfem, "DSProcesso", "cfem")

    print("[3/5] Merge")
    df_cfem = remover_colunas_duplicadas(df_proc, df_cfem)

    df = df_proc.merge(
        df_cfem,
        on="DSProcesso",
        how="inner",
        validate="one_to_one"
    )

    garantir_unicidade(df, "DSProcesso", "final")

    print("[4/5] Limpeza")

    df = df[df["id_top1_sub_grupo"].notna()]

    df = limpar_colunas(df)
    df = converter_categoricas(df)
    df = ordenar_colunas(df)

    print("[5/5] Salvando")

    ARQ_SAIDA_FINAL.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        ARQ_SAIDA_FINAL,
        index=False,
        compression="snappy"
    )

    print("\n✅ FINAL OK")
    print(ARQ_SAIDA_FINAL)

    exibir_resumo(df)

    return df


if __name__ == "__main__":
    gerar_features_finais()