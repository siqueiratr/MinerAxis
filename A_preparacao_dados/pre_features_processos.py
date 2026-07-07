"""
pre_features_processos.py
"""

import pandas as pd
from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER, CAMINHO_GOLD

# =============================================================================
# ARQUIVOS
# =============================================================================
ARQ_PROCESSO = CAMINHO_BRONZE / "processo.parquet"
ARQ_TARGET = CAMINHO_SILVER / "target_sucesso.parquet"
ARQ_EVENTOS = CAMINHO_SILVER / "historicoeventos.parquet"

ARQ_SOLO = CAMINHO_BRONZE / "processopropriedadesolo.parquet"
ARQ_PESSOA = CAMINHO_BRONZE / "processopessoa.parquet"

ARQ_SAIDA = CAMINHO_GOLD / "pre_features_processos.parquet"

# =============================================================================
# PARAMETROS
# =============================================================================
FASES_VALIDAS = [0, 1, 2, 3, 4, 8, 9, 10, 14, 15]

COLUNAS_REMOVER_PROCESSO = [
    "NRNUP", "NRProcesso",
    "IDUnidadeAdministrativaRegional",
    "IDUnidadeProtocolizadora",
    "DTPrioridade", "DTProtocolo", "QTAreaHA"
]

# =============================================================================
# UTILS
# =============================================================================
def validar_coluna(df, coluna, nome_df):
    if coluna not in df.columns:
        raise ValueError(f"Coluna '{coluna}' não encontrada em '{nome_df}'")

def remover_colunas_existentes(df, colunas):
    return df.drop(columns=[c for c in colunas if c in df.columns])

def remover_colunas_duplicadas(df_base, df_novo, chave="DSProcesso"):
    cols = [c for c in df_novo.columns if c in df_base.columns and c != chave]
    return df_novo.drop(columns=cols)

def garantir_unicidade_chave(df, chave, nome_df):
    if df[chave].nunique() != len(df):
        raise ValueError(f"{nome_df} não está único em {chave}")

# =============================================================================
# 1. PROCESSO
# =============================================================================
def tratar_processo(df):

    validar_coluna(df, "DSProcesso", "processo")
    validar_coluna(df, "IDFaseProcesso", "processo")

    df["IDFaseProcesso"] = pd.to_numeric(df["IDFaseProcesso"], errors="coerce")

    df = df[df["IDFaseProcesso"].isin(FASES_VALIDAS)].copy()

    df["flag_disponibilidade"] = (df["IDFaseProcesso"] == 8).astype(int)

    df = remover_colunas_existentes(df, COLUNAS_REMOVER_PROCESSO)

    df = df.drop_duplicates(subset=["DSProcesso"])

    garantir_unicidade_chave(df, "DSProcesso", "processo")

    return df

# =============================================================================
# 2. SOLO
# =============================================================================
def tratar_solo(df):

    validar_coluna(df, "DSProcesso", "solo")
    validar_coluna(df, "IDCondicaoPropriedadeSolo", "solo")

    df = df[["DSProcesso", "IDCondicaoPropriedadeSolo"]].drop_duplicates()

    df = df.sort_values(["DSProcesso", "IDCondicaoPropriedadeSolo"])
    df["ordem"] = df.groupby("DSProcesso").cumcount() + 1
    df = df[df["ordem"] <= 3]

    pivot = df.pivot(index="DSProcesso", columns="ordem", values="IDCondicaoPropriedadeSolo").reset_index()

    pivot.columns = ["DSProcesso"] + [f"solo_{i}" for i in range(1, len(pivot.columns))]

    garantir_unicidade_chave(pivot, "DSProcesso", "solo")

    return pivot

# =============================================================================
# 3. PESSOA
# =============================================================================
def tratar_pessoa(df):

    cols = ["DSProcesso", "IDPessoa", "IDTipoRelacao", "DTFimVigencia"]
    for c in cols:
        validar_coluna(df, c, "pessoa")

    df = df[cols].copy()
    df = df[df["IDTipoRelacao"] == 1]
    df = df[df["DTFimVigencia"].isna()]

    df = df.rename(columns={"IDPessoa": "Titular_Requerente"})

    freq = (
        df["Titular_Requerente"]
        .value_counts()
        .rename("freq")
        .reset_index()
        .rename(columns={"index": "Titular_Requerente"})
    )

    df = df.merge(freq, on="Titular_Requerente", how="left")

    df = (
        df.sort_values(["DSProcesso", "freq"], ascending=[True, False])
        .drop_duplicates("DSProcesso")
    )

    df = df[["DSProcesso", "Titular_Requerente"]]

    garantir_unicidade_chave(df, "DSProcesso", "pessoa")

    return df

# =============================================================================
# 4. TARGET
# =============================================================================
def tratar_target(df):

    validar_coluna(df, "DSProcesso", "target")

    rename_map = {
        "lavrado": "sucesso_lavrado",
        "em_producao": "sucesso_em_producao",
        "renunciado": "sucesso_renunciado",
        "estado_final": "sucesso_estado_final",
        "rotulavel": "sucesso_rotulavel",
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    df = df.drop_duplicates("DSProcesso")

    garantir_unicidade_chave(df, "DSProcesso", "target")

    return df

# =============================================================================
# PIPELINE FINAL
# =============================================================================
def gerar_pre_features_processos():

    print("[1/6] Processo...")
    df_proc = tratar_processo(pd.read_parquet(ARQ_PROCESSO))

    print("[2/6] Target...")
    df_target = tratar_target(pd.read_parquet(ARQ_TARGET))

    print("[3/6] Solo...")
    df_solo = tratar_solo(pd.read_parquet(ARQ_SOLO))

    print("[4/6] Pessoa...")
    df_pessoa = tratar_pessoa(pd.read_parquet(ARQ_PESSOA))

    print("[5/6] Eventos...")
    df_eventos = pd.read_parquet(ARQ_EVENTOS)

    # ✅ validação
    garantir_unicidade_chave(df_eventos, "DSProcesso", "historicoeventos")

    # ✅ tipagem correta
    if "dt_inicio_lavra" in df_eventos.columns:
        df_eventos["dt_inicio_lavra"] = pd.to_datetime(
            df_eventos["dt_inicio_lavra"], errors="coerce"
        )

    # normalizar chave
    for df in [df_proc, df_target, df_solo, df_pessoa, df_eventos]:
        df["DSProcesso"] = df["DSProcesso"].astype(str).str.strip()

    print("Base:", df_proc["DSProcesso"].nunique())
    print("Eventos:", df_eventos["DSProcesso"].nunique())

    print("[6/6] Merge final...")

    df_target = remover_colunas_duplicadas(df_proc, df_target)
    df_solo = remover_colunas_duplicadas(df_proc, df_solo)
    df_pessoa = remover_colunas_duplicadas(df_proc, df_pessoa)

    df = df_proc.merge(df_eventos, on="DSProcesso", how="inner")  # CHAVE

    df = df.merge(df_target, on="DSProcesso", how="left")
    df = df.merge(df_solo, on="DSProcesso", how="left")
    df = df.merge(df_pessoa, on="DSProcesso", how="left")

    garantir_unicidade_chave(df, "DSProcesso", "final")

    ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ARQ_SAIDA, index=False, compression="snappy")

    print("[OK] Final criado")
    print(f"Linhas: {len(df):,}")
    print(f"Colunas: {len(df.columns)}")

    return df

# =============================================================================
if __name__ == "__main__":
    gerar_pre_features_processos()