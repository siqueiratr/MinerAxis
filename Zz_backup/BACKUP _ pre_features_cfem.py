# pre_features_cfem.py | Versão atualizada com Estratégia 1 para top1/top2/top3_sub_grupo

import pandas as pd
from config_paths import CAMINHO_GOLD, CAMINHO_SILVER


# ============================================================
# Arquivos de entrada
# ============================================================

ARQ_BASE_PROCESSO = CAMINHO_SILVER / "base_processo_cfem.parquet"
ARQ_FEAT_MUN = CAMINHO_SILVER / "cfem_feat_mun.parquet"
ARQ_FEAT_GEO_SUB = CAMINHO_SILVER / "cfem_feat_geo_sub.parquet"

# Arquivo de saída
ARQ_SAIDA = CAMINHO_GOLD / "pre_features_cfem.parquet"


# ============================================================
# Funções utilitárias
# ============================================================

def log_etapa(atual: int, total: int, descricao: str) -> None:
    print(f"[{atual}/{total}] {descricao} ...")


def validar_colunas(df: pd.DataFrame, colunas_obrigatorias: list[str], nome_arquivo: str) -> None:
    faltantes = [col for col in colunas_obrigatorias if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"No arquivo '{nome_arquivo}' faltam as colunas obrigatórias: {faltantes}"
        )


def converter_int_nullable(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    for col in colunas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def converter_float(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    for col in colunas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def garantir_chave_unica(df: pd.DataFrame, colunas_chave: list[str], nome_df: str) -> None:
    qtd_linhas = len(df)
    qtd_unicas = df[colunas_chave].drop_duplicates().shape[0]

    if qtd_linhas != qtd_unicas:
        raise ValueError(
            f"O dataframe '{nome_df}' não está único na chave {colunas_chave}. "
            f"Linhas: {qtd_linhas:,} | chaves únicas: {qtd_unicas:,}"
        )


def normalizar_string(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    for col in colunas:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    return df


def criar_colunas_ausentes(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    for col in colunas:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def agregar_metricas_top3(
    df: pd.DataFrame,
    bases_metricas: list[str],
    sufixos: list[str] = ["", "_top2", "_top3"]
) -> pd.DataFrame:
    """
    Cria colunas agregadas (sum, max, mean) combinando top1, top2 e top3.
    Exemplo:
      val_hist_tot_cfem_mun_sub      (top1, sem sufixo)
      val_hist_tot_cfem_mun_sub_top2
      val_hist_tot_cfem_mun_sub_top3

    Gera:
      val_hist_tot_cfem_mun_sub_top3_sum
      val_hist_tot_cfem_mun_sub_top3_max
      val_hist_tot_cfem_mun_sub_top3_mean
    """
    for base in bases_metricas:
        cols_existentes = [f"{base}{suf}" for suf in sufixos if f"{base}{suf}" in df.columns]

        if not cols_existentes:
            continue

        bloco = df[cols_existentes].apply(pd.to_numeric, errors="coerce")

        df[f"{base}_top3_sum"] = bloco.fillna(0).sum(axis=1)
        df[f"{base}_top3_max"] = bloco.max(axis=1, skipna=True)
        df[f"{base}_top3_mean"] = bloco.mean(axis=1, skipna=True)

    return df


# ============================================================
# Leitura
# ============================================================

def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_base = pd.read_parquet(ARQ_BASE_PROCESSO)
    df_mun = pd.read_parquet(ARQ_FEAT_MUN)
    df_geo_sub = pd.read_parquet(ARQ_FEAT_GEO_SUB)

    validar_colunas(
        df_base,
        ["dsprocesso", "id_top1_mun", "id_top1_sub_grupo"],
        ARQ_BASE_PROCESSO.name
    )

    validar_colunas(
        df_mun,
        ["id_mun"],
        ARQ_FEAT_MUN.name
    )

    validar_colunas(
        df_geo_sub,
        ["id_mun", "id_sub_grupo"],
        ARQ_FEAT_GEO_SUB.name
    )

    return df_base, df_mun, df_geo_sub


# ============================================================
# Preparação dos blocos auxiliares
# ============================================================

def preparar_base(df_base: pd.DataFrame) -> pd.DataFrame:
    df = df_base.copy()

    df = normalizar_string(df, ["dsprocesso", "BTAtivo"])

    df = converter_int_nullable(
        df,
        [
            "qtd_municipios_sobrepostos",
            "qtd_substancias_ativas",

            "id_top1_mun", "id_top2_mun", "id_top3_mun",

            "id_top1_sub", "id_top2_sub", "id_top3_sub", "id_top4_sub", "id_top5_sub",

            "id_top1_sub_grupo", "id_top2_sub_grupo", "id_top3_sub_grupo",
        ]
    )

    df = converter_float(df, ["QTAreaHA"])

    garantir_chave_unica(df, ["dsprocesso"], "df_base")

    return df


def preparar_feat_mun(df_mun: pd.DataFrame) -> pd.DataFrame:
    colunas = [
        "id_mun",

        "val_hist_tot_cfem_mun",
        "n_subs_cfem_mun",
        "n_anos_pos_cfem_mun",
        "idx_div_subs_cfem_mun",

        "id_top1_sub_grupo_mun",
        "val_top1_cfem_mun",
        "id_top2_sub_grupo_mun",
        "val_top2_cfem_mun",
        "id_top3_sub_grupo_mun",
        "val_top3_cfem_mun",
        "id_top4_sub_grupo_mun",
        "val_top4_cfem_mun",
        "id_top5_sub_grupo_mun",
        "val_top5_cfem_mun",
    ]

    for col in colunas:
        if col not in df_mun.columns:
            df_mun[col] = pd.NA

    df = df_mun[colunas].copy()

    df = converter_int_nullable(
        df,
        [
            "id_mun",
            "n_subs_cfem_mun",
            "n_anos_pos_cfem_mun",
            "id_top1_sub_grupo_mun",
            "id_top2_sub_grupo_mun",
            "id_top3_sub_grupo_mun",
            "id_top4_sub_grupo_mun",
            "id_top5_sub_grupo_mun",
        ]
    )

    df = converter_float(
        df,
        [
            "val_hist_tot_cfem_mun",
            "idx_div_subs_cfem_mun",
            "val_top1_cfem_mun",
            "val_top2_cfem_mun",
            "val_top3_cfem_mun",
            "val_top4_cfem_mun",
            "val_top5_cfem_mun",
        ]
    )

    garantir_chave_unica(df, ["id_mun"], "df_mun")

    return df


def preparar_feat_geo_sub(df_geo_sub: pd.DataFrame) -> pd.DataFrame:
    colunas = [
        "id_mun",
        "id_sub_grupo",
        "id_regiao_imediata",
        "id_regiao_intermediaria",
        "uf",

        # município
        "val_hist_tot_cfem_mun_sub",
        "n_muns_pos_cfem_mun_sub",
        "n_anos_pos_cfem_mun_sub",
        "val_ult_ano_cfem_mun_sub",
        "med_ult_3a_cfem_mun_sub",
        "tend_hist_cfem_mun_sub",

        # ri
        "val_hist_tot_cfem_ri_sub",
        "n_muns_pos_cfem_ri_sub",
        "n_anos_pos_cfem_ri_sub",
        "val_ult_ano_cfem_ri_sub",
        "med_ult_3a_cfem_ri_sub",
        "tend_hist_cfem_ri_sub",

        # rint
        "val_hist_tot_cfem_rint_sub",
        "n_muns_pos_cfem_rint_sub",
        "n_anos_pos_cfem_rint_sub",
        "val_ult_ano_cfem_rint_sub",
        "med_ult_3a_cfem_rint_sub",
        "tend_hist_cfem_rint_sub",

        # uf
        "val_hist_tot_cfem_uf_sub",
        "n_muns_pos_cfem_uf_sub",
        "n_anos_pos_cfem_uf_sub",
        "val_ult_ano_cfem_uf_sub",
        "med_ult_3a_cfem_uf_sub",
        "tend_hist_cfem_uf_sub",

        # br
        "val_hist_tot_cfem_br_sub",
        "n_muns_pos_cfem_br_sub",
        "med_cfem_mun_br_sub",
        "n_anos_pos_cfem_br_sub",
        "val_ult_ano_cfem_br_sub",
        "med_ult_3a_cfem_br_sub",
        "tend_hist_cfem_br_sub",
    ]

    for col in colunas:
        if col not in df_geo_sub.columns:
            df_geo_sub[col] = pd.NA

    df = df_geo_sub[colunas].copy()
    df = normalizar_string(df, ["uf"])

    df = converter_int_nullable(
        df,
        [
            "id_mun",
            "id_sub_grupo",
            "id_regiao_imediata",
            "id_regiao_intermediaria",

            "n_muns_pos_cfem_mun_sub",
            "n_anos_pos_cfem_mun_sub",

            "n_muns_pos_cfem_ri_sub",
            "n_anos_pos_cfem_ri_sub",

            "n_muns_pos_cfem_rint_sub",
            "n_anos_pos_cfem_rint_sub",

            "n_muns_pos_cfem_uf_sub",
            "n_anos_pos_cfem_uf_sub",

            "n_muns_pos_cfem_br_sub",
            "n_anos_pos_cfem_br_sub",
        ]
    )

    colunas_float = [
        col for col in df.columns
        if col.startswith("val_") or col.startswith("med_") or col.startswith("tend_")
    ]
    df = converter_float(df, colunas_float)

    garantir_chave_unica(df, ["id_mun", "id_sub_grupo"], "df_geo_sub")

    return df


# ============================================================
# Helpers de merge geo_sub por topN de grupo
# ============================================================

def merge_geo_sub_rank(
    df_base: pd.DataFrame,
    df_geo_sub: pd.DataFrame,
    rank: int
) -> pd.DataFrame:
    """
    Faz o merge do geo_sub para id_top{rank}_sub_grupo.
    - rank=1: mantém os nomes sem sufixo (compatibilidade)
    - rank=2: renomeia métricas com sufixo _top2
    - rank=3: renomeia métricas com sufixo _top3
    """
    col_sub_rank = f"id_top{rank}_sub_grupo"

    if col_sub_rank not in df_base.columns:
        raise ValueError(f"Coluna '{col_sub_rank}' não encontrada em df_base.")

    geo = df_geo_sub.copy()

    if rank == 1:
        # mantém colunas como estão
        df_out = df_base.merge(
            geo,
            left_on=["id_top1_mun", col_sub_rank],
            right_on=["id_mun", "id_sub_grupo"],
            how="left"
        )
        df_out = df_out.drop(columns=["id_mun", "id_sub_grupo"], errors="ignore")
        return df_out

    # top2 e top3: renomeia colunas do geo_sub para evitar colisão
    sufixo = f"_top{rank}"

    colunas_chave = ["id_mun", "id_sub_grupo"]
    colunas_geo_fixas = ["id_regiao_imediata", "id_regiao_intermediaria", "uf"]

    colunas_para_renomear = [
        c for c in geo.columns
        if c not in colunas_chave + colunas_geo_fixas
    ]

    geo = geo.rename(columns={c: f"{c}{sufixo}" for c in colunas_para_renomear})

    df_out = df_base.merge(
        geo,
        left_on=["id_top1_mun", col_sub_rank],
        right_on=["id_mun", "id_sub_grupo"],
        how="left"
    )

    # remove chaves duplicadas do merge
    df_out = df_out.drop(columns=["id_mun", "id_sub_grupo"], errors="ignore")

    # remove geografia duplicada do top2/top3 (a geografia do município é a mesma do top1)
    cols_geo_duplicadas = [c for c in colunas_geo_fixas if c in df_out.columns and c in df_base.columns]
    if cols_geo_duplicadas:
        # se essas colunas já existiam antes no df_base, o merge não cria duplicata;
        # então apenas garantimos que não haja colunas com sufixos estranhos.
        pass

    return df_out


# ============================================================
# Construção das features finais por dsprocesso
# ============================================================

def construir_features_cfem(
    df_base: pd.DataFrame,
    df_mun: pd.DataFrame,
    df_geo_sub: pd.DataFrame
) -> pd.DataFrame:
    df = df_base.copy()

    # --------------------------------------------------------
    # 1) Merge com feat_mun
    # base.id_top1_mun == feat_mun.id_mun
    # --------------------------------------------------------
    df = df.merge(
        df_mun,
        left_on="id_top1_mun",
        right_on="id_mun",
        how="left"
    )

    df = df.drop(columns=["id_mun"], errors="ignore")

    # --------------------------------------------------------
    # 2) Merges com feat_geo_sub para top1 / top2 / top3
    # top1: mantém nomes sem sufixo
    # top2: sufixo _top2
    # top3: sufixo _top3
    # --------------------------------------------------------
    df = merge_geo_sub_rank(df, df_geo_sub, rank=1)
    df = merge_geo_sub_rank(df, df_geo_sub, rank=2)
    df = merge_geo_sub_rank(df, df_geo_sub, rank=3)

    # --------------------------------------------------------
    # 3) Features agregadas dos top3 grupos
    # --------------------------------------------------------
    df["qtd_sub_grupos_top3_validos"] = (
        df[["id_top1_sub_grupo", "id_top2_sub_grupo", "id_top3_sub_grupo"]]
        .notna()
        .sum(axis=1)
        .astype("Int64")
    )

    metricas_agregar = [
        # município
        "val_hist_tot_cfem_mun_sub",
        "val_ult_ano_cfem_mun_sub",
        "med_ult_3a_cfem_mun_sub",
        "tend_hist_cfem_mun_sub",

        # ri
        "val_hist_tot_cfem_ri_sub",
        "val_ult_ano_cfem_ri_sub",
        "med_ult_3a_cfem_ri_sub",
        "tend_hist_cfem_ri_sub",

        # rint
        "val_hist_tot_cfem_rint_sub",
        "val_ult_ano_cfem_rint_sub",
        "med_ult_3a_cfem_rint_sub",
        "tend_hist_cfem_rint_sub",

        # uf
        "val_hist_tot_cfem_uf_sub",
        "val_ult_ano_cfem_uf_sub",
        "med_ult_3a_cfem_uf_sub",
        "tend_hist_cfem_uf_sub",

        # br
        "val_hist_tot_cfem_br_sub",
        "med_cfem_mun_br_sub",
        "val_ult_ano_cfem_br_sub",
        "med_ult_3a_cfem_br_sub",
        "tend_hist_cfem_br_sub",
    ]

    df = agregar_metricas_top3(df, metricas_agregar)

    # score simples ponderado do potencial dos top3 grupos no município
    col_top1 = "val_hist_tot_cfem_mun_sub"
    col_top2 = "val_hist_tot_cfem_mun_sub_top2"
    col_top3 = "val_hist_tot_cfem_mun_sub_top3"

    if all(c in df.columns for c in [col_top1, col_top2, col_top3]):
        df["score_cfem_potencial_top3_mun_sub"] = (
            0.6 * df[col_top1].fillna(0)
            + 0.3 * df[col_top2].fillna(0)
            + 0.1 * df[col_top3].fillna(0)
        )

    # --------------------------------------------------------
    # Organização final das colunas
    # --------------------------------------------------------
    colunas_inicio = [
        "dsprocesso",
        "BTAtivo",
        "QTAreaHA",
        "qtd_municipios_sobrepostos",
        "qtd_substancias_ativas",

        "id_top1_mun",
        "id_top2_mun",
        "id_top3_mun",

        "id_top1_sub",
        "id_top2_sub",
        "id_top3_sub",
        "id_top4_sub",
        "id_top5_sub",

        "id_top1_sub_grupo",
        "id_top2_sub_grupo",
        "id_top3_sub_grupo",
        "qtd_sub_grupos_top3_validos",

        # feat_mun
        "val_hist_tot_cfem_mun",
        "n_subs_cfem_mun",
        "n_anos_pos_cfem_mun",
        "idx_div_subs_cfem_mun",
        "id_top1_sub_grupo_mun",
        "val_top1_cfem_mun",
        "id_top2_sub_grupo_mun",
        "val_top2_cfem_mun",
        "id_top3_sub_grupo_mun",
        "val_top3_cfem_mun",
        "id_top4_sub_grupo_mun",
        "val_top4_cfem_mun",
        "id_top5_sub_grupo_mun",
        "val_top5_cfem_mun",

        # geo/sub top1 (sem sufixo)
        "id_regiao_imediata",
        "id_regiao_intermediaria",
        "uf",

        # métricas principais top1
        "val_hist_tot_cfem_mun_sub",
        "val_hist_tot_cfem_ri_sub",
        "val_hist_tot_cfem_rint_sub",
        "val_hist_tot_cfem_uf_sub",
        "val_hist_tot_cfem_br_sub",

        # score/agregadas
        "score_cfem_potencial_top3_mun_sub",
    ]

    colunas_existentes_inicio = [c for c in colunas_inicio if c in df.columns]
    colunas_restantes = [c for c in df.columns if c not in colunas_existentes_inicio]

    df = df[colunas_existentes_inicio + colunas_restantes].copy()

    garantir_chave_unica(df, ["dsprocesso"], "features_cfem_final")

    return df


# ============================================================
# Resumo
# ============================================================

def exibir_resumo(df: pd.DataFrame) -> None:
    print("\nResumo da base final de features:")
    print(f"- Linhas: {len(df):,}")
    print(f"- dsprocesso únicos: {df['dsprocesso'].nunique():,}")

    colunas_para_verificar = [
        "id_top1_mun",
        "id_top1_sub",
        "id_top1_sub_grupo",
        "id_top2_sub_grupo",
        "id_top3_sub_grupo",

        "val_hist_tot_cfem_mun",
        "id_top1_sub_grupo_mun",

        "val_hist_tot_cfem_mun_sub",
        "val_hist_tot_cfem_mun_sub_top2",
        "val_hist_tot_cfem_mun_sub_top3",
        "val_hist_tot_cfem_mun_sub_top3_sum",
        "score_cfem_potencial_top3_mun_sub",

        "val_hist_tot_cfem_ri_sub",
        "val_hist_tot_cfem_rint_sub",
        "val_hist_tot_cfem_uf_sub",
        "val_hist_tot_cfem_br_sub",
    ]

    for col in colunas_para_verificar:
        if col in df.columns:
            print(f"- Nulos em {col}: {df[col].isna().sum():,}")

    print(f"- Total de colunas: {len(df.columns):,}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    total_etapas = 8

    log_etapa(1, total_etapas, "Lendo arquivos de entrada")
    df_base, df_mun, df_geo_sub = carregar_dados()

    log_etapa(2, total_etapas, "Preparando base de processos")
    df_base = preparar_base(df_base)

    log_etapa(3, total_etapas, "Preparando features consolidadas de município")
    df_mun = preparar_feat_mun(df_mun)

    log_etapa(4, total_etapas, "Preparando features hierárquicas geo_sub")
    df_geo_sub = preparar_feat_geo_sub(df_geo_sub)

    log_etapa(5, total_etapas, "Construindo features finais por dsprocesso")
    df_features = construir_features_cfem(
        df_base=df_base,
        df_mun=df_mun,
        df_geo_sub=df_geo_sub,
    )

    log_etapa(6, total_etapas, "Garantindo pasta de saída")
    ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)

    log_etapa(7, total_etapas, f"Salvando {ARQ_SAIDA.name}")
    df_features.to_parquet(ARQ_SAIDA, index=False)

    log_etapa(8, total_etapas, "Exibindo resumo final")
    exibir_resumo(df_features)

    print(f"\nArquivo salvo em: {ARQ_SAIDA}")


if __name__ == "__main__":
    main()
