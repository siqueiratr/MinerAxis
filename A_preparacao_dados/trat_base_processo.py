import pandas as pd
from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER


# ============================================================
# Arquivos de entrada
# ============================================================

ARQ_PROCESSO = CAMINHO_BRONZE / "processo.parquet"
ARQ_INTERSECAO_MUN_PRO = CAMINHO_SILVER / "processo_municipio_intersecao.parquet"
ARQ_PROCESSO_SUBSTANCIA = CAMINHO_SILVER / "processo_substancia.parquet"
ARQ_MAPA_SUB = CAMINHO_SILVER / "substancia_mapa_grupo.parquet"


# ============================================================
# Arquivo de saída
# ============================================================

ARQ_SAIDA = CAMINHO_SILVER / "base_processo_cfem.parquet"


# ============================================================
# Utilitários
# ============================================================

def normalizar_qtarea_ha(serie: pd.Series) -> pd.Series:
    """
    Converte QTAreaHA para float.
    Trata casos como:
    - '60,59' -> 60.59
    - valores já numéricos
    - strings vazias / inválidas -> NaN
    """
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce").astype("float64")

    s = serie.astype("string").str.strip()
    s = s.str.replace(".", "", regex=False)   # remove separador de milhar
    s = s.str.replace(",", ".", regex=False)  # converte decimal
    return pd.to_numeric(s, errors="coerce").astype("float64")


def validar_colunas(df: pd.DataFrame, colunas_obrigatorias: list[str], nome_arquivo: str) -> None:
    faltantes = [col for col in colunas_obrigatorias if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"No arquivo '{nome_arquivo}' faltam as colunas obrigatórias: {faltantes}"
        )


def validar_schema(
    df: pd.DataFrame,
    nome_df: str,
    colunas_obrigatorias: list[str],
    colunas_opcionais: list[str] | None = None,
) -> None:
    """
    Validação automática de schema.
    - garante colunas obrigatórias
    - informa colunas opcionais ausentes
    """
    df.columns = df.columns.str.strip()

    faltantes = [col for col in colunas_obrigatorias if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"[SCHEMA] DataFrame '{nome_df}' não possui as colunas obrigatórias: {faltantes}. "
            f"Colunas disponíveis: {df.columns.tolist()}"
        )

    if colunas_opcionais:
        opcionais_ausentes = [col for col in colunas_opcionais if col not in df.columns]
        if opcionais_ausentes:
            print(
                f"[SCHEMA][INFO] DataFrame '{nome_df}' sem colunas opcionais: {opcionais_ausentes}"
            )


def criar_colunas_ausentes(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    """
    Garante a existência das colunas no dataframe.
    """
    for col in colunas:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def converter_colunas_inteiras_nullable(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    """
    Converte colunas para inteiro anulável (Int64), ignorando colunas inexistentes.
    """
    for col in colunas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def garantir_chave_unica(df: pd.DataFrame, colunas_chave: list[str], nome_df: str) -> None:
    qtd_linhas = len(df)
    qtd_unicas = df[colunas_chave].drop_duplicates().shape[0]
    if qtd_linhas != qtd_unicas:
        raise ValueError(
            f"O dataframe '{nome_df}' não está único na chave {colunas_chave}. "
            f"Linhas: {qtd_linhas:,} | chaves únicas: {qtd_unicas:,}"
        )


# ============================================================
# Padronização
# ============================================================

def padronizar_processo(df: pd.DataFrame) -> pd.DataFrame:
    """
    Padroniza apenas as colunas necessárias do processo.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    rename_map = {
        "DSProcesso": "dsprocesso",
    }

    cols_para_renomear = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=cols_para_renomear)

    if "QTAreaHA" in df.columns:
        df["QTAreaHA"] = normalizar_qtarea_ha(df["QTAreaHA"])

    if "dsprocesso" in df.columns:
        df["dsprocesso"] = df["dsprocesso"].astype("string").str.strip()

    if "BTAtivo" in df.columns:
        df["BTAtivo"] = df["BTAtivo"].astype("string").str.strip()

    return df


def padronizar_processo_municipio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    rename_map = {
        "DSProcesso": "dsprocesso",
    }

    cols_para_renomear = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=cols_para_renomear)

    if "dsprocesso" in df.columns:
        df["dsprocesso"] = df["dsprocesso"].astype("string").str.strip()

    return df


def padronizar_processo_substancia(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    rename_map = {
        "DSProcesso": "dsprocesso",
    }

    cols_para_renomear = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=cols_para_renomear)

    if "dsprocesso" in df.columns:
        df["dsprocesso"] = df["dsprocesso"].astype("string").str.strip()

    return df


def padronizar_mapa_sub(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    # segurança defensiva: se vier com nomes alternativos
    rename_map = {
        "IDSubstancia": "id_sub",
        "IDSubstanciaGrupo": "id_sub_grupo",
    }

    cols_para_renomear = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=cols_para_renomear)

    df = converter_colunas_inteiras_nullable(df, ["id_sub", "id_sub_grupo"])

    return df


# ============================================================
# Regras / Cálculos
# ============================================================

def calcular_qtd_municipios_sobrepostos(df_proc_mun: pd.DataFrame) -> pd.DataFrame:
    """
    Conta quantos municípios sobrepostos existem por processo usando todas as colunas id_topX_mun
    disponíveis no arquivo de interseção.
    """
    colunas_municipio = [col for col in df_proc_mun.columns if col.startswith("id_top") and col.endswith("_mun")]

    if not colunas_municipio:
        df_proc_mun["qtd_municipios_sobrepostos"] = pd.Series(
            [pd.NA] * len(df_proc_mun), dtype="Int64"
        )
        return df_proc_mun

    df_proc_mun["qtd_municipios_sobrepostos"] = (
        df_proc_mun[colunas_municipio]
        .notna()
        .sum(axis=1)
        .astype("Int64")
    )

    return df_proc_mun


def calcular_top_grupos_substancia(
    df_proc_sub: pd.DataFrame,
    df_mapa_sub: pd.DataFrame
) -> pd.DataFrame:
    """
    Converte id_topX_sub em id_topX_sub_grupo (top 3 grupos únicos por processo).
    A ordem respeita a prioridade original de id_top1_sub, id_top2_sub, ...
    """
    df = df_proc_sub.copy()
    df.columns = df.columns.str.strip()

    validar_schema(
        df=df,
        nome_df="df_proc_sub",
        colunas_obrigatorias=["dsprocesso"],
    )

    validar_schema(
        df=df_mapa_sub,
        nome_df="df_mapa_sub",
        colunas_obrigatorias=["id_sub", "id_sub_grupo"],
    )

    colunas_sub = [c for c in df.columns if c.startswith("id_top") and c.endswith("_sub")]

    if not colunas_sub:
        # retorna estrutura vazia com dsprocesso único
        base = df[["dsprocesso"]].drop_duplicates().copy()
        base["id_top1_sub_grupo"] = pd.NA
        base["id_top2_sub_grupo"] = pd.NA
        base["id_top3_sub_grupo"] = pd.NA
        return converter_colunas_inteiras_nullable(
            base,
            ["id_top1_sub_grupo", "id_top2_sub_grupo", "id_top3_sub_grupo"]
        )

    # melt de forma segura
    df_long = df.melt(
        id_vars=["dsprocesso"],
        value_vars=colunas_sub,
        var_name="rank_sub_original",
        value_name="id_sub"
    ).dropna(subset=["id_sub"]).copy()

    df_long["id_sub"] = pd.to_numeric(df_long["id_sub"], errors="coerce").astype("Int64")

    # ordem original do top
    def extrair_ordem(col: str) -> int:
        # "id_top1_sub" -> 1
        try:
            return int(col.replace("id_top", "").replace("_sub", ""))
        except Exception:
            return 999

    df_long["ordem_sub_original"] = df_long["rank_sub_original"].map(extrair_ordem)

    # merge mapa substância -> grupo
    df_long = df_long.merge(
        df_mapa_sub[["id_sub", "id_sub_grupo"]],
        on="id_sub",
        how="left"
    )

    # fallback se algum id_sub não estiver no mapa
    df_long["id_sub_grupo"] = df_long["id_sub_grupo"].fillna(
        ((pd.to_numeric(df_long["id_sub"], errors="coerce") // 100) * 100)
    )
    df_long["id_sub_grupo"] = pd.to_numeric(df_long["id_sub_grupo"], errors="coerce").astype("Int64")

    # ordena por processo e posição original
    df_long = df_long.sort_values(["dsprocesso", "ordem_sub_original"]).copy()

    # remove grupos duplicados preservando a primeira aparição
    df_long = df_long.drop_duplicates(subset=["dsprocesso", "id_sub_grupo"], keep="first").copy()

    # cria novo ranking por grupo
    df_long["ordem_grupo"] = df_long.groupby("dsprocesso").cumcount() + 1

    # somente top3 grupos
    df_top3 = df_long[df_long["ordem_grupo"] <= 3].copy()
    df_top3["rank_grupo"] = df_top3["ordem_grupo"].astype("string")

    df_result = (
        df_top3
        .pivot(index="dsprocesso", columns="rank_grupo", values="id_sub_grupo")
        .rename(columns={
            "1": "id_top1_sub_grupo",
            "2": "id_top2_sub_grupo",
            "3": "id_top3_sub_grupo",
        })
        .reset_index()
    )

    # garante colunas mesmo se faltar top2/top3
    df_result = criar_colunas_ausentes(
        df_result,
        ["id_top1_sub_grupo", "id_top2_sub_grupo", "id_top3_sub_grupo"]
    )

    df_result = converter_colunas_inteiras_nullable(
        df_result,
        ["id_top1_sub_grupo", "id_top2_sub_grupo", "id_top3_sub_grupo"]
    )

    garantir_chave_unica(df_result, ["dsprocesso"], "top_grupos_substancia")

    return df_result


# ============================================================
# Leitura dos dados
# ============================================================

def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_processo = pd.read_parquet(ARQ_PROCESSO)
    df_proc_mun = pd.read_parquet(ARQ_INTERSECAO_MUN_PRO)
    df_proc_sub = pd.read_parquet(ARQ_PROCESSO_SUBSTANCIA)
    df_mapa_sub = pd.read_parquet(ARQ_MAPA_SUB)

    df_processo = padronizar_processo(df_processo)
    df_proc_mun = padronizar_processo_municipio(df_proc_mun)
    df_proc_sub = padronizar_processo_substancia(df_proc_sub)
    df_mapa_sub = padronizar_mapa_sub(df_mapa_sub)

    validar_schema(
        df=df_processo,
        nome_df="df_processo",
        colunas_obrigatorias=["dsprocesso", "BTAtivo", "QTAreaHA"],
    )

    validar_schema(
        df=df_proc_mun,
        nome_df="df_proc_mun",
        colunas_obrigatorias=["dsprocesso", "id_top1_mun"],
        colunas_opcionais=["id_top2_mun", "id_top3_mun"],
    )

    validar_schema(
        df=df_proc_sub,
        nome_df="df_proc_sub",
        colunas_obrigatorias=["dsprocesso", "id_top1_sub", "qtd_substancias_ativas"],
        colunas_opcionais=["id_top2_sub", "id_top3_sub", "id_top4_sub", "id_top5_sub"],
    )

    validar_schema(
        df=df_mapa_sub,
        nome_df="df_mapa_sub",
        colunas_obrigatorias=["id_sub", "id_sub_grupo"],
    )

    return df_processo, df_proc_mun, df_proc_sub, df_mapa_sub


# ============================================================
# Montagem da base
# ============================================================

def montar_base_processo_cfem(
    df_processo: pd.DataFrame,
    df_proc_mun: pd.DataFrame,
    df_proc_sub: pd.DataFrame,
    df_mapa_sub: pd.DataFrame
) -> pd.DataFrame:
    """
    Saída final:
    - dsprocesso
    - BTAtivo
    - QTAreaHA
    - qtd_municipios_sobrepostos
    - qtd_substancias_ativas
    - id_top1_mun
    - id_top2_mun
    - id_top3_mun
    - id_top1_sub
    - id_top2_sub
    - id_top3_sub
    - id_top4_sub
    - id_top5_sub
    - id_top1_sub_grupo
    - id_top2_sub_grupo
    - id_top3_sub_grupo

    Regras:
    - exclui linhas sem dsprocesso
    - exclui linhas sem id_top1_mun
    - exclui linhas sem id_top1_sub
    """
    # calcula quantidade de municípios sobrepostos
    df_proc_mun = calcular_qtd_municipios_sobrepostos(df_proc_mun)

    # top grupos
    df_top_grupo = calcular_top_grupos_substancia(df_proc_sub, df_mapa_sub)

    colunas_processo = ["dsprocesso", "BTAtivo", "QTAreaHA"]

    colunas_mun = [
        "dsprocesso",
        "qtd_municipios_sobrepostos",
        "id_top1_mun",
        "id_top2_mun",
        "id_top3_mun",
    ]

    colunas_sub = [
        "dsprocesso",
        "qtd_substancias_ativas",
        "id_top1_sub",
        "id_top2_sub",
        "id_top3_sub",
        "id_top4_sub",
        "id_top5_sub",
    ]

    # garante colunas opcionais antes da seleção
    df_proc_mun = criar_colunas_ausentes(df_proc_mun, colunas_mun)
    df_proc_sub = criar_colunas_ausentes(df_proc_sub, colunas_sub)

    df_processo_sel = df_processo[colunas_processo].copy()
    df_proc_mun_sel = df_proc_mun[colunas_mun].copy()
    df_proc_sub_sel = df_proc_sub[colunas_sub].copy()

    # remove duplicidade por dsprocesso
    df_processo_sel = df_processo_sel.drop_duplicates(subset=["dsprocesso"])
    df_proc_mun_sel = df_proc_mun_sel.drop_duplicates(subset=["dsprocesso"])
    df_proc_sub_sel = df_proc_sub_sel.drop_duplicates(subset=["dsprocesso"])
    df_top_grupo = df_top_grupo.drop_duplicates(subset=["dsprocesso"])

    # interseção entre os 3 arquivos base
    processos_comuns = (
        set(df_processo_sel["dsprocesso"])
        & set(df_proc_mun_sel["dsprocesso"])
        & set(df_proc_sub_sel["dsprocesso"])
    )

    df_processo_sel = df_processo_sel[df_processo_sel["dsprocesso"].isin(processos_comuns)].copy()
    df_proc_mun_sel = df_proc_mun_sel[df_proc_mun_sel["dsprocesso"].isin(processos_comuns)].copy()
    df_proc_sub_sel = df_proc_sub_sel[df_proc_sub_sel["dsprocesso"].isin(processos_comuns)].copy()
    df_top_grupo = df_top_grupo[df_top_grupo["dsprocesso"].isin(processos_comuns)].copy()

    # merge final
    df_base = (
        df_processo_sel
        .merge(df_proc_mun_sel, on="dsprocesso", how="left")
        .merge(df_proc_sub_sel, on="dsprocesso", how="left")
        .merge(df_top_grupo, on="dsprocesso", how="left")
    )

    # tipos
    colunas_int = [
        "qtd_municipios_sobrepostos",
        "qtd_substancias_ativas",
        "id_top1_mun", "id_top2_mun", "id_top3_mun",
        "id_top1_sub", "id_top2_sub", "id_top3_sub", "id_top4_sub", "id_top5_sub",
        "id_top1_sub_grupo", "id_top2_sub_grupo", "id_top3_sub_grupo",
    ]
    df_base = converter_colunas_inteiras_nullable(df_base, colunas_int)

    if "QTAreaHA" in df_base.columns:
        df_base["QTAreaHA"] = pd.to_numeric(df_base["QTAreaHA"], errors="coerce").astype("float64")

    if "BTAtivo" in df_base.columns:
        df_base["BTAtivo"] = df_base["BTAtivo"].astype("string").str.strip()

    if "dsprocesso" in df_base.columns:
        df_base["dsprocesso"] = df_base["dsprocesso"].astype("string").str.strip()

    # remove mínimos inválidos
    df_base = df_base.dropna(subset=["dsprocesso", "id_top1_mun", "id_top1_sub"]).copy()
    df_base = df_base[df_base["dsprocesso"].ne("")].copy()

    # ordenação final de colunas
    df_base = df_base[
        [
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
        ]
    ].copy()

    garantir_chave_unica(df_base, ["dsprocesso"], "base_processo_cfem")

    return df_base


# ============================================================
# Resumo
# ============================================================

def exibir_resumo(df: pd.DataFrame) -> None:
    print("\nResumo da base final:")
    print(f"- Linhas: {len(df):,}")
    print(f"- dsprocesso únicos: {df['dsprocesso'].nunique():,}")
    print(f"- Nulos em BTAtivo: {df['BTAtivo'].isna().sum():,}")
    print(f"- Nulos em QTAreaHA: {df['QTAreaHA'].isna().sum():,}")
    print(f"- Nulos em qtd_municipios_sobrepostos: {df['qtd_municipios_sobrepostos'].isna().sum():,}")
    print(f"- Nulos em qtd_substancias_ativas: {df['qtd_substancias_ativas'].isna().sum():,}")
    print(f"- Nulos em id_top1_mun: {df['id_top1_mun'].isna().sum():,}")
    print(f"- Nulos em id_top1_sub: {df['id_top1_sub'].isna().sum():,}")
    print(f"- Nulos em id_top1_sub_grupo: {df['id_top1_sub_grupo'].isna().sum():,}")
    print(f"- Colunas finais: {df.columns.tolist()}")


# ============================================================
# Execução principal
# ============================================================

def main() -> None:
    df_processo, df_proc_mun, df_proc_sub, df_mapa_sub = carregar_dados()

    df_base = montar_base_processo_cfem(
        df_processo,
        df_proc_mun,
        df_proc_sub,
        df_mapa_sub
    )

    ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df_base.to_parquet(ARQ_SAIDA, index=False)

    exibir_resumo(df_base)
    print(f"\nArquivo salvo em: {ARQ_SAIDA}")


if __name__ == "__main__":
    main()
