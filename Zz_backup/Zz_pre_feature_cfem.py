# pre_features_cfem.py | Versão otimizada sem loop final# pre_features_cfem.pyVersão otimizada:

""" DOCUMENTAÇÃO
- Sem loop final por processo
- Features geradas via merges vetorizados
- Pré-agregações CFEM
- Tendência linear calculada por fórmula vetorizada
- Sem chamadas repetidas ao sklearn por grupo
- Top 5 substâncias por município em formato largo
- Prints de progresso
"""

import pandas as pd
import numpy as np

from config_paths import CAMINHO_SILVER, CAMINHO_BRONZE, CAMINHO_GOLD


# ---------------------------------------------------------
# Arquivos
# ---------------------------------------------------------

ARQ_BASE_PROCESSOS = CAMINHO_GOLD / "pre_features_processos.parquet"
ARQ_CFEM_MUNICIPIOS = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"
ARQ_MUNICIPIOS = CAMINHO_BRONZE / "municipios.parquet"

ARQ_SAIDA_CFEM = CAMINHO_GOLD / "pre_features_cfem.parquet"


# ---------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------

def calcular_tendencia_groupby(df, chaves):
    """
    Calcula tendência linear por grupo usando fórmula fechada.

    slope = (n * sum(xy) - sum(x) * sum(y)) / (n * sum(x2) - sum(x)^2)

    Isso substitui chamadas repetidas ao LinearRegression().fit(),
    que são caras quando existem muitos grupos.
    """

    temp = df[chaves + ["Ano", "CFEM_Distribuido"]].copy()

    temp["x"] = temp["Ano"].astype(float)
    temp["y"] = temp["CFEM_Distribuido"].astype(float)
    temp["xy"] = temp["x"] * temp["y"]
    temp["x2"] = temp["x"] ** 2

    agg = (
        temp.groupby(chaves, dropna=False)
        .agg(
            n=("y", "size"),
            sum_x=("x", "sum"),
            sum_y=("y", "sum"),
            sum_xy=("xy", "sum"),
            sum_x2=("x2", "sum"),
        )
        .reset_index()
    )

    denom = agg["n"] * agg["sum_x2"] - agg["sum_x"] ** 2

    agg["tendencia"] = np.where(
        denom != 0,
        (agg["n"] * agg["sum_xy"] - agg["sum_x"] * agg["sum_y"]) / denom,
        0.0
    )

    return agg[chaves + ["tendencia"]]


def garantir_colunas_top5(df):
    """
    Garante que as colunas de top 5 existam mesmo quando algum município
    tiver menos de 5 substâncias.
    """

    for i in range(1, 6):
        col_sub = f"substancia_top_{i}"
        col_val = f"valor_cfem_substancia_top_{i}"

        if col_sub not in df.columns:
            df[col_sub] = None

        if col_val not in df.columns:
            df[col_val] = 0

    return df


# ---------------------------------------------------------
# Função principal
# ---------------------------------------------------------

def gerar_cfem_features():

    print("\n[1/12] Carregando pré-features de processos...")
    df_base = pd.read_parquet(ARQ_BASE_PROCESSOS)

    print("[2/12] Carregando CFEM distribuição...")
    df_cfem = pd.read_parquet(ARQ_CFEM_MUNICIPIOS)

    print("[3/12] Carregando municípios (BRONZE)...")
    df_mun = pd.read_parquet(ARQ_MUNICIPIOS)

    # -----------------------------------------------------
    # Ajustes mínimos de tipo
    # -----------------------------------------------------
    print("[4/12] Preparando colunas auxiliares...")

    df_cfem["Ano"] = df_cfem["Ano"].astype(int)
    df_cfem["CFEM_Distribuido"] = df_cfem["CFEM_Distribuido"].fillna(0)

    # Colunas auxiliares para evitar lambdas caras em groupby
    df_cfem["cfem_positivo"] = df_cfem["CFEM_Distribuido"] > 0

    df_cfem["cfem_2023"] = np.where(
        df_cfem["Ano"] == 2023,
        df_cfem["CFEM_Distribuido"],
        0
    )

    df_cfem["cfem_2123"] = np.where(
        df_cfem["Ano"].between(2021, 2023),
        df_cfem["CFEM_Distribuido"],
        np.nan
    )

    # =====================================================
    # 5. PRÉ-AGREGAÇÕES — MUNICÍPIO + SUBSTÂNCIA
    # =====================================================
    print("[5/12] Pré-agregando CFEM por município + substância...")

    grp_mun_sub = (
        df_cfem.groupby(["Município_Código", "Substância"], dropna=False)
        .agg(
            total=("CFEM_Distribuido", "sum"),
            max_anual=("CFEM_Distribuido", "max"),
            anos_positivos=("cfem_positivo", "sum"),
            primeiro_ano=("Ano", "min"),
            ultimo_ano=("Ano", "max"),
            valor_2023=("cfem_2023", "sum"),
            media_2123=("cfem_2123", "mean"),
        )
        .reset_index()
    )

    print("[6/12] Calculando tendências município + substância...")

    tendencias_mun_sub = calcular_tendencia_groupby(
        df_cfem,
        ["Município_Código", "Substância"]
    )

    grp_mun_sub = grp_mun_sub.merge(
        tendencias_mun_sub,
        on=["Município_Código", "Substância"],
        how="left"
    )

    grp_mun_sub = grp_mun_sub.rename(columns={
        "total": "cfem_mun_sub_total_2007_2023",
        "max_anual": "cfem_mun_sub_max_anual",
        "anos_positivos": "cfem_mun_sub_qtd_anos_positivos",
        "primeiro_ano": "cfem_mun_sub_primeiro_ano",
        "ultimo_ano": "cfem_mun_sub_ultimo_ano",
        "valor_2023": "cfem_mun_sub_valor_2023",
        "media_2123": "cfem_mun_sub_media_2021_2023",
        "tendencia": "cfem_mun_sub_tendencia_2007_2023",
    })

    # =====================================================
    # 7. PRÉ-AGREGAÇÃO — MUNICÍPIO
    # =====================================================
    print("[7/12] Pré-agregando CFEM por município...")

    grp_mun = (
        df_cfem.groupby("Município_Código", dropna=False)
        .agg(
            cfem_mun_total_2007_2023=("CFEM_Distribuido", "sum"),
            cfem_mun_qtd_substancias=("Substância", "nunique"),
            cfem_mun_qtd_anos_com_cfem=("cfem_positivo", "sum"),
        )
        .reset_index()
    )

    total_subs_brasil = df_cfem["Substância"].nunique()

    if total_subs_brasil > 0:
        grp_mun["cfem_mun_diversidade_substancias"] = (
            grp_mun["cfem_mun_qtd_substancias"] / total_subs_brasil
        )
    else:
        grp_mun["cfem_mun_diversidade_substancias"] = 0

    # =====================================================
    # 8. TOP 5 SUBSTÂNCIAS POR MUNICÍPIO
    # =====================================================
    print("[8/12] Calculando top 5 substâncias por município...")

    top5 = (
        df_cfem
        .groupby(["Município_Código", "Substância"], as_index=False, dropna=False)
        ["CFEM_Distribuido"]
        .sum()
        .sort_values(
            ["Município_Código", "CFEM_Distribuido"],
            ascending=[True, False]
        )
    )

    top5 = top5.groupby("Município_Código", dropna=False).head(5).copy()
    top5["rank"] = top5.groupby("Município_Código", dropna=False).cumcount() + 1

    top5_sub = top5.pivot(
        index="Município_Código",
        columns="rank",
        values="Substância"
    )

    top5_val = top5.pivot(
        index="Município_Código",
        columns="rank",
        values="CFEM_Distribuido"
    )

    top5_sub.columns = [f"substancia_top_{i}" for i in top5_sub.columns]
    top5_val.columns = [f"valor_cfem_substancia_top_{i}" for i in top5_val.columns]

    top5_wide = (
        top5_sub
        .join(top5_val)
        .reset_index()
    )

    # =====================================================
    # 9. PRÉ-AGREGAÇÃO — SUBSTÂNCIA
    # =====================================================
    print("[9/12] Pré-agregando CFEM por substância...")

    grp_sub = (
        df_cfem.groupby("Substância", dropna=False)
        .agg(
            cfem_sub_total_2007_2023=("CFEM_Distribuido", "sum"),
            cfem_sub_qtd_municipios=("Município_Código", "nunique"),
            cfem_sub_qtd_anos_positivos=("cfem_positivo", "sum"),
        )
        .reset_index()
    )

    grp_sub["cfem_sub_media_por_municipio"] = np.where(
        grp_sub["cfem_sub_qtd_municipios"] > 0,
        grp_sub["cfem_sub_total_2007_2023"] / grp_sub["cfem_sub_qtd_municipios"],
        0
    )

    # =====================================================
    # 10. PRÉ-AGREGAÇÃO — REGIÕES E UF
    # =====================================================
    print("[10/12] Pré-agregando CFEM por regiões e UF...")

    df_mun_lookup = (
        df_mun[[
            "Município_Código",
            "Regiao_Imediata_Código",
            "Regiao_Intermediaria_Código",
            "UF"
        ]]
        .drop_duplicates("Município_Código")
    )

    df_cfem = df_cfem.merge(
        df_mun_lookup,
        on="Município_Código",
        how="left"
    )

    # -----------------------------------------------------
    # Região imediata + substância
    # -----------------------------------------------------
    grp_reg_im = (
        df_cfem.groupby(
            ["Regiao_Imediata_Código", "Substância"],
            dropna=False
        )
        .agg(
            cfem_reg_imed_sub_total_2007_2023=("CFEM_Distribuido", "sum"),
            cfem_reg_imed_sub_qtd_municipios_positivos=("Município_Código", "nunique"),
            cfem_reg_imed_sub_qtd_anos_positivos=("cfem_positivo", "sum"),
            cfem_reg_imed_sub_valor_2023=("cfem_2023", "sum"),
            cfem_reg_imed_sub_media_2021_2023=("cfem_2123", "mean"),
        )
        .reset_index()
    )

    # -----------------------------------------------------
    # Região intermediária + substância
    # -----------------------------------------------------
    grp_reg_int = (
        df_cfem.groupby(
            ["Regiao_Intermediaria_Código", "Substância"],
            dropna=False
        )
        .agg(
            cfem_reg_inter_sub_total_2007_2023=("CFEM_Distribuido", "sum"),
            cfem_reg_inter_sub_qtd_municipios_positivos=("Município_Código", "nunique"),
            cfem_reg_inter_sub_media_2021_2023=("cfem_2123", "mean"),
        )
        .reset_index()
    )

    # -----------------------------------------------------
    # UF + substância
    # -----------------------------------------------------
    grp_uf = (
        df_cfem.groupby(["UF", "Substância"], dropna=False)
        .agg(
            cfem_uf_sub_total_2007_2023=("CFEM_Distribuido", "sum"),
            cfem_uf_sub_qtd_municipios_positivos=("Município_Código", "nunique"),
            cfem_uf_sub_media_2021_2023=("cfem_2123", "mean"),
        )
        .reset_index()
    )

    print("[11/12] Calculando tendências por UF...")

    tendencia_uf = calcular_tendencia_groupby(
        df_cfem,
        ["UF", "Substância"]
    ).rename(columns={
        "tendencia": "cfem_uf_sub_tendencia_2007_2023"
    })

    grp_uf = grp_uf.merge(
        tendencia_uf,
        on=["UF", "Substância"],
        how="left"
    )

    # =====================================================
    # 11.5 FEATURES FINAIS POR PROCESSO — SEM LOOP
    # =====================================================
    print("[11.5/12] Gerando features finais por processo via merges...")

    df_final = df_base.copy()

    # Guardar nomes originais para usar como chave padronizada
    df_final = df_final.rename(columns={
        "municipio_1": "Município_Código",
        "substancia_1": "Substância"
    })

    # -----------------------------------------------------
    # Adiciona região/UF do município do processo
    # -----------------------------------------------------
    df_final = df_final.merge(
        df_mun_lookup,
        on="Município_Código",
        how="left"
    )

    # -----------------------------------------------------
    # Município + substância
    # -----------------------------------------------------
    df_final = df_final.merge(
        grp_mun_sub,
        on=["Município_Código", "Substância"],
        how="left"
    )

    # -----------------------------------------------------
    # Município geral
    # -----------------------------------------------------
    df_final = df_final.merge(
        grp_mun,
        on="Município_Código",
        how="left"
    )

    # -----------------------------------------------------
    # Top 5 substâncias por município
    # -----------------------------------------------------
    df_final = df_final.merge(
        top5_wide,
        on="Município_Código",
        how="left"
    )

    df_final = garantir_colunas_top5(df_final)

    top_cols = [f"substancia_top_{i}" for i in range(1, 6)]

    rank_matrix = df_final[top_cols].eq(df_final["Substância"], axis=0)

    df_final["substancia_processo_esta_no_top5_municipio"] = (
        rank_matrix.any(axis=1).astype(int)
    )

    df_final["rank_substancia_processo_no_municipio"] = np.where(
        rank_matrix.any(axis=1),
        rank_matrix.to_numpy().argmax(axis=1) + 1,
        0
    )

    # -----------------------------------------------------
    # Substância geral
    # -----------------------------------------------------
    df_final = df_final.merge(
        grp_sub,
        on="Substância",
        how="left"
    )

    # -----------------------------------------------------
    # Região imediata + substância
    # -----------------------------------------------------
    df_final = df_final.merge(
        grp_reg_im,
        on=["Regiao_Imediata_Código", "Substância"],
        how="left"
    )

    # -----------------------------------------------------
    # Região intermediária + substância
    # -----------------------------------------------------
    df_final = df_final.merge(
        grp_reg_int,
        on=["Regiao_Intermediaria_Código", "Substância"],
        how="left"
    )

    # -----------------------------------------------------
    # UF + substância
    # -----------------------------------------------------
    df_final = df_final.merge(
        grp_uf,
        on=["UF", "Substância"],
        how="left"
    )

    # -----------------------------------------------------
    # Voltar nomes originais
    # -----------------------------------------------------
    df_final = df_final.rename(columns={
        "Município_Código": "municipio_1",
        "Substância": "substancia_1"
    })

    # -----------------------------------------------------
    # Preencher nulos
    # -----------------------------------------------------

    cols_zero = [
        col for col in df_final.columns
        if (
            col.startswith("cfem_")
            or col.startswith("valor_cfem_")
            or col.startswith("rank_")
            or col == "substancia_processo_esta_no_top5_municipio"
        )
    ]

    df_final[cols_zero] = df_final[cols_zero].fillna(0)

    # Top substâncias ficam como None quando não houver informação
    for i in range(1, 6):
        col_sub = f"substancia_top_{i}"
        col_val = f"valor_cfem_substancia_top_{i}"

        if col_sub in df_final.columns:
            df_final[col_sub] = df_final[col_sub].where(
                df_final[col_sub].notna(),
                None
            )

        if col_val in df_final.columns:
            df_final[col_val] = df_final[col_val].fillna(0)

    # Anos podem permanecer nulos quando não há histórico.
    # Se preferir transformar em zero, descomente:
    #
    # cols_ano = [
    #     "cfem_mun_sub_primeiro_ano",
    #     "cfem_mun_sub_ultimo_ano",
    # ]
    # for col in cols_ano:
    #     if col in df_final.columns:
    #         df_final[col] = df_final[col].fillna(0)

    # -----------------------------------------------------
    # Opcional: remover colunas auxiliares de localização
    # -----------------------------------------------------
    # Se você não quiser manter essas colunas no arquivo final,
    # descomente o bloco abaixo:
    #
    # cols_remover = [
    #     "Regiao_Imediata_Código",
    #     "Regiao_Intermediaria_Código",
    #     "UF",
    # ]
    # df_final = df_final.drop(
    #     columns=[c for c in cols_remover if c in df_final.columns]
    # )

    # =====================================================
    # 12. Salvar resultado final
    # =====================================================
    print("[12/12] Salvando arquivo final GOLD...")

    df_final.to_parquet(
        ARQ_SAIDA_CFEM,
        index=False,
        compression="snappy"
    )

    print("\n[OK] GOLD gerado com sucesso:", ARQ_SAIDA_CFEM.name)
    print("[OK] Linhas geradas:", len(df_final))
    print("[OK] Colunas geradas:", len(df_final.columns))

    return df_final


if __name__ == "__main__":
    gerar_cfem_features()

