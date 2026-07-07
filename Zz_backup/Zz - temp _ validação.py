# import pandas as pd
# from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER


# # ============================================================
# # Arquivos
# # ============================================================

# ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"
# ARQ_PROCESSO_SUBSTANCIA = CAMINHO_BRONZE / "processosubstancia.parquet"

# ARQ_SAIDA_XLSX = CAMINHO_SILVER / "analise_substancia.xlsx"


# # ============================================================
# # Util
# # ============================================================

# def normalizar(df):
#     candidatos_id = ["IDSubstancia", "id_sub", "id_substancia"]
#     candidatos_nm = ["NMSubstancia", "nm_substancia"]

#     col_id = next((c for c in candidatos_id if c in df.columns), None)
#     col_nm = next((c for c in candidatos_nm if c in df.columns), None)

#     if col_id is None:
#         raise ValueError("Coluna IDSubstancia não encontrada")

#     rename = {col_id: "id_sub"}
#     if col_nm:
#         rename[col_nm] = "nm_substancia"

#     df = df.rename(columns=rename)

#     df["id_sub"] = pd.to_numeric(df["id_sub"], errors="coerce").astype("Int64")

#     if "nm_substancia" not in df.columns:
#         df["nm_substancia"] = pd.NA

#     return df


# # ============================================================
# # Leitura
# # ============================================================

# def carregar_substancia():
#     df = pd.read_parquet(ARQ_SUBSTANCIA)
#     df = normalizar(df)

#     return df[["id_sub", "nm_substancia"]].dropna(subset=["id_sub"]).drop_duplicates()


# def carregar_processo():
#     df = pd.read_parquet(ARQ_PROCESSO_SUBSTANCIA)
#     df = normalizar(df)

#     return df.dropna(subset=["id_sub"])


# # ============================================================
# # Frequência
# # ============================================================

# def calcular_frequencia(df_proc):
#     freq = (
#         df_proc
#         .groupby("id_sub")
#         .size()
#         .reset_index(name="qtd_ocorrencias")
#         .sort_values("qtd_ocorrencias", ascending=False)
#     )
#     return freq


# # ============================================================
# # Mapa (usa substancia.parquet)
# # ============================================================

# def montar_mapa(df_subs, freq):

#     df = df_subs.copy()

#     # grupo base
#     df["id_grupo_base"] = (df["id_sub"] // 100) * 100
#     df["sufixo"] = df["id_sub"] % 100
#     df["flag_base"] = (df["sufixo"] == 0).astype(int)

#     # junta frequência
#     df = df.merge(freq, on="id_sub", how="left")
#     df["qtd_ocorrencias"] = df["qtd_ocorrencias"].fillna(0)

#     grupos = df[df["flag_base"] == 1][
#         ["id_sub", "nm_substancia", "qtd_ocorrencias"]
#     ].rename(columns={
#         "id_sub": "id_grupo_base",
#         "nm_substancia": "nm_grupo_base",
#         "qtd_ocorrencias": "qtd_ocorrencias_base"
#     })

#     variacoes = df[df["flag_base"] == 0][
#         ["id_sub", "nm_substancia", "id_grupo_base", "qtd_ocorrencias"]
#     ].rename(columns={
#         "id_sub": "id_variacao",
#         "nm_substancia": "nm_variacao",
#         "qtd_ocorrencias": "qtd_ocorrencias_variacao"
#     })

#     mapa = variacoes.merge(grupos, on="id_grupo_base", how="left")

#     resumo = (
#         mapa
#         .groupby(["id_grupo_base", "nm_grupo_base"])
#         .agg(
#             qtd_variacoes=("id_variacao", "nunique"),
#             ocorrencias_variacoes=("qtd_ocorrencias_variacao", "sum"),
#             ocorrencias_base=("qtd_ocorrencias_base", "max")
#         )
#         .reset_index()
#     )

#     resumo["total"] = resumo["ocorrencias_variacoes"].fillna(0) + resumo["ocorrencias_base"].fillna(0)

#     return mapa, grupos, resumo


# # ============================================================
# # Excel (CORRIGIDO)
# # ============================================================

# def salvar_excel(freq, mapa, grupos, resumo):

#     ARQ_SAIDA_XLSX.parent.mkdir(parents=True, exist_ok=True)

#     with pd.ExcelWriter(ARQ_SAIDA_XLSX, engine="openpyxl") as writer:

#         freq.to_excel(writer, sheet_name="frequencia", index=False)
#         resumo.to_excel(writer, sheet_name="resumo", index=False)
#         grupos.to_excel(writer, sheet_name="grupos", index=False)
#         mapa.to_excel(writer, sheet_name="mapa", index=False)


# # ============================================================
# # Main
# # ============================================================

# def main():

#     print("[1/5] Lendo processosubstancia...")
#     df_proc = carregar_processo()

#     print("[2/5] Calculando frequência...")
#     freq = calcular_frequencia(df_proc)

#     print("[3/5] Lendo substancia...")
#     df_subs = carregar_substancia()

#     print("[4/5] Montando mapa...")
#     mapa, grupos, resumo = montar_mapa(df_subs, freq)

#     print("[5/5] Salvando Excel...")
#     salvar_excel(freq, mapa, grupos, resumo)

#     print("OK")


# if __name__ == "__main__":
#     main()



############### __________________________


import pandas as pd
from config_paths import CAMINHO_GOLD


# ============================================================
# Arquivos
# ============================================================

ARQ_FEATURES = CAMINHO_GOLD / "features_cfem.parquet"
ARQ_SAIDA = CAMINHO_GOLD / "substancias_com_cfem_nulo.xlsx"


# ============================================================
# Execução
# ============================================================

def main():

    print("[1/3] Lendo features_cfem.parquet...")
    df = pd.read_parquet(ARQ_FEATURES)

    print("[2/3] Filtrando substâncias com features nulas...")

    cols_check = [
        "val_hist_tot_cfem_mun_sub",
        "val_hist_tot_cfem_ri_sub",
        "val_hist_tot_cfem_rint_sub",
        "val_hist_tot_cfem_uf_sub",
        "val_hist_tot_cfem_br_sub",
    ]

    # mantém apenas linhas onde TODAS essas colunas são nulas
    df_nulos = df[df[cols_check].isna().all(axis=1)].copy()

    # lista única de substâncias
    substancias = (
        df_nulos[["id_top1_sub"]]
        .dropna()
        .drop_duplicates()
        .sort_values("id_top1_sub")
        .reset_index(drop=True)
    )

    # (opcional mas útil) contagem por substância
    resumo = (
        df_nulos
        .groupby("id_top1_sub")
        .agg(qtd=("dsprocesso", "count"))
        .reset_index()
        .sort_values("qtd", ascending=False)
    )

    print("[3/3] Salvando Excel...")

    ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(ARQ_SAIDA, engine="openpyxl") as writer:
        substancias.to_excel(writer, sheet_name="substancias_unicas", index=False)
        resumo.to_excel(writer, sheet_name="resumo", index=False)

    print("\n✅ Finalizado")
    print(f"- Total de linhas com nulo: {len(df_nulos):,}")
    print(f"- Total de substâncias únicas: {len(substancias):,}")
    print(f"- Arquivo: {ARQ_SAIDA}")


if __name__ == "__main__":
    main()
