# temp_exportar_amostra_cfem_excel.py

"""
Script temporário para exportar uma amostra do arquivo
cfem_features_por_processo.parquet para Excel.

Uso:
    python temp_exportar_amostra_cfem_excel.py
"""

import pandas as pd

from config_paths import CAMINHO_GOLD, CAMINHO_MODEL, CAMINHO_SILVER


# ---------------------------------------------------------
# Configurações
# ---------------------------------------------------------

# ARQ_ENTRADA = CAMINHO_MODEL / "features_final_model.parquet"
# ARQ_SAIDA_EXCEL = CAMINHO_MODEL / "features_final_model.xlsx"

ARQ_ENTRADA = CAMINHO_GOLD / "features_final.parquet"
ARQ_SAIDA_EXCEL = CAMINHO_GOLD / "features_final_(2).xlsx"

# QTD_AMOSTRA = 1000
# AMOSTRA_ALEATORIA = True
# RANDOM_STATE = 42


# # ---------------------------------------------------------
# # Execução
# # ---------------------------------------------------------

# def exportar_amostra_excel():
#     print("\n[TEMP] Lendo arquivo parquet...")
#     print("[TEMP] Entrada:", ARQ_ENTRADA)

#     df = pd.read_parquet(ARQ_ENTRADA)

#     print("[TEMP] Linhas no arquivo:", len(df))
#     print("[TEMP] Colunas no arquivo:", len(df.columns))

#     qtd = min(QTD_AMOSTRA, len(df))

#     if AMOSTRA_ALEATORIA:
#         print(f"[TEMP] Gerando amostra aleatória com {qtd} linhas...")
#         df_amostra = df.sample(
#             n=qtd,
#             random_state=RANDOM_STATE
#         ).copy()
#     else:
#         print(f"[TEMP] Gerando amostra com as primeiras {qtd} linhas...")
#         df_amostra = df.head(qtd).copy()

#     print("[TEMP] Exportando Excel...")
#     print("[TEMP] Saída:", ARQ_SAIDA_EXCEL)

#     df_amostra.to_excel(
#         ARQ_SAIDA_EXCEL,
#         index=False,
#         engine="openpyxl"
#     )

#     print("\n[OK] Amostra exportada com sucesso!")
#     print("[OK] Arquivo:", ARQ_SAIDA_EXCEL)
#     print("[OK] Linhas exportadas:", len(df_amostra))
#     print("[OK] Colunas exportadas:", len(df_amostra.columns))


# if __name__ == "__main__":
#     exportar_amostra_excel()


# import pandas as pd
# from config_paths import CAMINHO_BRONZE, CAMINHO_GOLD, CAMINHO_SILVER

# ARQ_BASE_PROCESSOS = CAMINHO_BRONZE / "processo.parquet"
# ARQ_CFEM_MUNICIPIOS = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"
# ARQ_MUNICIPIOS = CAMINHO_BRONZE / "municipios.parquet"
# ARQ_INTERSECAO_MUN_PRO = CAMINHO_SILVER / "processo_municipio_intersecao.parquet"
# ARQ_MUNICIPIO_SUBSTANCIA = CAMINHO_SILVER / "processo_substancia.parquet"
# ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"

# # LER ARQUIVOS
# df_1 = pd.read_parquet(ARQ_BASE_PROCESSOS)
# df_2 = pd.read_parquet(ARQ_CFEM_MUNICIPIOS)
# df_3 = pd.read_parquet(ARQ_MUNICIPIOS)
# df_4 = pd.read_parquet(ARQ_INTERSECAO_MUN_PRO)
# df_5 = pd.read_parquet(ARQ_MUNICIPIO_SUBSTANCIA)
# df_6 = pd.read_parquet(ARQ_SUBSTANCIA)

# # PRINTAR AMOSTRAS
# print(f" Amostra {ARQ_BASE_PROCESSOS.name}:\n {df_1.head(1).T}\n ============================= \n")
# print(f" Amostra {ARQ_CFEM_MUNICIPIOS.name}:\n {df_2.head(1).T}\n ============================= \n")
# print(f" Amostra {ARQ_MUNICIPIOS.name}:\n {df_3.head(1).T}\n ============================= \n")
# print(f" Amostra {ARQ_INTERSECAO_MUN_PRO.name}:\n {df_4.head(1).T}\n ============================= \n")
# print(f" Amostra {ARQ_MUNICIPIO_SUBSTANCIA.name}:\n {df_5.head(1).T}\n ============================= \n")
# print(f" Amostra {ARQ_SUBSTANCIA.name}:\n {df_6.head(1).T}\n ============================= \n")



import pandas as pd

# Carregar os dois arquivos
ARQ_FEATURES = CAMINHO_GOLD / "features_final.parquet"
ARQ_CFEM = CAMINHO_SILVER / "cfem_raw.parquet"

df_features = pd.read_parquet(ARQ_FEATURES)

# Filtrar apenas os processos com sucesso
df_features = df_features[df_features["teve_sucesso_evento"] == 1]

# Contar quantidade de dsprocesso únicos por id_top1_sub_grupo
processos_por_grupo = (
    df_features.groupby("id_top1_sub_grupo")["DSProcesso"]
    .nunique()
    .reset_index()
    .rename(columns={"DSProcesso": "qtd_processos"})
)

# Carregar CFEM e preparar
df_cfem = pd.read_parquet(ARQ_CFEM)
df_cfem = df_cfem[df_cfem["ano"] >= 2006]
df_cfem["cfem (M R$)"] = df_cfem["cfem"] / 1000

# Agregar CFEM por id_sub_grupo
cfem_por_grupo = (
    df_cfem.groupby("id_sub_grupo")["cfem (M R$)"]
    .sum()
    .reset_index()
)

processos_por_grupo["id_top1_sub_grupo"] = processos_por_grupo["id_top1_sub_grupo"].astype(int)
cfem_por_grupo["id_sub_grupo"] = cfem_por_grupo["id_sub_grupo"].astype(int)

# Juntar tabelas (id_top1_sub_grupo ↔ id_sub_grupo)
df_final = processos_por_grupo.merge(
    cfem_por_grupo,
    left_on="id_top1_sub_grupo",
    right_on="id_sub_grupo",
    how="inner"
)

# Estimar CFEM médio por processo
df_final["cfem_por_processo (M R$)"] = (
    df_final["cfem (M R$)"] / df_final["qtd_processos"]
)

# Ordenar por maior CFEM e adicionar ranking
df_final = df_final.sort_values(by="cfem_por_processo (M R$)", ascending=False).reset_index(drop=True)
df_final["ordem_importancia"] = df_final.index + 1

df_final = df_final[[
    "ordem_importancia",
    "id_sub_grupo",
    "qtd_processos",
    "cfem (M R$)",
    "cfem_por_processo (M R$)"
]]

print(df_final.head(1).T)

# Exportar resultado
ARQ_SAIDA = CAMINHO_SILVER / "cfem_por_processo.parquet"
df_final.to_parquet(ARQ_SAIDA, index=False)
print(f"\nArquivo salvo em: {ARQ_SAIDA}")



