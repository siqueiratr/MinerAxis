import pandas as pd
import geopandas as gpd
from config_paths import CAMINHO_OUTPUT, CAMINHO_RAW, CAMINHO_BRONZE, CAMINHO_GOLD, CAMINHO_SILVER, CAMINHO_MODEL, CAMINHO_TABELAS

# #

# ARQ_ENTRADA = CAMINHO_GOLD / "features_final.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")
# print(len(df))


# ARQ_ENTRADA = CAMINHO_MODEL / "features_predicao.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")
# # print(df["target"].value_counts())
# # print(len(df))


# ARQ_ENTRADA = CAMINHO_TABELAS / "comparacao_modelos_importancia_features.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # quantidade de valores únicos na coluna DSProcesso
# print(df["modelo"].nunique())
# # print(f"\n{ARQ_ENTRADA.name} : {df.columns}")
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(50)}")


# ARQ_ENTRADA = CAMINHO_BRONZE / "processo.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(df["IDFaseProcesso"].value_counts())
# print(len(df))

# ARQ_ENTRADA = CAMINHO_SILVER / "historicoeventos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(df["IDFaseProcesso"].value_counts())
# print(len(df))

# ARQ_ENTRADA = CAMINHO_SILVER / "target_sucesso.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(len(df))

# ARQ_ENTRADA = CAMINHO_GOLD / "pre_features_processos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(len(df))

# ARQ_ENTRADA = CAMINHO_GOLD / "pre_features_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(len(df))


# ARQ_ENTRADA = CAMINHO_GOLD / "features_final.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(len(df))

# ARQ_ENTRADA = CAMINHO_TABELAS / "comparacao_modelos_metricas.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_TABELAS / "comparacao_modelos_ranking_auc.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_TABELAS / "comparacao_modelos_matriz_confusao.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_TABELAS / "comparacao_modelos_predicoes.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")       

# ARQ_ENTRADA = CAMINHO_TABELAS / "comparacao_modelos_importancia_features.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_TABELAS / "comparacao_modelos_curva_calibracao.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")


# PREDICT
# ARQ_ENTRADA = CAMINHO_OUTPUT / "predicoes_base_completa.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_TABELAS / "predicoes_top_processos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_TABELAS / "predicoes_top_processos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")


# # ARQ_ENTRADA = CAMINHO_TABELAS / "predicoes_top_processos.parquet"
# # df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# # ARQ_ENTRADA = CAMINHO_TABELAS / "predicoes_resumo_classes.parquet"
# # df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.columns}")
# print(f"\n{ARQ_ENTRADA.name} : {df.head(2).T}")


####################


# ARQ_ENTRADA = CAMINHO_BRONZE / "processosubstancia.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "substancia.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")


# ARQ_ENTRADA = CAMINHO_SILVER / "base_processo_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_mun_sub.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# qtd_id_mun = df['id_mun'].nunique()
# qtd_id_sub = df['id_sub'].nunique()
# print(f"\nQuantidade de id_mun únicos: {qtd_id_mun}")
# print(f"Quantidade de id_sub únicos: {qtd_id_sub}")
# print(f"id_mun x id_sub: {qtd_id_mun * qtd_id_sub} ")
# print(f"Validação: {len(df)}")

# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_mun.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_geo_sub.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

##################

# ARQ_ENTRADA = CAMINHO_GOLD / "pre_features_processos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# ARQ_ENTRADA = CAMINHO_GOLD / "features_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# ARQ_ENTRADA = CAMINHO_GOLD / "features_final.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")


# ARQ_ENTRADA = CAMINHO_BRONZE / "processoevento.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(2).T}")

# ARQ_ENTRADA = CAMINHO_SILVER / "processo_municipio_intersecao.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))


# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_mun_sub.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))

# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_mun.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))

# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_geo_sub.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))

############## 
# ARQ_ENTRADA = CAMINHO_SILVER / "BACKUP_historicoeventos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))


# ARQ_ENTRADA = CAMINHO_SILVER / "base_processo_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))


# ARQ_ENTRADA = CAMINHO_SILVER / "historicoeventos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))

# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_raw.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))


#############



ARQ_ENTRADA = CAMINHO_SILVER / "cfem_por_processo.parquet"
df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
print(f"\n{ARQ_ENTRADA.name} : {df.columns}")
print(df[["id_sub_grupo", "ordem_importancia", "cfem_por_processo (M R$)" ]].head(10))

# # Filtrar a partir dos anso 2000
# df = df[df["ano"] >= 2006]
# df["cfem (M R$)"] = df["cfem"] / 1000 # converter para milhões de reais
# df = df[['cfem (M R$)', 'id_sub_grupo']]
# print(f"\nNova tabela : {df.head(1).T}")

# cfem_total = df["cfem (M R$)"].sum()
# cfem_total_sub = df.groupby("id_sub_grupo")["cfem (M R$)"].sum().reset_index()

# print(f"\nTotal de CFEM dos ultimos 20 anos (Milhões de R$): {cfem_total:.2f}")
# print(f"\nTotal de CFEM por grupo dos ultimos 20 anos (Milhões de R$): \n{cfem_total_sub.head(10)}")


# ARQ_ENTRADA = CAMINHO_BRONZE / "municipios.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "substancia.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_RAW / "brasil_geo.geojson"
# df = gpd.read_file(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_RAW / "municipios_geo.geojson"
# df = gpd.read_file(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")


# #################
# ARQ_ENTRADA = CAMINHO_BRONZE / "municipios.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "processosubstancia.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "substancia.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")


# ARQ_ENTRADA = CAMINHO_RAW / "municipios_geo.geojson"
# df = gpd.read_file(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "municipios_geo.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "processo.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_SILVER / "historicoeventos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_SILVER / "base_processo_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_raw.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "processoevento.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "faseprocesso.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_SILVER / "base_processo_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "processopropriedadesolo.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_BRONZE / "condicaopropriedadesolo.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

#################


# ARQ_ENTRADA = CAMINHO_MODEL / "predicoes_processos_20260622_223909.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")

# ARQ_ENTRADA = CAMINHO_TABELAS / "modelo_predicoes_teste.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# # print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(f"\n{ARQ_ENTRADA.name} : {df.columns}")



######################

# ARQ_ENTRADA = CAMINHO_GOLD / "pre_features_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))

# ARQ_ENTRADA = CAMINHO_GOLD / "pre_features_processos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))

################


# ARQ_ENTRADA = CAMINHO_GOLD / "features_final.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(len(df))
# print(df.columns)

# ARQ_ENTRADA = CAMINHO_MODEL / "features_final_model.parquet"
# df = pd.read_pickle(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df}")
# print(len(df))

# ARQ_ENTRADA = CAMINHO_MODEL / "melhores_features.pkl"
# df = pd.read_pickle(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df}")
# print(len(df))



# ARQ_ENTRADA = CAMINHO_SILVER / "base_processo_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_mun_sub.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_mun.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# ARQ_ENTRADA = CAMINHO_SILVER / "cfem_feat_geo_sub.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# ARQ_ENTRADA = CAMINHO_GOLD / "features_cfem.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")
# print(df.columns)


# ---------------------------------------

# ARQ_ENTRADA = CAMINHO_SILVER / "historicoeventos.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# ARQ_SAIDA_EXCEL = CAMINHO_SILVER / "TEMP_amostra_historicoevento.xlsx"
# QTD_AMOSTRA = 1000
# AMOSTRA_ALEATORIA = True
# RANDOM_STATE = 42

# qtd = min(QTD_AMOSTRA, len(df))

# if AMOSTRA_ALEATORIA:
#     print(f"[TEMP] Gerando amostra aleatória com {qtd} linhas...")
#     df_amostra = df.sample(
#         n=qtd,
#         random_state=RANDOM_STATE
#     ).copy()
# else:
#     print(f"[TEMP] Gerando amostra com as primeiras {qtd} linhas...")
#     df_amostra = df.head(qtd).copy()

# print("[TEMP] Exportando Excel...")
# print("[TEMP] Saída:", ARQ_SAIDA_EXCEL)

# df_amostra.to_excel(
#     ARQ_SAIDA_EXCEL,
#     index=False,
#     engine="openpyxl"
# )


# ---------------------------------------

# ARQ_ENTRADA = CAMINHO_GOLD / "cfem_features_temporal.parquet"
# df = pd.read_parquet(ARQ_ENTRADA)
# print(f"\n{ARQ_ENTRADA.name} : {df.head(1).T}")

# ARQ_SAIDA_EXCEL = CAMINHO_SILVER / "TEMP_FEAT_CFEM.xlsx"
# QTD_AMOSTRA = 20
# AMOSTRA_ALEATORIA = True
# RANDOM_STATE = 42

# qtd = min(QTD_AMOSTRA, len(df))

# if AMOSTRA_ALEATORIA:
#     print(f"[TEMP] Gerando amostra aleatória com {qtd} linhas...")
#     df_amostra = df.sample(
#         n=qtd,
#         random_state=RANDOM_STATE
#     ).copy()
# else:
#     print(f"[TEMP] Gerando amostra com as primeiras {qtd} linhas...")
#     df_amostra = df.head(qtd).copy()

# print("[TEMP] Exportando Excel...")
# print("[TEMP] Saída:", ARQ_SAIDA_EXCEL)

# df_amostra.to_excel(
#     ARQ_SAIDA_EXCEL,
#     index=False,
#     engine="openpyxl"
# )