# ANALISE 1 - PANORAMA GERAL ANALISANDO AS DISTRIBUIÇÕES GERAIS DOS PROCESSOS MINERÁRIOS

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Caminho de entrada do arquivo GPKG
CAMINHO_GPKG = r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Arquivos.Py\Dataset\processos_consolidados.gpkg"
# Caminho de saída para os gráficos
CAMINHO_SAIDA = r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Output _ MAPAS"

print("Carregando base integrada...")
gdf_ativos = gpd.read_file(CAMINHO_GPKG, layer="processos_ativos")
gdf_inativos = gpd.read_file(CAMINHO_GPKG, layer="processos_inativos")
gdf = pd.concat([gdf_ativos, gdf_inativos], ignore_index=True)
print(f"Total de processos carregados: {len(gdf)}")


# 1. Distribuição por fase
print("Gerando gráfico: Distribuição por Fase...")
fase_counts = gdf["SCM_Fase"].value_counts().sort_values(ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x=fase_counts.values, y=fase_counts.index, palette="viridis")
plt.title("Distribuição dos Processos por Fase")
plt.xlabel("Quantidade de Processos")
plt.ylabel("Fase")
plt.tight_layout()
plt.savefig(os.path.join(CAMINHO_SAIDA, "01_Distribuicao_Fase.png"), dpi=300)
plt.close()


# 2. Distribuição por substância
print("Gerando gráfico: Distribuição por Substância...")
substancias = (
    gdf["SCM_Substancias"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

subst_counts = substancias.value_counts().head(20)

plt.figure(figsize=(12, 6))
sns.barplot(x=subst_counts.values, y=subst_counts.index, palette="magma")
plt.title("Top 20 Substâncias Minerais por Número de Processos")
plt.xlabel("Quantidade de Processos")
plt.ylabel("Substância")
plt.tight_layout()
plt.savefig(os.path.join(CAMINHO_SAIDA, "01_Top_Substancias.png"), dpi=300)
plt.close()


# 3. Distribuição por município
print("Gerando gráfico: Distribuição por Município...")
municipios = (
    gdf["SCM_Municipios"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

mun_counts = municipios.value_counts().head(20)

plt.figure(figsize=(12, 6))
sns.barplot(x=mun_counts.values, y=mun_counts.index, palette="cubehelix")
plt.title("Top 20 Municípios com Maior Número de Processos Minerários")
plt.xlabel("Quantidade de Processos")
plt.ylabel("Município")
plt.tight_layout()
plt.savefig(os.path.join(CAMINHO_SAIDA, "01_Top_Municipios.png"), dpi=300)
plt.close()

print("PANORAMA GERAL concluído com sucesso!")