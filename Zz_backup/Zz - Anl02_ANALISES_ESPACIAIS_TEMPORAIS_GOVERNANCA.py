# ANALISE 2 - ANÁLISES ESPACIAIS, TEMPORAIS E DE GOVERNANÇA DOS PROCESSOS MINERÁRIOS

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.stats import gaussian_kde
import libpysal
from esda import Moran

# Caminho do arquivo GPKG
CAMINHO_GPKG = r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Arquivos.Py\Dataset\processos_consolidados.gpkg"

print("Carregando base integrada...")
gdf_ativos = gpd.read_file(CAMINHO_GPKG, layer="processos_ativos")
gdf_inativos = gpd.read_file(CAMINHO_GPKG, layer="processos_inativos")
gdf = pd.concat([gdf_ativos, gdf_inativos], ignore_index=True)
print(f"Total de processos carregados: {len(gdf)}")


# ETAPA 2 — ANÁLISES ESPACIAIS
# 2.1 — Kernel Density (Mapa de Calor)
print("Gerando mapa de calor (Kernel Density)...")

gdf_points = gdf.copy()
gdf_points["centroid"] = gdf_points.geometry.centroid

coords = np.vstack([gdf_points.centroid.x, gdf_points.centroid.y])
kde = gaussian_kde(coords)

xmin, ymin, xmax, ymax = gdf.total_bounds
xx, yy = np.mgrid[xmin:xmax:500j, ymin:ymax:500j]
positions = np.vstack([xx.ravel(), yy.ravel()])
density = np.reshape(kde(positions).T, xx.shape)

plt.figure(figsize=(10, 8))
plt.imshow(np.rot90(density), cmap="hot", extent=[xmin, xmax, ymin, ymax])
plt.title("Mapa de Calor (Kernel Density) dos Processos Minerários")
plt.colorbar(label="Densidade")
plt.tight_layout()
plt.savefig("02_Mapa_Calor_KDE.png", dpi=300)
plt.close()


# 2.2 — Clusterização Espacial (Moran’s I)
print("Calculando Moran's I...")

coords = np.column_stack([gdf.geometry.centroid.x, gdf.geometry.centroid.y])
w = libpysal.weights.KNN.from_array(coords, k=8)
w.transform = "r"

gdf["Ano"] = gdf["DSProcesso"].str[-4:].astype(int)
y = gdf["Ano"].fillna(gdf["Ano"].median())

moran = Moran(y, w)

with open("02_Moran_I.txt", "w") as f:
    f.write(f"Moran's I: {moran.I}\n")
    f.write(f"p-value: {moran.p_sim}\n")

print("Moran's I salvo em 02_Moran_I.txt")


# ETAPA 3 — ANÁLISES TEMPORAIS
# 3.1 — Evolução anual dos processos
print("Gerando gráfico temporal...")

ano_counts = gdf["Ano"].value_counts().sort_index()

plt.figure(figsize=(12, 6))
sns.lineplot(x=ano_counts.index, y=ano_counts.values)
plt.title("Evolução Anual dos Processos Minerários")
plt.xlabel("Ano")
plt.ylabel("Quantidade de Processos")
plt.tight_layout()
plt.savefig("03_Evolucao_Anual_Processos.png", dpi=300)
plt.close()


# ETAPA 4 — ANÁLISES DE GOVERNANÇA
# 4.1 — Concentração por titularidade
print("Gerando análise de titulares...")

titulares = (
    gdf["SCM_Pessoas"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

top_titulares = titulares.value_counts().head(20)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_titulares.values, y=top_titulares.index, palette="coolwarm")
plt.title("Top 20 Titulares com Maior Número de Processos")
plt.xlabel("Quantidade de Processos")
plt.ylabel("Titular")
plt.tight_layout()
plt.savefig("04_Top_Titulares.png", dpi=300)
plt.close()

print("Análises concluídas com sucesso!")
