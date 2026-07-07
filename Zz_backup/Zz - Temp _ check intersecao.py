import pandas as pd
from config_paths import CAMINHO_BRONZE, CAMINHO_SILVER

import pandas as pd


# Caminhos dos arquivos
arquivo1 = CAMINHO_BRONZE / "processo.parquet"
arquivo2 = CAMINHO_SILVER / "processo_municipio_intersecao.parquet"
# arquivo2 = CAMINHO_SILVER / "processo_substancia.parquet"

# arquivo1 = CAMINHO_BRONZE / "processos_poligonais.parquet"
# arquivo2 = CAMINHO_BRONZE / "municipios_geo.parquet"

# Ler os arquivos
df1 = pd.read_parquet(arquivo1)
df2 = pd.read_parquet(arquivo2)

# # Pegar colunas
# print(f"Colunas {arquivo1.name}: \n{df1.head(1).T}")
# print(f"\nColunas {arquivo2.name}: \n{df2.head(1).T}")

# Pegar valores únicos de DSProcesso
set1 = set(df1["DSProcesso"].dropna())
set2 = set(df2["DSProcesso"].dropna())

# Interseção (presentes nos dois)
em_ambos = set1.intersection(set2)

# Apenas no arquivo 1
so_no_arquivo1 = set1.difference(set2)

# Apenas no arquivo 2
so_no_arquivo2 = set2.difference(set1)

# Resultados
print(f"\nTotal únicos {arquivo1.name}: {len(set1)}")
print(f"Total únicos {arquivo2.name}: {len(set2)}")
print(f"Presentes nos dois: {len(em_ambos)}")
print(f"Só no {arquivo1.name}: {len(so_no_arquivo1)}")
print(f"Só no {arquivo2.name}: {len(so_no_arquivo2)}")