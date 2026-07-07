from pathlib import Path

# Caminho base único do projeto
CAMINHO_DADOS = Path(
    r"C:\Users\sique\OneDrive\Documentos\06 - PPGMCS - UNIMONTES\06 - Dissertação\Base de Dados - Mineracao"
)

CAMINHO_RAW = CAMINHO_DADOS / "0_raw"
CAMINHO_BRONZE = CAMINHO_DADOS / "1_bronze"
CAMINHO_SILVER = CAMINHO_DADOS / "2_silver"
CAMINHO_GOLD = CAMINHO_DADOS / "3_gold"
CAMINHO_MODEL = CAMINHO_DADOS / "4_model"
CAMINHO_IMAGENS = CAMINHO_DADOS / "5_imagens"

# garante criação das pastas
CAMINHO_RAW.mkdir(parents=True, exist_ok=True)
CAMINHO_BRONZE.mkdir(parents=True, exist_ok=True)
CAMINHO_SILVER.mkdir(parents=True, exist_ok=True)
CAMINHO_GOLD.mkdir(parents=True, exist_ok=True)

# URL para obter a lista de municípios do IBGE em formato JSON
URL_MUNICIPIOS_IBGE = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios?orderBy=id"

# URL para obter as malhas geográficas dos municípios em formato GeoJSON
URL_MALHAS = (
    "https://servicodados.ibge.gov.br/api/v4/malhas/paises/BR"
    "?formato=application/vnd.geo+json"
    "&qualidade=maxima"
    "&intrarregiao=municipio"
)


# URL para obter as malhas geográficas dos municípios em formato GeoJSON
URL_MALHAS = (
    "https://servicodados.ibge.gov.br/api/v4/malhas/paises/BR"
    "?formato=application/vnd.geo+json"
    "&qualidade=maxima"
    "&intrarregiao=municipio"
)


URL_BRASIL = ("https://servicodados.ibge.gov.br/api/v4/malhas/paises/BR?formato=application/vnd.geo+json&qualidade=minima&intrarregiao=UF")
URL_MUN = ("https://servicodados.ibge.gov.br/api/v4/malhas/paises/BR?formato=application/vnd.geo+json&qualidade=minima&intrarregiao=municipio")