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
CAMINHO_TABELAS = CAMINHO_DADOS / "6_tabelas"
CAMINHO_OUTPUT = CAMINHO_DADOS / "7_output"


CAMINHO_TRAD_DADOS = CAMINHO_TABELAS / "traducao_graficos"