import pandas as pd
from config_paths import CAMINHO_SILVER, CAMINHO_BRONZE

ARQ_CFEM = CAMINHO_SILVER / "cfem_distribuicao_municipios.parquet"
ARQ_MUNICIPIOS = CAMINHO_BRONZE / "municipios.parquet"
ARQ_SUBSTANCIAS = CAMINHO_BRONZE / "substancia.parquet"

ARQ_SAIDA = CAMINHO_SILVER / "cfem_raw.parquet"


def main():

    print("1) Carregando dados...")

    df_cfem = pd.read_parquet(ARQ_CFEM)
    df_mun = pd.read_parquet(ARQ_MUNICIPIOS)
    df_sub = pd.read_parquet(ARQ_SUBSTANCIAS)

    print("2) Padronizando...")

    # ajustes mínimos
    df_cfem = df_cfem.rename(columns={
        "Município_Código": "id_mun",
        "Ano": "ano",
        "IDSubstancia": "id_sub",
        "CFEM_Distribuido": "cfem"
    })

    df_cfem["cfem"] = pd.to_numeric(df_cfem["cfem"], errors="coerce")

    print("3) Criando id_sub_grupo...")

    df_cfem["id_sub_grupo"] = ((df_cfem["id_sub"] // 100) * 100)

    print("4) Agregando estrutura base...")

    df_cfem = df_cfem.groupby(
        ["id_mun", "id_sub_grupo", "ano"],
        as_index=False
    )["cfem"].sum()

    print("5) Adicionando geografia...")

    df_mun = df_mun.rename(columns={
        "Município_Código": "id_mun",
        "Regiao_Imediata_Código": "id_regiao_imediata",
        "Regiao_Intermediaria_Código": "id_regiao_intermediaria",
        "UF": "uf"
    })

    geo = df_mun[
        ["id_mun", "id_regiao_imediata", "id_regiao_intermediaria", "uf"]
    ].drop_duplicates()

    df_cfem = df_cfem.merge(geo, on="id_mun", how="left")

    print("6) Salvando cfem_raw...")

    df_cfem.to_parquet(ARQ_SAIDA, index=False)

    print("OK - cfem_raw criado")


if __name__ == "__main__":
    main()