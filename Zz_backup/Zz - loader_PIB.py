# loader_PIB.py | Este codigo tem a função de carregar os dados do PIB municipal do IBGE, organizando-os em um DataFrame pronto para análise e modelagem. Ele utiliza a API do IBGE para obter as informações atualizadas do PIB por município e ano, realizando a limpeza e transformação dos dados para criar uma tabela de fatos de PIB municipal que pode ser integrada ao banco relacional de mineração.

import requests
import pandas as pd

def baixar_sidra(ano: int) -> pd.DataFrame | None:
    url = f"https://apisidra.ibge.gov.br/values/t/5938/n6/all/v/37/p/{ano}"
    resp = requests.get(url, timeout=30)
    if resp.status_code != 200:
        return None

    try:
        js = resp.json()
    except:
        return None

    if len(js) <= 1:
        return None

    _, *rows = js
    df_raw = pd.DataFrame(rows)

    df = df_raw[["D1C", "D1N", "D3N", "V"]].rename(columns={
        "D1C": "Município_Código",
        "D1N": "Município_Nome",
        "D3N": "Ano",
        "V": "Valor (R$ Mil)"
    })

    df["Município_Código"] = pd.to_numeric(df["Município_Código"], errors="coerce").astype("Int64")
    df["Ano"] = pd.to_numeric(df["Ano"], errors="coerce").astype("Int64")
    df["Valor (R$ Mil)"] = pd.to_numeric(df["Valor (R$ Mil)"], errors="coerce")

    df["PIB_Milhoes"] = df["Valor (R$ Mil)"] / 1000
    return df.drop(columns=["Valor (R$ Mil)"])

dfs = []
for ano in range(2002, 2050):
    df = baixar_sidra(ano)
    if df is None:
        break
    dfs.append(df)

df_final = pd.concat(dfs, ignore_index=True)
