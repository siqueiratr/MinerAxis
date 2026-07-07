# loader_geojson.py

import requests
from config_paths import CAMINHO_RAW, URL_BRASIL, URL_MUN

ARQ_BRASIL = CAMINHO_RAW / "brasil_geo.geojson"
ARQ_MUN = CAMINHO_RAW / "municipios_geo.geojson"


def baixar_geojson(url: str, caminho_saida):
    print(f"[API] Baixando dados geográficos de: {url}")
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()

    with open(caminho_saida, "w", encoding="utf-8") as f:
        f.write(resp.text)

    print(f"[OK] GeoJSON salvo em: {caminho_saida}")


if __name__ == "__main__":
    baixar_geojson(URL_BRASIL, ARQ_BRASIL)
    baixar_geojson(URL_MUN, ARQ_MUN)
