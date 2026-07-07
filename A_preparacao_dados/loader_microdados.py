# loader_microdados.py 

import os
from pathlib import Path
from collections import OrderedDict
from typing import Iterable, Optional

import pandas as pd

from config_paths import CAMINHO_RAW, CAMINHO_BRONZE

class MicrodadosSCM:
    """
    Classe responsável por:
    - localizar arquivos TXT
    - converter para parquet (uma vez só)
    - reutilizar parquet para leitura rápida
    - permitir leitura opcional por colunas
    - manter pequeno cache em memória (controlado)
    """

    def __init__(self, path=CAMINHO_RAW, max_cache_memoria=2):
        self.path = Path(path)
        self.max_cache_memoria = max_cache_memoria

        # Mapeia nome lógico -> caminho do arquivo
        arquivos = list(self.path.glob("*.txt"))
        self.mapa_arquivos = {
            arq.stem.strip().lower(): arq
            for arq in arquivos
        }

        # cache em memória limitado (para evitar estourar RAM)
        self.cache_memoria = OrderedDict()

        print(f"{len(self.mapa_arquivos)} arquivos encontrados.")

    def _caminho_cache(self, nome):
        return CAMINHO_BRONZE / f"{nome}.parquet"

    def _cache_valido(self, arq_txt, arq_parquet):
        """
        Evita reprocessamento:
        só usa parquet se ele for mais recente que o TXT
        """
        if not arq_parquet.exists():
            return False
        return arq_parquet.stat().st_mtime >= arq_txt.stat().st_mtime

    def _ler_txt(self, caminho):
        """
        Leitura do TXT.
        Usa chunks somente para arquivos muito grandes.
        """
        tamanho_mb = caminho.stat().st_size / (1024 * 1024)

        print(f"[LOAD] {caminho.name} ({tamanho_mb:.1f} MB)")

        if tamanho_mb > 200:
            chunks = []
            for chunk in pd.read_csv(
                caminho,
                sep=";",
                encoding="latin1",
                dtype=str,
                on_bad_lines="skip",
                chunksize=200_000,
                low_memory=False,
            ):
                # limpeza leve: remove espaços no começo/fim das colunas
                chunk.columns = [c.strip() for c in chunk.columns]
                chunks.append(chunk)

            df = pd.concat(chunks, ignore_index=True)
        else:
            df = pd.read_csv(
                caminho,
                sep=";",
                encoding="latin1",
                dtype=str,
                on_bad_lines="skip",
                low_memory=False,
            )
            df.columns = [c.strip() for c in df.columns]

        return df

    def _atualizar_cache_memoria(self, chave, df):
        """
        Mantém poucos dataframes em memória
        (os últimos usados).
        """
        if chave in self.cache_memoria:
            self.cache_memoria.move_to_end(chave)

        self.cache_memoria[chave] = df

        while len(self.cache_memoria) > self.max_cache_memoria:
            self.cache_memoria.popitem(last=False)

    def get(self, nome, columns: Optional[Iterable[str]] = None, force_rebuild=False):
        """
        Retorna a tabela solicitada.

        Fluxo:
        1. tenta pegar do cache em memória
        2. tenta ler parquet (se estiver atualizado)
        3. caso contrário, lê TXT e cria parquet
        """

        nome = nome.strip().lower()
        arq_txt = self.mapa_arquivos.get(nome)

        if arq_txt is None:
            print(f"[AVISO] '{nome}' não encontrado.")
            return None

        chave_cache = (nome, tuple(columns) if columns else None)

        # cache em memória
        if chave_cache in self.cache_memoria:
            print(f"[CACHE MEM] {nome}")
            return self.cache_memoria[chave_cache]

        arq_parquet = self._caminho_cache(nome)

        # leitura rápida via parquet
        if not force_rebuild and self._cache_valido(arq_txt, arq_parquet):
            print(f"[CACHE] {nome}")
            df = pd.read_parquet(arq_parquet, columns=columns)

        else:
            # leitura do TXT e criação do parquet
            df_full = self._ler_txt(arq_txt)

            df_full.to_parquet(
                arq_parquet,
                index=False,
                compression="snappy",
            )

            print(f"[OK] cache criado: {arq_parquet.name}")

            df = df_full if columns is None else df_full[list(columns)]

        self._atualizar_cache_memoria(chave_cache, df)

        return df


def encontrar_tabela(micro: MicrodadosSCM, nomes_possiveis, columns=None):
    """
    Tenta diferentes nomes de tabela até encontrar uma válida.
    Útil porque os arquivos nem sempre têm nome padronizado.
    """
    for nome in nomes_possiveis:
        df = micro.get(nome, columns=columns)
        if df is not None:
            return df
    return None

if __name__ == "__main__":
    micro = MicrodadosSCM()

    # Liste aqui os nomes dos arquivos TXT que você quer converter
    tabelas = list(micro.mapa_arquivos.keys())

    print("\nIniciando conversão de TXT → Parquet...\n")

    for nome in tabelas:
        print(f"Processando: {nome}")
        micro.get(nome, force_rebuild=False)

    print("\n[OK] Conversão concluída. Arquivos salvos em:", CAMINHO_BRONZE)
