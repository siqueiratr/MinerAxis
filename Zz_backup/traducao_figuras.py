import pandas as pd
from config_paths import CAMINHO_TRAD_DADOS, CAMINHO_IMAGENS

MAX_LINHAS = 200


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def carregar_df(nome_arquivo):
    caminho = CAMINHO_TRAD_DADOS / nome_arquivo

    if caminho.exists():
        return pd.read_parquet(caminho)

    print(f"⚠️ Arquivo não encontrado: {nome_arquivo}")
    return None


def df_para_texto(df):
    if df is None:
        return "ARQUIVO NÃO ENCONTRADO\n"

    texto = []
    texto.append(f"LINHAS: {df.shape[0]}")
    texto.append(f"COLUNAS: {df.shape[1]}\n")

    texto.append("COLUNAS:")
    for col in df.columns:
        texto.append(f"- {col}")

    texto.append("\nDADOS:")

    if len(df) <= MAX_LINHAS:
        texto.append(df.to_string(index=False))
    else:
        texto.append(df.head(MAX_LINHAS).to_string(index=False))
        texto.append(f"\n... (mostrando apenas {MAX_LINHAS} de {len(df)} linhas)")

    num_cols = df.select_dtypes(include="number").columns

    if len(num_cols) > 0:
        resumo = df[num_cols].describe().T
        texto.append("\nRESUMO NUMÉRICO:")
        texto.append(resumo.to_string())

    return "\n".join(texto)


def escrever_arquivo(nome_saida, lista_tabelas):
    caminho_saida = CAMINHO_IMAGENS / nome_saida

    with open(caminho_saida, "w", encoding="utf-8") as f:

        for nome_arquivo in lista_tabelas:
            f.write("=" * 100 + "\n")
            f.write(f"{nome_arquivo}\n")
            f.write("=" * 100 + "\n\n")

            df = carregar_df(nome_arquivo)
            conteudo = df_para_texto(df)

            f.write(conteudo)
            f.write("\n\n\n")

    print(f"✅ Gerado: {caminho_saida}")


# ============================================================
# LISTAS DE TABELAS
# ============================================================

# (mantidos intactos)
bloco1 = [
    "bloco1_fig1_status_processos.parquet",
    "bloco1_fig1_processos_ativos_regime.parquet",
    "bloco1_fig2_fases_por_regime.parquet",
    "bloco1_fig3_dinamica_autcon.parquet",
]

bloco2 = [
    "bloco2_top10_regime.parquet",
    "bloco2_abc_fases_autcon.parquet",
    "bloco2_itens_A_abc_autcon.parquet",
    "bloco2_top_req_5anos.parquet",
    "bloco2_top_concessao_5anos.parquet",
    "bloco2_top_renuncia_5anos.parquet",
    "bloco2_eventos_pesquisa_renovacao_alvara.parquet",
    "bloco2_eventos_pesquisa_prorrogacao_prazo_alvara.parquet",
    "bloco2_eventos_pesquisa_suspensao_trabalhos_pesquisa.parquet",
    "bloco2_cfem_substancias.parquet",
    "bloco2_freq_vs_cfem.parquet",
]

bloco3 = [
    "bloco3_figura_0_estatisticas_gerais.parquet",

    "bloco3_figura_1_tempos_anm_boxplot.parquet",
    "bloco3_figura_1_tempos_anm_linha.parquet",

    "bloco3_figura_2_tempos_empresa_boxplot.parquet",
    "bloco3_figura_2_tempos_empresa_linha.parquet",

    "bloco3_figura_3_permanencia_fases_boxplot.parquet",
    "bloco3_figura_3_permanencia_fases_linha.parquet",

    "bloco3_figura_4_substancias_anm_top_cfem.parquet",
    "bloco3_figura_5_substancias_empresa_top_cfem.parquet",
    "bloco3_figura_6_substancias_permanencia_top_cfem.parquet",
]


# ✅ FEATURES (ordenado)
features = [
    "ml_figura_2_painel_metricas.parquet",
    "ml_figura_2_painel_threshold.parquet",
    "ml_figura_3_matrizes_confusao_modelos.parquet",
    "ml_figura_4_painel_ks.parquet",
    "ml_figura_4_painel_precision_recall.parquet",
    "ml_figura_5_painel_faixas_prob.parquet",
    "ml_figura_6_pareto_importancia_features.parquet",
    "ml_figura_7_painel_percentual_classe_1.parquet",
    "ml_figura_7_painel_probabilidade_media.parquet",
    "ml_figura_8_curva_calibracao_pontos.parquet",
    "comparacao_modelos_importancia_features.parquet"
]

# ============================================================
# EXECUÇÃO
# ============================================================

def main():
    CAMINHO_IMAGENS.mkdir(parents=True, exist_ok=True)

    escrever_arquivo("resumo_bloco1_caracterizacao.txt", bloco1)
    escrever_arquivo("resumo_bloco2_substancias.txt", bloco2)
    escrever_arquivo("resumo_bloco3_tempos.txt", bloco3)

    escrever_arquivo("resumo_features.txt", features)

    print("\n✅ TODOS OS ARQUIVOS GERADOS COM SUCESSO!")


if __name__ == "__main__":
    main()