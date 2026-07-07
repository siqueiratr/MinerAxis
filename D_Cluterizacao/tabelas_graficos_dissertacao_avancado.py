# tabelas_graficos_dissertacao_avancado.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from textwrap import shorten

from config_paths import CAMINHO_OUTPUT, CAMINHO_BRONZE, CAMINHO_SILVER

# ============================================================
# CONFIGURAÇÃO VISUAL
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "figure.dpi": 120,
})

CORES = {
    "vermelho": "#8C1D18",
    "azul": "#1F4E79",
    "verde": "#2E7D32",
    "laranja": "#C76E00",
    "roxo": "#5E3C99",
    "cinza": "#4D4D4D",
    "teal": "#00796B",
    "crimson": "#9E1B32",
}


# ============================================================
# CAMINHOS
# ============================================================

PASTA_CLUSTERS = CAMINHO_OUTPUT / "clusters_municipios_processos"
PASTA_TABELAS = PASTA_CLUSTERS / "tabelas_dissertacao_avancado"
PASTA_GRAFICOS = PASTA_CLUSTERS / "graficos_dissertacao_avancado"

PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

ARQ_PREDICOES = CAMINHO_OUTPUT / "predicoes_base_completa.parquet"
ARQ_MUNICIPIOS = CAMINHO_BRONZE / "municipios.parquet"
ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"
ARQ_CFEM = CAMINHO_SILVER / "cfem_por_processo.parquet"

ARQ_EXCEL = PASTA_TABELAS / "tabelas_dissertacao_avancadas.xlsx"
ARQ_TRANSCRICAO = PASTA_GRAFICOS / "transcricao_graficos_dissertacao.txt"

TOP_N_SUBSTANCIAS_IMPORTANTES = 10
TOP_N_ESTADOS = 4
TOP_N_SUBSTANCIAS_ESTADO = 10


# ============================================================
# FUNÇÕES
# ============================================================

def formatar_substancia(nome):
    if pd.isna(nome):
        return "Substância não informada"
    return str(nome).strip().lower().capitalize()


def limpar_label(txt, tamanho=28):
    return shorten(str(txt), width=tamanho, placeholder="...")


def limpar_eixo(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.grid(axis="y", visible=False)


def salvar_fig(fig, nome_arquivo):
    fig.text(
        0.01,
        0.01,
        "Fonte: elaboração própria a partir da base de processos minerários, CFEM e modelo preditivo.",
        ha="left",
        fontsize=5.2,
        color="#555555",
    )

    fig.tight_layout(rect=[0, 0.035, 1, 1])

    fig.savefig(
        PASTA_GRAFICOS / nome_arquivo,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def barh_ax(
    ax,
    df_plot,
    coluna_label,
    coluna_valor,
    titulo,
    cor,
    top=8,
    casas=2,
    label_size=5.5,
    ordenar_por_valor=True,
):
    dados = df_plot.head(top).copy()

    if ordenar_por_valor:
        dados = dados.sort_values(coluna_valor)
    else:
        dados = dados.iloc[::-1].copy()

    if dados.empty:
        ax.text(0.5, 0.5, "Sem dados", ha="center", va="center")
        ax.set_axis_off()
        return

    labels = dados[coluna_label].astype(str).apply(lambda x: limpar_label(x, 28))

    barras = ax.barh(
        labels,
        dados[coluna_valor],
        color=cor,
        alpha=0.90,
    )

    ax.set_title(titulo, fontweight="bold", pad=3)
    ax.tick_params(axis="y", labelsize=label_size)

    max_valor = dados[coluna_valor].max()

    for barra in barras:
        largura = barra.get_width()

        if pd.notna(largura):
            ax.text(
                largura + max_valor * 0.015 if max_valor > 0 else largura,
                barra.get_y() + barra.get_height() / 2,
                f"{largura:.{casas}f}",
                va="center",
                fontsize=5.1,
                color="#333333",
            )

    limpar_eixo(ax)


# ============================================================
# CARREGAR BASES
# ============================================================

df = pd.read_parquet(ARQ_PREDICOES)
municipios = pd.read_parquet(ARQ_MUNICIPIOS)
subst = pd.read_parquet(ARQ_SUBSTANCIA)
cfem = pd.read_parquet(ARQ_CFEM)


# ============================================================
# PADRONIZAR CHAVES
# ============================================================

municipios = municipios.rename(columns={"Município_Código": "id_top1_mun"})
municipios["id_top1_mun"] = municipios["id_top1_mun"].astype(str)

subst = subst.rename(columns={
    "IDSubstancia": "id_top1_sub_grupo",
    "NMSubstancia": "nome_substancia",
})
subst["id_top1_sub_grupo"] = subst["id_top1_sub_grupo"].astype(str)
subst["nome_substancia"] = subst["nome_substancia"].apply(formatar_substancia)

cfem = cfem.rename(columns={"id_sub_grupo": "id_top1_sub_grupo"})
cfem["id_top1_sub_grupo"] = cfem["id_top1_sub_grupo"].astype(str)

df["id_top1_mun"] = df["id_top1_mun"].astype(str)
df["id_top1_sub_grupo"] = df["id_top1_sub_grupo"].astype(str)

df = df.merge(municipios, on="id_top1_mun", how="left")
df = df.merge(subst, on="id_top1_sub_grupo", how="left")
df = df.merge(cfem, on="id_top1_sub_grupo", how="left")

df["nome_substancia"] = df["nome_substancia"].apply(formatar_substancia)
df["ordem_importancia"] = df["ordem_importancia"].fillna(9999)
df["cfem (M R$)"] = df["cfem (M R$)"].fillna(0)
df["cfem_por_processo (M R$)"] = df["cfem_por_processo (M R$)"].fillna(0)
df["qtd_processos"] = df["qtd_processos"].fillna(0)

df["peso_importancia"] = 1 / df["ordem_importancia"].clip(lower=1)


# ============================================================
# TOP 10 SUBSTÂNCIAS MAIS IMPORTANTES PELA CFEM
# ============================================================

top10_substancias_ids = (
    cfem
    .sort_values("ordem_importancia", ascending=True)
    .head(TOP_N_SUBSTANCIAS_IMPORTANTES)["id_top1_sub_grupo"]
    .astype(str)
    .tolist()
)


# ============================================================
# BASES ANALÍTICAS
# ============================================================

df_historico = df[df["teve_sucesso_evento"] == 1].copy()

df_futuro = df[
    (df["teve_sucesso_evento"] == 0)
    & (df["foi_previsto"] == 1)
].copy()

df_futuro["sucesso_previsto"] = (
    df_futuro["classe_ensemble"] == 1
).astype(int)

df_futuro["potencial_importancia"] = (
    df_futuro["prob_media"]
    * df_futuro["sucesso_previsto"]
    * df_futuro["peso_importancia"]
)

df_historico["sucesso_atual"] = 1
df_historico["potencial_atual_importancia"] = df_historico["peso_importancia"]

df_futuro_sucesso = df_futuro[
    df_futuro["classe_ensemble"] == 1
].copy()

df_top10_hist = df_historico[
    df_historico["id_top1_sub_grupo"].isin(top10_substancias_ids)
].copy()

df_top10_futuro = df_futuro[
    df_futuro["id_top1_sub_grupo"].isin(top10_substancias_ids)
].copy()


# ============================================================
# FUNÇÃO DE RESUMO
# ============================================================

def gerar_resumo(base, grupo):
    tab = (
        base
        .groupby(grupo)
        .agg(
            qtd_dms=("DSProcesso", "count"),
            qtd_previstos_sucesso=("classe_ensemble", "sum"),
            prob_media=("prob_media", "mean"),
            prob_mediana=("prob_media", "median"),
            prob_maxima=("prob_media", "max"),
            soma_probabilidade=("prob_media", "sum"),
        )
        .reset_index()
    )

    tab["perc_previsto_sucesso"] = (
        tab["qtd_previstos_sucesso"] / tab["qtd_dms"]
    )

    tab["score_prioridade"] = (
        tab["soma_probabilidade"]
        * np.log1p(tab["qtd_previstos_sucesso"])
        * tab["prob_media"]
    )

    tab = tab.replace([np.inf, -np.inf], np.nan)
    tab["score_prioridade"] = tab["score_prioridade"].fillna(0)

    return tab.sort_values("score_prioridade", ascending=False)


# ============================================================
# TABELAS PRINCIPAIS
# ============================================================

tabela_geral = pd.DataFrame({
    "indicador": [
        "Total de DMs",
        "DMs com sucesso observado",
        "DMs sem sucesso observado avaliados no futuro",
        "DMs futuros previstos como sucesso",
        "Percentual dos avaliados futuros previstos como sucesso",
        "Probabilidade média dos avaliados futuros",
        "Probabilidade média dos previstos como sucesso futuro",
        "Quantidade de substâncias/grupos com previsão futura",
        "Quantidade de substâncias importantes analisadas",
        "Quantidade de UFs com previsão futura",
    ],
    "valor": [
        len(df),
        len(df_historico),
        len(df_futuro),
        len(df_futuro_sucesso),
        len(df_futuro_sucesso) / len(df_futuro) if len(df_futuro) else np.nan,
        df_futuro["prob_media"].mean(),
        df_futuro_sucesso["prob_media"].mean(),
        df_futuro_sucesso["id_top1_sub_grupo"].nunique(),
        TOP_N_SUBSTANCIAS_IMPORTANTES,
        df_futuro_sucesso["UF"].nunique(),
    ],
})

tab_municipio = gerar_resumo(
    df_futuro,
    ["id_top1_mun", "Município_Nome", "UF", "UF_Nome"],
)

tab_regiao_imediata = gerar_resumo(
    df_futuro,
    ["Regiao_Imediata_Código", "Regiao_Imediata_Nome", "UF"],
)

tab_regiao_intermediaria = gerar_resumo(
    df_futuro,
    ["Regiao_Intermediaria_Código", "Regiao_Intermediaria_Nome", "UF"],
)

tab_uf = gerar_resumo(
    df_futuro,
    ["UF", "UF_Nome", "Regiao_Brasil"],
)

tab_regiao_brasil = gerar_resumo(
    df_futuro,
    ["Regiao_Brasil", "Regiao_Brasil_Sigla"],
)

tab_substancia = gerar_resumo(
    df_futuro,
    ["id_top1_sub_grupo", "nome_substancia"],
)

tab_uf_substancia = gerar_resumo(
    df_futuro,
    ["UF", "id_top1_sub_grupo", "nome_substancia"],
)

tab_regiao_imediata["label_regiao"] = (
    tab_regiao_imediata["Regiao_Imediata_Nome"].astype(str)
    + " - "
    + tab_regiao_imediata["UF"].astype(str)
)

tab_regiao_intermediaria["label_regiao"] = (
    tab_regiao_intermediaria["Regiao_Intermediaria_Nome"].astype(str)
    + " - "
    + tab_regiao_intermediaria["UF"].astype(str)
)


# ============================================================
# TABELA — TOP 10 SUBSTÂNCIAS IMPORTANTES: ATUAL X FUTURO
# ============================================================

tab_top10_atual = (
    df_top10_hist
    .groupby(["id_top1_sub_grupo", "nome_substancia", "ordem_importancia"])
    .agg(
        qtd_sucesso_atual=("DSProcesso", "count"),
        importancia_atual=("potencial_atual_importancia", "sum"),
        ufs_atual=("UF", "nunique"),
        municipios_atual=("id_top1_mun", "nunique"),
    )
    .reset_index()
)

tab_top10_futuro = (
    df_top10_futuro
    .groupby(["id_top1_sub_grupo", "nome_substancia", "ordem_importancia"])
    .agg(
        qtd_dms_futuros=("DSProcesso", "count"),
        qtd_sucesso_futuro=("sucesso_previsto", "sum"),
        prob_media=("prob_media", "mean"),
        soma_probabilidade=("prob_media", "sum"),
        importancia_futura=("potencial_importancia", "sum"),
        ufs_futuro=("UF", "nunique"),
        municipios_futuro=("id_top1_mun", "nunique"),
    )
    .reset_index()
)

tab_top10_substancias = (
    pd.DataFrame({"id_top1_sub_grupo": top10_substancias_ids})
    .merge(
        subst[["id_top1_sub_grupo", "nome_substancia"]],
        on="id_top1_sub_grupo",
        how="left",
    )
    .merge(
        cfem[[
            "id_top1_sub_grupo",
            "ordem_importancia",
            "cfem (M R$)",
            "cfem_por_processo (M R$)",
        ]],
        on="id_top1_sub_grupo",
        how="left",
    )
    .merge(
        tab_top10_atual,
        on=["id_top1_sub_grupo", "nome_substancia", "ordem_importancia"],
        how="left",
    )
    .merge(
        tab_top10_futuro,
        on=["id_top1_sub_grupo", "nome_substancia", "ordem_importancia"],
        how="left",
    )
)

for col in [
    "qtd_sucesso_atual",
    "importancia_atual",
    "ufs_atual",
    "municipios_atual",
    "qtd_dms_futuros",
    "qtd_sucesso_futuro",
    "prob_media",
    "soma_probabilidade",
    "importancia_futura",
    "ufs_futuro",
    "municipios_futuro",
]:
    tab_top10_substancias[col] = tab_top10_substancias[col].fillna(0)

tab_top10_substancias["nome_substancia"] = (
    tab_top10_substancias["nome_substancia"]
    .apply(formatar_substancia)
)

tab_top10_substancias = tab_top10_substancias.sort_values(
    "ordem_importancia",
    ascending=True,
)


# ============================================================
# TABELAS — TOP 4 UFS
# ============================================================

top4_ufs_sucesso = (
    df_futuro_sucesso
    .groupby("UF")["sucesso_previsto"]
    .sum()
    .sort_values(ascending=False)
    .head(TOP_N_ESTADOS)
    .index
    .tolist()
)

top4_ufs_importancia = (
    df_futuro_sucesso
    .groupby("UF")["potencial_importancia"]
    .sum()
    .sort_values(ascending=False)
    .head(TOP_N_ESTADOS)
    .index
    .tolist()
)

tab_top4_ufs_substancias_sucesso = (
    df_futuro_sucesso[
        df_futuro_sucesso["UF"].isin(top4_ufs_sucesso)
    ]
    .groupby(["UF", "id_top1_sub_grupo", "nome_substancia", "ordem_importancia"])
    .agg(
        qtd_sucesso_futuro=("sucesso_previsto", "sum"),
        importancia_futura=("potencial_importancia", "sum"),
        prob_media=("prob_media", "mean"),
        soma_probabilidade=("prob_media", "sum"),
    )
    .reset_index()
    .sort_values(["UF", "qtd_sucesso_futuro"], ascending=[True, False])
)

tab_top4_ufs_substancias_importancia = (
    df_futuro_sucesso[
        df_futuro_sucesso["UF"].isin(top4_ufs_importancia)
    ]
    .groupby(["UF", "id_top1_sub_grupo", "nome_substancia", "ordem_importancia"])
    .agg(
        qtd_sucesso_futuro=("sucesso_previsto", "sum"),
        importancia_futura=("potencial_importancia", "sum"),
        prob_media=("prob_media", "mean"),
        soma_probabilidade=("prob_media", "sum"),
    )
    .reset_index()
    .sort_values(["UF", "ordem_importancia"], ascending=[True, True])
)


# ============================================================
# EXPORTAR TABELAS
# ============================================================

with pd.ExcelWriter(ARQ_EXCEL, engine="openpyxl") as writer:
    tabela_geral.to_excel(writer, sheet_name="geral", index=False)
    tab_municipio.to_excel(writer, sheet_name="municipios", index=False)
    tab_regiao_imediata.to_excel(writer, sheet_name="regiao_imediata", index=False)
    tab_regiao_intermediaria.to_excel(writer, sheet_name="regiao_intermediaria", index=False)
    tab_uf.to_excel(writer, sheet_name="uf", index=False)
    tab_regiao_brasil.to_excel(writer, sheet_name="regiao_brasil", index=False)
    tab_substancia.to_excel(writer, sheet_name="substancias", index=False)
    tab_top10_substancias.to_excel(writer, sheet_name="top10_substancias", index=False)
    tab_top4_ufs_substancias_sucesso.to_excel(writer, sheet_name="top4_uf_subst_sucesso", index=False)
    tab_top4_ufs_substancias_importancia.to_excel(writer, sheet_name="top4_uf_subst_import", index=False)
    tab_uf_substancia.to_excel(writer, sheet_name="uf_substancia", index=False)

tabela_geral.to_csv(
    PASTA_TABELAS / "tabela_geral.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)

tab_municipio.to_csv(
    PASTA_TABELAS / "ranking_municipios.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)

tab_uf.to_csv(
    PASTA_TABELAS / "ranking_uf.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)

tab_substancia.to_csv(
    PASTA_TABELAS / "ranking_substancias.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)

tab_top10_substancias.to_csv(
    PASTA_TABELAS / "top10_substancias_importancia_atual_futura.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)

tab_top4_ufs_substancias_sucesso.to_csv(
    PASTA_TABELAS / "top4_ufs_substancias_sucesso_futuro.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)

tab_top4_ufs_substancias_importancia.to_csv(
    PASTA_TABELAS / "top4_ufs_substancias_importancia_futura.csv",
    sep=";",
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# FIGURA 01 — QUANTIDADE DE DMS PREVISTOS COM SUCESSO
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.0))

barh_ax(
    axes[0, 0],
    tab_municipio.sort_values("qtd_previstos_sucesso", ascending=False),
    "Município_Nome",
    "qtd_previstos_sucesso",
    "Municípios",
    CORES["vermelho"],
    top=6,
    casas=0,
    label_size=5.2,
)

barh_ax(
    axes[0, 1],
    tab_uf.sort_values("qtd_previstos_sucesso", ascending=False),
    "UF",
    "qtd_previstos_sucesso",
    "UFs",
    CORES["verde"],
    top=8,
    casas=0,
    label_size=6,
)

barh_ax(
    axes[1, 0],
    tab_regiao_imediata.sort_values("qtd_previstos_sucesso", ascending=False),
    "label_regiao",
    "qtd_previstos_sucesso",
    "Regiões imediatas",
    CORES["laranja"],
    top=6,
    casas=0,
    label_size=5,
)

barh_ax(
    axes[1, 1],
    tab_regiao_intermediaria.sort_values("qtd_previstos_sucesso", ascending=False),
    "label_regiao",
    "qtd_previstos_sucesso",
    "Regiões intermediárias",
    CORES["roxo"],
    top=6,
    casas=0,
    label_size=5,
)

fig.suptitle(
    "Quantidade de DMs previstos com sucesso por recorte territorial",
    fontsize=8.5,
    fontweight="bold",
    y=0.995,
)

salvar_fig(fig, "01_painel_qtd_dms_previstos_sucesso.png")


# ============================================================
# FIGURA 02 — TOP 10 SUBSTÂNCIAS: ATUAL X FUTURO
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.0))

barh_ax(
    axes[0, 0],
    tab_top10_substancias.sort_values("qtd_sucesso_atual", ascending=False),
    "nome_substancia",
    "qtd_sucesso_atual",
    "Sucessos atuais",
    CORES["cinza"],
    top=10,
    casas=0,
    label_size=4.8,
)

barh_ax(
    axes[0, 1],
    tab_top10_substancias.sort_values("qtd_sucesso_futuro", ascending=False),
    "nome_substancia",
    "qtd_sucesso_futuro",
    "Sucessos futuros previstos",
    CORES["laranja"],
    top=10,
    casas=0,
    label_size=4.8,
)

barh_ax(
    axes[1, 0],
    tab_top10_substancias.sort_values("importancia_atual", ascending=False),
    "nome_substancia",
    "importancia_atual",
    "Importância atual",
    CORES["teal"],
    top=10,
    casas=3,
    label_size=4.8,
)

barh_ax(
    axes[1, 1],
    tab_top10_substancias.sort_values("importancia_futura", ascending=False),
    "nome_substancia",
    "importancia_futura",
    "Importância futura prevista",
    CORES["azul"],
    top=10,
    casas=3,
    label_size=4.8,
)

fig.suptitle(
    "Top 10 substâncias por importância econômica: atual x futuro previsto",
    fontsize=8.5,
    fontweight="bold",
    y=0.995,
)

salvar_fig(fig, "02_top10_substancias_atual_futuro.png")


# ============================================================
# FIGURA 03 — TOP 4 UFS: SUBSTÂNCIAS COM MAIS DMS PREVISTOS COM SUCESSO
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.0))
axes = axes.flatten()

if len(top4_ufs_sucesso) == 0:
    for ax in axes:
        ax.text(0.5, 0.5, "Sem dados", ha="center", va="center")
        ax.set_axis_off()
else:
    for i, ax in enumerate(axes):
        if i >= len(top4_ufs_sucesso):
            ax.set_axis_off()
            continue

        uf = top4_ufs_sucesso[i]

        dados_uf = (
            tab_top4_ufs_substancias_sucesso[
                tab_top4_ufs_substancias_sucesso["UF"] == uf
            ]
            .sort_values("qtd_sucesso_futuro", ascending=False)
        )

        barh_ax(
            ax,
            dados_uf,
            "nome_substancia",
            "qtd_sucesso_futuro",
            f"{uf}",
            CORES["azul"],
            top=TOP_N_SUBSTANCIAS_ESTADO,
            casas=0,
            label_size=4.8,
        )

fig.suptitle(
    "Top 4 UFs: substâncias com mais DMs previstos com sucesso",
    fontsize=8.5,
    fontweight="bold",
    y=0.995,
)

salvar_fig(fig, "03_top4_ufs_substancias_qtd_sucesso_futuro.png")


# ============================================================
# FIGURA 04 — TOP 4 UFS: SUBSTÂNCIAS MAIS IMPORTANTES
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.0))
axes = axes.flatten()

if len(top4_ufs_importancia) == 0:
    for ax in axes:
        ax.text(0.5, 0.5, "Sem dados", ha="center", va="center")
        ax.set_axis_off()
else:
    for i, ax in enumerate(axes):
        if i >= len(top4_ufs_importancia):
            ax.set_axis_off()
            continue

        uf = top4_ufs_importancia[i]

        dados_uf = (
            tab_top4_ufs_substancias_importancia[
                tab_top4_ufs_substancias_importancia["UF"] == uf
            ]
            .sort_values("ordem_importancia", ascending=True)
            .head(TOP_N_SUBSTANCIAS_ESTADO)
        )

        barh_ax(
            ax,
            dados_uf,
            "nome_substancia",
            "importancia_futura",
            f"{uf}",
            CORES["azul"],
            top=TOP_N_SUBSTANCIAS_ESTADO,
            casas=3,
            label_size=4.8,
            ordenar_por_valor=False,
        )

fig.suptitle(
    "Top 4 UFs: 10 substâncias mais importantes com sucesso futuro previsto",
    fontsize=8.5,
    fontweight="bold",
    y=0.995,
)

salvar_fig(fig, "04_top4_ufs_substancias_importancia_futura.png")


# ============================================================
# TRANSCRIÇÃO DOS GRÁFICOS
# ============================================================

def escrever_transcricao_graficos():
    linhas = []

    linhas.append("=" * 80)
    linhas.append("TRANSCRIÇÃO DOS GRÁFICOS — DISSERTAÇÃO")
    linhas.append("=" * 80)
    linhas.append("")
    linhas.append(f"Pasta dos gráficos: {PASTA_GRAFICOS}")
    linhas.append(f"Pasta das tabelas: {PASTA_TABELAS}")
    linhas.append(f"Arquivo Excel: {ARQ_EXCEL}")
    linhas.append("")

    linhas.append("=" * 80)
    linhas.append("RESUMO GERAL DA BASE")
    linhas.append("=" * 80)

    for _, row in tabela_geral.iterrows():
        valor = row["valor"]

        if pd.isna(valor):
            valor_fmt = "NaN"
        elif isinstance(valor, float):
            valor_fmt = f"{valor:.6f}"
        else:
            valor_fmt = str(valor)

        linhas.append(f"{row['indicador']}: {valor_fmt}")

    linhas.append("")

    def add_top(titulo, arquivo, tabela, label, valor, top=10, casas=4):
        linhas.append("=" * 80)
        linhas.append(titulo)
        linhas.append("=" * 80)
        linhas.append(f"Arquivo: {arquivo}")
        linhas.append("")

        dados = tabela.head(top).copy()

        if dados.empty:
            linhas.append("Sem dados disponíveis.")
            linhas.append("")
            return

        for i, (_, r) in enumerate(dados.iterrows(), start=1):
            valor_num = r[valor]

            if pd.isna(valor_num):
                valor_fmt = "NaN"
            else:
                valor_fmt = f"{valor_num:.{casas}f}"

            linhas.append(
                f"{i}. {r[label]} — {valor}: {valor_fmt}"
            )

        linhas.append("")

    add_top(
        "FIGURA 01 — Municípios por DMs previstos com sucesso",
        "01_painel_qtd_dms_previstos_sucesso.png",
        tab_municipio.sort_values("qtd_previstos_sucesso", ascending=False),
        "Município_Nome",
        "qtd_previstos_sucesso",
        top=6,
        casas=0,
    )

    add_top(
        "FIGURA 01 — UFs por DMs previstos com sucesso",
        "01_painel_qtd_dms_previstos_sucesso.png",
        tab_uf.sort_values("qtd_previstos_sucesso", ascending=False),
        "UF",
        "qtd_previstos_sucesso",
        top=8,
        casas=0,
    )

    add_top(
        "FIGURA 02 — Top 10 substâncias por sucesso atual",
        "02_top10_substancias_atual_futuro.png",
        tab_top10_substancias.sort_values("qtd_sucesso_atual", ascending=False),
        "nome_substancia",
        "qtd_sucesso_atual",
        top=10,
        casas=0,
    )

    add_top(
        "FIGURA 02 — Top 10 substâncias por sucesso futuro previsto",
        "02_top10_substancias_atual_futuro.png",
        tab_top10_substancias.sort_values("qtd_sucesso_futuro", ascending=False),
        "nome_substancia",
        "qtd_sucesso_futuro",
        top=10,
        casas=0,
    )

    for uf in top4_ufs_sucesso:
        add_top(
            f"FIGURA 03 — {uf}: substâncias com mais DMs previstos com sucesso",
            "03_top4_ufs_substancias_qtd_sucesso_futuro.png",
            tab_top4_ufs_substancias_sucesso[
                tab_top4_ufs_substancias_sucesso["UF"] == uf
            ].sort_values("qtd_sucesso_futuro", ascending=False),
            "nome_substancia",
            "qtd_sucesso_futuro",
            top=TOP_N_SUBSTANCIAS_ESTADO,
            casas=0,
        )

    for uf in top4_ufs_importancia:
        add_top(
            f"FIGURA 04 — {uf}: substâncias mais importantes no estado",
            "04_top4_ufs_substancias_importancia_futura.png",
            tab_top4_ufs_substancias_importancia[
                tab_top4_ufs_substancias_importancia["UF"] == uf
            ].sort_values("ordem_importancia", ascending=True),
            "nome_substancia",
            "importancia_futura",
            top=TOP_N_SUBSTANCIAS_ESTADO,
            casas=6,
        )

    with open(ARQ_TRANSCRICAO, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))

    print("[OK] Transcrição dos gráficos gerada:")
    print(ARQ_TRANSCRICAO)


escrever_transcricao_graficos()


print("[OK] Tabelas e gráficos avançados gerados.")
print(f"Tabelas: {PASTA_TABELAS}")
print(f"Gráficos: {PASTA_GRAFICOS}")
print(f"Transcrição: {ARQ_TRANSCRICAO}")