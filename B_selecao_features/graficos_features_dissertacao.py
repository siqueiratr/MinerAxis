# graficos_features_dissertacao.py
# ============================================================
# Versão final enxuta:
# - 3 figuras principais
# - sem estabilidade
# - sem shap por classe
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config_paths import CAMINHO_TABELAS, CAMINHO_IMAGENS, CAMINHO_TRAD_DADOS


# ============================================================
# CONFIGURAÇÕES
# ============================================================

CAMINHO_TABELAS_FEATURES = CAMINHO_TABELAS / "analise_features"
CAMINHO_FIGURAS = CAMINHO_IMAGENS / "analise_features"

TOP_GRAFICO = 25


# ============================================================
# ESTILO
# ============================================================

sns.set_theme(style="white")

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
})

COR_BORDA = "#7F7F7F"
COR_AZUL = "#4C78A8"
COR_VERMELHO = "#E15759"


# ============================================================
# AUXILIARES
# ============================================================

def garantir_pasta_saida():
    CAMINHO_FIGURAS.mkdir(parents=True, exist_ok=True)


def garantir_pasta_trad():
    CAMINHO_TRAD_DADOS.mkdir(parents=True, exist_ok=True)


def salvar_fig(fig, nome):
    fig.savefig(CAMINHO_FIGURAS / f"{nome}.png", dpi=300, bbox_inches="tight")
    fig.savefig(CAMINHO_FIGURAS / f"{nome}.pdf", bbox_inches="tight")


def aplicar_borda(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COR_BORDA)
        spine.set_linewidth(0.8)


def ler_csv(nome):
    path = CAMINHO_TABELAS_FEATURES / nome
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def carregar_tabelas():
    return {
        "ranking": ler_csv("ranking_features_completo.csv"),
        "shap_long": ler_csv("shap_valores_top_features_long.csv"),
        "ganho": ler_csv("ganho_acumulado_features.csv"),
        "consolidada": pd.read_parquet("tabela_consolidada_feature_selection.csv"),
    }


def normalizar(s):
    return s / s.max() if s.max() else s


# ============================================================
# FIGURA 1 — COMPARATIVO DE IMPORTÂNCIAS
# ============================================================

def figura_comparativo(tabelas):
    df = tabelas["consolidada"].head(TOP_GRAFICO).copy()

    df["ranking"] = normalizar(df["score_final"])
    df["shap"] = normalizar(df["mean_abs_shap"])
    df["perm"] = normalizar(df["permutation_mean"])

    longo = df.melt(
        id_vars="feature",
        value_vars=["ranking", "shap", "perm"],
        var_name="metodo",
        value_name="valor"
    )

    # Ordena features pela média das importâncias
    ordem = (
        longo.groupby("feature")["valor"]
        .mean()
        .sort_values(ascending=False)
        .index
    )

    # Paleta personalizada
    cores = {
        "ranking": "#4C78A8",  # azul
        "shap": "#E15759",     # vermelho
        "perm": "#59A14F"      # verde
    }

    # FacetGrid com largura fixa de 6.3
    g = sns.FacetGrid(
        longo,
        col="metodo",
        sharey=True,
        height=4,
        aspect=1.575,   # 4 * 1.575 = 6.3
        hue="metodo",
        palette=cores
    )

    g.map(
        sns.stripplot,
        "valor",
        "feature",
        order=ordem,
        orient="h",
        size=8,
        jitter=False,
        linewidth=0
    )

    # Ajustes visuais
    g.set_titles("{col_name}")
    g.set(xlim=(0, 1.05), xlabel="Importância normalizada", ylabel="")

    for ax in g.axes.flat:
        ax.xaxis.grid(False)
        ax.yaxis.grid(True)

        # Remove bordas
        for spine in ax.spines.values():
            spine.set_visible(False)

    sns.despine(left=True, bottom=True)

    return g.fig






# ============================================================
# FIGURA 2 — SHAP DISTRIBUIÇÃO
# ============================================================

def figura_shap(tabelas):
    df = tabelas["shap_long"]

    ordem = (
        df.assign(abs=df["shap_value"].abs())
        .groupby("feature")["abs"]
        .mean()
        .sort_values()
        .index
    )

    fig, ax = plt.subplots(figsize=(6.3, 5), layout="constrained")

    sns.boxplot(
        data=df,
        x="shap_value",
        y="feature",
        order=ordem,
        showfliers=False,
        color=COR_AZUL,
        ax=ax
    )

    ax.axvline(0, linestyle="--", color="gray")

    ax.set_title("Distribuição dos valores SHAP", fontweight="bold")
    ax.set_xlabel("Valor SHAP")
    ax.set_ylabel("")

    aplicar_borda(ax)

    return fig


# ============================================================
# FIGURA 3 — DIAGNÓSTICO (GANHO + CONCORDÂNCIA)
# ============================================================

def figura_diagnostico(tabelas):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), layout="constrained")

    ranking = tabelas["ranking"]
    ganho = tabelas["ganho"]

    # Scatter
    sns.scatterplot(
        data=ranking,
        x="score_cb_norm",
        y="score_st_norm",
        color=COR_AZUL,
        ax=axes[0]
    )

    axes[0].set_title("Concordância dos métodos")
    axes[0].set_xlabel("CatBoost, escala em log")
    axes[0].set_ylabel("Estatístico, escala em log")
    aplicar_borda(axes[0])

    # Eixos em log
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")



    # Ganho acumulado
    axes[1].plot(
        ganho["rank_final"],
        ganho["score_acumulado_norm"],
        color=COR_AZUL
    )

    axes[1].axhline(0.8, linestyle="--", color=COR_VERMELHO)

    axes[1].set_title("Ganho acumulado")
    axes[1].set_xlabel("Nº features")
    axes[1].set_ylabel("Importância acumulada")

    aplicar_borda(axes[1])

    return fig


# ============================================================
# MAIN
# ============================================================

def main():
    garantir_pasta_saida()
    garantir_pasta_trad()

    tabelas = carregar_tabelas()

    figs = {
        "fig_1_comparativo": figura_comparativo(tabelas),
        "fig_2_shap": figura_shap(tabelas),
        "fig_3_diagnostico": figura_diagnostico(tabelas),
    }

    for nome, fig in figs.items():
        salvar_fig(fig, nome)

    tabelas_plot = {
        "fig_1_comparativo": tabelas["consolidada"].head(TOP_GRAFICO),
        "fig_2_shap": tabelas["shap_long"],
        "fig_3_ganho": tabelas["ganho"],
    }

    for nome, df in tabelas_plot.items():
        df.to_parquet(CAMINHO_TRAD_DADOS / f"{nome}.parquet", index=False)

    print("✅ 3 figuras finais geradas com sucesso")
    print("✅ Pipeline enxuto e adequado para dissertação")

    return figs


if __name__ == "__main__":
    main()