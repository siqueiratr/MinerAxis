# graficos_modelagem_dissertacao.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import precision_recall_curve, average_precision_score

from config_paths import CAMINHO_TABELAS, CAMINHO_IMAGENS, CAMINHO_TRAD_DADOS


# ============================================================
# 0. ENTRADAS E SAÍDAS
# ============================================================

# ------------------------------------------------------------
# Entradas - saídas do model_compare.py
# ------------------------------------------------------------

ARQ_COMP_METRICAS = CAMINHO_TABELAS / "comparacao_modelos_metricas.parquet"
ARQ_COMP_RANKING = CAMINHO_TABELAS / "comparacao_modelos_ranking_auc.parquet"
ARQ_COMP_MATRIZ = CAMINHO_TABELAS / "comparacao_modelos_matriz_confusao.parquet"
ARQ_COMP_PREDICOES = CAMINHO_TABELAS / "comparacao_modelos_predicoes.parquet"
ARQ_COMP_IMPORTANCIA = CAMINHO_TABELAS / "comparacao_modelos_importancia_features.parquet"
ARQ_COMP_CALIBRACAO = CAMINHO_TABELAS / "comparacao_modelos_curva_calibracao.parquet"

# ------------------------------------------------------------
# Entradas - saídas do predict_pipeline.py
# ------------------------------------------------------------

ARQ_RESUMO_GERAL = CAMINHO_TABELAS / "predicoes_resumo_geral.parquet"
ARQ_RESUMO_MODELOS = CAMINHO_TABELAS / "predicoes_resumo_modelos.parquet"
ARQ_RESUMO_ENSEMBLE = CAMINHO_TABELAS / "predicoes_resumo_ensemble.parquet"
ARQ_FAIXAS_PROB = CAMINHO_TABELAS / "predicoes_faixas_probabilidade.parquet"
ARQ_CRUZAMENTO = CAMINHO_TABELAS / "predicoes_cruzamento_target_ensemble.parquet"
ARQ_STATS_PROB = CAMINHO_TABELAS / "predicoes_estatisticas_probabilidades.parquet"

# ------------------------------------------------------------
# Saídas
# ------------------------------------------------------------

TOP_FEATURES = 25
BINS_HIST_PROB = 30


# ============================================================
# 1. ESTILO
# ============================================================

sns.set_theme(style="white")

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})

COR_BORDA = "#7F7F7F"
COR_AZUL = "#4C78A8"
COR_VERMELHO = "#E15759"
COR_VERDE = "#59A14F"
COR_LARANJA = "#F28E2B"


# ============================================================
# 2. AUXILIARES
# ============================================================

def garantir_pastas():
    CAMINHO_IMAGENS.mkdir(parents=True, exist_ok=True)
    CAMINHO_TRAD_DADOS.mkdir(parents=True, exist_ok=True)


def aplicar_borda(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COR_BORDA)
        spine.set_linewidth(0.8)


def salvar_fig(fig, nome_base):
    garantir_pastas()

    fig.savefig(
        CAMINHO_IMAGENS / f"{nome_base}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        CAMINHO_IMAGENS / f"{nome_base}.pdf",
        bbox_inches="tight",
    )


def exportar_trad(df, nome):
    """
    Exporta exatamente a tabela usada para desenhar o gráfico.
    """
    if df is None or df.empty:
        return

    garantir_pastas()

    df.to_parquet(
        CAMINHO_TRAD_DADOS / f"{nome}.parquet",
        index=False
    )


def carregar_parquet(caminho, obrigatorio=False):
    if caminho.exists():
        return pd.read_parquet(caminho)

    if obrigatorio:
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    print(f"⚠️ Arquivo não encontrado, ignorando: {caminho}")
    return pd.DataFrame()


def preparar_eixo_vazio(ax, titulo="Sem dados"):
    ax.text(
        0.5,
        0.5,
        "Sem dados",
        ha="center",
        va="center",
        transform=ax.transAxes,
        color="gray",
    )
    ax.set_title(titulo, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    aplicar_borda(ax)


def ajustar_ylim_dinamico(ax, valores):
    valores = pd.to_numeric(valores, errors="coerce").dropna()

    if valores.empty:
        ax.set_ylim(0, 1.05)
        return

    min_val = valores.min()
    max_val = valores.max()

    if max_val == min_val:
        margem = 0.03
    else:
        margem = (max_val - min_val) * 0.35

    ax.set_ylim(
        max(0, min_val - margem),
        min(1.05, max_val + margem)
    )


def obter_colunas_pred_matriz(df):
    if {"pred_0", "pred_1"}.issubset(df.columns):
        return ["pred_0", "pred_1"]

    if {"Pred_0", "Pred_1"}.issubset(df.columns):
        return ["Pred_0", "Pred_1"]

    return None


def carregar_dados():
    return {
        "resumo_geral": carregar_parquet(ARQ_RESUMO_GERAL),
        "resumo_modelos": carregar_parquet(ARQ_RESUMO_MODELOS),
        "resumo_ensemble": carregar_parquet(ARQ_RESUMO_ENSEMBLE),
        "faixas_prob": carregar_parquet(ARQ_FAIXAS_PROB),
        "cruzamento": carregar_parquet(ARQ_CRUZAMENTO),
        "stats_prob": carregar_parquet(ARQ_STATS_PROB),

        "comp_metricas": carregar_parquet(ARQ_COMP_METRICAS),
        "comp_ranking": carregar_parquet(ARQ_COMP_RANKING),
        "comp_matriz": carregar_parquet(ARQ_COMP_MATRIZ),
        "comp_predicoes": carregar_parquet(ARQ_COMP_PREDICOES),
        "comp_importancia": carregar_parquet(ARQ_COMP_IMPORTANCIA),
        "comp_calibracao": carregar_parquet(ARQ_COMP_CALIBRACAO),
    }


def obter_melhor_modelo(dados):
    ranking = dados["comp_ranking"]

    if ranking.empty or "modelo" not in ranking.columns:
        return None

    ranking = ranking.copy()

    if "ranking_auc" in ranking.columns:
        ranking["ranking_auc"] = pd.to_numeric(
            ranking["ranking_auc"],
            errors="coerce"
        )
        ranking = ranking.dropna(subset=["ranking_auc"])

        if ranking.empty:
            return None

        return ranking.sort_values("ranking_auc").iloc[0]["modelo"]

    if "AUC" in ranking.columns:
        ranking["AUC"] = pd.to_numeric(
            ranking["AUC"],
            errors="coerce"
        )
        ranking = ranking.dropna(subset=["AUC"])

        if ranking.empty:
            return None

        return ranking.sort_values("AUC", ascending=False).iloc[0]["modelo"]

    return None


# ============================================================
# FIGURA 2 - COMPARAÇÃO ENTRE MODELOS + THRESHOLD
# ============================================================

def figura_2_comparacao_modelos(dados):
    metricas = dados["comp_metricas"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 2.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [2.4, 1]}
    )

    ax1, ax2 = axes

    if metricas.empty:
        preparar_eixo_vazio(ax1, "Métricas dos modelos")
        preparar_eixo_vazio(ax2, "Threshold")
        return fig

    metricas = metricas.copy()

    cols_metricas = ["AUC", "F1", "Recall", "Precision"]
    cols_metricas = [c for c in cols_metricas if c in metricas.columns]

    if not cols_metricas or "modelo" not in metricas.columns:
        preparar_eixo_vazio(ax1, "Métricas dos modelos")
    else:
        plot_metricas = metricas.melt(
            id_vars=["modelo"],
            value_vars=cols_metricas,
            var_name="métrica",
            value_name="valor"
        )

        plot_metricas["valor"] = pd.to_numeric(
            plot_metricas["valor"],
            errors="coerce"
        )

        plot_metricas = plot_metricas.dropna(subset=["valor"])

        sns.barplot(
            data=plot_metricas,
            x="métrica",
            y="valor",
            hue="modelo",
            ax=ax1,
            palette="Set2"
        )

        ajustar_ylim_dinamico(ax1, plot_metricas["valor"])

        for container in ax1.containers:
            ax1.bar_label(
                container,
                fmt="%.3f",
                fontsize=7,
                padding=2
            )

        ax1.set_title("Métricas de desempenho", fontweight="bold")
        ax1.set_xlabel("")
        ax1.set_ylabel("Valor")
        ax1.legend(frameon=False, ncols=3)
        ax1.grid(False)
        aplicar_borda(ax1)

        exportar_trad(
            plot_metricas,
            "ml_figura_2_painel_metricas"
        )

    if "threshold" in metricas.columns and "modelo" in metricas.columns:
        plot_threshold = metricas[["modelo", "threshold"]].copy()
        plot_threshold["threshold"] = pd.to_numeric(
            plot_threshold["threshold"],
            errors="coerce"
        )
        plot_threshold = plot_threshold.dropna(subset=["threshold"])

        if plot_threshold.empty:
            preparar_eixo_vazio(ax2, "Threshold")
        else:
            sns.barplot(
                data=plot_threshold,
                x="modelo",
                y="threshold",
                ax=ax2,
                color=COR_AZUL
            )

            for container in ax2.containers:
                ax2.bar_label(
                    container,
                    fmt="%.3f",
                    fontsize=7,
                    padding=2
                )

            ax2.set_ylim(0, 1.05)
            ax2.set_title("Threshold ótimo", fontweight="bold")
            ax2.set_xlabel("")
            ax2.set_ylabel("Threshold")
            ax2.tick_params(axis="x", rotation=45)
            ax2.grid(False)
            aplicar_borda(ax2)

            exportar_trad(
                plot_threshold,
                "ml_figura_2_painel_threshold"
            )
    else:
        preparar_eixo_vazio(ax2, "Threshold")

    fig.suptitle(
        "Comparação entre modelos candidatos",
        fontweight="bold",
        fontsize=11
    )

    return fig


# ============================================================
# FIGURA 3 - MATRIZES DE CONFUSÃO DOS MODELOS
# ============================================================

def figura_3_matrizes_confusao_modelos(dados):
    matriz = dados["comp_matriz"]

    if matriz.empty or "modelo" not in matriz.columns:
        fig, ax = plt.subplots(figsize=(6.3, 2.7), layout="constrained")
        preparar_eixo_vazio(ax, "Matrizes de confusão")
        return fig

    cols_pred = obter_colunas_pred_matriz(matriz)

    if cols_pred is None or "classe_real" not in matriz.columns:
        fig, ax = plt.subplots(figsize=(6.3, 2.7), layout="constrained")
        preparar_eixo_vazio(ax, "Matriz de confusão - colunas inválidas")
        return fig

    matriz = matriz.copy()
    matriz["classe_real"] = pd.to_numeric(
        matriz["classe_real"],
        errors="coerce"
    )

    modelos = list(matriz["modelo"].dropna().unique())
    n = len(modelos)
    # Se não houver modelos válidos, exibe um gráfico vazio
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(3.1 * n, 3.1),
        layout="constrained"
    )

    if n == 1:
        axes = [axes]

    transcricao = []

    for ax, modelo in zip(axes, modelos):
        df_m = matriz[matriz["modelo"] == modelo].copy()

        try:
            tn = df_m.loc[df_m["classe_real"] == 0, cols_pred[0]].values[0]
            fp = df_m.loc[df_m["classe_real"] == 0, cols_pred[1]].values[0]
            fn = df_m.loc[df_m["classe_real"] == 1, cols_pred[0]].values[0]
            tp = df_m.loc[df_m["classe_real"] == 1, cols_pred[1]].values[0]

            cm = np.array([[tn, fp], [fn, tp]], dtype=int)

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                linewidths=0.5,
                linecolor="white",
                xticklabels=["Previsto 0", "Previsto 1"],
                yticklabels=["Real 0", "Real 1"],
                ax=ax
            )

            transcricao.extend([
                {"modelo": modelo, "classe_real": "Real 0", "classe_prevista": "Previsto 0", "valor": int(tn)},
                {"modelo": modelo, "classe_real": "Real 0", "classe_prevista": "Previsto 1", "valor": int(fp)},
                {"modelo": modelo, "classe_real": "Real 1", "classe_prevista": "Previsto 0", "valor": int(fn)},
                {"modelo": modelo, "classe_real": "Real 1", "classe_prevista": "Previsto 1", "valor": int(tp)},
            ])

            ax.set_title(modelo, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("")

        except Exception:
            preparar_eixo_vazio(ax, f"{modelo} - erro na matriz")

        aplicar_borda(ax)

    if transcricao:
        exportar_trad(
            pd.DataFrame(transcricao),
            "ml_figura_3_matrizes_confusao_modelos"
        )

    fig.suptitle(
        "Matrizes de confusão por modelo",
        fontweight="bold",
        fontsize=11
    )

    return fig


# ============================================================
# FIGURA 4 - PRECISION-RECALL + KS
# ============================================================

def figura_4_precision_recall_ks(dados):
    predicoes = dados["comp_predicoes"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 2.7),
        layout="constrained"
    )

    ax1, ax2 = axes

    colunas_necessarias = {"modelo", "target_real", "probabilidade"}

    if predicoes.empty or not colunas_necessarias.issubset(predicoes.columns):
        preparar_eixo_vazio(ax1, "Curva Precision-Recall")
        preparar_eixo_vazio(ax2, "Curva KS")
        return fig

    base = predicoes[["modelo", "target_real", "probabilidade"]].copy()
    base["target_real"] = pd.to_numeric(base["target_real"], errors="coerce")
    base["probabilidade"] = pd.to_numeric(base["probabilidade"], errors="coerce")
    base = base.dropna()

    if base.empty:
        preparar_eixo_vazio(ax1, "Curva Precision-Recall")
        preparar_eixo_vazio(ax2, "Curva KS")
        return fig

    curvas_pr = []
    curvas_ks = []

    for modelo, df_m in base.groupby("modelo"):
        y_true = df_m["target_real"].astype(int)
        y_prob = df_m["probabilidade"].astype(float)

        if y_true.nunique() < 2:
            continue

        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)

        ax1.plot(
            recall,
            precision,
            linewidth=1.5,
            label=f"{modelo} | AP={ap:.3f}"
        )

        curvas_pr.append(
            pd.DataFrame({
                "modelo": modelo,
                "recall": recall,
                "precision": precision,
                "threshold": list(thresholds) + [np.nan],
                "average_precision": ap
            })
        )

        df_ks = df_m[["target_real", "probabilidade"]].copy()
        df_ks = (
            df_ks
            .sort_values("probabilidade", ascending=False)
            .reset_index(drop=True)
        )

        total_pos = (df_ks["target_real"] == 1).sum()
        total_neg = (df_ks["target_real"] == 0).sum()

        if total_pos == 0 or total_neg == 0:
            continue

        df_ks["acum_pos"] = (df_ks["target_real"] == 1).cumsum() / total_pos
        df_ks["acum_neg"] = (df_ks["target_real"] == 0).cumsum() / total_neg
        df_ks["ks"] = (df_ks["acum_pos"] - df_ks["acum_neg"]).abs()
        df_ks["percentil"] = (df_ks.index + 1) / len(df_ks)

        ks_max = df_ks["ks"].max()

        ax2.plot(
            df_ks["percentil"],
            df_ks["ks"],
            linewidth=1.5,
            label=f"{modelo} | KS={ks_max:.3f}"
        )

        tmp_ks = df_ks[["percentil", "acum_pos", "acum_neg", "ks"]].copy()
        tmp_ks["modelo"] = modelo
        curvas_ks.append(tmp_ks)

    ax1.set_title("Curva Precision-Recall", fontweight="bold")
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.02)
    ax1.legend(frameon=False, loc="lower left")
    ax1.grid(False)
    aplicar_borda(ax1)

    ax2.set_title("Curva KS", fontweight="bold")
    ax2.set_xlabel("Percentil ordenado pela probabilidade")
    ax2.set_ylabel("KS acumulado")
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0, 1.02)
    ax2.legend(frameon=False, loc="best")
    ax2.grid(False)
    aplicar_borda(ax2)

    if curvas_pr:
        exportar_trad(
            pd.concat(curvas_pr, ignore_index=True),
            "ml_figura_4_painel_precision_recall"
        )

    if curvas_ks:
        exportar_trad(
            pd.concat(curvas_ks, ignore_index=True),
            "ml_figura_4_painel_ks"
        )

    fig.suptitle(
        "Curvas de desempenho dos modelos candidatos",
        fontweight="bold",
        fontsize=11
    )

    return fig


# ============================================================
# FIGURA 5 - APLICAÇÃO FINAL
# ============================================================

def figura_5_aplicacao_final(dados):
    resumo_ensemble = dados["resumo_ensemble"]
    faixas_prob = dados["faixas_prob"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 2.7),
        layout="constrained"
    )

    ax1, ax2 = axes

    if resumo_ensemble.empty:
        preparar_eixo_vazio(ax1, "Distribuição do ensemble")
    else:
        plot_df = resumo_ensemble.copy()

        sns.barplot(
            data=plot_df,
            x="classe_ensemble",
            y="quantidade",
            hue="votos",
            ax=ax1,
            dodge=False, # para que as barras fiquem empilhadas
            palette="Blues"
        )
        ax1.set_yscale("log")
        ax1.set_title("Distribuição das previsões do ensemble", fontweight="bold")
        ax1.set_xlabel("Classe ensemble")
        ax1.set_ylabel("Quantidade")
        ax1.legend(title="Votos", frameon=False)
        ax1.grid(False)
        aplicar_borda(ax1)

        exportar_trad(plot_df, "ml_figura_5_painel_ensemble")

    base = faixas_prob.copy()

    if base.empty:
        preparar_eixo_vazio(ax2, "Distribuição de probabilidade")
    else:
        # reconstruir distribuição aproximada
        sns.histplot(
            data=base,
            x="prob_media",
            weights="quantidade",
            bins=20,
            color=COR_AZUL,
            ax=ax2
        )
        ax2.set_yscale("log")
        ax2.set_title("Distribuição da probabilidade média", fontweight="bold")
        ax2.set_xlabel("Probabilidade média")
        ax2.set_ylabel("Quantidade (ponderada)")
        ax2.set_xlim(0, 1)
        aplicar_borda(ax2)

        exportar_trad(base, "ml_figura_5_painel_distribuicao_probabilidade")

    fig.suptitle(
        "Aplicação final do modelo na base",
        fontweight="bold",
        fontsize=11
    )

    return fig


# ============================================================
# FIGURA 6 - PARETO DA IMPORTÂNCIA DAS FEATURES
# ============================================================

def figura_6_importancia_features_todos_modelos(dados, top_n=TOP_FEATURES):
    importancia = dados["comp_importancia"]

    if importancia.empty:
        return []

    if not {"modelo", "feature", "importancia"}.issubset(importancia.columns):
        return []

    importancia = importancia.copy()
    importancia["importancia"] = pd.to_numeric(
        importancia["importancia"], errors="coerce"
    )

    modelos = importancia["modelo"].dropna().unique()

    figs = []

    for modelo in modelos:
        df_modelo = (
            importancia[importancia["modelo"] == modelo]
            .dropna(subset=["importancia"])
            .copy()
        )

        if df_modelo.empty:
            continue

        plot_df = (
            df_modelo
            .sort_values("importancia", ascending=False)
            .head(top_n)
            .copy()
        )

        soma_imp = plot_df["importancia"].sum()
        if soma_imp == 0:
            continue

        plot_df["importancia_relativa"] = plot_df["importancia"] / soma_imp
        plot_df["importancia_acumulada"] = plot_df["importancia_relativa"].cumsum()
        plot_df["ordem"] = np.arange(1, len(plot_df) + 1)

        x = np.arange(len(plot_df))

        fig, ax1 = plt.subplots(figsize=(6.3, 4), layout="constrained")

        ax1.bar(x, plot_df["importancia"], color=COR_AZUL, alpha=0.85)
        ax1.set_xticks(x)
        ax1.set_xticklabels(plot_df["feature"], rotation=90, ha="center")

        ax1.set_title(f"Importância das variáveis - {modelo}", fontweight="bold")
        ax1.set_xlabel("Variáveis")
        ax1.set_ylabel("Importância")
        aplicar_borda(ax1)

        ax2 = ax1.twinx()
        ax2.plot(
            x,
            plot_df["importancia_acumulada"],
            color=COR_VERMELHO,
            marker="o",
            linewidth=1.4
        )

        ax2.axhline(0.8, color="black", linestyle="--", linewidth=1)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Proporção acumulada")

        fig.suptitle("Pareto da importância das variáveis", fontweight="bold", fontsize=11)

        figs.append(fig)

    return figs


# ============================================================
# FIGURA 7 - COMPARAÇÃO DAS PREDIÇÕES POR MODELO
# ============================================================

# ============================================================
# FIGURA 7 - COMPARAÇÃO DAS PREDIÇÕES POR MODELO
# ============================================================

def figura_7_comparacao_modelos_predicao(dados):
    resumo_modelos = dados["resumo_modelos"]

    # taxa real INFORMADA POR VOCÊ
    TAXA_REAL = 0.013847  # 1.3847%

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 2.7),
        layout="constrained"
    )

    ax1, ax2 = axes

    if resumo_modelos.empty:
        preparar_eixo_vazio(ax1, "Classe 1 por modelo")
        preparar_eixo_vazio(ax2, "Probabilidade média")
        return fig

    plot_df = resumo_modelos.copy()

    # =========================================================
    # PAINEL 1 - % classe 1
    # =========================================================
    if "percentual_classe_1" in plot_df.columns:

        plot_df["percentual_classe_1"] = pd.to_numeric(
            plot_df["percentual_classe_1"],
            errors="coerce"
        )

        plot_1 = plot_df.dropna(subset=["percentual_classe_1"]).copy()
        plot_1 = plot_1.sort_values("percentual_classe_1", ascending=False)

        sns.barplot(
            data=plot_1,
            x="modelo",
            y="percentual_classe_1",
            ax=ax1,
            color=COR_AZUL
        )

        # ----------------------------
        # limites dinâmicos
        # ----------------------------
        y_max = plot_1["percentual_classe_1"].max()

        # ----------------------------
        # limites dinâmicos
        # eixo Y sempre começa em ZERO
        # considera barras, média e taxa real
        # ----------------------------
        media = plot_1["percentual_classe_1"].mean()

        y_max_ref = max(
            plot_1["percentual_classe_1"].max(),
            media,
            TAXA_REAL
        )

        y_lim_sup = min(1.05, y_max_ref * 1.35)

        # proteção caso todos os valores sejam zero ou muito baixos
        if y_lim_sup == 0:
            y_lim_sup = 0.05

        ax1.set_ylim(0, y_lim_sup)

        # ----------------------------
        # labels com posição adaptativa
        # ----------------------------
        for i, v in enumerate(plot_1["percentual_classe_1"]):
            ax1.text(
                i,
                v + (y_max * 0.03),
                f"{v:.2%}",
                ha="center",
                fontsize=8
            )

        # ----------------------------
        # linha média modelo
        # ----------------------------

        ax1.axhline(
            media,
            linestyle="--",
            color="black",
            linewidth=1,
            label=f"Média modelos {media:.2%}"
        )

        # ----------------------------
        # linha TAXA REAL (CRUCIAL)
        # ----------------------------
        ax1.axhline(
            TAXA_REAL,
            linestyle=":",
            color=COR_VERMELHO,
            linewidth=1.5,
            label=f"Taxa real {TAXA_REAL:.2%}"
        )

        ax1.set_title("Percentual previsto de classe 1", fontweight="bold")
        ax1.set_xlabel("Modelo")
        ax1.set_ylabel("% classe 1 prevista")

        ax1.tick_params(axis="x", rotation=30)

        ax1.legend(frameon=False)
        ax1.grid(False)
        aplicar_borda(ax1)

        # exportação (incluindo taxa real)
        plot_export = plot_1.copy()
        plot_export["taxa_real"] = TAXA_REAL

        exportar_trad(
            plot_export,
            "ml_figura_7_painel_percentual_classe_1"
        )

    else:
        preparar_eixo_vazio(ax1, "Classe 1 por modelo")

    # =========================================================
    # PAINEL 2 - Probabilidade média
    # =========================================================

    if "prob_media" in plot_df.columns:

        plot_df["prob_media"] = pd.to_numeric(
            plot_df["prob_media"],
            errors="coerce"
        )

        plot_2 = plot_df.dropna(subset=["prob_media"]).copy()
        plot_2 = plot_2.sort_values("prob_media", ascending=False)

        sns.barplot(
            data=plot_2,
            x="modelo",
            y="prob_media",
            ax=ax2,
            color=COR_VERDE
        )

        # ----------------------------
        # limites dinâmicos
        # ----------------------------
        y_max = plot_2["prob_media"].max()

        ax2.set_ylim(
            0,
            min(1.05, y_max * 1.30)
        )

        # ----------------------------
        # labels
        # ----------------------------
        for i, v in enumerate(plot_2["prob_media"]):
            ax2.text(
                i,
                v + (y_max * 0.02),
                f"{v:.3f}",
                ha="center",
                fontsize=8
            )

        # ----------------------------
        # média
        # ----------------------------
        media = plot_2["prob_media"].mean()

        ax2.axhline(
            media,
            linestyle="--",
            color="black",
            linewidth=1,
            label=f"Média modelos {media:.3f}"
        )

        ax2.set_title("Probabilidade média prevista", fontweight="bold")
        ax2.set_xlabel("Modelo")
        ax2.set_ylabel("Probabilidade média")

        ax2.tick_params(axis="x", rotation=30)

        ax2.legend(frameon=False)
        ax2.grid(False)
        aplicar_borda(ax2)

        exportar_trad(
            plot_2,
            "ml_figura_7_painel_probabilidade_media"
        )

    else:
        preparar_eixo_vazio(ax2, "Probabilidade média")

    # =========================================================

    fig.suptitle(
        "Comparação entre comportamento dos modelos e taxa real",
        fontweight="bold",
        fontsize=11
    )

    return fig

# ============================================================
# FIGURA 8 - CURVA DE CALIBRAÇÃO
# ============================================================

def figura_8_curva_calibracao(dados):
    calibracao = dados["comp_calibracao"]

    fig, ax = plt.subplots(
        figsize=(6.3, 2.7),
        layout="constrained"
    )

    colunas_necessarias = {
        "modelo",
        "bin",
        "prob_min",
        "prob_max",
        "prob_pred_media",
        "frac_positivos",
        "qtd_observacoes"
    }

    if calibracao.empty or not colunas_necessarias.issubset(calibracao.columns):
        preparar_eixo_vazio(ax, "Curva de calibração")
        return fig

    base = calibracao.copy()

    for col in [
        "bin",
        "prob_min",
        "prob_max",
        "prob_pred_media",
        "frac_positivos",
        "qtd_observacoes"
    ]:
        base[col] = pd.to_numeric(base[col], errors="coerce")

    base = base.dropna(
        subset=["modelo", "prob_pred_media", "frac_positivos"]
    )

    if base.empty:
        preparar_eixo_vazio(ax, "Curva de calibração")
        return fig

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="black",
        linewidth=1,
        label="Calibração perfeita"
    )

    plot_export = []

    for modelo, df_m in base.groupby("modelo"):
        df_m = df_m.sort_values("prob_pred_media").copy()

        ax.plot(
            df_m["prob_pred_media"],
            df_m["frac_positivos"],
            marker="o",
            linewidth=1.5,
            markersize=4,
            label=modelo
        )

        plot_export.append(df_m)

    ax.set_title("Curva de calibração", fontweight="bold")
    ax.set_xlabel("Probabilidade média prevista")
    ax.set_ylabel("Fração observada de positivos")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="best")
    ax.grid(False)
    aplicar_borda(ax)

    if plot_export:
        exportar_trad(
            pd.concat(plot_export, ignore_index=True),
            "ml_figura_8_curva_calibracao_pontos"
        )

    fig.suptitle(
        "Aderência entre probabilidades previstas e frequências observadas",
        fontweight="bold",
        fontsize=11
    )

    return fig


# ============================================================
# FIGURA 9 - CURVA GAINS / LIFT
# ============================================================

def figura_9_curva_gains_lift(dados):
    predicoes = dados["comp_predicoes"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 2.7),
        layout="constrained"
    )

    ax1, ax2 = axes

    colunas_necessarias = {"modelo", "target_real", "probabilidade"}

    if predicoes.empty or not colunas_necessarias.issubset(predicoes.columns):
        preparar_eixo_vazio(ax1, "Curva Gains")
        preparar_eixo_vazio(ax2, "Curva Lift")
        return fig

    base = predicoes[["modelo", "target_real", "probabilidade"]].copy()
    base["target_real"] = pd.to_numeric(base["target_real"], errors="coerce")
    base["probabilidade"] = pd.to_numeric(base["probabilidade"], errors="coerce")
    base = base.dropna()

    if base.empty:
        preparar_eixo_vazio(ax1, "Curva Gains")
        preparar_eixo_vazio(ax2, "Curva Lift")
        return fig

    dados_gains = []
    dados_lift = []

    for modelo, df_m in base.groupby("modelo"):
        df_m = (
            df_m
            .sort_values("probabilidade", ascending=False)
            .reset_index(drop=True)
            .copy()
        )

        total = len(df_m)
        total_pos = (df_m["target_real"] == 1).sum()

        if total == 0 or total_pos == 0:
            continue

        df_m["ordem"] = np.arange(1, total + 1)
        df_m["percentual_base"] = df_m["ordem"] / total
        df_m["positivos_acumulados"] = (df_m["target_real"] == 1).cumsum()
        df_m["gains"] = df_m["positivos_acumulados"] / total_pos

        taxa_base = total_pos / total
        df_m["taxa_acumulada"] = df_m["positivos_acumulados"] / df_m["ordem"]
        df_m["lift"] = df_m["taxa_acumulada"] / taxa_base

        ax1.plot(
            df_m["percentual_base"],
            df_m["gains"],
            linewidth=1.5,
            label=modelo
        )

        ax2.plot(
            df_m["percentual_base"],
            df_m["lift"],
            linewidth=1.5,
            label=modelo
        )

        tmp_gains = df_m[
            [
                "modelo",
                "percentual_base",
                "probabilidade",
                "target_real",
                "positivos_acumulados",
                "gains"
            ]
        ].copy()

        tmp_lift = df_m[
            [
                "modelo",
                "percentual_base",
                "probabilidade",
                "target_real",
                "positivos_acumulados",
                "taxa_acumulada",
                "lift"
            ]
        ].copy()

        dados_gains.append(tmp_gains)
        dados_lift.append(tmp_lift)

    ax1.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="black",
        linewidth=1,
        label="Aleatório"
    )

    ax1.set_title("Curva Gains acumulada", fontweight="bold")
    ax1.set_xlabel("Percentual da base abordada")
    ax1.set_ylabel("Percentual de positivos capturados")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.02)
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(False)
    aplicar_borda(ax1)

    ax2.axhline(
        1,
        linestyle="--",
        color="black",
        linewidth=1,
        label="Lift = 1"
    )

    ax2.set_title("Curva Lift acumulada", fontweight="bold")
    ax2.set_xlabel("Percentual da base abordada")
    ax2.set_ylabel("Lift acumulado")
    ax2.set_xlim(0, 1.02)
    ax2.legend(frameon=False, loc="best")
    ax2.grid(False)
    aplicar_borda(ax2)

    if dados_gains:
        exportar_trad(
            pd.concat(dados_gains, ignore_index=True),
            "ml_figura_9_painel_gains"
        )

    if dados_lift:
        exportar_trad(
            pd.concat(dados_lift, ignore_index=True),
            "ml_figura_9_painel_lift"
        )

    fig.suptitle(
        "Curvas Gains e Lift dos modelos candidatos",
        fontweight="bold",
        fontsize=11
    )

    return fig


# ============================================================
# FIGURA 10 - DECISÃO OPERACIONAL / BUSINESS IMPACT
# ============================================================

def figura_10_matriz_decisoes_business_impact(dados):
    faixas_prob = dados["faixas_prob"]
    resumo_ensemble = dados["resumo_ensemble"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(6.3, 2.7),
        layout="constrained"
    )

    ax1, ax2 = axes

    # --------------------------------------------------------
    # Painel 1 - Composição percentual por faixa de probabilidade
    # --------------------------------------------------------

    if faixas_prob.empty or not {
        "faixa_prob_media",
        "classe_ensemble",
        "quantidade"
    }.issubset(faixas_prob.columns):

        preparar_eixo_vazio(ax1, "Composição por faixa")

    else:
        plot_df = faixas_prob.copy()

        plot_df["quantidade"] = pd.to_numeric(
            plot_df["quantidade"],
            errors="coerce"
        )

        plot_df = plot_df.dropna(subset=["quantidade"])

        tabela = (
            plot_df
            .groupby(["faixa_prob_media", "classe_ensemble"], dropna=False)
            .agg(quantidade=("quantidade", "sum"))
            .reset_index()
        )

        total_faixa = (
            tabela
            .groupby("faixa_prob_media")["quantidade"]
            .sum()
            .reset_index()
            .rename(columns={"quantidade": "total_faixa"})
        )

        tabela = tabela.merge(total_faixa, on="faixa_prob_media", how="left")

        tabela["percentual"] = tabela["quantidade"] / tabela["total_faixa"]

        pivot = tabela.pivot_table(
            index="faixa_prob_media",
            columns="classe_ensemble",
            values="percentual",
            aggfunc="sum",
            fill_value=0
        )

        pivot_qtd = tabela.pivot_table(
            index="faixa_prob_media",
            columns="classe_ensemble",
            values="quantidade",
            aggfunc="sum",
            fill_value=0
        )

        pivot = pivot.sort_index()
        pivot_qtd = pivot_qtd.reindex(pivot.index)

        cores = {
            0: "#BDBDBD",
            1: COR_AZUL
        }

        bottom = np.zeros(len(pivot))

        for classe in pivot.columns:
            valores = pivot[classe].values

            ax1.bar(
                pivot.index.astype(str),
                valores,
                bottom=bottom,
                label=f"Classe {classe}",
                color=cores.get(classe, COR_AZUL),
                edgecolor="white",
                linewidth=0.7
            )

            for i, v in enumerate(valores):
                if v >= 0.04:
                    ax1.text(
                        i,
                        bottom[i] + v / 2,
                        f"{v:.0%}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if classe == 1 else "black"
                    )

            bottom += valores

        totais_label = pivot_qtd.sum(axis=1)

        for i, total in enumerate(totais_label):
            ax1.text(
                i,
                1.025,
                f"n={int(total):,.0f}".replace(",", "."),
                ha="center",
                fontsize=7
            )

        ax1.set_ylim(0, 1.12)
        ax1.set_title("Composição das decisões por faixa", fontweight="bold")
        ax1.set_xlabel("Faixa de probabilidade média")
        ax1.set_ylabel("Participação dentro da faixa")
        ax1.tick_params(axis="x", rotation=30)
        ax1.legend(title="Decisão", frameon=False, loc="upper left")
        ax1.grid(False)
        aplicar_borda(ax1)

        exportar_trad(
            tabela[
                [
                    "faixa_prob_media",
                    "classe_ensemble",
                    "quantidade",
                    "total_faixa",
                    "percentual"
                ]
            ],
            "ml_figura_10_painel_composicao_faixa_decisao"
        )

    # --------------------------------------------------------
    # Painel 2 - Priorização operacional por votos
    # --------------------------------------------------------

    if resumo_ensemble.empty or not {
        "classe_ensemble",
        "votos",
        "quantidade",
        "prob_media"
    }.issubset(resumo_ensemble.columns):

        preparar_eixo_vazio(ax2, "Priorização operacional")

    else:
        plot_df = resumo_ensemble.copy()

        plot_df["quantidade"] = pd.to_numeric(
            plot_df["quantidade"],
            errors="coerce"
        )

        plot_df["prob_media"] = pd.to_numeric(
            plot_df["prob_media"],
            errors="coerce"
        )

        plot_df = plot_df.dropna(subset=["quantidade", "prob_media"])

        plot_df["impacto_esperado"] = (
            plot_df["quantidade"] * plot_df["prob_media"]
        )

        plot_df["grupo_decisao"] = (
            plot_df["votos"].astype(int).astype(str)
            + " votos | classe "
            + plot_df["classe_ensemble"].astype(int).astype(str)
        )

        plot_df = plot_df.sort_values(
            ["classe_ensemble", "votos"],
            ascending=[False, False]
        ).copy()

        x = np.arange(len(plot_df))

        barras = ax2.bar(
            x,
            plot_df["quantidade"],
            color=COR_LARANJA,
            alpha=0.85,
            label="Quantidade"
        )

        max_qtd = plot_df["quantidade"].max()

        for i, v in enumerate(plot_df["quantidade"]):
            ax2.text(
                i,
                v + max_qtd * 0.03,
                f"{int(v):,.0f}".replace(",", "."),
                ha="center",
                fontsize=7
            )

        ax2.set_ylim(0, max_qtd * 1.25)
        ax2.set_xticks(x)
        ax2.set_xticklabels(plot_df["grupo_decisao"], rotation=35, ha="right")
        ax2.set_title("Priorização por consenso dos modelos", fontweight="bold")
        ax2.set_xlabel("Grupo de decisão")
        ax2.set_ylabel("Quantidade de processos")
        ax2.grid(False)
        aplicar_borda(ax2)

        ax2b = ax2.twinx()

        ax2b.plot(
            x,
            plot_df["prob_media"],
            color=COR_AZUL,
            marker="o",
            linewidth=1.5,
            label="Probabilidade média"
        )

        max_prob = plot_df["prob_media"].max()

        ax2b.set_ylim(0, min(1.05, max_prob * 1.30))
        ax2b.set_ylabel("Probabilidade média")

        linhas1, labels1 = ax2.get_legend_handles_labels()
        linhas2, labels2 = ax2b.get_legend_handles_labels()

        ax2.legend(
            linhas1 + linhas2,
            labels1 + labels2,
            frameon=False,
            loc="upper right"
        )

        exportar_trad(
            plot_df[
                [
                    "classe_ensemble",
                    "votos",
                    "quantidade",
                    "prob_media",
                    "prob_mediana",
                    "prob_min",
                    "prob_max",
                    "impacto_esperado",
                    "grupo_decisao"
                ]
            ],
            "ml_figura_10_painel_priorizacao_operacional"
        )

    fig.suptitle(
        "Decisão operacional e impacto potencial",
        fontweight="bold",
        fontsize=11
    )

    return fig


# ============================================================
# EXECUÇÃO
# ============================================================

def main(exportar=True, mostrar=True):
    garantir_pastas()

    dados = carregar_dados()

    figuras = {
        # "ml_figura_2_comparacao_modelos":
        #     figura_2_comparacao_modelos(dados),

        # "ml_figura_3_matrizes_confusao_modelos":
        #     figura_3_matrizes_confusao_modelos(dados),

        # "ml_figura_4_precision_recall_ks":
        #     figura_4_precision_recall_ks(dados),

        # "ml_figura_5_aplicacao_final":
        #     figura_5_aplicacao_final(dados),

        # "ml_figura_6_importancia_features_modelo_final":
        #     figura_6_importancia_features_todos_modelos(dados),

        # "ml_figura_7_comparacao_modelos_predicao":
        #     figura_7_comparacao_modelos_predicao(dados),

        # "ml_figura_8_curva_calibracao":
        #     figura_8_curva_calibracao(dados),

        # "ml_figura_9_curva_gains_lift":
        #     figura_9_curva_gains_lift(dados),

        # "ml_figura_10_matriz_decisoes_business_impact":
        #     figura_10_matriz_decisoes_business_impact(dados),
    }



    figuras = {}

    # ===== FIGURA 6 (agora múltiplos gráficos) =====
    figs_f6 = figura_6_importancia_features_todos_modelos(dados)

    for i, fig in enumerate(figs_f6, start=1):
        nome = f"ml_figura_6_importancia_features_modelo_{i}"
        figuras[nome] = fig




    if exportar:
        for nome, fig in figuras.items():
            salvar_fig(fig, nome)

    if mostrar:
        plt.show()
    else:
        plt.close("all")

    print("✅ Gráficos gerados com sucesso!")
    print("✅ Figura 2: comparação de métricas e threshold.")
    print("✅ Figura 3: matrizes de confusão por modelo.")
    print("✅ Figura 4: curva Precision-Recall e curva KS.")
    print("✅ Figura 5: aplicação final.")
    print("✅ Figura 6: Pareto da importância das features.")
    print("✅ Figura 7: comparação das predições por modelo.")
    print("✅ Figura 8: curva de calibração.")
    print("✅ Figura 9: curva Gains / Lift.")
    print("✅ Figura 10: matriz de decisão e business impact.")
    print(f"Figuras: {CAMINHO_IMAGENS}")
    print(f"Tabelas transcritas: {CAMINHO_TRAD_DADOS}")

    return figuras


if __name__ == "__main__":
    figuras = main(exportar=True, mostrar=True)