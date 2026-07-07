import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from config_paths import CAMINHO_BRONZE, CAMINHO_IMAGENS, CAMINHO_TRAD_DADOS

# =========================================================
# CONSTANTES
# =========================================================
ARQ_PROCESSOS = CAMINHO_BRONZE / "processo.parquet"

EVENTOS_INICIO_LAVRA = [405, 1198, 1245, 2138]
EVENTOS_RENUNCIA_DESISTENCIA = [2166, 2170, 2174, 2160]
EVENTOS_RFP_POST = [290, 794]
EVENTOS_RFP_NEG = [795]

EVENTO_REQ_PESQ = [100, 104]
EVENTO_ALVARA = [176, 321, 322, 323, 964, 201]
EVENTO_REQ_LAVRA = [291, 681, 317, 318]
EVENTO_CONCESSAO_LAVRA = [400, 2132, 2611]

EVENTO_FRACASSO = [795, 11, 150, 278, 351, 430, 612, 708, 780, 838, 929, 1007, 1210, 2275, 2876]

EVENTOS = {
    "alvara_renovacao": [275, 271, 272, 277],
    "prorrogacao_prazo_alvara": [324, 325, 326, 965],
    "suspensao_trabalhos_pesquisa": [219],
    "renuncia_desistencia": [2166, 2170, 2174, 2160],
    "concessao_lavra": [1398],
    "inicio_lavra": [405, 1198, 1245, 2138],
}

TEMPOS_ANM = {
    "tempo_analise_requerimento_pesquisa": ([100, 104], [176, 321, 322, 323, 964, 201]),
    "tempo_analise_relatorio_final": ([290, 794, 795], [291, 681, 317, 318]),
    "tempo_analise_requerimento_lavra": ([350], [2106, 1054, 682]),
}

TEMPOS_EMPRESA = {
    "tempo_execucao_pesquisa": ([176, 321, 322, 323, 964, 201], [290, 794]),
    "tempo_elaboracao_requerimento_lavra": ([291, 681, 317, 318], [350]),
    "tempo_diligenciamento_ambiental": ([2106, 1054], [1398]),
}

# =========================================================
# MAPAS
# =========================================================
map_regime = {
    1: "AUT/CON", 2: "AUT/CON", 14: "AUT/CON",
    3: "AUT/CON", 4: "AUT/CON", 9: "AUT/CON", 10: "AUT/CON",
    5: "PLG", 6: "PLG",
    13: "LINC", 7: "LINC",
    11: "EXT", 12: "EXT",
    15: "DISP", 8: "DISP"
}

map_fase_nome = {
    1: "Req. Pesquisa",
    2: "Aut. Pesquisa",
    14: "Dir. Requerer Lavra",
    3: "Req. Lavra",
    4: "Concessão / Manifesto",
    9: "Concessão / Manifesto",
    10: "Concessão / Manifesto",
    5: "Req. PLG",
    6: "PLG",
    13: "Req. Licenciamento",
    7: "Licenciamento",
    11: "Req. Extração",
    12: "Registro Extração",
    15: "Apto Disponibilidade",
    8: "Disponibilidade"
}

ordem_fases = {
    1: 1, 2: 2, 14: 3, 3: 4, 4: 5, 9: 5, 10: 5,
    5: 1, 6: 2,
    13: 1, 7: 2,
    11: 1, 12: 2,
    15: 1, 8: 2
}

REGIMES = ["AUT/CON", "PLG", "LINC", "EXT", "DISP"]

TITULOS = {
    "PLG" : "Permissão lavra garimpeira (PLG)",
    "EXT" : "Regime de extração (EXT)",
    "LINC" : "Regime de licenciamento (LINC)",
    "DISP" : "Disponibilidade (DISP)",
    "AUT/CON" : "Regime de autorização/concessão (AUT/CON)"
}



# =========================================================
# ESTILO
# =========================================================
sns.set_theme(style="white")

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9
})

# azul principal + cinza
COR_ATIVO = "#4C78A8"
COR_INATIVO = "#C9CED6"
COR_BARRA = "#4C78A8"
COR_BORDA = "#7F7F7F"
COR_GRID = "#E6E6E6"

# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================
def formatar_valor(v):
    v = float(v)

    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M".replace(".", ",")
    elif v >= 1_000:
        return f"{v / 1_000:.1f}k".replace(".", ",")
    else:
        return str(int(v))
    
def salvar_fig(fig, nome):
    caminho = CAMINHO_IMAGENS / f"{nome}.png"
    fig.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight"
    )

def aplicar_borda(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COR_BORDA)
        spine.set_linewidth(0.8)

def ajustar_grid_barras(ax):
    ax.grid(False)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=COR_GRID, linewidth=0.6)

def carregar_dados():
    df = pd.read_parquet(ARQ_PROCESSOS)

    df["IDFaseProcesso"] = pd.to_numeric(df["IDFaseProcesso"], errors="coerce")
    df["NRAnoProcesso"] = pd.to_numeric(df["NRAnoProcesso"], errors="coerce")

    df["regime"] = df["IDFaseProcesso"].map(map_regime)
    df["fase_nome"] = df["IDFaseProcesso"].map(map_fase_nome)
    df["ordem"] = df["IDFaseProcesso"].map(ordem_fases)

    df = df[
        ["DSProcesso", "NRAnoProcesso", "BTAtivo", "IDFaseProcesso", "regime", "fase_nome", "ordem"]
    ].drop_duplicates()

    return df

def preparar_series_temporais_autcon(df_processo):
    import pandas as pd
    from config_paths import CAMINHO_BRONZE

    df_ev = pd.read_parquet(CAMINHO_BRONZE / "processoevento.parquet")

    # conversões
    df_ev["IDEvento"] = pd.to_numeric(df_ev["IDEvento"], errors="coerce")
    df_ev["DTEvento"] = pd.to_datetime(df_ev["DTEvento"], errors="coerce")
    df_ev["ano_evento"] = df_ev["DTEvento"].dt.year

    # ----------------------------------------
    # 1) REQUERIMENTO DE PESQUISA
    # ----------------------------------------
    req_pesq = (
        df_ev[df_ev["IDEvento"].isin(EVENTO_REQ_PESQ)]
        .merge(
            df_processo[["DSProcesso", "regime"]],
            on="DSProcesso",
            how="left"
        )
    )

    req_pesq = (
        req_pesq[req_pesq["regime"] == "AUT/CON"]
        .groupby("ano_evento")
        .size()
        .rename("req_pesquisa")
    )

    # ----------------------------------------
    # 2) ALVARA DE PESQUISA
    # ----------------------------------------
    alvara = (
        df_ev[df_ev["IDEvento"].isin(EVENTO_ALVARA)]
        .merge(
            df_processo[["DSProcesso", "regime"]],
            on="DSProcesso",
            how="left"
        )
    )

    alvara = (
        alvara[alvara["regime"] == "AUT/CON"]
        .groupby("ano_evento")
        .size()
        .rename("alvara_pesquisa")
    )

    # ----------------------------------------
    # 3) REQUERIMENTO DE LAVRA
    # ----------------------------------------
    req_lavra = (
        df_ev[df_ev["IDEvento"].isin(EVENTO_REQ_LAVRA)]
        .merge(
            df_processo[["DSProcesso", "regime"]],
            on="DSProcesso",
            how="left"
        )
    )

    req_lavra = (
        req_lavra[req_lavra["regime"] == "AUT/CON"]
        .groupby("ano_evento")
        .size()
        .rename("req_lavra")
    )

    # ----------------------------------------
    # 4) CONCESSÃO DE LAVRA
    # ----------------------------------------
    con_lavra = (
        df_ev[df_ev["IDEvento"].isin(EVENTO_CONCESSAO_LAVRA)]
        .merge(
            df_processo[["DSProcesso", "regime"]],
            on="DSProcesso",
            how="left"
        )
    )

    con_lavra = (
        con_lavra[con_lavra["regime"] == "AUT/CON"]
        .groupby("ano_evento")
        .size()
        .rename("concessao")
    )

    # ----------------------------------------
    # 5) EVENTO NEGATIVO
    # ----------------------------------------
    fracasso = (
        df_ev[df_ev["IDEvento"].isin(EVENTO_FRACASSO)]
        .merge(
            df_processo[["DSProcesso", "regime"]],
            on="DSProcesso",
            how="left"
        )
    )

    fracasso = (
        fracasso[fracasso["regime"] == "AUT/CON"]
        .groupby("ano_evento")
        .size()
        .rename("fracasso")
    )

    # ----------------------------------------
    # juntar tudo
    # ----------------------------------------
    df_temp = pd.concat([req_pesq, alvara, req_lavra, con_lavra, fracasso], axis=1).fillna(0)
    df_temp = df_temp.sort_index()
    df_temp.index.name = "ano"

    return df_temp

# =========================================================
# FIGURA 1
# =========================================================
def fazer_figura_1(df):
    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(6.3, 2),
        gridspec_kw={"width_ratios": [1, 1.5]},
        layout="constrained"
    )

    # ---------------------------------
    # ax1 - pizza
    # ---------------------------------
    status = df["BTAtivo"].value_counts().reindex(["N", "S"], fill_value=0)

    ax1.pie(
        status.values,
        labels=["Inativo", "Ativo"],
        colors=[COR_INATIVO, COR_ATIVO],
        autopct="%1.1f%%",
        wedgeprops={"width": 0.5, "edgecolor": "white"},
        textprops={"fontsize": 8}
    )
    ax1.set_title("Status dos processos", fontweight="bold")
    aplicar_borda(ax1)

    # ---------------------------------
    # ax2 - barras simples (apenas ativos)
    # ---------------------------------
    ativos = (
        df[df["BTAtivo"] == "S"]
        .groupby("regime")["DSProcesso"]
        .count()
        .reindex(REGIMES, fill_value=0)
    )

    x = range(len(ativos))

    ax2.bar(
        x,
        ativos.values,
        color=COR_ATIVO,
        edgecolor="none",
        linewidth=0,
        width=0.7,
        zorder=3
    )

    # rótulos
    max_y = ativos.max()

    for i, v in enumerate(ativos.values):
        if v > 0:
            ax2.text(i, v + max_y * 0.02, formatar_valor(v),
                    ha="center", va="bottom", fontsize=9)

    # espaço no topo (evita corte)
    ax2.set_ylim(0, max_y * 1.15)

    # eixo x
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(ativos.index)

    ax2.set_title("Processos ativos por regime", fontweight="bold")
    ax2.set_xlabel("")
    ax2.set_ylabel("")
    ax2.set_yticks([])

    ajustar_grid_barras(ax2)
    aplicar_borda(ax2)

    return fig 

# =========================================================
# FIGURA 2
# =========================================================
def plotar_fases_regime(ax, df, regime):
    base = df[(df["BTAtivo"] == "S") & (df["regime"] == regime)].copy()

    resumo = (
        base.groupby(["ordem", "fase_nome"])["DSProcesso"]
        .count()
        .reset_index(name="qtd")
        .sort_values(["ordem", "fase_nome"])
    )

    if resumo.empty:
        ax.text(
            0.5, 0.5, "Sem dados",
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=9, color="gray"
        )
        ax.set_title(regime, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        aplicar_borda(ax)
        return

    ax.bar(
        resumo["fase_nome"],
        resumo["qtd"],
        color=COR_BARRA,
        edgecolor="none",
        linewidth=0,
        width=0.4, # largura da barra
        zorder=3
    )
    
    ax.set_xlim(-0.5, len(resumo) - 0.5) # corrige espaçamento lateral

    max_y = resumo["qtd"].max()
    ax.set_ylim(0, max_y * 1.15)

    for i, v in enumerate(resumo["qtd"]):
        ax.text(i, v, formatar_valor(v), ha="center", va="bottom", fontsize=8)

    ax.set_title(TITULOS.get(regime, regime), fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8)

    ajustar_grid_barras(ax)
    aplicar_borda(ax)


def fazer_figura_2(df):
    fig = plt.figure(figsize=(6.3, 4.7), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.15])

    ax_plg = fig.add_subplot(gs[0, 0])
    ax_ext = fig.add_subplot(gs[0, 1])
    ax_linc = fig.add_subplot(gs[1, 0])
    ax_disp = fig.add_subplot(gs[1, 1])
    ax_autcon = fig.add_subplot(gs[2, :])

    plotar_fases_regime(ax_plg, df, "PLG")
    plotar_fases_regime(ax_ext, df, "EXT")
    plotar_fases_regime(ax_linc, df, "LINC")
    plotar_fases_regime(ax_disp, df, "DISP")
    plotar_fases_regime(ax_autcon, df, "AUT/CON")

    return fig


# =========================================================
# FIGURA 3
# =========================================================


def formatar_eixo_k(x, pos):
    if x >= 1_000:
        return f"{x/1000:.1f}k".replace(".", ",")
    else:
        return str(int(x))


def fazer_figura_3(df_temp):
    fig, ax = plt.subplots(figsize=(6.3, 2), layout="constrained")

    # linhas (sem marker)
    ax.plot(df_temp.index, df_temp["req_pesquisa"],
            color="#4ED983", linewidth=1.2, label="Req. pesquisa")

    ax.plot(df_temp.index, df_temp["alvara_pesquisa"],
            color="#CDD94E", linewidth=1.2, label="Alvará")

    ax.plot(df_temp.index, df_temp["req_lavra"],
            color="#D9A14E", linewidth=1.2, label="Req. lavra" ) # linestyle="--"

    ax.plot(df_temp.index, df_temp["concessao"],
            color="#D94E4E", linewidth=1.2, label="Concessão")
    
    ax.plot(df_temp.index, df_temp["fracasso"],
            color="#BDB4B4", linewidth=1.2, label="Fracasso")


    # título e eixos
    ax.set_title("Dinâmica de entrada e saída - regime AUT/CON", fontweight="bold")
    ax.set_xlabel("Ano")
    ax.set_ylabel("Processos")

    # Intervalo de corte
    ax.set_xlim(1960, 2025) 

    # ✅ formatação eixo Y
    ax.yaxis.set_major_formatter(FuncFormatter(formatar_eixo_k))

    # ✅ remover grid completamente
    ax.grid(False)

    # manter borda padrão
    aplicar_borda(ax)

    # legenda limpa
    ax.legend(frameon=False)

    return fig

# =========================================================
# TABELAS PARA TRADUÇÃO DOS GRÁFICOS
# =========================================================

def exportar_tabela_figura_1(df):
    # Pizza: status dos processos
    status = (
        df["BTAtivo"]
        .value_counts()
        .reindex(["N", "S"], fill_value=0)
        .rename_axis("codigo_status")
        .reset_index(name="quantidade")
    )

    status["status"] = status["codigo_status"].map({
        "N": "Inativo",
        "S": "Ativo"
    })

    total = status["quantidade"].sum()
    status["percentual"] = status["quantidade"] / total * 100
    status["figura"] = "Figura 1"
    status["painel"] = "Status dos processos"

    status = status[
        ["figura", "painel", "status", "codigo_status", "quantidade", "percentual"]
    ]

    status.to_parquet(
        CAMINHO_TRAD_DADOS / "bloco1_fig1_status_processos.parquet",
        index=False
    )

    # Barras: processos ativos por regime
    ativos = (
        df[df["BTAtivo"] == "S"]
        .groupby("regime")["DSProcesso"]
        .count()
        .reindex(REGIMES, fill_value=0)
        .rename_axis("regime")
        .reset_index(name="quantidade")
    )

    ativos["figura"] = "Figura 1"
    ativos["painel"] = "Processos ativos por regime"

    ativos = ativos[
        ["figura", "painel", "regime", "quantidade"]
    ]

    ativos.to_parquet(
        CAMINHO_TRAD_DADOS / "bloco1_fig1_processos_ativos_regime.parquet",
        index=False
    )


def exportar_tabela_figura_2(df):
    tabelas = []

    for regime in REGIMES:
        base = df[
            (df["BTAtivo"] == "S") &
            (df["regime"] == regime)
        ].copy()

        resumo = (
            base.groupby(["regime", "ordem", "fase_nome"])["DSProcesso"]
            .count()
            .reset_index(name="quantidade")
            .sort_values(["regime", "ordem", "fase_nome"])
        )

        resumo["titulo_painel"] = TITULOS.get(regime, regime)
        resumo["figura"] = "Figura 2"

        tabelas.append(resumo)

    tabela_figura_2 = pd.concat(tabelas, ignore_index=True)

    tabela_figura_2 = tabela_figura_2[
        ["figura", "regime", "titulo_painel", "ordem", "fase_nome", "quantidade"]
    ]

    tabela_figura_2.to_parquet(
        CAMINHO_TRAD_DADOS / "bloco1_fig2_fases_por_regime.parquet",
        index=False
    )


def exportar_tabela_figura_3(df_temp):
    tabela_figura_3 = df_temp.reset_index()

    tabela_figura_3 = tabela_figura_3.rename(columns={
        "ano": "ano",
        "req_pesquisa": "requerimento_pesquisa",
        "alvara_pesquisa": "alvara_pesquisa",
        "req_lavra": "requerimento_lavra",
        "concessao": "concessao_lavra",
        "fracasso": "eventos_fracasso"
    })

    tabela_figura_3["figura"] = "Figura 3"
    tabela_figura_3["painel"] = "Dinâmica de entrada e saída - regime AUT/CON"

    tabela_figura_3 = tabela_figura_3[
        [
            "figura",
            "painel",
            "ano",
            "requerimento_pesquisa",
            "alvara_pesquisa",
            "requerimento_lavra",
            "concessao_lavra",
            "eventos_fracasso"
        ]
    ]

    tabela_figura_3.to_parquet(
        CAMINHO_TRAD_DADOS / "bloco1_fig3_dinamica_autcon.parquet",
        index=False
    )

# =========================================================
# EXECUÇÃO
# =========================================================
CAMINHO_IMAGENS.mkdir(parents=True, exist_ok=True)

df_processo = carregar_dados()

# FIGURA 1
fig1 = fazer_figura_1(df_processo)
exportar_tabela_figura_1(df_processo)

salvar_fig(fig1, "figura_1_status_processos_regime")
plt.show()


# FIGURA 2
fig2 = fazer_figura_2(df_processo)
exportar_tabela_figura_2(df_processo)

salvar_fig(fig2, "figura_2_fases_processos_regime")
plt.show()


# FIGURA 3
df_temp = preparar_series_temporais_autcon(df_processo)

fig3 = fazer_figura_3(df_temp)
exportar_tabela_figura_3(df_temp)

salvar_fig(fig3, "figura_3_dinamica_autcon")
plt.show()