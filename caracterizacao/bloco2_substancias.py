import math
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config_paths import CAMINHO_BRONZE, CAMINHO_IMAGENS, CAMINHO_SILVER, CAMINHO_TRAD_DADOS

# =========================================================
# CONFIGURAÇÕES
# =========================================================

ARQ_PROCESSOS = CAMINHO_BRONZE / "processo.parquet"
ARQ_PROCESSO_SUBSTANCIA = CAMINHO_BRONZE / "processosubstancia.parquet"
ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"
ARQ_EVENTOS = CAMINHO_BRONZE / "processoevento.parquet"
ARQ_CFEM = CAMINHO_SILVER / "cfem_raw.parquet"

TOP_N = 10

INTERVALOS_PADRAO = [
    (1995, 2000),
    (2001, 2005),
    (2006, 2010),
    (2011, 2015),
    (2016, 2020),
    (2021, 2025),
]

N_INTERVALOS_5ANOS = 4
N_COLS_INTERVALOS = 2

EVENTO_CONCESSAO_LAVRA = [400, 2132, 2611]

EVENTOS_RENUNCIA_DESISTENCIA = [
    795, 11, 150, 278, 351, 430, 612, 708,
    780, 838, 929, 1007, 1210, 2275, 2876,
]

EVENTOS_PESQUISA = {
    "renovacao_alvara": [275, 271, 272, 277],
    "prorrogacao_prazo_alvara": [324, 325, 326, 965],
    "suspensao_trabalhos_pesquisa": [219],
}


# =========================================================
# MAPAS
# =========================================================

MAP_REGIME = {
    1: "AUT/CON", 2: "AUT/CON", 14: "AUT/CON",
    3: "AUT/CON", 4: "AUT/CON", 9: "AUT/CON", 10: "AUT/CON",
    5: "PLG", 6: "PLG",
    13: "LINC", 7: "LINC",
    11: "EXT", 12: "EXT",
    15: "DISP", 8: "DISP",
}

MAP_FASE_NOME = {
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
    8: "Disponibilidade",
}

ORDEM_FASES = {
    1: 1, 2: 2, 14: 3, 3: 4, 4: 5, 9: 5, 10: 5,
    5: 1, 6: 2,
    13: 1, 7: 2,
    11: 1, 12: 2,
    15: 1, 8: 2,
}

TITULOS = {
    "PLG": "Permissão lavra garimpeira (PLG)",
    "EXT": "Regime de extração (EXT)",
    "LINC": "Regime de licenciamento (LINC)",
    "DISP": "Disponibilidade (DISP)",
    "AUT/CON": "Regime de autorização/concessão (AUT/CON)",
    "Req. Pesquisa": "Requerimento de pesquisa",
    "Aut. Pesquisa": "Autorização de pesquisa",
    "Dir. Requerer Lavra": "Direito de requerer lavra",
    "Req. Lavra": "Requerimento de lavra",
    "Concessão / Manifesto": "Concessão / Manifesto",
}


# =========================================================
# AGRUPAMENTO POR USO
# =========================================================

USO_CONSTRUCAO = [1, 5, 6, 7, 9, 13, 14, 17]
USO_INDUSTRIAL = [2, 8, 3, 11, 12, 21, 23]
USO_AGRICOLA = [4, 10, 24]
USO_ESPECIAL = [15, 16, 22, 18, 19, 20, 99, 9999]

MAP_USO_GRUPO = {
    **{i: "Construção civil" for i in USO_CONSTRUCAO},
    **{i: "Usos industriais" for i in USO_INDUSTRIAL},
    **{i: "Usos agrícolas" for i in USO_AGRICOLA},
    **{i: "Usos especiais" for i in USO_ESPECIAL},
}

CORES_USO = {
    "Usos industriais": "#4C78A8",  # cor principal
    "Construção civil": "#B5B5B5",  # azul claro mais sóbrio
    "Usos agrícolas": "#6DCF7E",    # verde suave, menos saturado
    "Usos especiais": "#B888DD",    # lilás mais neutro
    "Não informado": "#D3D3D3",     # cinza mais claro e limpo
}

COR_BORDA = "#7F7F7F"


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
    "legend.fontsize": 8,
})


# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================

def garantir_pasta_saida() -> None:
    CAMINHO_IMAGENS.mkdir(parents=True, exist_ok=True)


def validar_colunas(df: pd.DataFrame, colunas: list[str], nome_df: str) -> None:
    faltantes = [col for col in colunas if col not in df.columns]
    if faltantes:
        raise ValueError(f"{nome_df} não possui as colunas obrigatórias: {faltantes}")


def formatar_valor(v) -> str:
    if pd.isna(v):
        return "-"

    v = float(v)

    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M".replace(".", ",")

    if v >= 1_000:
        return f"{v / 1_000:.1f}k".replace(".", ",")

    return str(int(v))


def aplicar_borda(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COR_BORDA)
        spine.set_linewidth(0.8)


def preparar_eixo_vazio(ax, titulo: str = "Sem dados") -> None:
    ax.text(
        0.5,
        0.5,
        "Sem dados",
        transform=ax.transAxes,
        ha="center",
        va="center",
    )
    ax.set_title(titulo, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    aplicar_borda(ax)


def remover_grid(ax) -> None:
    ax.grid(False)
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)


def salvar_fig(fig, nome_base: str) -> None:
    garantir_pasta_saida()

    fig.savefig(
        CAMINHO_IMAGENS / f"{nome_base}.png",
        dpi=300,
        bbox_inches="tight",
    )



def cor_por_uso(series: pd.Series) -> pd.Series:
    return (
        series
        .fillna("Não informado")
        .map(CORES_USO)
        .fillna(CORES_USO["Não informado"])
    )


def adicionar_legenda_uso(ax) -> None:
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            color=cor,
            label=grupo,
        )
        for grupo, cor in CORES_USO.items()
    ]

    ax.legend(
        handles=handles,
        title="Uso",
        frameon=False,
        loc="lower right",
        fontsize=7,
        title_fontsize=8,
    )


def grupo_uso_predominante(x) -> str:
    if x is None or len(x) == 0:
        return "Não informado"

    serie = x["grupo_uso"] if isinstance(x, pd.DataFrame) and "grupo_uso" in x.columns else x
    moda = serie.dropna().mode()

    return moda.iloc[0] if not moda.empty else "Não informado"


def agregar_top_por_substancia(
    df: pd.DataFrame,
    col_qtd: str = "qtd",
    top_n: int = TOP_N,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["NMSubstancia", col_qtd, "grupo_uso"])

    return (
        df.groupby("NMSubstancia", as_index=False)
        .agg(
            **{
                col_qtd: (col_qtd, "sum"),
                "grupo_uso": ("grupo_uso", grupo_uso_predominante),
            }
        )
        .sort_values(col_qtd, ascending=False)
        .head(top_n)
        .sort_values(col_qtd, ascending=True)
    )


def calcular_curva_abc(
    df: pd.DataFrame,
    coluna: str = "NMSubstancia",
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[coluna, "qtd", "perc", "perc_acum", "classe_abc", "grupo_uso"]
        )

    abc = (
        df.groupby(coluna)
        .size()
        .reset_index(name="qtd")
        .sort_values("qtd", ascending=False)
    )

    total = abc["qtd"].sum()

    abc["perc"] = abc["qtd"] / total if total else 0
    abc["perc_acum"] = abc["perc"].cumsum()
    abc["classe_abc"] = "C"

    abc.loc[abc["perc_acum"] <= 0.80, "classe_abc"] = "A"
    abc.loc[
        (abc["perc_acum"] > 0.80) & (abc["perc_acum"] <= 0.95),
        "classe_abc",
    ] = "B"

    uso = (
        df.groupby(coluna)["grupo_uso"]
        .agg(grupo_uso_predominante)
        .reset_index(name="grupo_uso")
    )

    return abc.merge(uso, on=coluna, how="left")


def definir_intervalos_5anos(
    tabela: pd.DataFrame,
    intervalos: list[tuple[int, int]] | None = None,
    n_intervalos: int = N_INTERVALOS_5ANOS,
) -> list[tuple[int, int]]:
    if intervalos is not None:
        return intervalos

    if tabela.empty or "bloco_5_anos" not in tabela.columns:
        return []

    blocos = sorted(tabela["bloco_5_anos"].dropna().unique())
    blocos = blocos[-n_intervalos:]

    return [(int(b), int(b) + 4) for b in blocos]


def plot_barras_horizontais(
    ax,
    dados: pd.DataFrame,
    titulo: str,
    col_valor: str = "qtd",
    labelsize: int = 7,
) -> None:
    if dados.empty:
        preparar_eixo_vazio(ax, titulo)
        return

    dados = dados.sort_values(col_valor, ascending=True)

    ax.barh(
        dados["NMSubstancia"],
        dados[col_valor],
        color=cor_por_uso(dados["grupo_uso"]),
        edgecolor="none",
    )

    max_x = dados[col_valor].max()

    for i, v in enumerate(dados[col_valor]):
        ax.text(
            v + max_x * 0.02,
            i,
            formatar_valor(v),
            va="center",
            fontsize=labelsize,
        )

    ax.set_xlim(0, max_x * 1.25)
    ax.set_xticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(titulo, fontweight="bold")
    ax.tick_params(axis="y", labelsize=labelsize)

    remover_grid(ax)
    aplicar_borda(ax)

def mapear_uso_substancia_global(base_sub: pd.DataFrame) -> dict:
    uso_global = (
        base_sub.groupby(["NMSubstancia", "grupo_uso"])
        .size()
        .reset_index(name="qtd")
        .sort_values(["NMSubstancia", "qtd"], ascending=[True, False])
        .drop_duplicates("NMSubstancia")
    )

    return dict(zip(uso_global["NMSubstancia"], uso_global["grupo_uso"]))

# =========================================================
# CARGA DOS DADOS
# =========================================================

def carregar_dados():
    df_processo = pd.read_parquet(ARQ_PROCESSOS)
    df_proc_sub = pd.read_parquet(ARQ_PROCESSO_SUBSTANCIA)
    df_sub = pd.read_parquet(ARQ_SUBSTANCIA)
    df_ev = pd.read_parquet(ARQ_EVENTOS)

    for df in [df_processo, df_proc_sub, df_sub, df_ev]:
        df.columns = df.columns.str.strip()

    validar_colunas(
        df_processo,
        ["DSProcesso", "NRAnoProcesso", "BTAtivo", "IDFaseProcesso"],
        "processo.parquet",
    )

    validar_colunas(
        df_proc_sub,
        ["DSProcesso", "IDSubstancia", "IDTipoUsoSubstancia"],
        "processosubstancia.parquet",
    )

    validar_colunas(
        df_sub,
        ["IDSubstancia", "NMSubstancia"],
        "substancia.parquet",
    )

    validar_colunas(
        df_ev,
        ["DSProcesso", "IDEvento", "DTEvento"],
        "processoevento.parquet",
    )

    df_processo["IDFaseProcesso"] = pd.to_numeric(
        df_processo["IDFaseProcesso"],
        errors="coerce",
    )

    df_processo["NRAnoProcesso"] = pd.to_numeric(
        df_processo["NRAnoProcesso"],
        errors="coerce",
    )

    df_processo["regime"] = df_processo["IDFaseProcesso"].map(MAP_REGIME)
    df_processo["fase_nome"] = df_processo["IDFaseProcesso"].map(MAP_FASE_NOME)
    df_processo["ordem"] = df_processo["IDFaseProcesso"].map(ORDEM_FASES)

    df_processo = (
        df_processo[
            [
                "DSProcesso",
                "NRAnoProcesso",
                "BTAtivo",
                "IDFaseProcesso",
                "regime",
                "fase_nome",
                "ordem",
            ]
        ]
        .drop_duplicates()
    )

    df_proc_sub["IDSubstancia"] = pd.to_numeric(
        df_proc_sub["IDSubstancia"],
        errors="coerce",
    )

    df_proc_sub["IDTipoUsoSubstancia"] = pd.to_numeric(
        df_proc_sub["IDTipoUsoSubstancia"],
        errors="coerce",
    )

    df_proc_sub["id_sub_grupo"] = (df_proc_sub["IDSubstancia"] // 100) * 100

    df_proc_sub["grupo_uso"] = (
        df_proc_sub["IDTipoUsoSubstancia"]
        .map(MAP_USO_GRUPO)
        .fillna("Não informado")
    )

    df_sub["IDSubstancia"] = pd.to_numeric(
        df_sub["IDSubstancia"],
        errors="coerce",
    )

    df_sub["id_sub_grupo"] = (df_sub["IDSubstancia"] // 100) * 100

    mapa_sub = (
        df_sub.groupby("id_sub_grupo")["NMSubstancia"]
        .first()
        .to_dict()
    )

    df_ev["IDEvento"] = pd.to_numeric(df_ev["IDEvento"], errors="coerce")
    df_ev["DTEvento"] = pd.to_datetime(df_ev["DTEvento"], errors="coerce")
    df_ev["ano_evento"] = df_ev["DTEvento"].dt.year

    base_sub = (
        df_processo[df_processo["BTAtivo"] == "S"]
        .merge(
            df_proc_sub[
                [
                    "DSProcesso",
                    "id_sub_grupo",
                    "IDTipoUsoSubstancia",
                    "grupo_uso",
                ]
            ],
            on="DSProcesso",
            how="left",
        )
    )

    # primeiro garante o nome da substância
    base_sub["NMSubstancia"] = base_sub["id_sub_grupo"].map(mapa_sub)

    base_sub = base_sub.dropna(subset=["NMSubstancia"]).copy()

    # depois calcula uso predominante
    mapa_uso_global = mapear_uso_substancia_global(base_sub)

    # por fim aplica
    base_sub["grupo_uso"] = base_sub["NMSubstancia"].map(mapa_uso_global)

    return df_processo, base_sub, df_ev


# =========================================================
# GERAÇÃO DAS TABELAS
# =========================================================

def gerar_tabela_top(
    df: pd.DataFrame,
    grupos: list[str],
    top_n: int = TOP_N,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=grupos + ["qtd", "grupo_uso"])

    return (
        df.groupby(grupos, as_index=False)
        .agg(
            qtd=("NMSubstancia", "size"),
            grupo_uso=("grupo_uso", grupo_uso_predominante),
        )
        .sort_values(grupos[:-1] + ["qtd"], ascending=[True] * (len(grupos) - 1) + [False])
        .groupby(grupos[0])
        .head(top_n)
    )

def carregar_cfem(base_sub: pd.DataFrame) -> pd.DataFrame:
    df_cfem = pd.read_parquet(ARQ_CFEM)
    df_cfem.columns = df_cfem.columns.str.strip()

    validar_colunas(
        df_cfem,
        ["id_sub_grupo", "ano", "cfem"],
        "cfem_raw.parquet",
    )

    df_cfem["id_sub_grupo"] = pd.to_numeric(df_cfem["id_sub_grupo"], errors="coerce")
    df_cfem["ano"] = pd.to_numeric(df_cfem["ano"], errors="coerce")
    df_cfem["cfem"] = pd.to_numeric(df_cfem["cfem"], errors="coerce").fillna(0)

    mapa_sub = (
        base_sub[["id_sub_grupo", "NMSubstancia", "grupo_uso"]]
        .drop_duplicates("id_sub_grupo")
    )

    tab_cfem = (
        df_cfem.groupby("id_sub_grupo", as_index=False)
        .agg(cfem_total=("cfem", "sum"))
        .merge(mapa_sub, on="id_sub_grupo", how="inner")
        .sort_values("cfem_total", ascending=False)
    )

    return tab_cfem

def gerar_tabelas_bloco2(base_sub: pd.DataFrame, df_ev: pd.DataFrame) -> dict:
    tab_top10_regime = gerar_tabela_top(
        base_sub,
        ["regime", "NMSubstancia"],
        TOP_N,
    )

    base_autcon = base_sub[base_sub["regime"] == "AUT/CON"].copy()

    abc_fases = []

    for fase, df_fase in base_autcon.groupby("fase_nome"):
        abc = calcular_curva_abc(df_fase)
        abc["fase_nome"] = fase
        abc_fases.append(abc)

    tab_abc = (
        pd.concat(abc_fases, ignore_index=True)
        if abc_fases
        else pd.DataFrame()
    )

    tab_itens_a = (
        tab_abc[tab_abc["classe_abc"] == "A"].copy()
        if not tab_abc.empty
        else pd.DataFrame()
    )

    req = base_autcon[base_autcon["fase_nome"] == "Req. Pesquisa"].copy()
    req["bloco_5_anos"] = (req["NRAnoProcesso"] // 5) * 5

    tab_req_5anos = gerar_tabela_top(
        req,
        ["bloco_5_anos", "NMSubstancia"],
        TOP_N,
    )

    base_proc_sub = (
        base_sub[["DSProcesso", "regime", "NMSubstancia", "grupo_uso"]]
        .drop_duplicates()
    )

    tab_conc_5anos = gerar_tabela_evento_5anos(
        df_ev,
        base_proc_sub,
        EVENTO_CONCESSAO_LAVRA,
    )

    tab_ren_5anos = gerar_tabela_evento_5anos(
        df_ev,
        base_proc_sub,
        EVENTOS_RENUNCIA_DESISTENCIA,
    )

    tabs_eventos_pesquisa = {}

    for nome_evento, lista_eventos in EVENTOS_PESQUISA.items():
        ev = (
            df_ev[df_ev["IDEvento"].isin(lista_eventos)]
            .merge(base_proc_sub, on="DSProcesso", how="left")
        )

        ev = ev[ev["regime"] == "AUT/CON"].copy()

        tab = (
            ev.groupby("NMSubstancia", as_index=False)
            .agg(
                qtd=("NMSubstancia", "size"),
                grupo_uso=("grupo_uso", grupo_uso_predominante),
            )
            .sort_values("qtd", ascending=False)
        )

        tabs_eventos_pesquisa[nome_evento] = tab

    tab_cfem = carregar_cfem(base_sub)

    tab_freq_vs_cfem = cruzar_frequencia_vs_cfem(
        tab_abc,
        tab_cfem,
    )

    return {
        "top10_regime": tab_top10_regime,
        "abc_fases_autcon": tab_abc,
        "itens_A_abc_autcon": tab_itens_a,
        "top_req_5anos": tab_req_5anos,
        "top_concessao_5anos": tab_conc_5anos,
        "top_renuncia_5anos": tab_ren_5anos,
        "eventos_pesquisa": tabs_eventos_pesquisa,
        "cfem_substancias": tab_cfem,
        "freq_vs_cfem": tab_freq_vs_cfem,
    }

def cruzar_frequencia_vs_cfem(tab_abc, tab_cfem):
    freq = (
        tab_abc.groupby("NMSubstancia", as_index=False)
        .agg(qtd=("qtd", "sum"))
    )

    df = freq.merge(
        tab_cfem[["NMSubstancia", "cfem_total"]],
        on="NMSubstancia",
        how="inner",
    )

    return df

def gerar_tabela_evento_5anos(
    df_ev: pd.DataFrame,
    base_proc_sub: pd.DataFrame,
    eventos: list[int],
) -> pd.DataFrame:
    ev = (
        df_ev[df_ev["IDEvento"].isin(eventos)]
        .merge(base_proc_sub, on="DSProcesso", how="left")
    )

    ev = ev[ev["regime"] == "AUT/CON"].copy()
    ev["bloco_5_anos"] = (ev["ano_evento"] // 5) * 5

    return gerar_tabela_top(
        ev,
        ["bloco_5_anos", "NMSubstancia"],
        TOP_N,
    )


# =========================================================
# FIGURAS
# =========================================================

def fazer_figura_4_top10_substancias_regime(tab_top10_regime: pd.DataFrame):
    fig = plt.figure(figsize=(6.3, 6.4), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25])

    eixos = {
        "PLG": fig.add_subplot(gs[0, 0]),
        "EXT": fig.add_subplot(gs[0, 1]),
        "LINC": fig.add_subplot(gs[1, 0]),
        "AUT/CON": fig.add_subplot(gs[1, 1]),
    }

    tab_top10_regime["NMSubstancia"] = tab_top10_regime["NMSubstancia"].str.capitalize()

    for regime, ax in eixos.items():
        dados = tab_top10_regime[tab_top10_regime["regime"] == regime]
        plot_barras_horizontais(
            ax,
            dados,
            titulo=TITULOS.get(regime, regime),
        )

    adicionar_legenda_uso(list(eixos.values())[-1])

    return fig


def fazer_figura_5_abc_itens_a_por_fase(tab_itens_a: pd.DataFrame):
    fig = plt.figure(figsize=(6.3, 7.5), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25])

    eixos = {
        "Req. Pesquisa": fig.add_subplot(gs[0, 0]),
        "Aut. Pesquisa": fig.add_subplot(gs[0, 1]),
        "Req. Lavra": fig.add_subplot(gs[1, 0]),
        "Concessão / Manifesto": fig.add_subplot(gs[1, 1]),
    }
    tab_itens_a["NMSubstancia"] = tab_itens_a["NMSubstancia"].str.capitalize()
    for fase, ax in eixos.items():
        dados = tab_itens_a[tab_itens_a["fase_nome"] == fase] if not tab_itens_a.empty else pd.DataFrame()
        plot_barras_horizontais(
            ax,
            dados,
            titulo=TITULOS.get(fase, fase),
        )

    adicionar_legenda_uso(list(eixos.values())[-1])

    fig.suptitle(
        "Itens A da Curva ABC por fase - AUT/CON",
        fontweight="bold",
        fontsize=10,
    )

    return fig


def fazer_figura_top_intervalos(
    tabela: pd.DataFrame,
    titulo: str,
    intervalos: list[tuple[int, int]] | None = None,
    n_intervalos: int = N_INTERVALOS_5ANOS,
    ncols: int = N_COLS_INTERVALOS,
    nome_col: str = "qtd",
):
    intervalos = definir_intervalos_5anos(
        tabela,
        intervalos=intervalos,
        n_intervalos=n_intervalos,
    )

    if not intervalos:
        fig, ax = plt.subplots(figsize=(6.3, 2.5), layout="constrained")
        preparar_eixo_vazio(ax, titulo)
        return fig

    n = len(intervalos)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.3, 2.7 * nrows),
        layout="constrained",
    )

    axes = [axes] if n == 1 else list(pd.Series(axes.flatten()))

    for ax, (inicio, fim) in zip(axes, intervalos):
        d = tabela[
            (tabela["bloco_5_anos"] >= inicio)
            & (tabela["bloco_5_anos"] <= fim)
        ].copy()

        d = agregar_top_por_substancia(
            d,
            col_qtd=nome_col,
            top_n=TOP_N,
        )

        plot_barras_horizontais(
            ax,
            d,
            titulo=f"{inicio}-{fim}",
            col_valor=nome_col,
        )

    for ax in axes[len(intervalos):]:
        ax.axis("off")

    adicionar_legenda_uso(axes[min(len(intervalos), len(axes)) - 1])

    fig.suptitle(
        titulo,
        fontweight="bold",
        fontsize=10,
    )

    return fig


def fazer_figura_eventos_pesquisa_agg(tabs_eventos_pesquisa: dict):
    fig, ax = plt.subplots(figsize=(6.3, 3.4), layout="constrained")

    df_renov = tabs_eventos_pesquisa.get("renovacao_alvara", pd.DataFrame())
    df_pror = tabs_eventos_pesquisa.get("prorrogacao_prazo_alvara", pd.DataFrame())

    df = pd.concat([df_renov, df_pror], ignore_index=True)

    dados = agregar_top_por_substancia(
        df,
        col_qtd="qtd",
        top_n=12,
    )

    plot_barras_horizontais(
        ax,
        dados,
        titulo="Substâncias com mais eventos de pesquisa - renovação + prorrogação - AUT/CON",
        labelsize=8,
    )

    adicionar_legenda_uso(ax)

    return fig

def fazer_figura_cfem_ranking(tab_cfem):
    fig, ax = plt.subplots(figsize=(6.3, 3.5), layout="constrained")

    dados = tab_cfem.head(10).sort_values("cfem_total", ascending=True)

    dados["NMSubstancia"] = dados["NMSubstancia"].str.capitalize()

    ax.barh(
        dados["NMSubstancia"],
        dados["cfem_total"],
        color=cor_por_uso(dados["grupo_uso"]),
        edgecolor="none",
    )

    max_x = dados["cfem_total"].max()

    for i, v in enumerate(dados["cfem_total"]):
        ax.text(
            v + max_x * 0.02,
            i,
            formatar_valor(v),
            va="center",
            fontsize=8,
        )

    ax.set_title("Substâncias mais relevantes por CFEM", fontweight="bold")
    ax.set_xticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")

    remover_grid(ax)
    aplicar_borda(ax)
    adicionar_legenda_uso(ax)

    return fig

# =========================================================
# EXPORTAÇÃO DAS TABELAS PARA TRADUÇÃO DOS GRÁFICOS
# =========================================================

def garantir_pasta_trad_dados() -> None:
    CAMINHO_TRAD_DADOS.mkdir(parents=True, exist_ok=True)


def exportar_tabelas(tabelas: dict) -> None:
    garantir_pasta_trad_dados()

    for nome, tabela in tabelas.items():

        # Caso especial: dicionário de eventos de pesquisa
        if isinstance(tabela, dict):
            for subnome, subtabela in tabela.items():
                if subtabela is not None and not subtabela.empty:
                    subtabela = subtabela.copy()
                    subtabela["grupo_tabela"] = nome
                    subtabela["evento"] = subnome

                    subtabela.to_parquet(
                        CAMINHO_TRAD_DADOS / f"bloco2_{nome}_{subnome}.parquet",
                        index=False
                    )

        # Demais tabelas
        else:
            if tabela is not None and not tabela.empty:
                tabela = tabela.copy()
                tabela["grupo_tabela"] = nome

                tabela.to_parquet(
                    CAMINHO_TRAD_DADOS / f"bloco2_{nome}.parquet",
                    index=False
                )

def fazer_figura_freq_vs_cfem(df):
    fig, ax = plt.subplots(figsize=(6.3, 3.5), layout="constrained")

    if df.empty:
        preparar_eixo_vazio(ax, "Frequência vs CFEM")
        return fig

    df = df.copy()

    # ✅ remover zeros (IMPORTANTE para log)
    df = df[(df["qtd"] > 0) & (df["cfem_total"] > 0)]

    # ✅ converter milhares → bilhões
    df["cfem_total"] = df["cfem_total"] / 1_000_000

    ax.scatter(
        df["qtd"],
        df["cfem_total"],
        color="#4C78A8",
        alpha=0.7,
    )

    # ✅ escala log
    ax.set_xscale("log")
    ax.set_yscale("log")

    # labels
    # ✅ selecionar top 10 por CFEM
    df["score"] = df["qtd"] * (df["cfem_total"] ** 5)
    top_labels = df.nlargest(5, "score")

    for _, row in top_labels.iterrows():
        ax.text(
            row["qtd"],
            row["cfem_total"],
            row["NMSubstancia"],
            fontsize=6,
        )

    # ✅ rótulos corrigidos
    ax.set_xlabel("Frequência nos processos (escala log)")
    ax.set_ylabel("CFEM total (R$ bilhões, escala log)")

    ax.set_title(
        "Frequência vs relevância econômica",
        fontweight="bold"
    )

    remover_grid(ax)
    aplicar_borda(ax)

    return fig

# =========================================================
# EXECUÇÃO
# =========================================================

def main(exportar: bool = True, mostrar: bool = True) -> dict:
    garantir_pasta_saida()

    _, base_sub, df_ev = carregar_dados()
    tabelas = gerar_tabelas_bloco2(base_sub, df_ev)

    figuras = {
        "figura_4_top10_substancias_regime": fazer_figura_4_top10_substancias_regime(
            tabelas["top10_regime"]
        ),
        "figura_5_itens_A_abc_por_fase_autcon": fazer_figura_5_abc_itens_a_por_fase(
            tabelas["itens_A_abc_autcon"]
        ),
        "figura_6a_top_req_pesquisa_intervalos": fazer_figura_top_intervalos(
            tabelas["top_req_5anos"],
            "Top substâncias em requerimentos de pesquisa por intervalos",
            intervalos=INTERVALOS_PADRAO,
        ),
        "figura_6b_top_concessao_lavra_intervalos": fazer_figura_top_intervalos(
            tabelas["top_concessao_5anos"],
            "Top substâncias com concessão de lavra por intervalos",
            intervalos=INTERVALOS_PADRAO,
        ),
        "figura_6c_top_renuncia_desistencia_intervalos": fazer_figura_top_intervalos(
            tabelas["top_renuncia_5anos"],
            "Top substâncias com renúncia/desistência por intervalos",
            intervalos=INTERVALOS_PADRAO,
        ),
        "figura_7_eventos_pesquisa_agg": fazer_figura_eventos_pesquisa_agg(
            tabelas["eventos_pesquisa"]
        ),
        "figura_8_cfem_ranking": fazer_figura_cfem_ranking(
            tabelas["cfem_substancias"]
        ),

        "figura_9_freq_vs_cfem": fazer_figura_freq_vs_cfem(
            tabelas["freq_vs_cfem"]
        ),
    }

    if exportar:
        exportar_tabelas(tabelas)

        for nome, fig in figuras.items():
            salvar_fig(fig, nome)

    if mostrar:
        plt.show()
    else:
        plt.close("all")

    print("✅ Bloco 2 - Substâncias finalizado com sucesso!")

    return tabelas


if __name__ == "__main__":
    tabelas = main(exportar=True, mostrar=True)