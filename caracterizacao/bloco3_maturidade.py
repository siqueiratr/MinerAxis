import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config_paths import CAMINHO_BRONZE, CAMINHO_IMAGENS, CAMINHO_SILVER, CAMINHO_TRAD_DADOS


# =========================================================
# CONFIGURAÇÕES
# =========================================================

ARQ_PROCESSOS = CAMINHO_BRONZE / "processo.parquet"
ARQ_EVENTOS = CAMINHO_BRONZE / "processoevento.parquet"
ARQ_PROCESSO_SUBSTANCIA = CAMINHO_BRONZE / "processosubstancia.parquet"
ARQ_SUBSTANCIA = CAMINHO_BRONZE / "substancia.parquet"
ARQ_CFEM = CAMINHO_SILVER / "cfem_raw.parquet"

TOP_N_SUBSTANCIAS_CFEM = 10

PERIODOS_10_ANOS = [
    (1985, 1994),
    (1995, 2004),
    (2005, 2014),
    (2015, 2025),
]

BLOCOS_5_ANOS_LINHA = [
    (1985, 1989),
    (1990, 1994),
    (1995, 1999),
    (2000, 2004),
    (2005, 2009),
    (2010, 2014),
    (2015, 2019),
    (2020, 2025),
]


# =========================================================
# EVENTOS
# =========================================================

EVENTO_REQ_PESQ = [100, 104]
EVENTO_ALVARA = [176, 321, 322, 323, 964, 201]
EVENTO_RFP = [290, 794]
EVENTO_REQ_LAVRA = [291, 681, 317, 318]
EVENTO_PROTOCOLO_REQ_LAVRA = [350]
EVENTO_PAE_ANALISADO_EXIG_AMB = [2106, 1054, 682]
EVENTO_PUBLICACAO_CONCESSAO = [1398]

EVENTOS_RENUNCIA_DESISTENCIA = [
    795, 11, 150, 278, 351, 430, 612, 708,
    780, 838, 929, 1007, 1210, 2275, 2876,
]

TEMPOS_ANM = {
    "Req. pesquisa": (EVENTO_REQ_PESQ, EVENTO_ALVARA),
    "RFP ": (EVENTO_RFP, EVENTO_REQ_LAVRA),
    "Req. lavra": (EVENTO_PROTOCOLO_REQ_LAVRA, EVENTO_PAE_ANALISADO_EXIG_AMB),
    "Portaria": (EVENTO_PAE_ANALISADO_EXIG_AMB, EVENTO_PUBLICACAO_CONCESSAO),
}

TEMPOS_EMPRESA = {
    "Exe. pesquisa": (EVENTO_ALVARA, EVENTO_RFP),
    "Obt. lincença": ([2106, 1054], EVENTO_PUBLICACAO_CONCESSAO),
}

PERMANENCIA_FASES = {
    "Req. pesquisa": (EVENTO_REQ_PESQ, EVENTO_ALVARA),
    "Alvará pesquisa": (EVENTO_ALVARA, EVENTO_PROTOCOLO_REQ_LAVRA),
    "Req. lavra": (EVENTO_PROTOCOLO_REQ_LAVRA, EVENTO_PAE_ANALISADO_EXIG_AMB),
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


# =========================================================
# ESTILO
# =========================================================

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


# =========================================================
# AUXILIARES
# =========================================================

def garantir_pasta_saida():
    CAMINHO_IMAGENS.mkdir(parents=True, exist_ok=True)


def garantir_pasta_trad_dados():
    CAMINHO_TRAD_DADOS.mkdir(parents=True, exist_ok=True)


def aplicar_borda(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COR_BORDA)
        spine.set_linewidth(0.8)


def salvar_fig(fig, nome_base):
    garantir_pasta_saida()

    fig.savefig(
        CAMINHO_IMAGENS / f"{nome_base}.png",
        dpi=300,
        bbox_inches="tight",
    )


def validar_colunas(df, colunas, nome_df):
    faltantes = [c for c in colunas if c not in df.columns]
    if faltantes:
        raise ValueError(f"{nome_df} não possui as colunas obrigatórias: {faltantes}")


def classificar_periodo(ano, tipo="boxplot"):
    if pd.isna(ano):
        return None

    periodos = PERIODOS_10_ANOS if tipo == "boxplot" else BLOCOS_5_ANOS_LINHA

    for inicio, fim in periodos:
        if inicio <= ano <= fim:
            return f"{inicio}-{fim}"

    return None


def ordem_periodos(tipo="boxplot"):
    periodos = PERIODOS_10_ANOS if tipo == "boxplot" else BLOCOS_5_ANOS_LINHA
    return [f"{inicio}-{fim}" for inicio, fim in periodos]


def preparar_eixo_vazio(ax, titulo="Sem dados"):
    ax.text(
        0.5,
        0.5,
        "Sem dados",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    ax.set_title(titulo, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    aplicar_borda(ax)


# =========================================================
# CARGA
# =========================================================

def carregar_dados():
    df_proc = pd.read_parquet(ARQ_PROCESSOS)
    df_ev = pd.read_parquet(ARQ_EVENTOS)
    df_proc_sub = pd.read_parquet(ARQ_PROCESSO_SUBSTANCIA)
    df_sub = pd.read_parquet(ARQ_SUBSTANCIA)
    df_cfem = pd.read_parquet(ARQ_CFEM)

    for df in [df_proc, df_ev, df_proc_sub, df_sub, df_cfem]:
        df.columns = df.columns.str.strip()

    validar_colunas(df_proc, ["DSProcesso", "IDFaseProcesso"], "processo.parquet")
    validar_colunas(df_ev, ["DSProcesso", "IDEvento", "DTEvento"], "processoevento.parquet")
    validar_colunas(df_proc_sub, ["DSProcesso", "IDSubstancia", "IDTipoUsoSubstancia"], "processosubstancia.parquet")
    validar_colunas(df_sub, ["IDSubstancia", "NMSubstancia"], "substancia.parquet")
    validar_colunas(df_cfem, ["id_sub_grupo", "ano", "cfem"], "cfem_raw.parquet")

    df_proc["IDFaseProcesso"] = pd.to_numeric(df_proc["IDFaseProcesso"], errors="coerce")
    df_proc["regime"] = df_proc["IDFaseProcesso"].map(MAP_REGIME)

    df_proc = df_proc[["DSProcesso", "IDFaseProcesso", "regime"]].drop_duplicates()

    df_ev["IDEvento"] = pd.to_numeric(df_ev["IDEvento"], errors="coerce")
    df_ev["DTEvento"] = pd.to_datetime(df_ev["DTEvento"], errors="coerce")
    df_ev = df_ev.dropna(subset=["DSProcesso", "IDEvento", "DTEvento"])

    df_ev = df_ev.merge(
        df_proc[["DSProcesso", "regime"]],
        on="DSProcesso",
        how="left",
    )

    df_ev = df_ev[df_ev["regime"] == "AUT/CON"].copy()

    processos_excluir = (
        df_ev[df_ev["IDEvento"].isin(EVENTOS_RENUNCIA_DESISTENCIA)]
        ["DSProcesso"]
        .drop_duplicates()
    )

    df_ev = df_ev[~df_ev["DSProcesso"].isin(processos_excluir)].copy()

    df_proc_sub["IDSubstancia"] = pd.to_numeric(df_proc_sub["IDSubstancia"], errors="coerce")
    df_proc_sub["IDTipoUsoSubstancia"] = pd.to_numeric(df_proc_sub["IDTipoUsoSubstancia"], errors="coerce")

    df_proc_sub["id_sub_grupo"] = (df_proc_sub["IDSubstancia"] // 100) * 100
    df_proc_sub["grupo_uso"] = df_proc_sub["IDTipoUsoSubstancia"].map(MAP_USO_GRUPO).fillna("Não informado")

    df_sub["IDSubstancia"] = pd.to_numeric(df_sub["IDSubstancia"], errors="coerce")
    df_sub["id_sub_grupo"] = (df_sub["IDSubstancia"] // 100) * 100

    mapa_sub = df_sub.groupby("id_sub_grupo")["NMSubstancia"].first().to_dict()

    base_sub = (
        df_proc_sub[["DSProcesso", "id_sub_grupo", "grupo_uso"]]
        .drop_duplicates()
    )

    base_sub["NMSubstancia"] = base_sub["id_sub_grupo"].map(mapa_sub)
    base_sub = base_sub.dropna(subset=["NMSubstancia"])

    base_sub = base_sub[~base_sub["DSProcesso"].isin(processos_excluir)].copy()

    df_cfem["id_sub_grupo"] = pd.to_numeric(df_cfem["id_sub_grupo"], errors="coerce")
    df_cfem["ano"] = pd.to_numeric(df_cfem["ano"], errors="coerce")
    df_cfem["cfem"] = pd.to_numeric(df_cfem["cfem"], errors="coerce").fillna(0)

    return df_ev, base_sub, df_cfem


# =========================================================
# TEMPOS
# =========================================================

def calcular_tempo_entre_eventos(df_ev, eventos_inicio, eventos_fim, indicador):
    inicio = (
        df_ev[df_ev["IDEvento"].isin(eventos_inicio)]
        .groupby("DSProcesso", as_index=False)["DTEvento"]
        .min()
        .rename(columns={"DTEvento": "dt_inicio"})
    )

    fim = (
        df_ev[df_ev["IDEvento"].isin(eventos_fim)]
        .groupby("DSProcesso", as_index=False)["DTEvento"]
        .min()
        .rename(columns={"DTEvento": "dt_fim"})
    )

    df = inicio.merge(fim, on="DSProcesso", how="inner")
    df = df[df["dt_fim"] >= df["dt_inicio"]].copy()

    df["tempo_dias"] = (df["dt_fim"] - df["dt_inicio"]).dt.days
    df["tempo_anos"] = df["tempo_dias"] / 365.25

    df["ano_inicio"] = df["dt_inicio"].dt.year
    df["ano_fim"] = df["dt_fim"].dt.year

    df["periodo"] = df["ano_inicio"].apply(lambda x: classificar_periodo(x, tipo="boxplot"))
    df["periodo_linha"] = df["ano_inicio"].apply(lambda x: classificar_periodo(x, tipo="linha"))

    df["indicador"] = indicador

    df = df.dropna(subset=["periodo", "periodo_linha", "tempo_anos"])

    return df


def gerar_tempos(df_ev, dicionario_tempos):
    tabelas = []

    for indicador, (eventos_inicio, eventos_fim) in dicionario_tempos.items():
        tmp = calcular_tempo_entre_eventos(
            df_ev,
            eventos_inicio,
            eventos_fim,
            indicador,
        )

        tabelas.append(tmp)

    return pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()


# =========================================================
# CFEM / SUBSTÂNCIAS
# =========================================================

def selecionar_substancias_relevantes_cfem(base_sub, df_cfem, top_n=TOP_N_SUBSTANCIAS_CFEM):
    ids_elegiveis = base_sub["id_sub_grupo"].dropna().unique()

    ranking_cfem = (
        df_cfem[df_cfem["id_sub_grupo"].isin(ids_elegiveis)]
        .groupby("id_sub_grupo", as_index=False)
        .agg(cfem_total=("cfem", "sum"))
        .sort_values("cfem_total", ascending=False)
        .head(top_n)
    )

    return ranking_cfem


def enriquecer_com_substancias(df_tempos, base_sub, ranking_cfem):
    if df_tempos.empty:
        return df_tempos

    df = df_tempos.merge(
        base_sub[["DSProcesso", "id_sub_grupo", "NMSubstancia", "grupo_uso"]],
        on="DSProcesso",
        how="left",
    )

    df = df.dropna(subset=["NMSubstancia", "id_sub_grupo"])

    df = df.merge(
        ranking_cfem,
        on="id_sub_grupo",
        how="inner",
    )

    return df


# =========================================================
# TABELAS BASE
# =========================================================

def gerar_tabelas_bloco3(df_ev, base_sub, df_cfem):
    tempos_anm = gerar_tempos(df_ev, TEMPOS_ANM)
    tempos_empresa = gerar_tempos(df_ev, TEMPOS_EMPRESA)
    permanencia = gerar_tempos(df_ev, PERMANENCIA_FASES)

    ranking_cfem = selecionar_substancias_relevantes_cfem(
        base_sub,
        df_cfem,
        top_n=TOP_N_SUBSTANCIAS_CFEM,
    )

    tempos_anm_sub = enriquecer_com_substancias(tempos_anm, base_sub, ranking_cfem)
    tempos_empresa_sub = enriquecer_com_substancias(tempos_empresa, base_sub, ranking_cfem)
    permanencia_sub = enriquecer_com_substancias(permanencia, base_sub, ranking_cfem)

    return {
        "tempos_anm": tempos_anm,
        "tempos_empresa": tempos_empresa,
        "permanencia_fases": permanencia,
        "tempos_anm_substancias": tempos_anm_sub,
        "tempos_empresa_substancias": tempos_empresa_sub,
        "permanencia_substancias": permanencia_sub,
        "ranking_cfem_substancias": ranking_cfem,
    }


# =========================================================
# TABELAS EXATAS DOS GRÁFICOS
# =========================================================

def estatisticas_boxplot(df, col_grupo):
    """
    Gera os números representados no boxplot:
    Q1, mediana, Q3, whiskers calculados com 1.5 * IQR,
    média, mínimo, máximo, n_processos e n_observacoes.
    """

    if df.empty:
        return pd.DataFrame()

    linhas = []

    for chaves, d in df.groupby(col_grupo):
        if not isinstance(chaves, tuple):
            chaves = (chaves,)

        serie = d["tempo_anos"].dropna()

        if serie.empty:
            continue

        q1 = serie.quantile(0.25)
        mediana = serie.median()
        q3 = serie.quantile(0.75)
        iqr = q3 - q1

        limite_inf = q1 - 1.5 * iqr
        limite_sup = q3 + 1.5 * iqr

        sem_outliers = serie[(serie >= limite_inf) & (serie <= limite_sup)]

        linha = dict(zip(col_grupo, chaves))

        linha.update({
            "n_processos": d["DSProcesso"].nunique(),
            "n_observacoes": len(serie),
            "media_anos": serie.mean(),
            "min_anos": serie.min(),
            "q1_anos": q1,
            "mediana_anos": mediana,
            "q3_anos": q3,
            "max_anos": serie.max(),
            "limite_inferior_outlier_anos": limite_inf,
            "limite_superior_outlier_anos": limite_sup,
            "whisker_inferior_anos": sem_outliers.min(),
            "whisker_superior_anos": sem_outliers.max(),
        })

        linhas.append(linha)

    return pd.DataFrame(linhas)


def tabela_linha_mediana(df):
    """
    Gera exatamente os dados usados na linha:
    mediana por indicador e período de 5 anos.
    """

    if df.empty:
        return pd.DataFrame()

    return (
        df.dropna(subset=["periodo_linha"])
        .groupby(["periodo_linha", "indicador"], as_index=False)
        .agg(
            mediana_anos=("tempo_anos", "median"),
            n_processos=("DSProcesso", "nunique"),
            n_observacoes=("tempo_anos", "count"),
        )
    )


def gerar_tabelas_graficos(tabelas):
    """
    Gera somente as tabelas agregadas equivalentes aos gráficos.
    Essas são as tabelas que serão salvas no CAMINHO_TRAD_DADOS.
    """

    tabelas_graficos = {}

    bases_fig0 = {
        "ANM": tabelas["tempos_anm"],
        "Empresa": tabelas["tempos_empresa"],
        "Permanência": tabelas["permanencia_fases"],
    }

    fig0 = []

    for grupo, df in bases_fig0.items():
        tmp = estatisticas_boxplot(df, ["indicador"])
        if not tmp.empty:
            tmp.insert(0, "grupo", grupo)
            fig0.append(tmp)

    tabelas_graficos["figura_0_estatisticas_gerais"] = (
        pd.concat(fig0, ignore_index=True) if fig0 else pd.DataFrame()
    )

    conjuntos_periodo = {
        "figura_1_tempos_anm": tabelas["tempos_anm"],
        "figura_2_tempos_empresa": tabelas["tempos_empresa"],
        "figura_3_permanencia_fases": tabelas["permanencia_fases"],
    }

    for nome, df in conjuntos_periodo.items():
        tabelas_graficos[f"{nome}_boxplot"] = estatisticas_boxplot(
            df,
            ["periodo", "indicador"],
        )

        tabelas_graficos[f"{nome}_linha"] = tabela_linha_mediana(df)

    conjuntos_substancias = {
        "figura_4_substancias_anm_top_cfem": tabelas["tempos_anm_substancias"],
        "figura_5_substancias_empresa_top_cfem": tabelas["tempos_empresa_substancias"],
        "figura_6_substancias_permanencia_top_cfem": tabelas["permanencia_substancias"],
    }

    for nome, df in conjuntos_substancias.items():
        tabelas_graficos[nome] = estatisticas_boxplot(
            df,
            ["NMSubstancia", "indicador"],
        )

    return tabelas_graficos


# =========================================================
# FIGURA 0 - ESTATÍSTICAS GERAIS
# =========================================================

def fazer_figura_0_estatisticas_gerais(tabelas):
    bases = {
        "ANM": tabelas["tempos_anm"],
        "Empresa": tabelas["tempos_empresa"],
        "Permanência": tabelas["permanencia_fases"],
    }

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6.3, 3),
        layout="constrained",
    )

    for ax, (grupo, df) in zip(axes, bases.items()):
        if df.empty:
            preparar_eixo_vazio(ax, grupo)
            continue

        sns.boxplot(
            data=df,
            x="indicador",
            y="tempo_anos",
            showfliers=False,
            color=COR_AZUL,
            ax=ax,
        )

        ax.set_title(grupo, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Tempo, anos")
        ax.tick_params(axis="x", rotation=90)
        ax.grid(False)
        aplicar_borda(ax)

    fig.suptitle(
        "Estatísticas gerais consolidadas - distribuição dos tempos",
        fontweight="bold",
        fontsize=11,
    )

    return fig


# =========================================================
# FIGURAS BOXPLOT + LINHA
# =========================================================

def fazer_figura_boxplots_separados(df, titulo_figura, nome_grupo, ncols=2):
    indicadores = list(df["indicador"].dropna().unique())
    n = len(indicadores)

    if n == 0:
        fig, ax = plt.subplots(figsize=(6.3, 2.2), layout="constrained")
        preparar_eixo_vazio(ax, titulo_figura)
        return fig

    ncols = min(ncols, n)
    nrows_box = math.ceil(n / ncols)

    fig = plt.figure(
        figsize=(6.3, 2.7 * nrows_box + 2.2),
        layout="constrained",
    )

    gs = fig.add_gridspec(
        nrows_box + 1,
        ncols,
        height_ratios=[1] * nrows_box + [0.8],
    )

    ordem_box_completa = ordem_periodos("boxplot")
    ordem_linha_completa = ordem_periodos("linha")

    for i, indicador in enumerate(indicadores):
        row = i // ncols
        col = i % ncols

        ax = fig.add_subplot(gs[row, col])

        dados = df[df["indicador"] == indicador].copy()

        if dados.empty:
            preparar_eixo_vazio(ax, indicador)
            continue

        ordem_box = [
            p for p in ordem_box_completa
            if p in dados["periodo"].dropna().unique()
        ]

        if len(ordem_box) == 0:
            preparar_eixo_vazio(ax, indicador)
            continue

        sns.boxplot(
            data=dados,
            x="periodo",
            y="tempo_anos",
            order=ordem_box,
            showfliers=False,
            color=COR_AZUL,
            ax=ax,
        )

        ax.set_title(indicador, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Tempo, anos")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(False)
        aplicar_borda(ax)

    total_slots = nrows_box * ncols

    for j in range(n, total_slots):
        row = j // ncols
        col = j % ncols
        ax = fig.add_subplot(gs[row, col])
        ax.axis("off")

    ax_line = fig.add_subplot(gs[nrows_box, :])

    linhas = (
        df.dropna(subset=["periodo_linha"])
        .groupby(["periodo_linha", "indicador"], as_index=False)["tempo_anos"]
        .median()
        .rename(columns={"tempo_anos": "mediana_anos"})
    )

    if linhas.empty:
        preparar_eixo_vazio(ax_line, "Evolução da mediana dos tempos")
    else:
        linhas["periodo_linha"] = pd.Categorical(
            linhas["periodo_linha"],
            categories=ordem_linha_completa,
            ordered=True,
        )

        linhas = linhas.sort_values(["indicador", "periodo_linha"])

        for indicador, dados_ind in linhas.groupby("indicador"):
            dados_ind = dados_ind.dropna(subset=["periodo_linha"])

            if dados_ind.empty:
                continue

            ax_line.plot(
                dados_ind["periodo_linha"].astype(str),
                dados_ind["mediana_anos"],
                marker="o",
                linewidth=1.2,
                label=indicador,
            )

        ax_line.set_title(
            "Evolução da mediana dos tempos - blocos de 5 anos",
            fontweight="bold",
        )

        ax_line.set_xlabel("")
        ax_line.set_ylabel("Mediana, anos")
        ax_line.tick_params(axis="x", rotation=25)
        ax_line.grid(False)
        aplicar_borda(ax_line)

        ax_line.legend(
            frameon=False,
            ncols=2,
            loc="best",
        )

    fig.suptitle(
        titulo_figura,
        fontweight="bold",
        fontsize=11,
    )

    return fig


# =========================================================
# FIGURAS POR SUBSTÂNCIA - TOP CFEM
# =========================================================

def plot_substancia_indicador(ax, df, indicador):
    dados = df[df["indicador"] == indicador].copy()

    if dados.empty:
        preparar_eixo_vazio(ax, indicador)
        return

    ordem = (
        dados.groupby("NMSubstancia")["cfem_total"]
        .max()
        .sort_values(ascending=True)
        .index
    )

    sns.boxplot(
        data=dados,
        y="NMSubstancia",
        x="tempo_anos",
        order=ordem,
        showfliers=False,
        color=COR_AZUL,
        ax=ax,
    )

    ax.set_title(indicador, fontweight="bold")
    ax.set_xlabel("Tempo, anos")
    ax.set_ylabel("")
    ax.grid(False)
    aplicar_borda(ax)


def fazer_figura_substancias_separadas(df, titulo_figura, ncols=2):
    indicadores = list(df["indicador"].dropna().unique())
    n = len(indicadores)

    if n == 0:
        fig, ax = plt.subplots(figsize=(6.3, 2.5), layout="constrained")
        preparar_eixo_vazio(ax, titulo_figura)
        return fig

    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.3, 3 * nrows),
        layout="constrained",
    )

    if nrows == 1 and ncols == 1:
        axes = [axes]
    elif nrows == 1 or ncols == 1:
        axes = list(axes)
    else:
        axes = list(axes.flatten())

    for ax, indicador in zip(axes, indicadores):
        plot_substancia_indicador(ax, df, indicador)

    for ax in axes[len(indicadores):]:
        ax.axis("off")

    fig.suptitle(
        titulo_figura,
        fontweight="bold",
        fontsize=11,
    )

    return fig


# =========================================================
# EXPORTAÇÃO
# =========================================================

def exportar_tabelas(tabelas):
    garantir_pasta_trad_dados()

    tabelas_graficos = gerar_tabelas_graficos(tabelas)

    for nome, tabela in tabelas_graficos.items():
        if isinstance(tabela, pd.DataFrame):
            tabela.to_parquet(
                CAMINHO_TRAD_DADOS / f"bloco3_{nome}.parquet",
                index=False,
            )


# =========================================================
# EXECUÇÃO
# =========================================================

def main(exportar=True, mostrar=True):
    garantir_pasta_saida()

    df_ev, base_sub, df_cfem = carregar_dados()

    tabelas = gerar_tabelas_bloco3(df_ev, base_sub, df_cfem)

    print("tempos_anm:", tabelas["tempos_anm"].shape)
    print("tempos_empresa:", tabelas["tempos_empresa"].shape)
    print("permanencia_fases:", tabelas["permanencia_fases"].shape)
    print("ranking_cfem_substancias:", tabelas["ranking_cfem_substancias"].shape)

    figuras = {
        "figura_0_estatisticas_gerais": fazer_figura_0_estatisticas_gerais(tabelas),

        "figura_1_tempos_anm_box_linha": fazer_figura_boxplots_separados(
            tabelas["tempos_anm"],
            "Tempo de análise da ANM por período - AUT/CON",
            nome_grupo="ANM",
        ),

        "figura_2_tempos_empresa_box_linha": fazer_figura_boxplots_separados(
            tabelas["tempos_empresa"],
            "Tempo de execução pela empresa por período - AUT/CON",
            nome_grupo="Empresa",
        ),

        "figura_3_permanencia_fases_box_linha": fazer_figura_boxplots_separados(
            tabelas["permanencia_fases"],
            "Tempo de permanência por fase - AUT/CON",
            nome_grupo="Permanência",
        ),

        "figura_4_substancias_anm_top_cfem": fazer_figura_substancias_separadas(
            tabelas["tempos_anm_substancias"],
            "Tempo de análise da ANM por substância - Top CFEM",
        ),

        "figura_5_substancias_empresa_top_cfem": fazer_figura_substancias_separadas(
            tabelas["tempos_empresa_substancias"],
            "Tempo de execução pela empresa por substância - Top CFEM",
        ),

        "figura_6_substancias_permanencia_top_cfem": fazer_figura_substancias_separadas(
            tabelas["permanencia_substancias"],
            "Tempo de permanência por substância - Top CFEM",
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

    print("✅ Bloco 3 - Maturidade finalizado com sucesso!")
    print("✅ Processos com renúncia/desistência/indeferimento foram excluídos.")
    print("✅ Boxplots em períodos de 10 anos a partir de 1985.")
    print("✅ Linhas de mediana em blocos de 5 anos.")
    print("✅ Substâncias selecionadas pelo ranking de CFEM.")
    print("✅ TRAD_DADOS agora salva somente os dados agregados representados nos gráficos.")

    return tabelas


if __name__ == "__main__":
    tabelas = main(exportar=True, mostrar=True)