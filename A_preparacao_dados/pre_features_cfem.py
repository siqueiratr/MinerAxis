# pre_features_cfem.py

import pandas as pd
import numpy as np
from tqdm import tqdm
from config_paths import CAMINHO_SILVER, CAMINHO_GOLD

tqdm.pandas()

ARQ_CFEM = CAMINHO_SILVER / "cfem_raw.parquet"
ARQ_BASE = CAMINHO_SILVER / "base_processo_cfem.parquet"
ARQ_EVENTOS = CAMINHO_SILVER / "historicoeventos.parquet"

ARQ_SAIDA = CAMINHO_GOLD / "pre_features_cfem.parquet"


# ============================================================
# MAPA REGIÕES
# ============================================================
def criar_mapa_regioes(df_cfem):
    return df_cfem[
        ["id_mun", "id_regiao_imediata", "id_regiao_intermediaria", "uf"]
    ].drop_duplicates()


# ============================================================
# CORTE
# ============================================================
def carregar_corte():
    df = pd.read_parquet(ARQ_EVENTOS)

    df = df.rename(columns={"DSProcesso": "dsprocesso"})
    df["data_corte"] = pd.to_datetime(df["dt_inicio_lavra"], errors="coerce")
    df["ano_corte"] = df["data_corte"].dt.year - 1

    return df[["dsprocesso", "ano_corte"]]


# ============================================================
# CFEM
# ============================================================
def carregar_cfem():
    df = pd.read_parquet(ARQ_CFEM)

    df["valor_cfem"] = pd.to_numeric(df["cfem"], errors="coerce").fillna(0)
    df["ano"] = pd.to_numeric(df["ano"], errors="coerce")

    return df


# ============================================================
# AGREGAÇÕES BASE
# ============================================================
def agregar_cfem(df):

    mun = df.groupby(
        ["id_mun", "id_sub_grupo", "ano"], as_index=False
    )["valor_cfem"].sum()

    ri = df.groupby(
        ["id_regiao_imediata", "id_sub_grupo", "ano"], as_index=False
    )["valor_cfem"].sum()

    rint = df.groupby(
        ["id_regiao_intermediaria", "id_sub_grupo", "ano"], as_index=False
    )["valor_cfem"].sum()

    uf = df.groupby(
        ["uf", "id_sub_grupo", "ano"], as_index=False
    )["valor_cfem"].sum()

    br = df.groupby(
        ["id_sub_grupo", "ano"], as_index=False
    )["valor_cfem"].sum()

    return mun, ri, rint, uf, br


# ============================================================
# APLICAR CORTE
# ============================================================
def aplicar_corte(df):
    return df[
        (df["ano_corte"].isna()) |
        (df["ano"] <= df["ano_corte"])
    ]


# ============================================================
# TENDÊNCIA
# ============================================================
def tendencia(anos, valores):
    mask = ~pd.isna(anos) & ~pd.isna(valores)

    anos = anos[mask]
    valores = valores[mask]

    if len(anos) < 2:
        return 0

    return np.polyfit(anos, valores, 1)[0]


# ============================================================
# MAIN
# ============================================================
def main():

    print("[1] Carregando dados...")
    df_proc = pd.read_parquet(ARQ_BASE)
    df_cfem = carregar_cfem()
    df_corte = carregar_corte()

    df_proc["dsprocesso"] = df_proc["dsprocesso"].astype(str).str.strip()
    df_corte["dsprocesso"] = df_corte["dsprocesso"].astype(str).str.strip()

    print("[2] Merge com eventos (mantendo todos)...")
    df_proc = df_proc.merge(df_corte, on="dsprocesso", how="left")

    print("[3] Agregando CFEM...")
    df_mun, df_ri, df_rint, df_uf, df_br = agregar_cfem(df_cfem)

    # ============================================================
    # MUNICÍPIO
    # ============================================================
    print("[4] Município...")

    df_mun_feat = df_proc.merge(
        df_mun,
        left_on=["id_top1_mun", "id_top1_sub_grupo"],
        right_on=["id_mun", "id_sub_grupo"],
        how="left"
    )

    df_mun_feat = aplicar_corte(df_mun_feat)
    df_mun_feat = df_mun_feat.sort_values(["dsprocesso", "ano"])

    mun_agg = df_mun_feat.groupby("dsprocesso").agg(
        cfem_mun_sub_total=("valor_cfem", "sum"),
        cfem_mun_sub_anos=("ano", "nunique"),
        cfem_mun_sub_ult_ano=("valor_cfem", "last"),
    ).reset_index()

    ult3 = df_mun_feat.groupby("dsprocesso").tail(3)

    media3 = ult3.groupby("dsprocesso")["valor_cfem"].mean().reset_index()
    media3.columns = ["dsprocesso", "cfem_mun_sub_media_3anos"]

    trend = df_mun_feat.groupby("dsprocesso").progress_apply(
        lambda g: tendencia(g["ano"].values, g["valor_cfem"].values)
    ).reset_index(name="cfem_mun_sub_tendencia")

    mun_agg = mun_agg.merge(media3, on="dsprocesso", how="left")
    mun_agg = mun_agg.merge(trend, on="dsprocesso", how="left")

    mun_agg["tem_cfem_mun_sub"] = (
        mun_agg["cfem_mun_sub_total"] > 0
    ).astype(int)

    # ============================================================
    # MAPA REGIONAL
    # ============================================================
    print("[X] Criando mapa...")

    mapa = criar_mapa_regioes(df_cfem)

    df_proc = df_proc.merge(
        mapa,
        left_on="id_top1_mun",
        right_on="id_mun",
        how="left"
    )

    # ============================================================
    # REGIÃO IMEDIATA
    # ============================================================
    print("[5] RI...")

    df_ri_feat = df_proc.merge(
        df_ri,
        left_on=["id_regiao_imediata", "id_top1_sub_grupo"],
        right_on=["id_regiao_imediata", "id_sub_grupo"],
        how="left"
    )

    df_ri_feat = aplicar_corte(df_ri_feat)
    df_ri_feat = df_ri_feat.sort_values(["dsprocesso", "ano"])

    ri_agg = df_ri_feat.groupby("dsprocesso").agg(
        cfem_ri_sub_total=("valor_cfem", "sum"),
        cfem_ri_sub_anos=("ano", "nunique"),
    ).reset_index()

    ri_agg["tem_cfem_ri_sub"] = (
        ri_agg["cfem_ri_sub_total"] > 0
    ).astype(int)

    ri_trend = df_ri_feat.groupby("dsprocesso").progress_apply(
        lambda g: tendencia(g["ano"].values, g["valor_cfem"].values)
    ).reset_index(name="cfem_ri_sub_tendencia")

    ri_agg = ri_agg.merge(ri_trend, on="dsprocesso", how="left")

    # ============================================================
    # REGIÃO INTERMEDIÁRIA
    # ============================================================
    print("[6] RINT...")

    df_rint_feat = df_proc.merge(
        df_rint,
        left_on=["id_regiao_intermediaria", "id_top1_sub_grupo"],
        right_on=["id_regiao_intermediaria", "id_sub_grupo"],
        how="left"
    )

    df_rint_feat = aplicar_corte(df_rint_feat)

    rint_agg = df_rint_feat.groupby("dsprocesso").agg(
        cfem_rint_sub_total=("valor_cfem", "sum"),
        cfem_rint_sub_anos=("ano", "nunique"),
    ).reset_index()

    rint_agg["tem_cfem_rint_sub"] = (
        rint_agg["cfem_rint_sub_total"] > 0
    ).astype(int)

    # ============================================================
    # UF
    # ============================================================
    print("[7] UF...")

    df_uf_feat = df_proc.merge(
        df_uf,
        left_on=["uf", "id_top1_sub_grupo"],
        right_on=["uf", "id_sub_grupo"],
        how="left"
    )

    df_uf_feat = aplicar_corte(df_uf_feat)

    uf_agg = df_uf_feat.groupby("dsprocesso").agg(
        cfem_uf_sub_total=("valor_cfem", "sum"),
    ).reset_index()

    uf_agg["tem_cfem_uf_sub"] = (
        uf_agg["cfem_uf_sub_total"] > 0
    ).astype(int)

    # ============================================================
    # MERGE FINAL PARCIAL
    # ============================================================
    print("[8] Consolidando...")

    df_final = df_proc.merge(mun_agg, on="dsprocesso", how="left")
    df_final = df_final.merge(ri_agg, on="dsprocesso", how="left")
    df_final = df_final.merge(rint_agg, on="dsprocesso", how="left")
    df_final = df_final.merge(uf_agg, on="dsprocesso", how="left")

    # ============================================================
    # BRASIL - OTIMIZADO PARA NÃO EXPLODIR MEMÓRIA
    # ============================================================
    print("[9] Brasil...")

    df_br_opt = df_br.copy()
    df_br_opt["ano"] = pd.to_numeric(df_br_opt["ano"], errors="coerce")
    df_br_opt["id_sub_grupo"] = pd.to_numeric(df_br_opt["id_sub_grupo"], errors="coerce")

    df_br_opt = df_br_opt.dropna(subset=["ano", "id_sub_grupo"])

    df_br_opt["ano"] = df_br_opt["ano"].astype("int64")
    df_br_opt["id_sub_grupo"] = df_br_opt["id_sub_grupo"].astype("int64")

    df_br_opt = df_br_opt.sort_values(["id_sub_grupo", "ano"])

    df_br_opt["cfem_br_sub_total"] = df_br_opt.groupby(
        "id_sub_grupo"
    )["valor_cfem"].cumsum()


    # ============================================================
    # Processos COM corte
    # ============================================================
    proc_com_corte = df_proc[df_proc["ano_corte"].notna()][
        ["dsprocesso", "id_top1_sub_grupo", "ano_corte"]
    ].copy()

    proc_com_corte["ano_corte"] = pd.to_numeric(
        proc_com_corte["ano_corte"], errors="coerce"
    )

    proc_com_corte["id_top1_sub_grupo"] = pd.to_numeric(
        proc_com_corte["id_top1_sub_grupo"], errors="coerce"
    )

    proc_com_corte = proc_com_corte.dropna(
        subset=["ano_corte", "id_top1_sub_grupo"]
    )

    proc_com_corte["ano_corte"] = proc_com_corte["ano_corte"].astype("int64")
    proc_com_corte["id_top1_sub_grupo"] = proc_com_corte["id_top1_sub_grupo"].astype("int64")


    br_base_asof = df_br_opt[
        ["id_sub_grupo", "ano", "cfem_br_sub_total"]
    ].copy()

    br_base_asof["ano"] = br_base_asof["ano"].astype("int64")
    br_base_asof["id_sub_grupo"] = br_base_asof["id_sub_grupo"].astype("int64")


    # IMPORTANTE:
    # merge_asof exige ordenação global pela chave "on"
    proc_com_corte = proc_com_corte.sort_values(
        ["ano_corte", "id_top1_sub_grupo"]
    ).reset_index(drop=True)

    br_base_asof = br_base_asof.sort_values(
        ["ano", "id_sub_grupo"]
    ).reset_index(drop=True)


    if len(proc_com_corte) > 0:
        br_com_corte = pd.merge_asof(
            proc_com_corte,
            br_base_asof,
            left_on="ano_corte",
            right_on="ano",
            left_by="id_top1_sub_grupo",
            right_by="id_sub_grupo",
            direction="backward"
        )[["dsprocesso", "cfem_br_sub_total"]]
    else:
        br_com_corte = pd.DataFrame(
            columns=["dsprocesso", "cfem_br_sub_total"]
        )


    # ============================================================
    # Processos SEM corte
    # ============================================================
    proc_sem_corte = df_proc[df_proc["ano_corte"].isna()][
        ["dsprocesso", "id_top1_sub_grupo"]
    ].copy()

    proc_sem_corte["id_top1_sub_grupo"] = pd.to_numeric(
        proc_sem_corte["id_top1_sub_grupo"], errors="coerce"
    )

    proc_sem_corte = proc_sem_corte.dropna(subset=["id_top1_sub_grupo"])
    proc_sem_corte["id_top1_sub_grupo"] = proc_sem_corte["id_top1_sub_grupo"].astype("int64")

    br_total_historico = df_br_opt.groupby(
        "id_sub_grupo", as_index=False
    ).tail(1)[["id_sub_grupo", "cfem_br_sub_total"]]

    br_sem_corte = proc_sem_corte.merge(
        br_total_historico,
        left_on="id_top1_sub_grupo",
        right_on="id_sub_grupo",
        how="left"
    )[["dsprocesso", "cfem_br_sub_total"]]


    # ============================================================
    # Junta COM corte + SEM corte
    # ============================================================
    br_agg = pd.concat(
        [br_com_corte, br_sem_corte],
        ignore_index=True
    )

    df_final = df_final.merge(
        br_agg,
        on="dsprocesso",
        how="left"
    )




    # ============================================================
    # FEATURES DERIVADAS
    # ============================================================
    print("[10] Derivadas...")

    for c in df_final.columns:
        if "cfem" in c:
            df_final[c] = df_final[c].fillna(0)

    df_final["log_cfem_mun_sub_total"] = np.log1p(
        df_final["cfem_mun_sub_total"]
    )

    df_final["ratio_mun_vs_ri"] = (
        df_final["cfem_mun_sub_total"] /
        (df_final["cfem_ri_sub_total"] + 1)
    )

    df_final["ratio_ri_vs_uf"] = (
        df_final["cfem_ri_sub_total"] /
        (df_final["cfem_uf_sub_total"] + 1)
    )

    df_final["score_cluster_mineral"] = (
        0.5 * np.sqrt(df_final["cfem_mun_sub_total"] + 1) +
        0.3 * np.sqrt(df_final["cfem_ri_sub_total"] + 1) +
        0.2 * np.sqrt(df_final["cfem_uf_sub_total"] + 1)
    )

    # ============================================================
    # SALVAR
    # ============================================================
    print("[11] Salvando...")

    ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(ARQ_SAIDA, index=False)

    print("\nFINALIZADO")
    print(f"Linhas: {len(df_final):,}")
    print(f"Colunas: {len(df_final.columns)}")


if __name__ == "__main__":
    main()


