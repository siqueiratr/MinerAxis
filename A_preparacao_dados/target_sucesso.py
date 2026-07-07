# target_sucesso.py | Gera o dataset final por processo com classificação de sucesso

import pandas as pd
from pathlib import Path
from loader_microdados import MicrodadosSCM, encontrar_tabela
from config_paths import CAMINHO_SILVER

ARQUIVO_SAIDA = CAMINHO_SILVER / "target_sucesso.parquet"

# Eventos relevantes
EVENTOS_INICIO = {405, 1198, 1245, 2138}
EVENTOS_SUSPENSAO = {411, 441, 443, 445, 446, 439, 447, 437, 1203, 1254}
EVENTOS_RENUNCIA = {
    11, 150, 278, 351, 430, 612, 708, 780, 838, 929, 1007, 1210, 2275, 2876
}

FASES_PRODUTIVAS = {4, 6, 7, 12}

EVENTOS_STATUS = EVENTOS_INICIO | EVENTOS_SUSPENSAO
EVENTOS_RELEVANTES = EVENTOS_STATUS | EVENTOS_RENUNCIA


def gerar_target_sucesso(micro: MicrodadosSCM) -> pd.DataFrame:

    # ---------------------------
    # 1. Carregar tabelas
    # ---------------------------
    processo = encontrar_tabela(
        micro, ["Processo"],
        columns=["DSProcesso", "IDFaseProcesso", "BTAtivo"]
    )

    proc_evento = encontrar_tabela(
        micro, ["ProcessoEvento"],
        columns=["DSProcesso", "IDEvento", "DTEvento"]
    )

    if processo is None or proc_evento is None:
        raise ValueError("Tabela necessária não encontrada.")

    # ---------------------------
    # 2. Preparação da tabela de processos
    # ---------------------------
    processo_min = processo.copy()
    processo_min["DSProcesso"] = processo_min["DSProcesso"].astype(str).str.strip()

    processo_min["IDFaseProcesso"] = (
        pd.to_numeric(processo_min["IDFaseProcesso"], errors="coerce")
        .fillna(-1).astype(int)
    )

    processo_min["BTAtivo"] = processo_min["BTAtivo"].astype(str).str.strip()
    processo_min = processo_min.drop_duplicates("DSProcesso")

    # ---------------------------
    # 3. Preparação dos eventos
    # ---------------------------
    df_evt = proc_evento.copy()
    df_evt["DSProcesso"] = df_evt["DSProcesso"].astype(str).str.strip()
    df_evt["IDEvento"] = pd.to_numeric(df_evt["IDEvento"], errors="coerce")
    df_evt["DTEvento"] = pd.to_datetime(df_evt["DTEvento"], errors="coerce")

    df_evt = df_evt.dropna(subset=["DSProcesso", "IDEvento"])
    df_evt["IDEvento"] = df_evt["IDEvento"].astype(int)

    df_evt = df_evt[df_evt["IDEvento"].isin(EVENTOS_RELEVANTES)]
    df_evt = df_evt.sort_values(["DSProcesso", "DTEvento"], kind="mergesort")

    # ---------------------------
    # 4. Flags agregadas por processo
    # ---------------------------
    df_evt["lavrado"] = df_evt["IDEvento"].isin(EVENTOS_INICIO).astype(int)
    df_evt["renunciado"] = df_evt["IDEvento"].isin(EVENTOS_RENUNCIA).astype(int)

    base = df_evt.groupby("DSProcesso", as_index=False).agg({
        "lavrado": "max",
        "renunciado": "max"
    })

    # ---------------------------
    # 5. NOVA LÓGICA DE EM PRODUÇÃO
    # ---------------------------
    evt_inicio = (
        df_evt[df_evt["IDEvento"].isin(EVENTOS_INICIO)]
        .groupby("DSProcesso")["DTEvento"].max()
    )

    evt_susp = (
        df_evt[df_evt["IDEvento"].isin(EVENTOS_SUSPENSAO)]
        .groupby("DSProcesso")["DTEvento"].max()
    )

    evt_ren = (
        df_evt[df_evt["IDEvento"].isin(EVENTOS_RENUNCIA)]
        .groupby("DSProcesso")["DTEvento"].max()
    )

    df_status = pd.DataFrame({
        "DSProcesso": evt_inicio.index.union(evt_susp.index).union(evt_ren.index),
        "ultimo_inicio": evt_inicio,
        "ultimo_susp": evt_susp,
        "ultimo_ren": evt_ren
    }).reset_index(drop=True)

    df_status["em_producao"] = (
        (df_status["ultimo_inicio"].notna()) &
        (
            df_status["ultimo_susp"].isna() |
            (df_status["ultimo_inicio"] > df_status["ultimo_susp"])
        ) &
        (
            df_status["ultimo_ren"].isna() |
            (df_status["ultimo_inicio"] > df_status["ultimo_ren"])
        )
    ).astype(int)

    base = base.merge(df_status[["DSProcesso", "em_producao"]], on="DSProcesso", how="left")
    base["em_producao"] = base["em_producao"].fillna(0).astype(int)

    # ---------------------------
    # 6. Merge com tabela de processos
    # ---------------------------
    target = processo_min.merge(base, on="DSProcesso", how="left")

    target["lavrado"] = target["lavrado"].fillna(0).astype(int)
    target["renunciado"] = target["renunciado"].fillna(0).astype(int)
    target["em_producao"] = target["em_producao"].fillna(0).astype(int)

    # ---------------------------
    # 7. Classificação do estado final
    # ---------------------------
    target["estado_final"] = "indefinido"

    # desenvolvimento somente se ativo
    cond_dev = (
        ~target["IDFaseProcesso"].isin(FASES_PRODUTIVAS)
        & (target["BTAtivo"] == "S")
    )
    target.loc[cond_dev, "estado_final"] = "em_desenvolvimento"

    # encerrado fora da fase produtiva
    cond_encerrado = (
        ~target["IDFaseProcesso"].isin(FASES_PRODUTIVAS)
        & (target["BTAtivo"] == "N")
    )

    target.loc[
        cond_encerrado & (target["lavrado"] == 0),
        "estado_final"
    ] = "renunciado_sem_producao"

    target.loc[
        cond_encerrado & (target["lavrado"] == 1),
        "estado_final"
    ] = "producao_paralisada"

    # demais estados (fase produtiva)
    cond_base = target["IDFaseProcesso"].isin(FASES_PRODUTIVAS)

    target.loc[
        cond_base & (target["lavrado"] == 0) & (target["renunciado"] == 0) & (target["BTAtivo"] == "S"),
        "estado_final"
    ] = "nunca_produziu"

    target.loc[
        cond_base & (target["lavrado"] == 1) & (target["em_producao"] == 1) & (target["renunciado"] == 0),
        "estado_final"
    ] = "em_producao"

    target.loc[
        cond_base & (target["lavrado"] == 1) & (target["em_producao"] == 0) & (target["renunciado"] == 0),
        "estado_final"
    ] = "producao_paralisada"

    target.loc[
        cond_base & (target["renunciado"] == 1) & (target["lavrado"] == 0),
        "estado_final"
    ] = "renunciado_sem_producao"

    target.loc[
        cond_base & (target["renunciado"] == 1) & (target["lavrado"] == 1),
        "estado_final"
    ] = "renunciado_apos_producao"

    # ---------------------------
    # 8. Rotulável e sucesso/fracasso
    # ---------------------------
    target["rotulavel"] = (
        target["IDFaseProcesso"].isin(FASES_PRODUTIVAS)
        | (target["BTAtivo"] == "N")
        | (target["renunciado"] == 1)
    ).astype(int)

    target["sucesso_fracasso"] = pd.Series(pd.NA, index=target.index, dtype="Int8")

    mask_fracasso = (target["renunciado"] == 1) | (target["BTAtivo"] == "N")
    mask_sucesso = (target["lavrado"] == 1) & (~mask_fracasso)

    target.loc[mask_sucesso, "sucesso_fracasso"] = 1
    target.loc[mask_fracasso, "sucesso_fracasso"] = 0

    # ---------------------------
    # 9. FILTRAR APENAS PROCESSOS PRESENTES NOS DOIS ARQUIVOS
    # ---------------------------
    processos_comuns = set(processo_min["DSProcesso"]) & set(base["DSProcesso"])
    target = target[target["DSProcesso"].isin(processos_comuns)].copy()

    # ---------------------------
    # 10. Salvar resultado
    # ---------------------------
    target.to_parquet(ARQUIVO_SAIDA, index=False)
    print(f"[OK] target salvo em: {ARQUIVO_SAIDA}")

    return target


if __name__ == "__main__":
    micro = MicrodadosSCM()
    target = gerar_target_sucesso(micro)
    print(target.head())
    print("Total de processos:", len(target))
