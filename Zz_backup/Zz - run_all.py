# run_all.py | Executa todo o pipeline MinerAxis com barra de progresso
"""
DOCUMENTAÇÃO

Resumo:
- Executa automaticamente todos os módulos do pipeline:
    1. loader_microdados.py
    2. loader_municipio.py
    3. loader_CFEM.py
    4. target_sucesso.py
    5. features_processo.py
    6. features_cfem.py
    7. dataset_final.py

- Exibe progresso no formato [1/7], [2/7], etc.
- Ideal para rodar tudo no VS Code com um único comando:
      python run_all.py
"""

import subprocess
import sys

# Lista de scripts na ordem correta
PIPELINE = [
    "loader_microdados.py",
    "loader_municipio.py",
    "loader_CFEM.py",
    "target_sucesso.py",
    "features_processo.py",
    "features_cfem.py",
    "dataset_final.py",
]

def run_script(script, index, total):
    print(f"\n[{index}/{total}] Executando: {script}")

    result = subprocess.run([sys.executable, script])

    if result.returncode != 0:
        print(f"\n[ERRO] Falha ao executar {script}")
        sys.exit(result.returncode)

    print(f"[OK] {script} concluído.")


def run_all():
    total = len(PIPELINE)

    print("\n======================================")
    print(" INICIANDO PIPELINE COMPLETO MINERAXIS")
    print("======================================\n")

    for i, script in enumerate(PIPELINE, start=1):
        run_script(script, i, total)

    print("\n======================================")
    print(" PIPELINE COMPLETO EXECUTADO COM SUCESSO")
    print("======================================\n")


if __name__ == "__main__":
    run_all()
