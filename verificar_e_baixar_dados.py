# verificar_e_baixar_dados.py
"""
Confere quais arquivos de EEG (rest, assr, fast) faltam localmente e, se pedido,
baixa só esses do OpenNeuro (ds006780).

Uso (na pasta do projeto, com a venv ativa):
    python verificar_e_baixar_dados.py                     -> só lista o que falta
    python verificar_e_baixar_dados.py baixar rest assr    -> baixa o que falta dessas tarefas
Para baixar é preciso: pip install openneuro-py
Os caminhos vêm do config.py (DATASET_DIR, PARTICIPANTS_FILE, BASE_DIR).
"""
import sys
from pathlib import Path

import pandas as pd

import config

RAIZ = Path(config.DATASET_DIR)
SAIDA = Path(config.BASE_DIR) / "dados_faltantes.csv"   # arquivo local; não precisa ir para o Git

# tarefa: (palavra no nome do arquivo, em minúsculas;
#          coluna "completou" no participants.tsv;
#          nome da tarefa nos arquivos do OpenNeuro)
TAREFAS = {
    "rest": ("rest", "completed_Resting_state", "Restingstate"),
    "assr": ("assr", "completed_ASSR", "ASSR"),
    "fast": ("fast", "completed_FAST", "FAST"),
}


def verificar():
    """Lista os participantes ASD/TD que completaram a tarefa mas não têm o .bdf local."""
    p = pd.read_csv(config.PARTICIPANTS_FILE, sep="\t")
    p = p[p["group"].isin(["ASD", "TD"])]
    linhas = []
    for tarefa, (kw, coluna, _) in TAREFAS.items():
        for _, r in p[p[coluna] == "yes"].iterrows():
            sub = str(r["participant_id"])
            eeg = RAIZ / sub / "eeg"
            tem = eeg.exists() and any(kw in f.name.lower() for f in eeg.glob("*_eeg.bdf"))
            if not tem:
                linhas.append({"participant_id": sub, "grupo": r["group"], "tarefa": tarefa,
                               "pasta_existe": (RAIZ / sub).exists()})
    return pd.DataFrame(linhas, columns=["participant_id", "grupo", "tarefa", "pasta_existe"])


if __name__ == "__main__":
    args = sys.argv[1:]
    baixar = bool(args) and args[0] == "baixar"
    pedidas = args[1:] if baixar else list(TAREFAS)
    invalidas = [t for t in pedidas if t not in TAREFAS]
    if invalidas or not pedidas:
        raise SystemExit(f"Tarefas válidas: {list(TAREFAS)}. Recebi: {pedidas}")

    f = verificar()
    f.to_csv(SAIDA, index=False)
    if f.empty:
        print("Nada falta.")
    else:
        print(f.groupby("tarefa").size().to_string())
        print()
        print(f.groupby(["tarefa", "pasta_existe"]).size().to_string())
    print("\nSalvo em", SAIDA)

    if baixar:
        import openneuro as on

        f = f[f["tarefa"].isin(pedidas)]
        include = [f"{r.participant_id}/eeg/*task-{TAREFAS[r.tarefa][2]}*" for r in f.itertuples()]
        if not include:
            # lista vazia poderia ser tratada como "baixar tudo": melhor parar aqui
            raise SystemExit("Nada a baixar para essas tarefas.")
        print(len(include), "padrões. Exemplos:", include[:3])
        on.download(dataset="ds006780", target_dir=str(RAIZ), include=include)
