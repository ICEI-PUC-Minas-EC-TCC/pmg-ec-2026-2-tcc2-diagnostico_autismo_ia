# Célula autônoma: precisão, recall e F1 (classe TEA) do deep learning,
# SEM treinar de novo. Usa as probabilidades que o auditoria_dl.py já salvou
# em resultados/dl/oof_dl_<matriz>_honesto.npz. Rode na pasta do projeto.
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

CORTE = 0.50   # o mesmo corte fixo do protocolo honesto


def fmt(m, d):
    return f"{m:.3f} $\\pm$ {d:.3f}".replace(".", ",")


nomes = {"original": "Original (sem ICA)", "ica": "Com ICA"}
for matriz, nome in nomes.items():
    d = np.load(f"resultados/dl/oof_dl_{matriz}_honesto.npz", allow_pickle=True)
    y, probs = d["y"].astype(int), d["prob"]          # probs: um sorteio por linha
    linhas = []
    for p in probs:
        pred = (p >= CORTE).astype(int)
        linhas.append([
            precision_score(y, pred, zero_division=0),
            recall_score(y, pred, zero_division=0),
            f1_score(y, pred, zero_division=0),
        ])
    a = np.array(linhas)
    m, s = a.mean(axis=0), a.std(axis=0)
    print(f"% {nome}: {len(probs)} sorteios, {len(y)} crianças")
    print(f"{nome} & {fmt(m[0], s[0])} & {fmt(m[1], s[1])} & {fmt(m[2], s[2])} \\\\")
    print(f"%   conferência: F1 aqui = {m[2]:.3f} (tabela atual: 0,718 sem ICA e 0,678 com ICA)\n")