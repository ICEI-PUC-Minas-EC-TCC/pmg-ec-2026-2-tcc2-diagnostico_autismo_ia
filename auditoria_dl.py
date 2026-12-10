# auditoria_dl.py
"""
Auditoria do deep learning (BrainNet-CNN do 03_treinamento_dl.py).

Reaproveita, sem alterar, as funções do grupo (tensores, rede, sementes): a entrada e o
modelo são os mesmos. O que muda é só o PROTOCOLO de avaliação:

  honesto (padrão): o teste de cada partição só é usado no fim, para medir.
      - parada antecipada olha uma validação feita com crianças do TREINO;
      - corte de classificação fixo em 0,50 (como nas outras auditorias);
      - partições por criança, estratificadas, com o mesmo sorteio (semente) das
        auditorias do SVM: dá para comparar sorteio a sorteio.
  grupo: reproduz as duas escolhas do 03 que usam o teste para decidir:
      - a parada antecipada olha o próprio conjunto de teste (val_loss do teste);
      - o corte é escolhido (0,30 a 0,70) olhando as previsões finais de todas as crianças.
      Serve para medir quanto essas escolhas inflam o resultado.

Uso (na pasta do projeto, com a venv ativa):
    python auditoria_dl.py                         -> matriz original, 3 sorteios, protocolo honesto
    python auditoria_dl.py ica                     -> matriz com ICA
    python auditoria_dl.py original 3 grupo        -> protocolo do 03
    python auditoria_dl.py original 1 honesto 5    -> teste rápido (1 sorteio, no máximo 5 épocas)

Saídas: tabela no terminal, resultados/dl/auditoria_dl_<matriz>_<protocolo>.csv e
        resultados/dl/oof_dl_<matriz>_<protocolo>.npz (probabilidade de TEA de cada criança, por sorteio).
"""
import importlib
import os
import sys
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (balanced_accuracy_score, f1_score, recall_score,
                             roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler

MATRIZ = sys.argv[1] if len(sys.argv) > 1 else "original"
N_REP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
PROTOCOLO = sys.argv[3] if len(sys.argv) > 3 else "honesto"
MAX_EPOCAS = int(sys.argv[4]) if len(sys.argv) > 4 else 100
assert MATRIZ in ("original", "ica"), "matriz: original ou ica"
assert PROTOCOLO in ("honesto", "grupo"), "protocolo: honesto ou grupo"

CORTE = 0.50
K_FEATS = 60
N_CHUNKS = 6          # igual ao 03
SAIDA = Path("resultados") / "dl"
SAIDA.mkdir(parents=True, exist_ok=True)

g = importlib.import_module("03_treinamento_dl")     # funções do grupo
cfg = g.config
tf = g.tf


def metricas(y_, prob, corte):
    pred = (prob >= corte).astype(int)
    return {
        "AUC": roc_auc_score(y_, prob),
        "Balanceada": balanced_accuracy_score(y_, pred),
        "Recall TEA": recall_score(y_, pred, pos_label=1, zero_division=0),
        "Recall TD": recall_score(y_, pred, pos_label=0, zero_division=0),
        "Acurácia": accuracy_score(y_, pred),
        "F1 TEA": f1_score(y_, pred, pos_label=1, zero_division=0),
        "F1 macro": f1_score(y_, pred, average="macro", zero_division=0),
    }


# 1) Dados: mesma leitura do 03 (repouso), da matriz original ou da matriz com ICA
if MATRIZ == "ica":
    pasta = Path("resultados") / "ica"
    X = np.load(pasta / "X_ica_rest.npy")
    y = np.load(pasta / "y_ica_rest.npy")
    meta = pd.read_csv(pasta / "meta_ica_rest.csv")
else:
    X = np.load(cfg.X_FEATURES_PATH)
    y = np.load(cfg.Y_LABELS_PATH)
    meta = pd.read_csv(cfg.METADATA_PATH)
if "paradigma" in meta.columns:
    m = meta["paradigma"].values == "rest"
    X, y, pids = X[m], y[m], meta["participante_id"].values[m]
else:
    pids = meta["participante_id"].values

topo, spec, y_chunk, pid_chunk = g.reconstruir_tensor_topologico_e_espectral(
    X, pids, y, n_chunks=N_CHUNKS)
del X
n_canais = topo.shape[1]
pids_u = pd.unique(pid_chunk)                        # mesma ordem das auditorias do SVM
y_child = np.array([int(y_chunk[pid_chunk == p][0]) for p in pids_u])
print(f"Matriz: {MATRIZ} | protocolo: {PROTOCOLO} | crianças: {len(pids_u)} | "
      f"TEA: {int(y_child.sum())} | TD: {int((y_child == 0).sum())} | "
      f"amostras (blocos): {len(y_chunk)} | sorteios: {N_REP} | épocas máx.: {MAX_EPOCAS}", flush=True)


def um_sorteio(s):
    prob_chunk = np.zeros(len(y_chunk))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    for f, (tr_c, te_c) in enumerate(cv.split(pids_u, y_child)):
        t0 = time.time()
        tf.keras.backend.clear_session()
        g.fixar_sementes(cfg.RANDOM_STATE + 100 * s + f)

        tr = np.where(np.isin(pid_chunk, pids_u[tr_c]))[0]     # blocos das crianças de treino
        te = np.where(np.isin(pid_chunk, pids_u[te_c]))[0]     # blocos das crianças de teste
        assert not set(pid_chunk[tr]) & set(pid_chunk[te]), "criança no treino e no teste"

        # escalonamento e seleção das 60 colunas: só com o treino
        scaler = RobustScaler().fit(spec[tr])
        spec_tr, spec_te = scaler.transform(spec[tr]), scaler.transform(spec[te])
        sel = SelectKBest(f_classif, k=K_FEATS).fit(spec_tr, y_chunk[tr])
        spec_tr, spec_te = sel.transform(spec_tr), sel.transform(spec_te)
        topo_tr, topo_te, y_tr = topo[tr], topo[te], y_chunk[tr]

        if PROTOCOLO == "grupo":
            # como no 03: o teste é a validação da parada antecipada
            ajuste = np.ones(len(tr), dtype=bool)
            validacao = ([topo_te, spec_te], y_chunk[te])
        else:
            # honesto: separa 20% das crianças DO TREINO para a parada antecipada
            c_fit, c_val = train_test_split(tr_c, test_size=0.2, stratify=y_child[tr_c],
                                            random_state=1000 * s + f)
            ajuste = np.isin(pid_chunk[tr], pids_u[c_fit])
            val = ~ajuste
            assert not set(pid_chunk[te]) & set(pid_chunk[tr][val]), "criança de teste na validação"
            validacao = ([topo_tr[val], spec_tr[val]], y_tr[val])

        y_aj = y_tr[ajuste]
        pesos = {0: len(y_aj) / (2.0 * np.sum(y_aj == 0)), 1: len(y_aj) / (2.0 * np.sum(y_aj == 1))}
        model = g.criar_rede_convolucional_hibrida(n_canais, K_FEATS)
        parada = g.callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                           restore_best_weights=True, verbose=0)
        model.fit([topo_tr[ajuste], spec_tr[ajuste]], y_aj,
                  validation_data=validacao, epochs=MAX_EPOCAS, batch_size=16,
                  class_weight=pesos, callbacks=[parada], verbose=0)
        prob_chunk[te] = model.predict([topo_te, spec_te], verbose=0).ravel()
        print(f"   sorteio {s} | partição {f + 1}/5 | {time.time() - t0:.0f} s", flush=True)

    # uma probabilidade por criança: média dos seus blocos
    prob_child = pd.Series(prob_chunk).groupby(pid_chunk).mean().reindex(pids_u).values
    corte = CORTE
    if PROTOCOLO == "grupo":
        # como no 03: varre cortes de 0,30 a 0,70 e fica com o de maior acurácia balanceada
        # nas próprias previsões finais
        corte = max(np.linspace(0.30, 0.70, 100),
                    key=lambda th: balanced_accuracy_score(y_child, (prob_child >= th).astype(int)))
    return metricas(y_child, prob_child, corte), prob_child, corte


resultados, probs, cortes = [], [], []
for s in range(N_REP):
    r, p, c = um_sorteio(s)
    resultados.append(r); probs.append(p); cortes.append(c)
    print(f"sorteio {s}: AUC {r['AUC']:.3f} | balanceada {r['Balanceada']:.3f} | "
          f"F1 macro {r['F1 macro']:.3f} | F1 TEA {r['F1 TEA']:.3f} | corte {c:.2f}", flush=True)

linha = {"matriz": MATRIZ, "protocolo": PROTOCOLO, "sorteios": N_REP}
for k in resultados[0]:
    v = np.array([r[k] for r in resultados])
    linha[k] = f"{v.mean():.3f} ± {v.std():.3f}"
    linha[k + "_media"] = float(v.mean())
linha["corte médio"] = f"{np.mean(cortes):.2f}"
df = pd.DataFrame([linha])
cols = ["matriz", "protocolo", "sorteios", "AUC", "Balanceada", "Recall TEA", "Recall TD",
        "F1 TEA", "F1 macro", "corte médio"]
pd.set_option("display.width", 250)
print("\n" + df[cols].to_string(index=False))
nome = f"{MATRIZ}_{PROTOCOLO}"
df.to_csv(SAIDA / f"auditoria_dl_{nome}.csv", index=False, encoding="utf-8-sig")
np.savez(SAIDA / f"oof_dl_{nome}.npz", prob=np.array(probs), y=y_child, pids=pids_u)
print(f"\nSalvo em {SAIDA / ('auditoria_dl_' + nome + '.csv')}")