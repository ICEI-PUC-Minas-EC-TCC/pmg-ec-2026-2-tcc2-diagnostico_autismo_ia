# auditoria_modelos.py
"""
Auditoria do olho em outros modelos, modelo só com os indicadores do olho e
métricas por classe (recall, precisão e F1), na tarefa de repouso.

Uso (na pasta do projeto, com a venv ativa; crie antes a pasta resultados\\modelos):
    python auditoria_modelos.py                 -> matriz original, 10 sorteios
    python auditoria_modelos.py ica             -> matriz com ICA, 10 sorteios
    python auditoria_modelos.py original 3      -> teste rápido, 3 sorteios

Saídas: tabela no terminal e resultados/modelos/auditoria_modelos_<matriz>.csv
"""
import importlib
import sys
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import mne
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

mne.set_log_level("ERROR")
MATRIZ = sys.argv[1] if len(sys.argv) > 1 else "original"
N_REP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
CORTE = 0.50                      # corte fixo, como nas outras auditorias
SAIDA = Path("resultados") / "modelos"
SAIDA.mkdir(parents=True, exist_ok=True)

g = importlib.import_module("02_treinamento_ml")
cfg = g.config

# 1) Uma linha por criança (repouso), igual aos outros scripts
if MATRIZ == "ica":
    pasta = Path("resultados") / "ica"
    X = np.load(pasta / "X_ica_rest.npy")
    y = np.load(pasta / "y_ica_rest.npy")
    meta = pd.read_csv(pasta / "meta_ica_rest.csv")
else:
    X = np.load(cfg.X_FEATURES_PATH)
    y = np.load(cfg.Y_LABELS_PATH)
    meta = pd.read_csv(cfg.METADATA_PATH)

mask = meta["paradigma"].values == "rest"
pids_ep = meta["participante_id"].values[mask]
X_ep, y_ep = X[mask], y[mask]
del X
ids = pd.unique(pids_ep)
Xs = np.nan_to_num(np.array([g.extrair_assinatura_limpa(X_ep[pids_ep == p]) for p in ids]))
ys = np.array([int(y_ep[pids_ep == p][0]) for p in ids])
print(f"Matriz: {MATRIZ} | crianças: {len(ids)} | TEA: {int(ys.sum())} | "
      f"TD: {int((ys == 0).sum())} | sorteios: {N_REP}")

# 2) Sexo e idade
part = pd.read_csv(cfg.PARTICIPANTS_FILE, sep="\t").set_index("participant_id")
sexo = pd.factorize(part.loc[ids, "sex"])[0]
idade = pd.to_numeric(part.loc[ids, "age"], errors="coerce").values
SEXO_IDADE = np.column_stack([idade, sexo])

# 3) Ordem dos canais e mapa das colunas (igual ao auditoria_proxy_ocular.py)
arq = sorted(Path(cfg.DATASET_DIR).glob("sub-*/eeg/*Restingstate*_eeg.bdf"))[0]
raw = mne.io.read_raw_bdf(arq, preload=False, verbose=False)
raw.pick([ch for ch in cfg.CANAIS_10_20 if ch in raw.ch_names])
ordem = [str(c) for c in raw.ch_names]
assert len(ordem) == 19
BLOCO, N_CONN = 836, 171
ii, jj = np.triu_indices(19, k=1)
BANDAS = ["delta", "teta", "alfa", "beta"]


def col_par(a, b, banda="delta"):
    i, j = sorted([ordem.index(a), ordem.index(b)])
    k = int(np.where((ii == i) & (jj == j))[0][0])
    return BANDAS.index(banda) * N_CONN + k


def colunas(canais_ok, bandas=BANDAS):
    arr = np.array(ordem)
    ok = np.isin(arr[ii], list(canais_ok)) & np.isin(arr[jj], list(canais_ok))
    pares = np.where(ok)[0]
    idx = np.concatenate([BANDAS.index(b) * N_CONN + pares for b in bandas])
    return np.concatenate([idx, idx + BLOCO])        # mediana + amplitude interquartil


PROXIES = [col_par("F7", "F8"), col_par("Fp1", "Fp2")]   # indicadores do olho (delta)

# 4) Modelos (o pré-processamento e a seleção das 60 colunas são iguais para todos)
MODELOS = {
    "SVM (do grupo)": lambda: SVC(C=1.0, kernel="rbf", class_weight="balanced",
                                  probability=True, random_state=cfg.RANDOM_STATE),
    "Regressão logística": lambda: LogisticRegression(C=1.0, class_weight="balanced",
                                                      max_iter=5000),
    "Floresta aleatória": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=cfg.RANDOM_STATE, n_jobs=-1),
    "Gradient boosting": lambda: GradientBoostingClassifier(random_state=cfg.RANDOM_STATE),
}


def pipe_selecao(clf_fab, n_cols):
    return Pipeline([
        ("scaler", RobustScaler()),
        ("selector", SelectKBest(f_classif, k=min(60, n_cols))),
        ("clf", clf_fab()),
    ])


def pipe_pequeno(clf_fab):
    """Para poucas colunas (indicadores do olho, sexo e idade): sem seleção."""
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", clf_fab()),
    ])


def metricas(y_, prob):
    pred = (prob >= CORTE).astype(int)
    return {
        "AUC": roc_auc_score(y_, prob),
        "Balanceada": balanced_accuracy_score(y_, pred),
        "Recall TEA": recall_score(y_, pred, pos_label=1, zero_division=0),
        "Precisão TEA": precision_score(y_, pred, pos_label=1, zero_division=0),
        "Acurácia": accuracy_score(y_, pred),
        "F1 TEA": f1_score(y_, pred, pos_label=1, zero_division=0),
        "Recall TD": recall_score(y_, pred, pos_label=0, zero_division=0),
        "F1 macro": f1_score(y_, pred, average="macro", zero_division=0),
    }


def avaliar(M, montar, n_rep=N_REP, ajuste=None):
    """Validação cruzada por criança (5 partições, n_rep sorteios).
    Se 'ajuste' vier, essas colunas são descontadas de M (regressão ajustada
    só no treino de cada partição)."""
    resultados = []
    for s in range(n_rep):
        prob = np.zeros(len(ys))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        for tr, te in cv.split(M, ys):
            A, B = M[tr], M[te]
            if ajuste is not None:
                P = np.column_stack([np.ones(len(ys)), ajuste])
                coef, *_ = np.linalg.lstsq(P[tr], A, rcond=None)
                A, B = A - P[tr] @ coef, B - P[te] @ coef
            modelo = montar(M.shape[1])
            modelo.fit(A, ys[tr])
            prob[te] = modelo.predict_proba(B)[:, 1]
        resultados.append(metricas(ys, prob))
    return resultados


linhas = []


def registrar(modelo, condicao, res):
    linha = {"modelo": modelo, "condicao": condicao}
    for k in res[0]:
        v = np.array([r[k] for r in res])
        linha[k] = f"{v.mean():.3f} ± {v.std():.3f}"
        linha[k + "_media"] = float(v.mean())
        linha[k + "_dp"] = float(v.std())
    linhas.append(linha)


# 5) Referência: responder sempre TEA
prev = ys.mean()
f1_tea = 2 * prev / (prev + 1)
linhas.append({
    "modelo": "Referência", "condicao": "Responder sempre TEA",
    "AUC": "0.500", "Balanceada": "0.500", "Recall TEA": "1.000",
    "Precisão TEA": f"{prev:.3f}", "F1 TEA": f"{f1_tea:.3f}",
    "Recall TD": "0.000", "F1 macro": f"{f1_tea / 2:.3f}",
})

# 6) Conjuntos de colunas
todas = np.arange(Xs.shape[1])
conect = colunas(ordem)
conect_sem_proxies = np.array([c for c in conect if c not in set(PROXIES)])
sem_olho = colunas(set(ordem) - {"Fp1", "Fp2", "F7", "F8"})

# 7) Mesmos testes em cada modelo
for nome, fab in MODELOS.items():
    print(f"\n=== {nome} ===", flush=True)
    montar = lambda n, fab=fab: pipe_selecao(fab, n)

    registrar(nome, "Todas as colunas", avaliar(Xs[:, todas], montar))
    print("  todas as colunas: ok", flush=True)
    registrar(nome, "Conectividade (4 bandas)", avaliar(Xs[:, conect], montar))
    print("  conectividade: ok", flush=True)
    registrar(nome, "Conectividade, descontando F7-F8 e Fp1-Fp2",
              avaliar(Xs[:, conect_sem_proxies], montar, ajuste=Xs[:, PROXIES]))
    print("  descontando indicadores: ok", flush=True)
    registrar(nome, "Conectividade, sem Fp1, Fp2, F7 e F8",
              avaliar(Xs[:, sem_olho], montar))
    print("  sem canais do olho: ok", flush=True)

    rng2 = np.random.default_rng(1)
    outros = [c for c in ordem if c not in {"Fp1", "Fp2", "F7", "F8"}]
    auc4 = []
    for _ in range(8):
        fora = set(rng2.choice(outros, size=4, replace=False))
        auc4.append(np.mean([r["AUC"] for r in avaliar(
            Xs[:, colunas(set(ordem) - fora)], montar, n_rep=3)]))
    linhas.append({"modelo": nome, "condicao": "Controle: sem 4 canais ao acaso",
                   "AUC": f"{np.mean(auc4):.3f} (de {np.min(auc4):.3f} a {np.max(auc4):.3f})"})
    
    # controle: descontar 2 pares posteriores sorteados no lugar dos indicadores
    rng = np.random.default_rng(0)
    post = ["P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
    pares_post = [col_par(a, b) for ia, a in enumerate(post) for b in post[ia + 1:]]
    aucs = []
    for _ in range(5):
        dois = list(rng.choice(pares_post, size=2, replace=False))
        cols = np.array([c for c in conect if c not in set(dois)])
        aucs.append(np.mean([r["AUC"] for r in
                             avaliar(Xs[:, cols], montar, n_rep=3, ajuste=Xs[:, dois])]))
    linhas.append({"modelo": nome,
                   "condicao": "Controle: descontando 2 pares posteriores ao acaso",
                   "AUC": f"{np.mean(aucs):.3f} (de {np.min(aucs):.3f} a {np.max(aucs):.3f})"})
    print("  controle de pares posteriores: ok", flush=True)

# 8) Modelos só com os indicadores do olho (e referências sem EEG)
print("\n=== Modelos só com poucas colunas ===", flush=True)
conjuntos = {
    "Só os 2 indicadores do olho (F7-F8 e Fp1-Fp2)": Xs[:, PROXIES],
    "Só F7-F8": Xs[:, [PROXIES[0]]],
    "Piso: sexo e idade": SEXO_IDADE,
    "Indicadores do olho + sexo e idade": np.column_stack([Xs[:, PROXIES], SEXO_IDADE]),
}
for nome_modelo in MODELOS:
    fab = MODELOS[nome_modelo]
    for nome_conj, M in conjuntos.items():
        registrar(nome_modelo, nome_conj, avaliar(M, lambda n, fab=fab: pipe_pequeno(fab)))
        print(f"  {nome_modelo} | {nome_conj}: ok", flush=True)

# 9) Tabela final
df = pd.DataFrame(linhas)
cols_exib = ["modelo", "condicao", "AUC", "Balanceada", "Recall TEA",
             "Precisão TEA", "F1 TEA", "Recall TD", "F1 macro"]
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
print("\n" + df[cols_exib].fillna("").to_string(index=False))
saida_csv = SAIDA / f"auditoria_modelos_{MATRIZ}.csv"
df.to_csv(saida_csv, index=False, encoding="utf-8-sig")
print(f"\nSalvo em {saida_csv}")