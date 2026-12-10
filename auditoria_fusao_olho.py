# auditoria_fusao_olho.py
"""
Auditoria da Super-Fusão Multi-Paradigma (Fase 4 de 05_fusao_multi_paradigma.py).

Uso (na pasta do projeto, com a venv ativa; crie antes a pasta resultados\\fusao):
    python auditoria_fusao_olho.py                 -> matriz original, 3 controles
    python auditoria_fusao_olho.py ica             -> matriz com ICA (rest, fast e assr)
    python auditoria_fusao_olho.py original 1      -> teste rápido (1 controle)

O que faz:
 1) Reproduz as 10 especialistas e as 2 fusões do repositório. Confira se o modo
    "Pesos do repositório" da condição "Original" dá 82,52% (fusão 1) e 80,60% balanceada (fusão 2).
 2) Avalia cada fusão de três jeitos:
      - pesos do repositório + limiar de Youden (como no 05; otimista, escolhidos nas mesmas crianças);
      - pesos iguais (sem ajuste nenhum);
      - empilhamento: regressão logística sobre as notas das especialistas, em validação
        cruzada por criança, limiar 0,5 (menos otimista; não é perfeitamente aninhado).
 3) Repete tudo descontando os indicadores do olho (F7-F8 e Fp1-Fp2 em delta), com a
    regressão ajustada só no treino de cada partição, dentro de cada especialista.
 4) Controle: descontar 2 pares posteriores sorteados no lugar dos indicadores.
 5) Piso: sexo e idade.
As notas (OOF) de cada condição ficam em resultados/fusao/; se o processo parar, rode de
novo e ele reaproveita o que já foi feito (apague os oofs_*.npz para refazer do zero).
"""
import importlib
import os
import sys
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import mne
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

mne.set_log_level("ERROR")
MATRIZ = sys.argv[1] if len(sys.argv) > 1 else "original"
N_CONTROLES = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SAIDA = Path("resultados") / "fusao"
SAIDA.mkdir(parents=True, exist_ok=True)

m05 = importlib.import_module("05_fusao_multi_paradigma")   # funções do grupo
cfg = m05.config


# ---------------------------------------------------------------- dados
def carregar_dados():
    if MATRIZ != "ica":
        return m05.carregar_ou_construir_cache()
    pasta = Path("resultados") / "ica"
    cache = pasta / "cache_multi_ica.npz"
    if cache.exists():
        return np.load(cache, allow_pickle=True)
    print("[ICA] Construindo tensores e características de Riemann com as matrizes com ICA...")
    d = {}
    for p in ["rest", "fast", "assr"]:
        X = np.load(pasta / f"X_ica_{p}.npy")
        y = np.load(pasta / f"y_ica_{p}.npy")
        meta = pd.read_csv(pasta / f"meta_ica_{p}.csv")
        topo, spec, y_c, grp = m05.reconstruir_tensor_e_espectral(
            X, meta["participante_id"].values, y, n_chunks=6)
        d[f"{p}_topo"], d[f"{p}_spec"] = topo, spec
        d[f"{p}_riem"] = m05.extrair_features_riemann_e_grafo(topo)
        d[f"{p}_y"], d[f"{p}_grp"] = y_c, grp
        print(f"  {p}: ok", flush=True)
    np.savez(cache, **d)
    return np.load(cache, allow_pickle=True)


print(f"Matriz: {MATRIZ} | controles: {N_CONTROLES}", flush=True)
data = carregar_dados()

rest_grp, rest_y = data["rest_grp"], data["rest_y"]
folds_pids = []
for tr_idx, te_idx in GroupKFold(n_splits=5).split(data["rest_spec"], rest_y, groups=rest_grp):
    folds_pids.append((set(rest_grp[tr_idx]), set(rest_grp[te_idx])))
pids_103 = pd.unique(rest_grp)
y_103 = np.array([rest_y[rest_grp == pid][0] for pid in pids_103])
pid_to_idx = {pid: i for i, pid in enumerate(pids_103)}
print(f"Crianças: {len(pids_103)} | TEA: {int(y_103.sum())} | TD: {int((y_103 == 0).sum())}")

paradigms = {}
for p in ["rest", "fast", "assr"]:
    spec, riem = data[f"{p}_spec"], data[f"{p}_riem"]
    paradigms[p] = {
        "topo": data[f"{p}_topo"], "spec": spec, "riem": riem,
        "comb": np.nan_to_num(np.hstack([spec, riem]), nan=0.0, posinf=0.0, neginf=0.0),
        "y": data[f"{p}_y"], "grp": data[f"{p}_grp"],
    }

for p_stim, p_delta in [("fast", "delta_fast"), ("assr", "delta_assr")]:
    topo_d, spec_d, riem_d, comb_d, y_d, grp_d = [], [], [], [], [], []
    grp_stim = paradigms[p_stim]["grp"]
    for pid in pd.unique(grp_stim):
        if pid not in pid_to_idx:
            continue
        m_r = paradigms["rest"]["grp"] == pid
        m_s = paradigms[p_stim]["grp"] == pid
        topo_d.append(paradigms[p_stim]["topo"][m_s] - paradigms["rest"]["topo"][m_r])
        spec_d.append(paradigms[p_stim]["spec"][m_s] - paradigms["rest"]["spec"][m_r])
        riem_d.append(paradigms[p_stim]["riem"][m_s] - paradigms["rest"]["riem"][m_r])
        comb_d.append(paradigms[p_stim]["comb"][m_s] - paradigms["rest"]["comb"][m_r])
        y_d.append(paradigms[p_stim]["y"][m_s])
        grp_d.append(grp_stim[m_s])
    paradigms[p_delta] = {
        "topo": np.vstack(topo_d), "spec": np.vstack(spec_d), "riem": np.vstack(riem_d),
        "comb": np.vstack(comb_d), "y": np.concatenate(y_d), "grp": np.concatenate(grp_d),
    }

# Ordem dos canais e coluna dos pares na banda delta (mediana), no vetor 'spec'
arq = sorted(Path(cfg.DATASET_DIR).glob("sub-*/eeg/*Restingstate*_eeg.bdf"))[0]
raw = mne.io.read_raw_bdf(arq, preload=False, verbose=False)
raw.pick([ch for ch in cfg.CANAIS_10_20 if ch in raw.ch_names])
ordem = [str(c) for c in raw.ch_names]
assert len(ordem) == 19
ii, jj = np.triu_indices(19, k=1)


def col_delta(a, b):
    i, j = sorted([ordem.index(a), ordem.index(b)])
    return int(np.where((ii == i) & (jj == j))[0][0])


PROXIES = [col_delta("F7", "F8"), col_delta("Fp1", "Fp2")]
POST = ["P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
PARES_POST = [col_delta(a, b) for ia, a in enumerate(POST) for b in POST[ia + 1:]]


# ----------------------------------------------------- especialistas (iguais ao 05)
def lr(f): return LogisticRegression(C=0.2, class_weight="balanced", max_iter=500, random_state=42 + f)
def svm(f): return SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42 + f)
def et(f): return ExtraTreesClassifier(n_estimators=300, max_depth=6, class_weight="balanced", random_state=42 + f)
def mlp(f): return MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=300, random_state=42 + f)


# nome: (paradigma, tipo de característica, classificador, k, por_chunk)
ESPECIALISTAS = {
    "rest_lr40": ("rest", "spec", lr, 40, False),
    "rest_comb_lr60": ("rest", "comb", lr, 60, False),
    "rest_comb_svm40": ("rest", "comb", svm, 40, False),
    "rest_comb_et60": ("rest", "comb", et, 60, False),
    "fast_riem_svm40": ("fast", "riem", svm, 40, True),
    "fast_riem_mlp60": ("fast", "riem", mlp, 60, False),
    "fast_comb_svm40": ("fast", "comb", svm, 40, False),
    "assr_comb_mlp60": ("assr", "comb", mlp, 60, False),
    "dassr_spec_lr100": ("delta_assr", "spec", lr, 100, True),
    "dfast_spec_mlp60": ("delta_fast", "spec", mlp, 60, True),
}


def rodar_especialista(cfgs, ajuste=None):
    """Mesma lógica do avaliar_ml do 05. Se 'ajuste' vier (índices de colunas do vetor
    'spec'), essas colunas são descontadas das demais, com a regressão ajustada só no
    treino de cada partição; as próprias colunas saem do conjunto."""
    p, tipo, clf_fn, k_best, por_chunk = cfgs
    dados = paradigms[p]
    X_all, y_all, grp_all = dados[tipo], dados["y"], dados["grp"]
    n_prox = 0
    if ajuste is not None:
        prox = dados["spec"][:, ajuste]
        if tipo in ("spec", "comb"):
            X_all = np.delete(X_all, ajuste, axis=1)
        X_all = np.hstack([X_all, prox])
        n_prox = len(ajuste)

    if not por_chunk:
        pids_u = pd.unique(grp_all)
        X_all = np.array([np.median(X_all[grp_all == pid], axis=0) for pid in pids_u])
        y_all = np.array([y_all[grp_all == pid][0] for pid in pids_u])
        grp_all = pids_u

    oof = np.full(len(pids_103), np.nan)
    for fold_idx, (tr_pids, te_pids) in enumerate(folds_pids):
        m_tr = np.isin(grp_all, list(tr_pids))
        m_te = np.isin(grp_all, list(te_pids))
        X_tr, X_te, y_tr = X_all[m_tr], X_all[m_te], y_all[m_tr]
        grp_te = grp_all[m_te]

        if n_prox:
            A_tr, P_tr = X_tr[:, :-n_prox].astype(float), X_tr[:, -n_prox:].astype(float)
            A_te, P_te = X_te[:, :-n_prox].astype(float), X_te[:, -n_prox:].astype(float)
            Ptr = np.column_stack([np.ones(len(P_tr)), P_tr])
            Pte = np.column_stack([np.ones(len(P_te)), P_te])
            coef, *_ = np.linalg.lstsq(Ptr, A_tr, rcond=None)
            X_tr, X_te = A_tr - Ptr @ coef, A_te - Pte @ coef

        scaler = RobustScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        sel = SelectKBest(f_classif, k=min(k_best, X_tr_s.shape[1]))
        X_tr_sel = sel.fit_transform(X_tr_s, y_tr)
        X_te_sel = sel.transform(X_te_s)

        clf = clf_fn(fold_idx)
        clf.fit(X_tr_sel, y_tr)
        probs = clf.predict_proba(X_te_sel)[:, 1]
        for pid in pd.unique(grp_te):
            if pid in pid_to_idx:
                oof[pid_to_idx[pid]] = np.mean(probs[grp_te == pid])
    return oof


def obter_oofs(rotulo, ajuste=None):
    caminho = SAIDA / f"oofs_{MATRIZ}_{rotulo}.npz"
    if caminho.exists():
        d = np.load(caminho)
        print(f"  [{rotulo}] reaproveitando {caminho.name}", flush=True)
        return {k: d[k] for k in ESPECIALISTAS}
    print(f"  [{rotulo}] calculando as 10 especialistas...", flush=True)
    oofs = {}
    for nome, cfgs in ESPECIALISTAS.items():
        oofs[nome] = rodar_especialista(cfgs, ajuste)
        print(f"    {nome}: ok", flush=True)
    np.savez(caminho, **oofs)
    return oofs


# ---------------------------------------------------------------- fusões
def norm_z(p):
    res = p.copy()
    m = ~np.isnan(res)
    res[m] = (res[m] - np.mean(res[m])) / (np.std(res[m]) + 1e-8)
    return 1.0 / (1.0 + np.exp(-res))


def fundir(oofs, nomes, pesos):
    P = np.column_stack([norm_z(oofs[n]) for n in nomes])
    W = np.where(np.isnan(P), 0.0, np.asarray(pesos, dtype=float))
    return np.sum(np.where(np.isnan(P), 0.0, P) * W, axis=1) / np.sum(W, axis=1)


W_REC = np.array([0.351, 0.027, 0.163, 0.073, 0.100, 0.287])
W_BAL = np.array([0.257, 0.047, 0.169, 0.130, 0.324, 0.068])
FUSOES = {
    "Fusão 1 (82,52% no repositório)": (
        ["rest_lr40", "fast_riem_svm40", "fast_riem_mlp60", "fast_comb_svm40",
         "assr_comb_mlp60", "dassr_spec_lr100"], W_REC),
    "Fusão 2 (80,60% balanceada)": (
        ["rest_lr40", "rest_comb_lr60", "rest_comb_svm40", "rest_comb_et60",
         "dassr_spec_lr100", "dfast_spec_mlp60"], W_BAL),
}


N_TEA = int(y_103.sum())
N_TD = int((y_103 == 0).sum())


def f1_por_classe(sen, esp):
    """F1 de TEA, F1 de TD e F1 macro, a partir da sensibilidade, da especificidade e do
    tamanho de cada classe (reconstrói a matriz de confusão: acertos e erros de cada classe)."""
    sen, esp = float(sen), float(esp)
    if sen > 1.0 or esp > 1.0:               # caso venham em porcentagem
        sen, esp = sen / 100.0, esp / 100.0
    tp, tn = sen * N_TEA, esp * N_TD         # acertos em TEA e em TD
    fn, fp = N_TEA - tp, N_TD - tn           # erros em TEA e em TD
    f1_tea = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1_td = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) > 0 else 0.0
    return f1_tea, f1_td, (f1_tea + f1_td) / 2


def resumo_fixo(prob, th=0.5):
    pred = (prob >= th).astype(int)
    sen = recall_score(y_103, pred, pos_label=1, zero_division=0)
    esp = recall_score(y_103, pred, pos_label=0, zero_division=0)
    f1_tea, _, f1_macro = f1_por_classe(sen, esp)
    return {
        "AUC": roc_auc_score(y_103, prob),
        "Acurácia": float(np.mean(pred == y_103)),
        "Balanceada": balanced_accuracy_score(y_103, pred),
        "Sensibilidade TEA": sen,
        "Precisão TEA": precision_score(y_103, pred, pos_label=1, zero_division=0),
        "Especificidade TD": esp,
        "F1 TEA": f1_tea,
        "F1 macro": f1_macro,
    }


def resumo_youden(prob):
    acc, bal, esp, sen, _, _ = m05.otimizar_youden(y_103, prob)
    f1_tea, _, f1_macro = f1_por_classe(sen, esp)
    sen_f, esp_f = float(sen), float(esp)
    if sen_f > 1.0 or esp_f > 1.0:           # caso venham em porcentagem
        sen_f, esp_f = sen_f / 100.0, esp_f / 100.0
    tp, fp = sen_f * N_TEA, (1 - esp_f) * N_TD
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {"AUC": roc_auc_score(y_103, prob), "Acurácia": float(acc), "Balanceada": float(bal),
            "Sensibilidade TEA": float(sen), "Especificidade TD": float(esp),
            "Precisão TEA": prec,
            "F1 TEA": f1_tea, "F1 macro": f1_macro}


def empilhar(oofs, nomes, n_rep=10):
    """Regressão logística sobre as notas das especialistas, em CV por criança, limiar 0,5.
    Estimativa menos otimista que os pesos fixos, mas não perfeitamente aninhada."""
    P = np.column_stack([norm_z(oofs[n]) for n in nomes])
    P = np.where(np.isnan(P), 0.5, P)
    saidas = []
    for s in range(n_rep):
        prob = np.zeros(len(y_103))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        for tr, te in cv.split(P, y_103):
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
            m.fit(P[tr], y_103[tr])
            prob[te] = m.predict_proba(P[te])[:, 1]
        saidas.append(resumo_fixo(prob))
    return {k: float(np.mean([r[k] for r in saidas])) for k in saidas[0]}


# ---------------------------------------------------------------- rodada
print("\n--- Especialistas ---", flush=True)
oofs_base = obter_oofs("base")
oofs_desc = obter_oofs("desc", ajuste=PROXIES)
rng = np.random.default_rng(0)
oofs_ctrl = []
for i in range(N_CONTROLES):
    dois = [int(c) for c in rng.choice(PARES_POST, size=2, replace=False)]
    oofs_ctrl.append(obter_oofs(f"ctrl{i}", ajuste=dois))

linhas = []


def registrar(cond, fusao, metodo, d, obs=""):
    linhas.append({"condicao": cond, "fusao": fusao, "metodo": metodo, **d, "obs": obs})


for cond, oofs in (("Original", oofs_base), ("Descontando F7-F8 e Fp1-Fp2", oofs_desc)):
    for nome_f, (nomes, pesos) in FUSOES.items():
        registrar(cond, nome_f, "Pesos do repositório + Youden (otimista)",
                  resumo_youden(fundir(oofs, nomes, pesos)))
        registrar(cond, nome_f, "Pesos iguais + Youden", resumo_youden(fundir(oofs, nomes, np.ones(len(nomes)))))
        registrar(cond, nome_f, "Empilhamento em CV, limiar 0,5", empilhar(oofs, nomes))

for nome_f, (nomes, pesos) in FUSOES.items():
    aucs, bals, f1ts, f1ms = [], [], [], []
    for oofs in oofs_ctrl:
        r = resumo_youden(fundir(oofs, nomes, pesos))
        aucs.append(r["AUC"])
        bals.append(r["Balanceada"])
        f1ts.append(r["F1 TEA"])
        f1ms.append(r["F1 macro"])
    registrar(f"Controle: 2 pares posteriores ao acaso (média de {N_CONTROLES})", nome_f,
              "Pesos do repositório + Youden (otimista)",
              {"AUC": float(np.mean(aucs)), "Acurácia": np.nan, "Balanceada": float(np.mean(bals)),
               "Sensibilidade TEA": np.nan, "Especificidade TD": np.nan,
               "F1 TEA": float(np.mean(f1ts)), "F1 macro": float(np.mean(f1ms))},
              obs=f"AUC de {np.min(aucs):.3f} a {np.max(aucs):.3f}")

# especialistas individuais
esp_linhas = []
for nome in ESPECIALISTAS:
    def auc(o):
        m = ~np.isnan(o)
        return roc_auc_score(y_103[m], o[m])
    esp_linhas.append({
        "especialista": nome,
        "AUC original": auc(oofs_base[nome]),
        "AUC descontando indicadores": auc(oofs_desc[nome]),
        "AUC controle (média)": float(np.mean([auc(o[nome]) for o in oofs_ctrl])) if oofs_ctrl else np.nan,
    })

# piso: sexo e idade (CV repetida)
part = pd.read_csv(cfg.PARTICIPANTS_FILE, sep="\t").set_index("participant_id")
X_piso = np.column_stack([pd.to_numeric(part.loc[pids_103, "age"], errors="coerce").values,
                          pd.factorize(part.loc[pids_103, "sex"])[0]])
aucs_piso = []
for s in range(10):
    prob = np.zeros(len(y_103))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X_piso, y_103):
        m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                      ("clf", LogisticRegression(class_weight="balanced"))])
        m.fit(X_piso[tr], y_103[tr])
        prob[te] = m.predict_proba(X_piso[te])[:, 1]
    aucs_piso.append(roc_auc_score(y_103, prob))

# ---------------------------------------------------------------- saída
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
df_esp = pd.DataFrame(esp_linhas)
print("\n=== Especialistas (AUC por criança, 5 partições) ===")
print(df_esp.round(3).to_string(index=False))

df = pd.DataFrame(linhas)
print("\n=== Fusões ===")
print("Confira (condição Original, pesos do repositório): fusão 1 deve dar acurácia 82,52%; "
      "fusão 2, balanceada 80,60%.")
print(df.round(3).fillna("").to_string(index=False))
print(f"\nPiso (sexo e idade, regressão logística): AUC {np.mean(aucs_piso):.3f} ± {np.std(aucs_piso):.3f}")
_prev = N_TEA / (N_TEA + N_TD)
_f1_sempre = 2 * _prev / (_prev + 1)
print(f"Referência (responder sempre TEA): F1 TEA {_f1_sempre:.3f} | F1 macro {_f1_sempre / 2:.3f}")

df.to_csv(SAIDA / f"auditoria_fusao_{MATRIZ}.csv", index=False, encoding="utf-8-sig")
df_esp.to_csv(SAIDA / f"especialistas_{MATRIZ}.csv", index=False, encoding="utf-8-sig")
print(f"\nSalvo em {SAIDA}")
