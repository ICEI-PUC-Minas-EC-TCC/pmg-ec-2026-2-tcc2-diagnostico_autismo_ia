# 01b_extracao_ica.py
"""
Mesma extração do 01_extracao.py, com UMA mudança: ICA para remover
componentes de olho ANTES de calcular as features.

Uso (na pasta do projeto, com a venv ativa):
    python 01b_extracao_ica.py rest
    python 01b_extracao_ica.py assr fast

- Reaproveita as funções do 01_extracao.py (filtros, épocas, features idênticos).
- NÃO mexe nos arquivos do pipeline original: tudo vai para resultados/ica/.
- Guarda um arquivo por criança (cache): se o processo parar, é só rodar de novo.
"""
import os
import sys
import importlib

import numpy as np
import pandas as pd
import mne

import config

mne.set_log_level("ERROR")
orig = importlib.import_module("01_extracao")  # o nome começa com número, por isso importlib

# ---- Escolhas (todas ajustáveis) ------------------------------------------
LIMIAR_R = 0.40     # correlação mínima (em módulo) entre o componente e o indicador do olho
MAX_REMOVER = 4     # no máximo quantos componentes remover por gravação
SEMENTE = 97        # a ICA tem sorteio interno; fixar deixa o resultado reproduzível
SAIDA = os.path.join("resultados", "ica")
CACHE = os.path.join(SAIDA, "cache")
# ----------------------------------------------------------------------------


def zscore(a):
    return (a - a.mean(axis=-1, keepdims=True)) / a.std(axis=-1, keepdims=True)


def correlacoes_com_olho(ica, raw_fit):
    """Correlação de cada componente com dois indicadores do olho."""
    nomes = raw_fit.ch_names
    for c in ("Fp1", "Fp2", "F7", "F8"):
        if c not in nomes:
            raise ValueError(f"Canal {c} ausente; não dá para montar o indicador do olho.")
    dados = raw_fit.get_data()
    piscada = (dados[nomes.index("Fp1")] + dados[nomes.index("Fp2")]) / 2  # piscadas
    lateral = dados[nomes.index("F7")] - dados[nomes.index("F8")]          # olhar para os lados

    fontes = zscore(ica.get_sources(raw_fit).get_data())
    n = fontes.shape[1]
    r_piscada = fontes @ zscore(piscada) / n
    r_lateral = fontes @ zscore(lateral) / n
    return r_piscada, r_lateral


def escolher_componentes(r_piscada, r_lateral):
    forca = np.maximum(np.abs(r_piscada), np.abs(r_lateral))
    ordem = np.argsort(-forca)
    candidatos = [int(i) for i in ordem if forca[i] >= LIMIAR_R]
    return sorted(candidatos[:MAX_REMOVER])


def limpar_com_ica(raw):
    """Recebe o raw já pré-processado pelo grupo; devolve o raw sem os componentes de olho."""
    # A ICA aprende melhor com filtro passa-alta de 1 Hz; o resultado é aplicado no sinal original.
    raw_fit = raw.copy().filter(1.0, None, fir_design="firwin", verbose=False)

    # Com referência média o sinal perde 1 grau de liberdade: n canais -> n-1 componentes.
    n_comp = len(raw.ch_names) - 1
    ica = mne.preprocessing.ICA(
        n_components=n_comp, method="fastica", random_state=SEMENTE, max_iter=1000
    )
    ica.fit(raw_fit, verbose=False)

    r_p, r_l = correlacoes_com_olho(ica, raw_fit)
    excluir = escolher_componentes(r_p, r_l)
    ica.apply(raw, exclude=excluir, verbose=False)
    return raw, excluir, r_p, r_l


def tabela_criancas(p_key):
    task_kw, completed_col = config.PARADIGMS[p_key]
    df = pd.read_csv(config.PARTICIPANTS_FILE, sep="\t")
    df = df[df["group"].isin(["ASD", "TD"])]
    df = df[df[completed_col] == "yes"].reset_index(drop=True)
    return task_kw, df


def processar_paradigma(p_key):
    task_kw, df = tabela_criancas(p_key)
    os.makedirs(CACHE, exist_ok=True)
    caminho_log = os.path.join(SAIDA, f"log_ica_{p_key}.csv")
    print(f"\n---> {p_key.upper()}: {len(df)} crianças")

    for i, row in df.iterrows():
        pid = row["participant_id"]
        label = 1 if row["group"] == "ASD" else 0
        caminho = os.path.join(CACHE, f"{p_key}_{pid}.npz")
        if os.path.exists(caminho):
            continue

        arquivos = orig.encontrar_arquivos_bdf(pid, task_kw)
        if not arquivos:
            print(f"[AVISO] sem .bdf para {pid}")
            continue

        try:
            feats_lista, linhas_log = [], []
            for f in arquivos:
                raw = orig.preprocess_raw(f)
                raw, excl, r_p, r_l = limpar_com_ica(raw)
                feats_lista.append(orig.extract_features(raw))
                linhas_log.append({
                    "participante_id": pid,
                    "arquivo": os.path.basename(f),
                    "n_removidos": len(excl),
                    "componentes": " ".join(map(str, excl)),
                    "max_r_piscada": float(np.max(np.abs(r_p))),
                    "max_r_lateral": float(np.max(np.abs(r_l))),
                })
            feats = np.vstack(feats_lista)
            np.savez(caminho, feats=feats, label=label,
                     arquivo=np.array(os.path.basename(arquivos[0])))
            pd.DataFrame(linhas_log).to_csv(
                caminho_log, mode="a", header=not os.path.exists(caminho_log), index=False
            )
            print(f"[{p_key.upper()} {i + 1}/{len(df)}] {pid} ({row['group']}) "
                  f"-> {len(feats)} épocas, removidos: {[l['n_removidos'] for l in linhas_log]}")
        except Exception as e:
            print(f"[ERRO] {pid} ({p_key}): {e}")


def montar(p_key):
    """Junta os arquivos por criança em X, y e metadados, na mesma ordem do original."""
    _, df = tabela_criancas(p_key)
    X_list, y_list, meta = [], [], []
    for _, row in df.iterrows():
        pid = row["participant_id"]
        caminho = os.path.join(CACHE, f"{p_key}_{pid}.npz")
        if not os.path.exists(caminho):
            continue
        d = np.load(caminho)
        feats = d["feats"]
        X_list.append(feats)
        y_list.append(np.full(len(feats), int(d["label"])))
        meta.extend({
            "arquivo": str(d["arquivo"]),
            "participante_id": pid,
            "grupo": row["group"],
            "paradigma": p_key,
        } for _ in range(len(feats)))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    df_meta = pd.DataFrame(meta)
    np.save(os.path.join(SAIDA, f"X_ica_{p_key}.npy"), X)
    np.save(os.path.join(SAIDA, f"y_ica_{p_key}.npy"), y)
    df_meta.to_csv(os.path.join(SAIDA, f"meta_ica_{p_key}.csv"), index=False)
    print(f"{p_key.upper()}: X = {X.shape[0]} épocas x {X.shape[1]} features, "
          f"{df_meta['participante_id'].nunique()} crianças")
    return df_meta


def conferir_com_original(p_key, df_meta_novo):
    """A ICA não muda o número de épocas: confere criança a criança com a matriz original."""
    try:
        meta_old = pd.read_csv(config.METADATA_PATH)
        if "paradigma" not in meta_old.columns:
            meta_old["paradigma"] = "rest"
        meta_old = meta_old[meta_old["paradigma"] == p_key]
        a = meta_old.groupby("participante_id").size()
        b = df_meta_novo.groupby("participante_id").size()
        comum = a.index.intersection(b.index)
        diferentes = [p for p in comum if a[p] != b[p]]
        print(f"Conferência com a matriz original: {len(comum)} crianças em comum, "
              f"{len(diferentes)} com número de épocas diferente {diferentes[:5]}")
    except Exception as e:
        print(f"[AVISO] não consegui conferir com o original ({e})")


if __name__ == "__main__":
    paradigmas = sys.argv[1:] or ["rest"]
    for p in paradigmas:
        if p not in config.PARADIGMS:
            raise SystemExit(f"Paradigma '{p}' não existe. Opções: {list(config.PARADIGMS)}")
    os.makedirs(SAIDA, exist_ok=True)
    for p in paradigmas:
        processar_paradigma(p)
        conferir_com_original(p, montar(p))