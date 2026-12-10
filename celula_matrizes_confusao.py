# Célula autônoma: contagens médias da matriz de confusão (TEA = classe positiva) a partir dos CSVs.
# Rode na pasta do projeto. Copie as linhas impressas para a tabela do artigo.
import pandas as pd

N_TEA, N_TD = 63, 40


def fmt(x, casas):
    return f"{x:.{casas}f}".replace(".", ",")


def linha(nome, rec_tea, rec_td, casas=1):
    tp = rec_tea * N_TEA          # TEA corretamente identificados
    tn = rec_td * N_TD            # TD corretamente identificados
    fn, fp = N_TEA - tp, N_TD - tn
    print(f"{nome} & {fmt(tp, casas)} & {fmt(fn, casas)} & {fmt(tn, casas)} & {fmt(fp, casas)} \\\\")


# 1) Machine Learning com ICA (média de 10 sorteios)
ml = pd.read_csv("resultados/modelos/auditoria_modelos_ica.csv", encoding="utf-8-sig")
ml = ml[ml["condicao"] == "Conectividade (4 bandas)"].set_index("modelo")
nomes = {
    "SVM (do grupo)": "SVM",
    "Regressão logística": "Regressão Logística",
    "Floresta aleatória": "Floresta Aleatória",
    "Gradient boosting": r"\textit{Gradient Boosting}",
}
print("% ---- Machine Learning (com ICA) ----")
for m, n in nomes.items():
    linha(n, ml.loc[m, "Recall TEA_media"], ml.loc[m, "Recall TD_media"])

# 2) Rede neural (média de 10 sorteios)
print("\n% ---- Rede neural ----")
for matriz, n in [("original", "Rede neural (sem ICA)"), ("ica", "Rede neural (com ICA)")]:
    d = pd.read_csv(f"resultados/dl/auditoria_dl_{matriz}_honesto.csv", encoding="utf-8-sig").iloc[0]
    linha(n, d["Recall TEA_media"], d["Recall TD_media"])

# 3) Modelos híbridos
print("\n% ---- Modelos híbridos ----")
alvos = [
    ("original", "Pesos do repositório + Youden (otimista)", "média ponderada, sem ICA", 0),
    ("original", "Empilhamento em CV, limiar 0,5", "empilhamento, sem ICA", 1),
    ("ica", "Empilhamento em CV, limiar 0,5", "empilhamento, com ICA", 1),
]
for matriz, metodo, rotulo, casas in alvos:
    df = pd.read_csv(f"resultados/fusao/auditoria_fusao_{matriz}.csv", encoding="utf-8-sig")
    df = df[(df["condicao"] == "Original") & (df["metodo"] == metodo)]
    for _, r in df.iterrows():
        nome = "Fusão Global" if r["fusao"].startswith("Fusão 1") else "Fusão Balanceada"
        linha(f"{nome} ({rotulo})", r["Sensibilidade TEA"], r["Especificidade TD"], casas)