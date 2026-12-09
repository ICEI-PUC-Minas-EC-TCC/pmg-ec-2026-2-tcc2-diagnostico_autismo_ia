# Célula autônoma: acurácia (e especificidade) dos modelos para a tabela de comparação.
# Lê os CSVs das auditorias, sem retreinar. Rode na pasta do projeto.
# Para as médias de 10 sorteios o cálculo é exato: acurácia = (recall_TEA*63 + recall_TD*40) / 103.
import pandas as pd

N_TEA, N_TD = 63, 40
N = N_TEA + N_TD


def pct(x):
    return f"{100 * x:.1f}".replace(".", ",")


def linha(nome, acc, esp):
    print(f"{nome} & Acc {pct(acc)} & Esp {pct(esp)}")


# 1) Machine Learning com ICA
ml = pd.read_csv("resultados/modelos/auditoria_modelos_ica.csv", encoding="utf-8-sig")
ml = ml[ml["condicao"] == "Conectividade (4 bandas)"].set_index("modelo")
print("% ---- Machine Learning (com ICA) ----")
for m, nome in {"SVM (do grupo)": "SVM", "Regressão logística": "Regressão Logística",
                "Floresta aleatória": "Floresta Aleatória", "Gradient boosting": "Gradient Boosting"}.items():
    rt, rd = ml.loc[m, "Recall TEA_media"], ml.loc[m, "Recall TD_media"]
    linha(nome, (rt * N_TEA + rd * N_TD) / N, rd)

# 2) Rede neural
print("\n% ---- Rede neural ----")
for matriz, nome in [("original", "BrainNet-CNN (sem ICA)"), ("ica", "BrainNet-CNN (com ICA)")]:
    d = pd.read_csv(f"resultados/dl/auditoria_dl_{matriz}_honesto.csv", encoding="utf-8-sig").iloc[0]
    rt, rd = d["Recall TEA_media"], d["Recall TD_media"]
    linha(nome, (rt * N_TEA + rd * N_TD) / N, rd)

# 3) Modelos híbridos (o CSV da fusão já traz a acurácia e a especificidade)
print("\n% ---- Modelos híbridos ----")
alvos = [
    ("original", "Pesos do repositório + Youden (otimista)", "média ponderada"),
    ("original", "Empilhamento em CV, limiar 0,5", "empilhamento, sem ICA"),
    ("ica", "Empilhamento em CV, limiar 0,5", "empilhamento, com ICA"),
]
for matriz, metodo, rotulo in alvos:
    df = pd.read_csv(f"resultados/fusao/auditoria_fusao_{matriz}.csv", encoding="utf-8-sig")
    df = df[(df["condicao"] == "Original") & (df["metodo"] == metodo)]
    for _, r in df.iterrows():
        nome = "Fusão Global" if r["fusao"].startswith("Fusão 1") else "Fusão Balanceada"
        linha(f"{nome} ({rotulo})", r["Acurácia"], r["Especificidade TD"])

# 4) Referência: responder sempre TEA
print(f"\n% Referência (sempre TEA): Acc {pct(N_TEA / N)}")