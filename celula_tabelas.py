# Célula autônoma: gera as linhas das tabelas LaTeX a partir dos CSVs das auditorias.
# Rode na pasta do projeto. Copie a saída e substitua as linhas correspondentes no .tex.
import pandas as pd

COND = "Conectividade (4 bandas)"   # mesma condição usada nas tabelas do artigo
NOMES = {
    "SVM (do grupo)": "SVM",
    "Regressão logística": "Regressão Logística",
    "Floresta aleatória": "Floresta Aleatória",
    "Gradient boosting": r"\textit{Gradient Boosting}",
}


def ler(matriz):
    df = pd.read_csv(f"resultados/modelos/auditoria_modelos_{matriz}.csv", encoding="utf-8-sig")
    return df[df["condicao"] == COND].set_index("modelo")


def fmt(df, modelo, metrica):
    m, d = df.loc[modelo, metrica + "_media"], df.loc[modelo, metrica + "_dp"]
    return f"{m:.3f} $\\pm$ {d:.3f}".replace(".", ",")


ica, orig = ler("ica"), ler("original")

print("% ---- Tabela exp_ml: AUC, Precisão, Recall, F1 (com ICA) ----")
for m, nome in NOMES.items():
    cols = [fmt(ica, m, k) for k in ["AUC", "Precisão TEA", "Recall TEA", "F1 TEA"]]
    print(nome, *cols, sep=" & ", end=" \\\\\n")

print("\n% ---- Tabela exp_efeito_ica: AUC sem/com ICA, F1 sem/com ICA ----")
for m, nome in NOMES.items():
    cols = [fmt(orig, m, "AUC"), fmt(ica, m, "AUC"), fmt(orig, m, "F1 TEA"), fmt(ica, m, "F1 TEA")]
    print(nome, *cols, sep=" & ", end=" \\\\\n")

print("\n% ---- Conferência: F1 macro com ICA (para a frase da discussão) ----")
for m, nome in NOMES.items():
    print(nome, fmt(ica, m, "F1 macro"))