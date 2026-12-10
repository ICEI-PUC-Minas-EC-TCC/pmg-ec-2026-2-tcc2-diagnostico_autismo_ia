# Célula autônoma: linhas LaTeX da tabela de modelos híbridos (precisão, recall, F1 da classe TEA).
# Pré-requisito: rodar o auditoria_fusao_olho.py (já com a edição da precisão) para "original" e "ica".
# Rode na pasta do projeto.
import pandas as pd


def fmt(x):
    return f"{x:.3f}".replace(".", ",")


# (matriz, método): "original" reproduz as fusões do repositório; "ica" é o empilhamento com ICA
alvos = [
    ("original", "Pesos do repositório + Youden (otimista)"),
    ("original", "Empilhamento em CV, limiar 0,5"),   # comparativo sem ICA
    ("ica", "Empilhamento em CV, limiar 0,5"),
]
for matriz, metodo in alvos:
    df = pd.read_csv(f"resultados/fusao/auditoria_fusao_{matriz}.csv", encoding="utf-8-sig")
    df = df[(df["condicao"] == "Original") & (df["metodo"] == metodo)]
    print(f"% matriz {matriz} | {metodo}")
    for _, r in df.iterrows():
        print(f"{r['fusao']} & {fmt(r['Precisão TEA'])} & {fmt(r['Sensibilidade TEA'])} "
              f"& {fmt(r['F1 TEA'])} \\\\")
    print()