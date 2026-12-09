# Gera a figura de matrizes de confusão do artigo (3 painéis), com as contagens médias da tabela.
# Linhas = classe real (TD, TEA); colunas = classe prevista (TD, TEA): [[VN, FP], [FN, VP]].
# A cor mostra a proporção dentro de cada classe real; o texto mostra a contagem e a porcentagem.
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

modelos = {
    "SVM (com ICA)": np.array([[17.6, 22.4], [11.8, 51.2]]),
    "Rede neural (com ICA)": np.array([[17.2, 22.8], [18.9, 44.1]]),
    "Fusão Global\n(empilhamento, com ICA)": np.array([[27.7, 12.3], [22.5, 40.5]]),
}

fig, eixos = plt.subplots(1, 3, figsize=(11, 3.9), constrained_layout=True)
for ax, (nome, cm) in zip(eixos, modelos.items()):
    pct = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["TD", "TEA"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["TD", "TEA"])
    ax.set_xlabel("Classe prevista", fontsize=10)
    ax.set_ylabel("Classe real", fontsize=10)
    ax.set_title(nome, fontsize=10)
    for i in range(2):
        for j in range(2):
            texto = f"{cm[i, j]:.1f}".replace(".", ",") + f"\n({pct[i, j] * 100:.0f}%)"
            ax.text(j, i, texto, ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if pct[i, j] > 0.5 else "black")

fig.colorbar(im, ax=eixos, shrink=0.8, label="Proporção da classe real")
fig.savefig("matrizes_confusao_artigo.png", dpi=300)
fig.savefig("matrizes_confusao_artigo.pdf")
print("Figura salva: matrizes_confusao_artigo.png e .pdf")