# Proposta de Ferramenta Baseada em IA para Auxílio no Diagnóstico do TEA com Base em Exames de EEG

**Proposta de Ferramenta Baseada em IA para Auxílio no Diagnóstico do TEA com Base em Exames de EEG**
Trabalho de Conclusão de Curso (TCC II) — Engenharia de Computação, PUC Minas.

Este repositório reúne o código e os resultados que sustentam o artigo: classificação de crianças com Transtorno do Espectro Autista (TEA) e com desenvolvimento típico (DT) a partir de conectividade funcional de EEG, no dataset OpenNeuro `ds006780` (versão 1.0.0), com remoção de artefatos oculares por ICA.

**Grupo:** André da Silva Lobo, João Pedro Oliveira Diorio, Luan Alison Cardoso de Carvalho, Marcos Victor Melo Dias Araújo, Rubens Henrique Gomes de Freitas. **Orientador:** Felipe Augusto Lara Soares.

## 1. Arquivos

| Arquivo | Origem | Papel |
|---|---|---|
| `01_extracao.py`, `02_treinamento_ml.py`, `03_treinamento_dl.py`, `05_fusao_multi_paradigma.py` | Marcos (repositório `marcosVictorM/tcc2_EEG_TEA`), sem alteração | Pipeline original do grupo. Os scripts de avaliação abaixo importam funções deles; por isso precisam estar na mesma pasta |
| `config.py` | Marcos, com **uma linha alterada** | Agora lê o caminho do dataset da variável `TCC_DATASET_DIR` (o padrão anterior foi mantido) |
| `01b_extracao_ica.py` | André | Extração com ICA (remoção de componentes oculares) |
| `auditoria_modelos.py` | André | Avalia SVM, regressão logística, floresta aleatória e gradient boosting |
| `auditoria_dl.py` | André | Avalia a rede neural (BrainNet-CNN do `03`) com outro protocolo de avaliação |
| `auditoria_fusao_olho.py` | André | Avalia os modelos híbridos (fusão multiparadigma) |
| `auditoria_fusao_celula_metricas.py`, `auditoria_dl_celula_metricas_faltantes.py`, `celula_tabelas.py`, `celula_acuracia.py`, `celula_matrizes_confusao.py` | André | Leem os resultados já salvos e imprimem os números das tabelas do artigo |
| `gerar_matrizes_artigo.py` | André | Gera a figura de matrizes de confusão do artigo (ver aviso na seção 6) |
| `verificar_e_baixar_dados.py` | André | Confere e baixa as gravações que faltam no dataset |
| `resultados/` | André | Saídas que o artigo usa (CSV e TXT) |

O histórico completo do pipeline do Marcos (fases anteriores, com resultados antigos que **não** são os do artigo) está em `marcosVictorM/tcc2_EEG_TEA`.

## 2. Requisitos

- Windows com PowerShell e Python 3.11 (testado com 3.11.9).
- Espaço em disco: os dados do `ds006780` usados aqui (repouso, FAST e ASSR) ocupam cerca de 18 GB; deixe pelo menos 20 GB livres.
- Bibliotecas, nas versões em que tudo foi executado:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Com versões diferentes, os números podem variar um pouco (os sorteios usam semente fixa). Uma diferença grande indica problema nos dados ou no ambiente. A rede neural (Passo 4) é uma exceção: seus resultados variam entre execuções mesmo com o mesmo ambiente (ver seção 6).

**A cada sessão nova do PowerShell** (evita acentos trocados nas saídas):

```powershell
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
```

Para guardar o que aparece no terminal: `python script.py | Tee-Object -FilePath resultados\script.txt`.

**Rode sempre de dentro da pasta do projeto**, com o ambiente ativo: vários scripts usam caminhos relativos (por exemplo `resultados/ica`).

## 3. Dados

Defina onde os dados brutos ficam (sem editar nenhum arquivo):

```powershell
$env:TCC_DATASET_DIR = "C:\dados\sfari"
```

Baixe primeiro a tabela de participantes, que o script de verificação lê logo no início:

```powershell
python -c "import os, openneuro as on; on.download(dataset='ds006780', target_dir=os.environ['TCC_DATASET_DIR'], include=['participants.tsv'])"
```

Depois confira e baixe o que falta (repouso, FAST e ASSR):

```powershell
python verificar_e_baixar_dados.py
python verificar_e_baixar_dados.py baixar rest assr fast
python verificar_e_baixar_dados.py
```

O primeiro comando só lista o que falta. O segundo baixa. O terceiro deve terminar com "Nada falta."

## 4. Como reproduzir, na ordem

Cada passo depende dos arquivos gerados pelos anteriores. Nos scripts longos, use `python -u` para ver o progresso em tempo real.

**Passo 1 — extração original (sem ICA)**

```powershell
python -u 01_extracao.py
```

Leva cerca de 25 minutos. Gera `X_features.npy`, `y_labels.npy` e `metadata.csv` (não ficam no Git). Conferência no fim do terminal: 171.980 épocas × 760 características; épocas por paradigma: repouso 36.389, FAST 88.840, ASSR 46.751; 105 crianças únicas.

**Passo 2 — extração com ICA**

Se já rodou este passo antes, apague os logs antigos primeiro. O script grava os logs em modo de acréscimo, e uma nova execução duplicaria as linhas (e a contagem de 528 gravações da seção 5 sairia errada):

```powershell
Remove-Item resultados\ica\log_ica_*.csv -ErrorAction SilentlyContinue
python -u 01b_extracao_ica.py rest fast assr
```

Guarda um arquivo por criança em `resultados/ica/cache`; se parar, basta rodar de novo. Avisos como `FastICA did not converge` e `unstable mixing matrix` são esperados e não interrompem a execução. Conferência: repouso com 103 crianças e 36.389 épocas; FAST com 102 crianças e 88.840 épocas; ASSR com 96 crianças e 46.751 épocas; 0 crianças com número de épocas diferente da matriz original.

**Passo 3 — modelos de Machine Learning (REST)**

```powershell
python auditoria_modelos.py original 10
python auditoria_modelos.py ica 10
```

O número é a quantidade de sorteios da validação cruzada (o artigo usa 10). Para um teste rápido do ambiente, use `3`.

**Passo 4 — rede neural (REST)**

```powershell
python -u auditoria_dl.py original 10
python -u auditoria_dl.py ica 10
python auditoria_dl_celula_metricas_faltantes.py
```

Este passo é demorado: são 10 sorteios de 5 partições, treinando uma rede em cada (cerca de 5 a 11 segundos por partição, em CPU). O último comando lê os arquivos `oof_dl_*.npz` gerados pelos dois anteriores (não ficam no Git) e imprime a precisão, que o CSV não traz. Teste rápido: `python -u auditoria_dl.py original 1 honesto 5`.

**Passo 5 — modelos híbridos (REST, FAST e ASSR)**

```powershell
python -u auditoria_fusao_olho.py original
python -u auditoria_fusao_olho.py ica
python auditoria_fusao_celula_metricas.py
```

Reaproveita resultados parciais (`oofs_*.npz`); para refazer do zero, apague esses arquivos. Teste rápido: `python auditoria_fusao_olho.py original 1`. O último comando imprime as linhas da tabela de modelos híbridos. Os rótulos "Fusão 1 (82,52% no repositório)" e "Fusão 2 (80,60% balanceada)" nas saídas são herdados do repositório original e correspondem à Fusão Global e à Fusão Balanceada do artigo; valem os números, não os rótulos.

**Passo 6 — linhas das tabelas do artigo**

```powershell
python celula_tabelas.py
python celula_acuracia.py
python celula_matrizes_confusao.py
python gerar_matrizes_artigo.py
```

Os três primeiros só leem os CSV de `resultados/` e imprimem os números. O formato final das tabelas no LaTeX foi ajustado à mão a partir dessa saída.

## 5. De onde sai cada resultado do artigo

| Resultado no artigo | Comando | Arquivo com o número |
|---|---|---|
| Tabela de Machine Learning (com ICA e F1 sem ICA) | `auditoria_modelos.py ica 10` e `original 10` | `resultados/modelos/auditoria_modelos_{ica,original}.csv`, linha **"Conectividade (4 bandas)"** |
| Tabela da rede neural | `auditoria_dl.py ... 10` | `resultados/dl/auditoria_dl_{original,ica}_honesto.csv` (recall e F1); precisão em `resultados/dl/auditoria_dl_metricas_faltantes.txt` |
| Tabela dos modelos híbridos | `auditoria_fusao_olho.py original` e `ica` | `resultados/fusao/auditoria_fusao_{original,ica}.csv`, condição **"Original"**, métodos "Pesos do repositório + Youden (otimista)" e "Empilhamento em CV, limiar 0,5" |
| Acurácias e matrizes de confusão | `celula_acuracia.py`, `celula_matrizes_confusao.py` | calculadas a partir dos CSV acima |
| Estatísticas da ICA (528 gravações, média de 2,6 componentes, 13% no limite de 4) | (ver abaixo) | `resultados/ica/log_ica_rest.csv` |
| Referência "sempre TEA" (acurácia 61,2%, F1 0,759) | — | linha "Referência" de `auditoria_modelos_*.csv` |

Os CSV de `resultados/modelos` têm outras linhas além de "Conectividade (4 bandas)" (por exemplo "Todas as colunas" e controles com os indicadores oculares). Elas **não** alimentam as tabelas do artigo.

Estatísticas da ICA no repouso:

```powershell
python -c "import pandas as pd; l=pd.read_csv('resultados/ica/log_ica_rest.csv'); print(len(l), 'gravacoes'); print(l['n_removidos'].describe()); print(l['n_removidos'].value_counts().sort_index())"
```

Crianças com FAST e ASSR entre as 103 do repouso (depois do Passo 1):

```powershell
python -c "import pandas as pd; m=pd.read_csv('metadata.csv'); m=m[m['grupo'].isin(['ASD','TD'])]; r=set(m[m['paradigma']=='rest']['participante_id']); [print(p, len(set(m[m['paradigma']==p]['participante_id'])&r)) for p in ('fast','assr')]"
```

### Verificação rápida, sem baixar dados nem treinar

Com os `resultados/` deste repositório, os scripts `celula_*.py` e `auditoria_fusao_celula_metricas.py` já regeneram as linhas das tabelas (por exemplo, o SVM com ICA dá precisão 0,696, recall 0,813 e F1 0,750). Isso confere os números do artigo sem refazer o pipeline. A exceção é `auditoria_dl_celula_metricas_faltantes.py`, que precisa dos `oof_dl_*.npz` do Passo 4.

## 6. Como interpretar os resultados (leia antes de comparar)

- **A rede neural não é determinística.** As sementes são fixadas, mas o TensorFlow pode alterar a ordem dos cálculos de ponto flutuante (oneDNN), e duas execuções do mesmo comando dão resultados diferentes. Em testes de reprodução com 10 sorteios, a média do F1 da classe TEA ficou em 0,716 e 0,722 sem ICA (artigo: 0,718) e em 0,686 com ICA (artigo: 0,678); a precisão ficou em 0,715 sem ICA (artigo: 0,698) e 0,663 com ICA (artigo: 0,660). O desvio-padrão varia mais que a média. Uma nova execução dá valores próximos, não idênticos, nas linhas da rede neural das tabelas de desempenho, de acurácia e de matrizes de confusão. Os CSV de `resultados/dl` versionados são os do artigo. Os demais resultados (extração, Machine Learning e fusão) reproduzem valores idênticos.
- **A rede neural do artigo não é a saída do `03_treinamento_dl.py`.** O `auditoria_dl.py` reaproveita, sem alterar, a rede e os tensores do `03`, mas muda o protocolo de avaliação: a parada antecipada usa 20% das crianças do **treino** (e não o conjunto de teste), o corte de classificação é fixo em 0,50 (e não escolhido olhando as previsões finais) e as partições são estratificadas, com as mesmas sementes dos modelos de Machine Learning. Rodar só o `03` dá outro resultado. O modo `python auditoria_dl.py original 3 grupo` reproduz as duas escolhas do `03` (resultado em `resultados/dl/auditoria_dl_original_grupo.csv`) e serve para medir quanto elas inflam o desempenho.
- **Corte de classificação.** Nos modelos de Machine Learning e na rede neural, o artigo fixa o corte em 0,50. O `02_treinamento_ml.py` do grupo escolhe o corte pelo índice de Youden dentro do treino.
- **Média ponderada (híbridos).** Os pesos e o corte vêm do código do grupo e foram definidos nas mesmas crianças avaliadas, então a estimativa é otimista. O `auditoria_fusao_olho.py` reproduz essas configurações e acrescenta o empilhamento em validação cruzada. A avaliação do empilhamento não é perfeitamente aninhada.
- **Baseline.** Um classificador que sempre prevê TEA tem acurácia de 61,2% e F1 da classe TEA de 0,759, maior que o de todos os modelos com ICA. As métricas da classe TEA devem ser lidas junto com as matrizes de confusão.
- **`gerar_matrizes_artigo.py`** contém as contagens médias das três matrizes **digitadas no código**, copiadas da tabela de matrizes de confusão do artigo. A tabela vem de `celula_matrizes_confusao.py`; a figura não lê os CSV.
- **Os scripts sobrescrevem os resultados.** Rodar as auditorias regrava os arquivos de `resultados/`. Para manter os valores do artigo, faça uma cópia da pasta antes ou use `git restore -- resultados/` depois.
- **Pequenas diferenças nos CSV de Machine Learning.** Ao regenerar `resultados/modelos/`, aparecem as colunas `Acurácia`, `Acurácia_media` e `Acurácia_dp`, que as versões antigas não tinham, e a AUC do Random Forest com piso de sexo e idade muda na quarta casa decimal. Nada disso altera os valores publicados.

## 7. Problemas comuns

- `ModuleNotFoundError: config`: você não está na pasta do projeto.
- `FileNotFoundError` com `.bdf` ou `participants.tsv`: `TCC_DATASET_DIR` está errado ou os dados não foram baixados.
- `FileNotFoundError` com `X_features.npy`: falta o Passo 1. Com `X_ica_*.npy`: falta o Passo 2.
- Acentos trocados nos `.txt`: defina a codificação UTF-8 (seção 2) e repita.