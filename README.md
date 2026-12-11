# Application of Hybrid Visual Transformers for Seed Species Identification

Código e resultados numéricos da **versão revisada**. A execução de referência é `revision/results/retraining_20261205/`. O Hybrid ViT com aumento acertou 164 das 208 imagens de avaliação (78,85% de acurácia e 73,34% de F1 macro). Cada uma das dez configurações foi ajustada uma vez. A avaliação é retrospectiva. As 208 imagens já haviam participado da seleção de modelos em experimentos anteriores. A independência entre lotes físicos não foi estabelecida.

## Arquivos e procedência

Os quatro primeiros scripts foram conferidos byte a byte por SHA-256 com os registros da execução. Os três primeiros hashes constam de `protocol.json` e o quarto de `results_complete.json`. Os demais arquivos têm funções de verificação ou apresentação.

| Arquivo em `revision/` | Função |
| --- | --- |
| `run_retraining.py` | Entrada principal. Divisão por imagem, aumento, treinamento, validação interna, parada antecipada, seleção dos pesos e chamada da avaliação. |
| `retrain_models.py` | Dez configurações, pesos iniciais ImageNet, modelos de referência e ablações. |
| `evaluate_historical.py` | Dependência obrigatória. Contém a classe HybridViT dentro de historical_models, a ordem das classes e as métricas. A execução histórica avulsa está fora do escopo do pacote. |
| `retrain_outputs.py` | Avaliação, matrizes, curvas, métricas por espécie, perturbações, atribuições, recortes, reamostragem, custo computacional e relatório. É chamado pelo script principal. |
| `historical_manifest.json` | Índice portátil das 983 imagens com classes, identificadores e hashes. |
| `verify_retraining.py` | Verificação integral da execução, inclusive checkpoints e PNGs originais. Exige a árvore completa de resultados. |
| `test_retraining.py`, `test_evaluate_historical.py` | Seis testes de divisão, sobreposição, seleção, retomada, classes e métricas, com dados simulados quando aplicável. |
| `manuscript/make_figures.py` | Adaptação para o pacote do script de composição das Figuras 2, 4, 5, 6 e 7. Omite o desenho preliminar da arquitetura e permite rodar sem os painéis fotográficos. |
| `manuscript/draw_figure.py` | Script original da Figura 3 corrigida, com fontes Times New Roman do Windows. |
| `manuscript/make_tables.py` | Exportador CSV preparado para este pacote a partir das definições de tabelas do gerador do Word. A Tabela 2 contém as configurações descritas no manuscrito. |

## Reprodução sem treinamento

Execute os comandos na raiz extraída, onde se encontra a pasta `revision`. O gerador de tabelas usa apenas a biblioteca padrão do Python. Os gráficos usam NumPy, Matplotlib e Pillow. Para obter a mesma aparência, use Times New Roman no Windows. O script da Figura 3 aponta diretamente para os arquivos times.ttf e timesbd.ttf em C:/Windows/Fonts.

```powershell
python revision/manuscript/make_tables.py
python revision/manuscript/make_figures.py
python revision/manuscript/draw_figure.py
```

Os arquivos de saída ficam em `revision/manuscript/`. A comparação local confirmou que as seis tabelas coincidem célula a célula com o Word revisado. As Figuras 2 a 7 foram reproduzidas com conteúdo binário idêntico ao incorporado no documento, usando os painéis locais nas Figuras 6 e 7. A Figura 1 veio do manuscrito original.

| Elemento | Fonte dentro da execução de referência |
| --- | --- |
| Figura 1 | Montagem fotográfica do manuscrito original, fora do pacote. |
| Figuras 2 e 3 | Esquemas de pré-processamento e arquitetura definidos nos dois scripts de figuras. |
| Figura 4 | `hybrid_aug/epoch_history.csv` e a época selecionada em `hybrid_aug/evaluation.json`. |
| Figura 5 | `hybrid_aug/confusion_counts.csv`. Linhas representam as espécies verdadeiras. |
| Figuras 6 e 7 | Para gerar ambas, colocar `augmentation_crop_examples.png` e `attribution_examples.png` na raiz da execução de referência e executar novamente make_figures.py. Esses painéis contêm fotografias e foram omitidos. |
| Tabelas 1 e 2 | Partições e configurações em `protocol.json`, além das definições do método em run_retraining.py. |
| Tabela 3 | `per_species.csv`, linhas do Hybrid ViT. |
| Tabelas 4 e 6 | `comparison.csv`, incluindo as medições computacionais originais. |
| Tabela 5 | `robustness.csv`. |

Os históricos e as predições estão em `<configuração>/history.json` e `<configuração>/evaluation.json`. Os dez arquivos de avaliação guardam ao todo 2.080 predições limpas, 208 por configuração. Os contrastes e o diagnóstico dos recortes estão em `descriptive_photo_resampling.csv`, `ablation_comparison.csv` e `augmentation_crop_diagnostics.csv`. O arquivo `selection_sealed.json` lista os hashes dos pesos selecionados.

## Ambiente e execução integral

O protocolo registrou Python 3.11.5, torch 2.3.1+cu118, torchvision 0.18.1+cu118, NumPy 1.26.4, Pillow 10.3.0, CUDA 11.8 e RTX 4060 Ti. As versões de Matplotlib e scikit-learn em requirements.txt foram verificadas no ambiente local durante a organização do pacote. Para o treinamento, o programa exige CUDA e suporte a BF16.

```powershell
python -m pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -B -m unittest discover -s revision -p "test*.py"
```

A execução integral requer as 983 imagens RGB de 224 × 224 em `Fotos_Lilian_10Class_Combined/`, preservando os caminhos de cada ID. A pasta histórica `Test/` fornece 620 imagens de treinamento e 155 de validação interna. A pasta `Validation/` fornece as 208 imagens da avaliação. O manifesto portátil conserva os identificadores, os hashes individuais, os horários, as classes e a ordem. Os caminhos ficaram relativos e foram removidas as referências a documentos internos e a pesos históricos. No protocolo distribuído, os caminhos do executável e das inicializações foram generalizados. O campo manifest_sha256 registra o manifesto original, cujo hash difere do arquivo portátil. Consulte SHA256SUMS.txt para os hashes dos arquivos deste pacote.

Antes de iniciar uma nova execução, disponibilize os seis pesos ImageNet-1K V1 em `revision/pretrained/` ou no cache do Torch Hub. Os nomes, URLs e hashes constam em `conditions[].initialization` de `protocol.json`. Confira especialmente ConvNeXt-Tiny e Swin-T, que podem ser omitidos pelo programa na ausência dos pesos. Use um diretório novo. O diretório de referência contém resultados para consulta e não permite retomar o treino.

```powershell
# Conferência de entradas e teste com tensores sintéticos
python -B revision/run_retraining.py --preflight --run-dir revision/results/new_run
# Este comando inicia treinamento
python -B revision/run_retraining.py --run-dir revision/results/new_run
# Verificação da execução integral gerada na máquina
python -B revision/verify_retraining.py revision/results/new_run
```

O ZIP não contém fotografias, painéis fotográficos, checkpoints, arquivos de retomada, pesos ImageNet, correspondência editorial ou manuscrito. Os scripts de gráficos leem a pasta de referência por padrão. Para usar outra rodada, ajuste o caminho de entrada e confira as épocas, classes, escalas e exemplos antes de interpretar as figuras. A distribuição das fotos e a escolha de licença do código ficam a cargo dos autores.
