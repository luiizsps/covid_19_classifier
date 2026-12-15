# Classificação de COVID-19 em radiografias de tórax com *transfer learning* e avaliação entre fontes

Este repositório contém um único notebook, `main.ipynb`, que implementa de ponta a ponta um experimento de
classificação binária de radiografias de tórax (**COVID** × **não-COVID**). O notebook:

1. baixa a *COVID-19 Radiography Database* do Kaggle;
2. identifica a fonte de origem de cada imagem e monta uma divisão **entre fontes**: as fontes usadas no treino nunca
   aparecem no teste;
3. remove duplicatas e quase-duplicatas que poderiam vazar do treino para o teste;
4. extrai features de três redes convolucionais pré-treinadas na ImageNet e **congeladas** (MobileNetV2, ResNet18 e
   InceptionV3);
5. treina sobre essas features um mesmo bloco classificador pequeno, com validação cruzada, calibração de probabilidades
   e avaliação completa no teste (métricas, acerto por fonte, curvas ROC, diagramas de confiabilidade e Grad-CAM).

As três redes passam exatamente pelo mesmo pipeline (mesma divisão, mesmo balanceamento, mesmos folds, mesma cabeça,
mesma calibração e mesmas métricas). A única variável é o *backbone*, o que torna a comparação entre elas controlada.

---

## Sumário

- [Estrutura do repositório](#estrutura-do-repositório)
- [Requisitos](#requisitos)
- [Instalação](#instalação)
- [Execução](#execução)
- [Parâmetros configuráveis](#parâmetros-configuráveis)
- [Arquivos gerados](#arquivos-gerados)
- [Metodologia: etapas e motivação](#metodologia-etapas-e-motivação)
- [Resultados (esquema A)](#resultados-esquema-a)
- [Limitações](#limitações)
- [Solução de problemas](#solução-de-problemas)

---

## Estrutura do repositório

```
.
├── main.ipynb            # notebook com todo o experimento (dados, treino, avaliação)
├── requirements.txt      # dependências Python
├── README.md             # este documento
└── dataset_processado/   # criado pelo notebook; ignorado pelo git (ver "Arquivos gerados")
```

A base de dados **não** faz parte do repositório: o notebook a baixa automaticamente na primeira execução.

---

## Requisitos

| Item | Requisito |
|---|---|
| Sistema operacional | Linux, macOS ou Windows |
| Python | 3.9 ou superior (executado com 3.10.12) |
| Memória RAM | 8 GB recomendados |
| Disco | ~1 GB para a base baixada (cache do `kagglehub`) e ~1 GB para as saídas em `dataset_processado/` |
| Internet | Necessária na primeira execução, para baixar a base (~800 MB) e os pesos pré-treinados das redes (~150 MB) |
| GPU | Opcional. Com GPU NVIDIA (CUDA) a extração de features é muito mais rápida; sem GPU o notebook roda em CPU |

Versões com que o notebook foi executado: `torch 2.2.2`, `torchvision 0.17.2`, `numpy 1.26.4`, `pandas 2.2.3`,
`scikit-learn 1.6.1`, `opencv 4.11.0`, `matplotlib 3.10.1`, `kagglehub 1.0.2`, `openpyxl 3.1.5`.

---

## Instalação

### Opção 1: ambiente local (recomendada)

```bash
git clone <url-deste-repositório>
cd covid_19_classifier

# Ambiente virtual isolado
python3 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1

# Dependências
pip install --upgrade pip
pip install -r requirements.txt
```

**GPU.** No Linux, o `pip install torch` padrão já inclui suporte a CUDA. No Windows, o pacote padrão do PyTorch é
apenas CPU; para usar a GPU, instale `torch` e `torchvision` com a variante CUDA indicada no instalador oficial do
PyTorch **antes** de rodar `pip install -r requirements.txt`. Para conferir se a GPU foi reconhecida:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Opção 2: Google Colab

1. Abra o Colab e faça o upload de `main.ipynb` (*Arquivo → Fazer upload de notebook*).
2. Opcional: *Ambiente de execução → Alterar o tipo de ambiente de execução → GPU*.
3. Execute normalmente (ver abaixo). A primeira célula instala o que faltar (`kagglehub`, `openpyxl` etc.).

No Colab, `dataset_processado/` é criado no disco temporário da sessão e é apagado quando a sessão termina. Baixe as
pastas `dataset_processado/modelos/` e `dataset_processado/figuras/` se quiser guardar os resultados.

---

## Execução

### Execução completa

```bash
source .venv/bin/activate
jupyter notebook main.ipynb        # ou: jupyter lab main.ipynb
```

No Jupyter, use **Kernel → Restart Kernel and Run All Cells** (ou *Run All*). As células devem ser executadas **em
ordem, de cima para baixo**: cada seção usa variáveis definidas nas anteriores.

Também é possível executar sem abrir a interface, gravando o resultado em um novo notebook:

```bash
jupyter nbconvert --to notebook --execute main.ipynb \
    --output main_executado.ipynb --ExecutePreprocessor.timeout=-1
```

Não é preciso baixar nem preparar nada manualmente:

- a **seção 0** instala as dependências que faltarem e define todos os parâmetros;
- a **seção 1** baixa a base do Kaggle com o `kagglehub` (base pública, sem login) e a guarda em cache
  (`~/.cache/kagglehub/`; o local pode ser alterado pela variável de ambiente `KAGGLEHUB_CACHE`). Execuções seguintes
  reaproveitam o cache;
- os pesos ImageNet das redes são baixados pelo `torchvision` na primeira vez e também ficam em cache.

### Tempo de execução

Referência medida numa GPU modesta (NVIDIA MX350, 2 GB):

| Etapa | Tempo aproximado |
|---|---|
| Download da base (primeira vez) | depende da conexão (~800 MB) |
| Seções 3–8: metadados, duplicatas, divisão e gravação das imagens processadas | alguns minutos (CPU, 8 *threads*) |
| Seção 11: extração de features (MobileNetV2 / ResNet18 / InceptionV3) | ~50 s / ~30 s / ~130 s |
| Seção 15: validação cruzada (5 folds × 50 épocas, por modelo) | ~1–1,5 min por modelo |
| Demais seções | segundos |

Em CPU, a extração de features é a etapa mais lenta (dezenas de minutos, sobretudo na InceptionV3). Ela é feita uma
única vez por configuração: as features ficam em cache em `dataset_processado/cache_features/` e são reaproveitadas
nas execuções seguintes, desde que o conjunto de imagens não mude.

### Retomar a partir dos baselines

A seção 8 grava em disco a divisão completa (`divisao.csv`). Se o kernel for reiniciado depois disso, basta executar a
**seção 0** e continuar a partir da **seção 9**; não é necessário refazer download, deduplicação e divisão.

### Reproduzir as outras configurações

Todos os parâmetros ficam na **seção 0**. Para as variantes do experimento, altere o valor e execute o notebook
inteiro de novo (as saídas de cada configuração ficam em arquivos com nomes distintos, nada é sobrescrito):

| Objetivo | Alteração |
|---|---|
| Cruzamento no sentido inverso | `ESQUEMA = "B"` |
| Avaliar o pré-processamento com CLAHE + letterbox | `PREPROC = "nosso"` |
| Rodar só alguns modelos | por exemplo, `MODELOS = ["mobilenetv2"]` |
| Estimar a variância entre execuções | repetir com outros valores de `SEMENTE` e reportar média ± desvio |

---

## Parâmetros configuráveis

Definidos na célula de configuração da seção 0.

| Parâmetro | Padrão | Significado |
|---|---|---|
| `ESQUEMA` | `"A"` | Esquema de divisão entre fontes (`"A"` ou `"B"`, ver adiante) |
| `NEG_INCLUI_PNEUMONIA` | `True` | Inclui Lung_Opacity e Viral Pneumonia na classe não-COVID |
| `FRAC_VAL` | `0.20` | Fração reservada à validação fixa registrada em `divisao.csv` |
| `SEMENTE` | `42` | Semente de todos os sorteios (divisão, balanceamento, folds, inicialização) |
| `TAM_PROC` | `224` | Lado das imagens gravadas na seção 8 |
| `USAR_CLAHE` | `True` | Aplica CLAHE nas imagens gravadas na seção 8 |
| `USAR_MASCARA` | `False` | Multiplica a imagem pela máscara pulmonar fornecida na base |
| `LIMIAR_PHASH` | `10` | Distância de Hamming máxima (de 64 bits) para dois pHashes serem candidatos a duplicata |
| `LIMIAR_CORR` | `0.97` | Correlação mínima entre miniaturas para confirmar a quase-duplicata |
| `PREPROC` | `"simples"` | Entrada dos modelos: imagem original redimensionada (`"simples"`) ou CLAHE + letterbox (`"nosso"`) |
| `MODELOS` | os três | Quais backbones executar |
| `N_FOLDS` | `5` | Número de folds da validação cruzada |
| `LR` / `DECAY` | `1e-3` / `1e-4` | Taxa de aprendizado inicial do Adam e seu decaimento por iteração |
| `BATCH` | `16` | Tamanho do lote |
| `EPOCAS_MAX` | `50` | Teto de épocas; o número usado é escolhido pela validação cruzada |
| `N_DENSO` / `DROPOUT` | `256` / `0.5` | Largura da camada oculta e taxa de *dropout* da cabeça |
| `N_BINS_ECE` | `10` | Número de faixas de confiança no cálculo do ECE |

---

## Arquivos gerados

Tudo o que o notebook produz fica em `dataset_processado/` (ignorado pelo git):

```
dataset_processado/
├── esquema_A_binario/                  # parte de dados (seção 8)
│   ├── divisao.csv                     # cada imagem: fonte, bloco, rótulo, partição, grupo, caminhos
│   ├── removidas_do_teste.csv          # imagens de teste descartadas por repetirem o treino
│   ├── pares_teste_trainval.csv        # pares quase-duplicados teste × treino (para inspeção visual)
│   └── {treino,val,teste}/{COVID,nao_COVID}/*.png   # imagens com CLAHE + letterbox
├── cache_features/                     # features de cada backbone (.npz), reaproveitadas entre execuções
├── modelos/                            # um conjunto de arquivos por modelo (prefixo baseline_<rede>_esquema_<E>_binario_<preproc>)
│   ├── <prefixo>.pt                    # pesos da cabeça + configuração
│   ├── <prefixo>_config.json           # nº de épocas, temperatura, tamanhos dos conjuntos
│   ├── <prefixo>_metricas.csv          # métricas: validação cruzada, teste completo e teste 1:1
│   ├── <prefixo>_teste_por_fonte.csv   # acurácia por fonte × classe original
│   ├── <prefixo>_predicoes_teste.csv   # probabilidade de COVID (calibrada e não calibrada) por imagem de teste
│   ├── <prefixo>_validacao_cruzada.csv # métricas por fold
│   ├── <prefixo>_historico_cv.csv      # perda e AUROC por época e por fold
│   └── baselines_esquema_<E>_binario_<preproc>_comparacao_teste.csv
└── figuras/<prefixo>/                  # 01 validação cruzada, 02 confusão + ROC, 03 confiabilidade, 04 Grad-CAM
```

O arquivo `.pt` guarda apenas a cabeça treinada. O backbone é o da ImageNet, sem alterações, e pode ser reconstruído
com a função `construir_backbone` do notebook.

---

## Metodologia: etapas e motivação

A numeração abaixo segue a das seções do notebook.

### Formulação do problema

A tarefa é binária: **COVID** (classe positiva) contra **não-COVID**, que reúne radiografias normais, com opacidade
pulmonar e com pneumonia viral. Incluir outras doenças pulmonares na classe negativa torna o problema mais exigente e
mais próximo do uso real: separar COVID de pulmões saudáveis é muito mais fácil do que separá-la de outras condições
que também produzem opacidades, e um classificador que só aprendeu "doente × saudável" não teria utilidade para
diferenciar COVID.

### O problema central: atalho de fonte

A base reúne imagens de várias bases públicas, e cada classe vem majoritariamente de fontes diferentes (por exemplo,
a maior parte das imagens COVID vem de hospitais espanhóis, enquanto a maior parte das normais vem de outra base). Cada fonte tem
características próprias que nada têm a ver com a doença: equipamento, protocolo de aquisição, faixa etária dos
pacientes, contraste, bordas, marcações de texto, formato e compressão do arquivo.

Quando a classe e a fonte estão confundidas dessa forma, uma rede pode atingir acurácia quase perfeita aprendendo a
**reconhecer a fonte** em vez da patologia. Isso é uma variável de confusão: a correlação entre "fonte" e "rótulo"
existe nos dados de treino, mas não se mantém em nenhum uso real. Uma divisão aleatória das imagens em treino e teste
não detecta o problema, porque o teste herda a mesma correlação. Por isso todo o desenho do experimento parte de uma
regra: **o teste é feito somente com fontes que o modelo nunca viu**. Se o modelo tiver aprendido a fonte, o desempenho
cai no teste; se tiver aprendido a doença, se mantém.

### Seção 0 — Configuração

Concentra dependências, parâmetros e funções de apoio numa única célula, para que qualquer variante do experimento seja
obtida alterando um valor, e não o código. A função `ler_cinza` padroniza a leitura (PNG de 8 ou 16 bits, cinza ou
colorido → `uint8` em tons de cinza), eliminando diferenças de formato entre fontes logo na entrada. Todas as fontes de
aleatoriedade (`random`, `numpy`, `torch`) são semeadas pela mesma `SEMENTE`.

### Seção 1 — Download e extração

O `kagglehub` baixa a versão publicada da base e a mantém em cache, o que torna a execução reproduzível sem passos
manuais. A pasta raiz é localizada procurando o arquivo `COVID.metadata.xlsx`, e não por um caminho fixo, porque a
estrutura de pastas do arquivo compactado muda entre versões da base. Asserções conferem que as quatro pastas de
classes e suas planilhas existem antes de continuar.

### Seções 2 e 3 — Fontes, blocos, esquemas e leitura dos metadados

Cada classe tem uma planilha com o nome do arquivo e a URL de origem. A função `fonte_da_url` traduz a URL na fonte da
imagem (BIMCV, Hannover, COVID-CXNet, conjunto SIRM/GitHub/Eurorad, RSNA, Mooney). A ordem dos testes importa porque
algumas URLs compartilham palavras (RSNA e Mooney contêm "kaggle", por exemplo). As contagens obtidas são comparadas
com as contagens oficiais da descrição da base, como verificação de que o mapeamento está correto; uma URL sem fonte
reconhecida interrompe a execução em vez de ser silenciosamente descartada.

A base **não traz identificador de paciente**, e o mesmo paciente pode ter várias radiografias. Para que nenhum
paciente apareça simultaneamente no treino e no teste, as fontes que podem compartilhar pacientes são agrupadas em
**blocos**, e um bloco inteiro vai sempre para o mesmo lado:

| Bloco | Fontes | Motivo do agrupamento |
|---|---|---|
| BIMCV | BIMCV | Fonte única |
| RSNA | Normal e Lung_Opacity da RSNA | Mesma base de origem, logo possivelmente os mesmos pacientes |
| Cohen/CXNet/Hannover | SIRM/GitHub/Eurorad, COVID-CXNet, Hannover | COVID-CXNet foi montada a partir das mesmas coleções públicas; Hannover entra por precaução |
| Mooney | Normal e Viral Pneumonia de Mooney | Mesmo hospital pediátrico, com várias imagens por paciente |

Os blocos são combinados em dois esquemas, para que o cruzamento possa ser feito nos dois sentidos:

| Esquema | Treino (+ validação) | Teste |
|---|---|---|
| A | BIMCV (COVID) + RSNA (Normal, Lung_Opacity) | Cohen/CXNet/Hannover (COVID) + Mooney (Normal, Viral Pneumonia) |
| B | Cohen/CXNet/Hannover (COVID) + Mooney (Normal, Viral Pneumonia) | BIMCV (COVID) + RSNA (Normal, Lung_Opacity) |

Cada lado contém as duas classes, de modo que tanto o treino quanto o teste são problemas binários completos.

### Seção 4 — Rótulos e partições

COVID recebe o rótulo positivo e as demais classes o negativo (`NEG_INCLUI_PNEUMONIA`). Cada imagem é atribuída a
treino+validação ou teste unicamente pelo bloco ao qual pertence e pelo esquema escolhido.

### Seção 5 — Duplicatas e quase-duplicatas

Bases compiladas de várias coleções costumam conter a mesma radiografia mais de uma vez, às vezes com tamanho,
compressão ou recorte ligeiramente diferentes. Uma imagem presente no treino e no teste infla artificialmente o
desempenho medido, pois o modelo é avaliado em algo que já viu. A detecção usa três assinaturas por imagem,
complementares entre si:

1. **MD5 dos pixels** — detecta cópias exatas. É barato e não tem falsos positivos, mas não detecta uma imagem
   reescalada ou recomprimida.
2. **pHash de 64 bits** — a imagem é reduzida a 32×32, transformada pela DCT e os 8×8 coeficientes de mais baixa
   frequência são binarizados pela mediana. As baixas frequências descrevem a estrutura global da imagem e mudam pouco
   com reescala, compressão ou pequenas alterações de brilho, então duas versões da mesma radiografia ficam a poucos
   bits de distância (distância de Hamming ≤ `LIMIAR_PHASH`). O pHash permite comparar todas as imagens de teste com
   todas as de treino de forma rápida (operações de bits), mas, por ser uma descrição grosseira, pode aproximar
   radiografias diferentes que apenas têm anatomia parecida.
3. **Correlação de Pearson entre miniaturas 64×64 padronizadas** — confirma cada candidato do pHash. Com miniaturas de
   média zero e variância unitária, a correlação mede a semelhança pixel a pixel independentemente de brilho e
   contraste globais. Exigir correlação ≥ `LIMIAR_CORR` (0,97) elimina os falsos positivos do pHash: radiografias de
   pacientes diferentes raramente passam desse valor.

O uso em dois estágios (filtro rápido e permissivo, seguido de confirmação precisa) torna viável comparar ~21 mil
imagens entre si sem abrir mão da precisão.

- **5.1** — Toda imagem de teste que é cópia exata ou quase-duplicata confirmada de alguma imagem de treino é **removida
  do teste** (104 imagens no esquema A; os pares ficam em `pares_teste_trainval.csv` para conferência visual). Remove-se
  do teste, e não do treino, porque a pureza do teste é o que garante a validade da avaliação.
- **5.2** — Cópias exatas dentro de uma mesma partição são removidas (59 no esquema A). Quase-duplicatas dentro do treino
  são unidas em **grupos** por uma estrutura *union-find* (se A≈B e B≈C, então A, B e C formam um grupo). Na ausência
  de ID de paciente, o grupo serve como aproximação de "mesmo paciente/mesmo exame".

### Seção 6 — Divisão treino / validação

Dentro das fontes de treino, uma divisão estratificada por rótulo e fonte e agrupada pelos grupos de quase-duplicatas
separa 20% para validação. A estratificação garante que a validação tenha todas as fontes de treino na mesma
proporção; o agrupamento impede que duas versões da mesma imagem fiquem uma em cada lado. Essa divisão é registrada em
`divisao.csv` para quem quiser usar uma validação fixa; os baselines (seção 9 em diante) unem treino e validação e usam
validação cruzada.

### Seção 7 — Verificações

Asserções garantem, antes de qualquer treino, que nenhuma fonte, bloco, grupo de quase-duplicatas ou imagem idêntica
(MD5) aparece ao mesmo tempo em treino/validação e teste. Se alguma alteração futura no código quebrar essas
propriedades, a execução para aqui, em vez de produzir resultados silenciosamente inválidos.

### Seção 8 — Pré-processamento e gravação

As imagens são gravadas em disco já processadas: tons de cinza → (máscara pulmonar, opcional) → **CLAHE** →
**letterbox** para 224×224.

- **CLAHE** (equalização de histograma adaptativa com limite de contraste) equaliza o contraste em regiões locais
  (blocos 8×8) em vez da imagem inteira. Isso realça estruturas pulmonares e reduz diferenças de exposição entre
  equipamentos. O limite de contraste (`clipLimit = 2`) impede que regiões homogêneas tenham o ruído amplificado.
- **Letterbox** reduz a imagem preservando a proporção e completa o quadrado com preto. Redimensionar diretamente para
  um quadrado distorceria a anatomia de forma diferente conforme a proporção original de cada fonte, o que seria mais
  uma característica de fonte disponível para o modelo explorar.

A tabela `divisao.csv` gravada aqui é a ponte entre a preparação dos dados e os baselines: tudo o que vem depois lê
apenas esse arquivo.

### Seção 9 — Divisão carregada

Treino e validação são unidos em um único conjunto de treino, pois a seleção de hiperparâmetros passa a ser feita por
validação cruzada (seção 15), que aproveita todas as imagens tanto para treinar quanto para validar. O teste não muda
e é o mesmo para os três modelos.

### Seção 10 — Balanceamento 1:1

No esquema A há ~2,4 mil imagens COVID e ~15 mil não-COVID no treino. Treinar com essa proporção faria o classificador
incorporar a prevalência de treino como probabilidade *a priori* e favorecer a classe majoritária, e essa prevalência
é um artefato da compilação da base, não uma propriedade da população. O treino é então balanceado 1:1: todas as
imagens COVID e o mesmo número de não-COVID. Os negativos são sorteados **em partes iguais entre as classes originais**
disponíveis (no esquema A, Normal e Lung_Opacity), para que nenhum subtipo de negativo domine o que a rede aprende como
"não-COVID". Se uma classe não tiver imagens suficientes, a cota restante é redistribuída entre as outras.

O teste é avaliado de duas formas:

- **teste completo**, com todas as imagens de teste;
- **teste 1:1**, uma subamostra balanceada pelo mesmo critério.

A razão é que algumas métricas dependem da prevalência e outras não. Sensibilidade, especificidade e AUROC são
condicionais à classe verdadeira e não mudam com a proporção de classes; PPV e F1 dependem dela (pelo teorema de Bayes,
o PPV cai quando a classe positiva fica mais rara, mesmo com sensibilidade e especificidade fixas). Reportar as duas
versões separa o que é qualidade do modelo do que é efeito da proporção de classes.

O sorteio é feito uma única vez com a semente fixa, então os três modelos usam exatamente as mesmas imagens.

### Seção 11 — Pré-processamento de entrada e extração de features

**Entrada das redes.** O canal cinza é repetido nos três canais e normalizado com a média e o desvio-padrão da
ImageNet, porque os pesos pré-treinados foram aprendidos com essa distribuição de entrada; outra escala deslocaria as
ativações de todas as camadas para regiões em que os filtros nunca operaram. Dois modos:

- `PREPROC = "simples"` (padrão): a imagem original é convertida para cinza e redimensionada diretamente para o lado de
  entrada da rede (interpolação por área ao reduzir, que evita *aliasing*; bicúbica ao ampliar). É a intervenção mínima
  e funciona como referência.
- `PREPROC = "nosso"`: usa as imagens com CLAHE + letterbox da seção 8. Como todo o resto do pipeline é idêntico,
  comparar os dois modos isola o efeito desse pré-processamento.

**Por que três arquiteturas.** As redes representam famílias de projeto distintas, com tamanhos diferentes:

| Modelo | Ideia central | Parâmetros do corpo | Entrada | Vetor de features |
|---|---|---|---|---|
| MobileNetV2 | Convoluções separáveis em profundidade e blocos residuais invertidos; eficiente | 2,2 M | 224×224 | 1280 |
| ResNet18 | Conexões residuais, que facilitam o fluxo do gradiente em redes profundas | 11,2 M | 224×224 | 512 |
| InceptionV3 | Módulos com ramos paralelos de filtros de tamanhos diferentes (multiescala) | 21,8 M | 299×299 | 2048 |

A InceptionV3 recebe 299×299 porque essa é a resolução para a qual foi projetada e treinada: com 224×224 os filtros
veriam as estruturas numa escala diferente da aprendida. O ramo auxiliar e o classificador original da InceptionV3 só
servem ao treino na ImageNet e são descartados.

**Por que congelar o backbone.** Há menos de 5 mil imagens de treino após o balanceamento, contra milhões de
parâmetros em cada backbone. Ajustar todos esses parâmetros com tão poucos exemplos aumenta muito o risco de
sobreajuste, e, num cenário com atalho de fonte, o ajuste fino tende justamente a especializar as features nas
características das fontes de treino. Congelar o corpo mantém as features genéricas (bordas, texturas, formas)
aprendidas na ImageNet e restringe o aprendizado a um classificador pequeno, que mede quão boas essas features são
para o problema. É a referência (*baseline*) natural antes de qualquer ajuste fino.

**Por que extrair as features uma única vez.** Com os pesos congelados, a BatchNorm em modo de inferência (que usa as
estatísticas fixas da ImageNet) e sem *data augmentation*, o backbone é uma função determinística: a mesma imagem
produz sempre o mesmo vetor. Calcular esse vetor uma vez e treinar a cabeça sobre ele é **matematicamente equivalente**
a passar a imagem pela rede a cada época, com custo muito menor. As features ficam em cache em disco, um arquivo por
modelo, configuração e esquema; o cache é validado pela lista de arquivos e é recalculado se ela mudar.

O vetor de cada imagem é obtido por *global average pooling* (GAP) do último mapa de ativações: a média espacial de
cada canal. O GAP reduz um mapa como 7×7×1280 a 1280 números, independentemente da posição em que uma característica
aparece, e dispensa uma camada densa enorme sobre o mapa achatado.

### Seção 12 — Bloco classificador

GAP → Dense(256, ReLU) → Dropout(0,5) → Dense(2) → softmax.

- A camada oculta de 256 unidades com ReLU permite combinar as features de forma não linear, o que uma regressão
  logística direta sobre elas não faria, mantendo o número de parâmetros pequeno (130–530 mil, conforme o backbone).
- O *dropout* de 50% zera aleatoriamente metade das ativações a cada passo de treino. Isso impede que a cabeça dependa
  de poucas features específicas e funciona como regularização, importante com poucos exemplos.
- A saída tem duas unidades com softmax (uma probabilidade por classe), o que é equivalente a uma única saída sigmoide
  no caso binário e se integra diretamente à entropia cruzada e à calibração por temperatura.

A cabeça é **idêntica** nos três modelos; só muda a dimensão de entrada, que acompanha o vetor de cada backbone. Assim
as diferenças de desempenho podem ser atribuídas ao backbone, e não ao classificador.

### Seção 13 — Treino

- **Perda: entropia cruzada.** É o negativo do log-verossimilhança do rótulo correto sob a distribuição prevista pelo
  modelo; minimizá-la equivale a estimar as probabilidades por máxima verossimilhança. Com duas classes, a entropia
  cruzada categórica e a binária coincidem. Por ser uma regra de pontuação própria, ela é minimizada quando as
  probabilidades previstas são as verdadeiras, o que a torna adequada tanto para treinar quanto para calibrar.
- **Sem pesos por classe e sem *augmentation*.** O treino já é 1:1, então ponderar classes seria redundante; e a
  ausência de *augmentation* é o que permite treinar sobre features pré-calculadas (seção 11).
- **Otimizador: Adam**, com taxa inicial η₀ = 10⁻³. O Adam adapta o passo de cada parâmetro a partir de médias móveis do
  gradiente e do seu quadrado, o que o torna pouco sensível à escala de cada feature e converge bem sem ajuste fino da
  taxa de aprendizado. `eps = 1e-7` evita divisão por zero.
- **Decaimento da taxa de aprendizado** a cada iteração t: η_t = η₀ / (1 + d·t), com d = 10⁻⁴. Passos maiores no início
  aceleram a descida; passos progressivamente menores reduzem a oscilação em torno do mínimo no final do treino.
- **Lote de 16 imagens.** Lotes pequenos produzem estimativas de gradiente mais ruidosas, o que tem efeito
  regularizador, e com uma cabeça pequena sobre features pré-calculadas o custo computacional é irrelevante.
- **Reprodutibilidade.** Cada treino reinicia as sementes; o resultado de um modelo não depende de quais outros foram
  executados antes.

### Seção 14 — Métricas

COVID é a classe positiva; a predição é o `argmax` da softmax, ou seja, limiar 0,5. O limiar **não é ajustado no
teste**: escolher o limiar olhando o teste transformaria o teste em validação e produziria uma estimativa otimista.

| Métrica | Definição | Por que é reportada |
|---|---|---|
| Sensibilidade | VP / (VP + FN) | Fração dos casos COVID detectados; um falso negativo é o erro clinicamente mais grave |
| Especificidade | VN / (VN + FP) | Fração dos não-COVID corretamente descartados |
| PPV (precisão) | VP / (VP + FP) | Probabilidade de um positivo previsto ser de fato COVID; depende da prevalência |
| F1 | Média harmônica de PPV e sensibilidade | Resume os dois num único número, penalizando desequilíbrio entre eles |
| Acurácia | (VP + VN) / N | Referência comum, mas enganosa quando as classes são desbalanceadas |
| Acurácia balanceada | (Sensibilidade + Especificidade) / 2 | Equivalente à acurácia num cenário 1:1; não é dominada pela classe majoritária |
| AUROC | Área sob a curva ROC | Probabilidade de um positivo receber escore maior que um negativo; independe de limiar e de prevalência |
| AP | Área sob a curva precisão × sensibilidade | Complementa a AUROC focando na classe positiva; sensível à prevalência |
| ECE | Σ_b (|B_b|/N)·|acc(B_b) − conf(B_b)| em 10 faixas de confiança | Mede o quanto a confiança do modelo corresponde à sua taxa de acerto |
| Acurácia por fonte | Acurácia em cada combinação fonte × classe original | Mostra se o desempenho médio esconde falhas concentradas em uma fonte |

### Seção 15 — Validação cruzada (5 folds)

O conjunto de treino é dividido em 5 folds estratificados por rótulo; cada fold treina uma cabeça do zero com 80% das
imagens e valida nos 20% restantes, por até `EPOCAS_MAX` épocas. Motivos:

- **Todas as imagens servem para treinar e para validar**, e a estimativa vem com média e desvio entre folds, o que uma
  única divisão fixa não fornece.
- **Escolha do número de épocas sem usar o teste.** Para cada modelo, o número de épocas é aquele que minimiza a
  **perda média de validação entre os folds**. A perda é usada, e não a acurácia ou a AUROC, porque é contínua e
  sensível à qualidade das probabilidades: começa a subir assim que o modelo passa a ficar excessivamente confiante
  (sobreajuste), mesmo antes de a acurácia mudar.
- **Predições fora-do-fold.** Na época escolhida, cada imagem de treino recebe a predição de um modelo que não a viu.
  Essas predições estimam o desempenho em validação e alimentam a calibração (seção 17), sem tocar no teste.

Os folds são os mesmos para os três modelos (mesma semente), de modo que a comparação também é pareada na validação.

*Ressalva:* a divisão dos folds é por imagem, não por grupo; quase-duplicatas do treino podem cair em folds diferentes
e inflar levemente a validação. O teste não é afetado, pois a seção 5 removeu dele tudo o que se repete no treino.

### Seção 16 — Modelo final

Cada cabeça final é treinada com **todo** o conjunto de treino pelo número de épocas escolhido na validação cruzada.
Isso aproveita 100% dos dados de treino; o número de épocas, que é o único hiperparâmetro dependente dos dados, já foi
fixado sem usar o teste. Apenas os pesos da cabeça e a configuração são salvos.

### Seção 17 — Calibração por temperatura

Redes neurais treinadas com entropia cruzada tendem a produzir probabilidades mais extremas do que a sua taxa real de
acerto. O *temperature scaling* divide os logits por um escalar T > 0 antes da softmax: p̂ = softmax(z / T). T > 1
suaviza as probabilidades, T < 1 as torna mais extremas.

- Por ser uma transformação **monotônica** com um único parâmetro, não altera a ordem dos escores nem o `argmax`:
  AUROC, sensibilidade, especificidade, PPV e F1 permanecem idênticos. Só muda o quanto a probabilidade reflete a
  confiança real, o que importa quando o número será lido como uma probabilidade.
- Ter um único parâmetro torna o ajuste praticamente imune a sobreajuste.
- T é ajustado minimizando a entropia cruzada nas **predições fora-do-fold** de cada modelo, com L-BFGS, e
  parametrizado como `exp(log_t)` para ser sempre positivo. O teste não participa.

### Seção 18 — Teste

As cabeças finais, já com o número de épocas e a temperatura fixados, são avaliadas uma única vez nas fontes de teste.
Para cada modelo são mostradas: a tabela de métricas (validação cruzada × teste completo × teste 1:1, incluindo o ECE
antes e depois da calibração), a acurácia por fonte, as matrizes de confusão, as curvas ROC e o diagrama de
confiabilidade. A seção 18.1 reúne os três modelos numa tabela comparativa sobre as mesmas imagens de teste.

### Seção 19 — Grad-CAM

O Grad-CAM produz um mapa de quais regiões da imagem mais contribuíram para o escore de COVID: cada canal do último
mapa de ativações do backbone é ponderado pela média do gradiente do logit COVID em relação a ele, os canais são
somados e apenas as contribuições positivas são mantidas (ReLU). O mapa é então ampliado para o tamanho da imagem.

Seis imagens de teste (três COVID e três não-COVID) são sorteadas uma única vez, então os três modelos são
visualizados sobre as mesmas imagens. O Grad-CAM é usado como **verificação de sanidade**: calor concentrado nos
campos pulmonares é compatível com o aprendizado da patologia; calor em bordas, cantos, marcações de texto ou fora do
tórax indica que o modelo está usando características da fonte.

### Seção 20 — Artefatos

Predições, métricas, histórico da validação cruzada, configuração e figuras são gravados em disco (ver
[Arquivos gerados](#arquivos-gerados)), para que os resultados possam ser analisados sem reexecutar o notebook.

### Seção 21 — Como ler o resultado

Roteiro de interpretação incluído no próprio notebook: comparar validação cruzada com teste (a distância entre os dois
mede o quanto o modelo dependia das fontes de treino), teste completo com teste 1:1 (efeito da prevalência), os
modelos entre si, o desempenho por fonte e a calibração.

---

## Resultados (esquema A)

Esquema A, `PREPROC = "simples"`, `SEMENTE = 42`. Treino: 4.856 imagens (1:1). Teste completo: 3.712 imagens
(1.035 COVID, 2.677 não-COVID). Teste 1:1: 2.070 imagens.

### Teste completo

| Métrica | MobileNetV2 | ResNet18 | InceptionV3 |
|---|---|---|---|
| AUROC | **0,952** | 0,898 | 0,920 |
| AP | **0,892** | 0,783 | 0,832 |
| Acurácia balanceada | **0,882** | 0,793 | 0,840 |
| Sensibilidade | **0,924** | 0,913 | 0,802 |
| Especificidade | 0,840 | 0,674 | **0,878** |
| PPV | 0,691 | 0,520 | **0,718** |
| F1 | **0,791** | 0,662 | 0,758 |
| ECE (calibrado) | 0,057 | 0,177 | **0,036** |

### Validação cruzada × teste (AUROC)

| Modelo | Validação cruzada | Teste completo | Teste 1:1 | Épocas | Temperatura T |
|---|---|---|---|---|---|
| MobileNetV2 | 0,990 | 0,952 | 0,952 | 27 | 1,49 |
| ResNet18 | 0,987 | 0,898 | 0,903 | 40 | 1,43 |
| InceptionV3 | 0,970 | 0,920 | 0,925 | 24 | 1,23 |

### Acurácia por fonte de teste

| Fonte | Classe | n | MobileNetV2 | ResNet18 | InceptionV3 |
|---|---|---|---|---|---|
| COVID-CXNet | COVID | 376 | 0,939 | 0,931 | 0,830 |
| Hannover | COVID | 164 | 0,933 | 0,909 | 0,793 |
| SIRM/GitHub/Eurorad | COVID | 495 | 0,909 | 0,901 | 0,784 |
| Mooney | Normal | 1.339 | 0,958 | 0,947 | 0,966 |
| Mooney | Viral Pneumonia | 1.338 | 0,723 | 0,400 | 0,791 |

### Leitura

- **Queda da validação para o teste.** Todos os modelos perdem desempenho ao passar para fontes inéditas, o que
  confirma que parte do que aprendem na validação cruzada é específico das fontes de treino. Por isso o teste entre
  fontes é a medida relevante de generalização.
- **AUROC quase igual no teste completo e no 1:1**, como esperado de uma métrica que não depende da prevalência; PPV e
  F1 sobem no 1:1 porque a classe positiva deixa de ser minoritária.
- **O ponto fraco comum é a pneumonia viral pediátrica** (Mooney), confundida com COVID: é uma doença pulmonar
  infecciosa com achados radiológicos semelhantes, numa população (crianças) ausente do treino. A ResNet18 erra 60%
  dessas imagens, o que explica sua especificidade baixa.
- **A MobileNetV2 obteve o melhor equilíbrio** (maior AUROC, AP e acurácia balanceada); a InceptionV3 é mais
  conservadora (maior especificidade e melhor calibração, menor sensibilidade).
- **A calibração por temperatura reduziu o ECE no teste nos três modelos**, mas o ECE no teste continua maior que na
  validação: a temperatura ajustada nas fontes de treino corrige parte, não toda, a superconfiança em fontes novas.

Pequenas diferenças numéricas podem ocorrer em outro hardware ou versão de bibliotecas (operações em GPU não são
estritamente determinísticas), sem alterar as conclusões.

---

## Limitações

- **Sem identificador de paciente.** A separação de pacientes entre treino e teste é garantida por blocos de fontes e
  por detecção de quase-duplicatas, mas não pode ser verificada diretamente.
- **Fonte e classe continuam confundidas dentro de cada lado.** No esquema A, toda COVID de treino vem da BIMCV e todo
  negativo da RSNA. A divisão entre fontes revela o problema, mas não o elimina do treino.
- **Folds por imagem.** A validação cruzada pode estar levemente otimista por quase-duplicatas em folds diferentes
  (o teste não é afetado).
- **Backbone congelado.** As features não são adaptadas ao domínio de radiografias; o resultado é uma referência
  inferior para métodos com ajuste fino.
- **Uma única semente.** Os números acima vêm de uma execução; para comparar modelos com rigor, repita com várias
  sementes e reporte média ± desvio.
- **Uso clínico.** Este é um experimento de pesquisa e não deve ser usado para diagnóstico.

---

## Solução de problemas

| Sintoma | Causa provável e solução |
|---|---|
| Erro ao baixar a base na seção 1 | Verifique a conexão. Se o Kaggle exigir autenticação no seu ambiente, gere um token na sua conta do Kaggle e defina a variável de ambiente `KAGGLE_API_TOKEN` (no Colab, como um segredo com esse nome) antes de executar |
| `ModuleNotFoundError` após a seção 0 instalar pacotes | Reinicie o kernel e execute novamente desde o início |
| `ImportError` relacionado a `openpyxl` | Instale com `pip install openpyxl`; é necessário para ler as planilhas `.xlsx` de metadados |
| `CUDA out of memory` na seção 11 | Reduza o `batch_size=64` da função `extrair` (por exemplo, para 16) ou execute em CPU |
| `AssertionError: ... divisao.csv não existe` | A seção 9 foi executada sem que as seções 1–8 tivessem rodado nesta configuração; execute-as primeiro |
| `ValueError: URLs sem fonte mapeada` | A base publicada mudou; inspecione as URLs listadas e ajuste a função `fonte_da_url` |
| Execução muito lenta | Sem GPU, a extração de features (seção 11) é a etapa mais lenta; ela só roda uma vez por configuração graças ao cache |
