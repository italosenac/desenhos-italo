# Desenho Italo

Projeto de Ítalo Rodrigues Pereira, ADS, 4º módulo, SENAC/PE. Museu fictício: Ciência Viva.

O visitante desenha no Canvas. Uma CNN **treinada neste projeto, do zero**, estima categoria e confiança ou responde “Não sei”. O feedback fica em SQLite; um chat por palavras-chave consulta as estatísticas. As imagens dos visitantes são processadas localmente.

**Versão hospedada para apresentação:** [abrir o site público com HTTPS](https://d1l16t5w3eezyn.cloudfront.net) · [prints e PDF online](https://d1l16t5w3eezyn.cloudfront.net/apresentacao/). Na versão AWS, os desenhos são enviados ao servidor do projeto, que executa os mesmos pesos. A versão local permanece disponível. Detalhes em [DEPLOY_AWS.md](DEPLOY_AWS.md).

## Prints para apresentar

Abra [o índice das capturas](resultados/apresentacao/index.html), [o PDF completo](resultados/apresentacao/apresentacao.pdf) e [o roteiro de fala](resultados/apresentacao/roteiro.md).

| Arquivos em `resultados/apresentacao/` | Conteúdo |
| --- | --- |
| `01_desenhos.png` a `04_desenhos.png` | Exemplos com palpite, confiança, categoria correta e origem. |
| `desenho_01.png` em diante | Cartões individuais pequenos para slides. |
| `tela_house.png`, `tela_dog.png`, `tela_dog_acerto.png`, `tela_heart.png`, `tela_outro.png` | Capturas da interface verdadeira; cachorro aparece com erro e acerto. |
| `05_escolhas.png` | Classes, fontes e modelo. |
| `06_preparacao.png` | Imagem recebida, recorte e centralização. |
| `07_nao_sei.png` | Regras de rejeição. |
| `08_qualidade.png` | Teste completo e resultados por classe. |
| `09_codigo_tela.png` | Tela, fluxo e arquivos. |
| `10_chat.png` | Consultas ao banco de apresentação, identificado como simulado. |
| `manifesto.json` | Índices, origem, seleção e resposta da API. |

Os cartões usam o primeiro exemplo de cada classe, desconhecidos, o primeiro erro aceito e a primeira abstenção conhecida. São ilustrações; a qualidade usa o teste completo. Bitmaps foram ampliados e passaram novamente pela API; os cartões registram essa resposta efetiva. O banco de apresentação é separado de `dados/museu.sqlite3`. As capturas **não são sessão humana ao vivo**.

## Executar

Com os modelos entregues:

```powershell
.venv\Scripts\python.exe app.py
```

Abra **http://127.0.0.1:5000**. Pare uma instância antiga com Ctrl+C antes de reiniciar. Em **http://127.0.0.1:5000/estado**, confira `modelo_cnn14.keras` e 14 categorias.

Instalação limpa e reprodução dos experimentos, na ordem:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --no-cache-dir --no-compile -r requirements.txt
.venv\Scripts\python.exe treinamento.py
.venv\Scripts\python.exe treinamento_cnn.py
.venv\Scripts\python.exe treinamento14.py
.venv\Scripts\python.exe -m pytest -q --junitxml=resultados/testes.xml
.venv\Scripts\python.exe app.py
```

Use Python 3.14 de 64 bits. A preparação inicial requer internet, alguns GB e vários minutos em CPU. Com os dados armazenados, funciona localmente. Não é preciso repetir o treino para apresentar. Para regenerar capturas usando o Edge instalado:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-apresentacao.txt
.venv\Scripts\python.exe preparar_apresentacao.py
```

O script substitui apenas evidências e banco de apresentação. O servidor temporário em `127.0.0.1:5002` é encerrado ao final.

## Classes, dados e preparação

**14 classes:** casa, árvore, carro, peixe, círculo, estrela, sol, guarda-chuva, maçã, flor, relógio, bicicleta, cachorro e coração. A saída auxiliar “outros desenhos” serve para rejeição.

**13 classes humanas:** bitmaps 28 × 28 do [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset), Google, Inc., [CC BY 4.0](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/LICENSE). Usamos imagens públicas, não o reconhecedor nem pesos prontos. Dados completos foram compactados sem perda, após conferir SHA-256. Algumas categorias adicionais usam os primeiros 6.000 desenhos como reservatório; o sorteio dentro dele limita a representatividade.

**Coração:** ausente da [lista oficial](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/categories.txt). Inicialmente foi substituído por círculo, com autorização. Agora há um gerador próprio, com proporção, assimetria, posição, rotação e espessura variáveis: 3.500 exemplos de treino, 400 de validação, 500 de teste, sementes distintas. **Acerto sintético não comprova desempenho em corações humanos.**

**Desconhecidos:** banana, avião, caneca, rosto, anjo, sereia, cadeira e rabiscos sintéticos. Urso, guitarra e camiseta aparecem apenas no teste. Cachorro era negativo na CNN de 12 classes; agora é positivo, com imagens novas e sem os antigos negativos no treino atual.

Preparação compartilhada: cinza, inversão, tinta acima de 20, remoção de margens vazias, proporção preservada ao reduzir para até 26 × 26, centralização em 28 × 28 e divisão por 255. Não há limpeza agressiva interna. Canvas vazio é bloqueado antes da rede.

## Modelo e rejeição

CNN Keras/PyTorch: convoluções 16/32/48, dois max pooling, Dense 64, L2, Dropout 35% e 15 saídas. A CNN usa a organização espacial; a MLP histórica recebe 784 valores. Metade do treino recebe pequenas rotações e deslocamentos fixos. Validação e teste não recebem essas variações. [EarlyStopping](https://keras.io/api/callbacks/early_stopping/) restaura os melhores pesos pela validação.

Temperatura e limites são escolhidos na validação. A aceitação exige confiança, margem, densidade e teto de probabilidade auxiliar adequados. Confiança não garante acerto. Limites efetivos: `dados/cnn14.json` e prancha 07.

Treino: **58.600**; validação: **7.320**; teste: **9.400**, com 7.000 conhecidos e 2.400 desconhecidos. Os conhecidos incluem 500 corações sintéticos. O teste exclui índices dos experimentos anteriores. Treino/validação reutilizam imagens próprias anteriores, removendo qualquer bitmap igual ao novo teste. Índices e sementes: `dados/selecao14.json`.

## Qualidade

<!-- METRICAS14 -->
| Medida no novo teste | Resultado |
| --- | ---: |
| Acerto total nas 13 classes humanas da base | **5.811/6.500 = 89,40%** |
| Coração, exclusivamente sintético | **500/500 = 100%** |
| Acerto total misto, com abstenções como falha | 6.311/7.000 = 90,16% |
| Precisão entre respostas aceitas, conjunto misto | 6.311/6.483 = 97,35% |
| Rejeição de desconhecidos | **2.104/2.400 = 87,67%** |
| Rejeição nas três categorias ausentes do treino | **368/600 = 61,33%** |
| Rejeição de rabiscos sintéticos | 94/100 = 94% |
| Cachorro, acerto total | **350/500 = 70%**, com 126 abstenções |

Ainda foram aceitos indevidamente **296 desconhecidos**. Urso e camiseta continuam difíceis. Antes da rejeição, as maiores confusões foram árvore → flor (24), peixe → cachorro (18), cachorro → flor (14) e carro → cachorro (13). Os melhores pesos vieram da época 12; foram executadas 15 épocas. Os limites escolhidos na validação foram confiança ≥ 50%, margem ≥ 10 pontos percentuais, densidade entre 1% e 70% e probabilidade auxiliar ≤ 15%. Não houve reajuste após olhar o teste. Fonte: `resultados/avaliacao14.json` e `matriz_confusao14.png`.
<!-- FIM_METRICAS14 -->

No experimento anterior de **12 classes**, MLP e CNN usaram as mesmas 6.000 imagens conhecidas e 2.600 desconhecidas. Acerto total: **70,43% → 92,02%**; rejeição: **62,54% → 92,85%**; precisão entre aceitas: **91,39% → 97,96%**. Evidência: `resultados/avaliacao_cnn.json`. Não misture com o teste atual de 14 classes.

Acerto total conta abstenções em conhecidos como falha. Precisão entre aceitas exclui abstenções. Rejeição usa outro conjunto. O chat usa aceitas com feedback. Apresente o denominador. As matrizes mostram os erros.

## Feedback, chat e sessão humana

Acertou confirma palpite aceito; Errou exige categoria correta ou Outro desenho. Na abstenção, marque Outro e Acertou se era desconhecido; marque a classe conhecida e Errou se deveria ser reconhecida. Há um feedback por tentativa; ele não retreina a rede.

O chat responde a quantos desenhos, taxa, confusões e abstenções. Simulados são identificados e separados. O banco normal usa uma tabela, sem imagens ou dados pessoais.

**Avaliação humana pendente:** dois desenhos por classe (28 conhecidos) e pelo menos 10 desconhecidos, um clique e feedback por desenho, sem intercalar visitantes. Anote os IDs:

```powershell
.venv\Scripts\python.exe banco.py --avaliar-ao-vivo ID_INICIAL ID_FINAL
```

O comando verifica o protocolo e gera `resultados/testes_ao_vivo.*` em CSV/JSON. Use somente após desenhos humanos. Compare com a base; traço, proporção e estilo podem explicar diferenças.

Os **12 testes Pytest passaram**, em 19,45 segundos, incluindo os três modelos e o fluxo Flask/SQLite com banco temporário. Houve 12 avisos de depreciação de compatibilidade Keras/PyTorch/NumPy, sem falhas. Evidência: `resultados/testes.xml`. A captura automatizada percorreu inferência, feedback e chat no Edge; isso não substitui o uso humano de mouse e toque.

## Organização

| Arquivo | Responsabilidade |
| --- | --- |
| `treinamento14.py` | Classes atuais, coração sintético, seleção, treino e teste. |
| `treinamento.py`, `dados_cnn.py`, `treinamento_cnn.py` | Histórico e funções de seleção, treino, calibração e avaliação. |
| `cnn.py`, `reconhecimento.py` | Arquitetura, preparação, probabilidades e decisão. |
| `app.py` | Rotas locais da página, palpite, feedback, chat e estado. |
| `banco.py`, `chat.py` | SQLite e estatísticas por palavras-chave. |
| `templates/`, `static/` | Tela, estilo, mouse e toque. |
| `test_projeto.py` | Testes com modelos reais e banco temporário. |
| `preparar_apresentacao.py` | Cartões, capturas no Edge e PDF. |

Leia `decisoes.md` e `relato-ia.md`.
