# Decisões do projeto

Escolhi 14 classes para viabilizar treino e avaliação: casa, árvore, carro, peixe, círculo, estrela, sol, guarda-chuva, maçã, flor, relógio, bicicleta, cachorro e coração. A saída auxiliar de outros desenhos serve para rejeição; não há promessa de reconhecimento universal.

A MLP com 784 entradas e 64 neurônios foi a referência. KNN foi considerado, mas compara exemplos a cada uso. Após um falso positivo de confiança alta, Ítalo autorizou Keras. A CNN usa relações espaciais e melhorou acerto total e rejeição no teste pareado de 12 classes. A referência antiga foi preservada. A mudança de biblioteca e arquitetura ampliou as restrições iniciais, com autorização.

O modelo atual treina do zero em Keras/PyTorch, compatível com Python 3.14 instalado. Convoluções 16/32/48, Dense 64, L2, Dropout e variações procuram reduzir a memorização. Uma ferramenta visual pré-treinada foi investigada durante o pedido anterior de ampliar repertório, mas não foi integrada nem usada nas evidências: esta atividade exige treino próprio.

Treze classes vêm do Quick, Draw!, sob CC BY 4.0. Coração não existe na base e foi inicialmente substituído por círculo, autorizado. Agora há um gerador próprio. Seu teste é sintético: taxa alta não prova generalização humana. TU-Berlin também foi consultado e não contém coração; não foi usado no treino.

Cachorro era negativo na versão anterior, explicando a rejeição relatada. Agora é positivo, com imagens novas e sem antigos rótulos negativos. A tela lista as classes; /estado identifica o modelo carregado e ajuda a perceber um Flask antigo.

A preparação compartilhada remove margens, converte para cinza, inverte a tinta, preserva proporção e centraliza em 28 × 28. Não remove detalhes internos agressivamente. Diferenças de espessura e estilo continuam possíveis. Variações são aplicadas somente ao treino.

Há 58.600 exemplos de treino, 7.320 de validação e 9.400 de teste. O teste novo exclui índices anteriores. Treino/validação reaproveitam dados próprios, removendo qualquer bitmap igual ao teste. Corações usam sementes distintas. Índices foram guardados. O reservatório de 6.000 desenhos em algumas categorias limita a representatividade.

Pesos, temperatura e limites são definidos na validação. Confiança, margem, densidade e saída auxiliar decidem a rejeição antes do teste final. O compromisso é reconhecer conhecidos sem aceitar excessivamente desconhecidos. Confiança alta ainda pode acompanhar erro.

A qualidade mostra denominadores: acerto total com abstenções como falha; precisão entre aceitas; rejeição; taxas por classe e confusões. Coração sintético fica separado das 13 classes humanas. Os exemplos ilustrativos incluem erros e abstenções; não substituem a avaliação completa.

Canvas e Pointer Events atendem mouse/toque. Flask recebe PNG local; SQLite registra tentativa e feedback único. O chat consulta por palavras-chave. Feedback não retreina a rede. A taxa do chat usa somente aceitas com feedback, diferente do acerto total técnico.

As capturas usam banco próprio e origem simulada. Previsões vêm da API real após ampliar os bitmaps e prepará-los novamente; podem diferir dos vetores originais. O Edge captura a interface verdadeira; pranchas adicionais explicam os métodos.

A sessão humana permanece pendente: dois desenhos por classe e dez desconhecidos, com feedback e IDs. Não foi inventada taxa ao vivo. A prioridade futura é coletar estilos humanos variados, sobretudo corações, com validação e teste novos.
