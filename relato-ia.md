# Relato do uso de inteligência artificial

Este relato deve ser revisado e complementado por Ítalo Rodrigues Pereira antes da entrega. Ele descreve acontecimentos da implementação, sem atribuir ao estudante experiências não relatadas.

A IA ajudou a implementar Flask, Canvas, treinamento local, preparação das imagens, SQLite, chat e testes. Foram úteis as sugestões de compartilhar a preparação das imagens, separar registros fictícios e calcular o acerto total incluindo abstenções. As evidências reais foram guardadas sem inventar resultados humanos.

A primeira MLP aceitou como guarda-chuva um desenho fora das categorias, com confiança exibida como 100%. A imagem foi enviada por Ítalo. Isso mostrou uma falha da rejeição e motivou sua autorização para Keras. A evolução usa uma CNN treinada do zero, negativos e calibração de confiança. A MLP foi preservada e ambos os modelos foram comparados em desenhos novos, com limites escolhidos na validação.

Ocorreram correções reais: a IA presumiu que coração existia na base, mas o arquivo retornou 404; a lista oficial foi conferida e Ítalo escolheu círculo. Houve acentos incorretos no terminal, corrigidos em UTF-8. A instalação de Keras e PyTorch encontrou falta de espaço; os dados públicos foram compactados sem perda, com verificação de integridade. Uma leitura de cabeçalho usou uma função privada ausente no NumPy instalado e foi substituída pela função pública. Permissões de rede e diretórios de cache também exigiram ajustes.

**A complementar pelo autor:** explicar quais partes estudou, o que alterou pessoalmente e quais sugestões compreendeu. Executar o protocolo humano, registrar os resultados e descrever dificuldades reais ao desenhar. Conferir os números finais no README e em resultados/avaliacao_cnn.json. A assistência na geração do código não substitui sua compreensão nem a avaliação humana.

A revisão do enunciado definiu novamente um repertório pequeno e treino próprio. A investigação de modelo visual pré-treinado ficou fora da aplicação. Cachorro, antes negativo, virou classe positiva em outro experimento; coração foi incluído com imagens sintéticas, sem atribuir a elas qualidade humana. A IA auxiliou a gerar cartões e capturas no Edge, com banco separado e origem identificada. O autor deve conferir as explicações e executar a sessão humana pendente.
