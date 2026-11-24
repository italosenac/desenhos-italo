# Roteiro de apresentação — aproximadamente 5 minutos

1. **Escolhas (40 s).** Mostre 05_escolhas.png: “Escolhi 14 classes para conseguir treinar e medir. Usei desenhos humanos públicos em 13 e criei corações sintéticos. Treinei a rede do zero.”
2. **Resultados (60 s).** Mostre casa, cachorro, coração, rabisco e erro real. Leia palpite e confiança. Explique que confiança não é certeza e coração exige validação humana.
3. **Preparação (40 s).** Mostre 06_preparacao.png: “Recorto a tinta, preservo proporção e centralizo em 28 × 28. O código atende Canvas e base.”
4. **Rejeição (45 s).** Mostre 07_nao_sei.png. A CNN aprende padrões locais. Negativos e limites da validação ajudam a rejeitar. Mais exigência também pode recusar desenhos válidos.
5. **Qualidade (50 s).** Mostre 08_qualidade.png e a matriz, com denominadores. “São resultados do teste reservado; a taxa humana ao vivo está pendente.” Aponte uma confusão e as melhorias: centralização, variações, CNN, negativos e calibração.
6. **Tela e chat (45 s).** Mostre uma tela real e 10_chat.png. Feedback vai ao SQLite; chat consulta totais, taxa e confusões. O print usa banco separado de apresentação.
7. **Código (20 s).** Mostre 09_codigo_tela.png. Explique a divisão entre tela, Flask, reconhecimento, treino, banco, chat e testes.

Antes de apresentar, reinicie app.py e confira /estado. Demonstre o mouse com um desenho real e dê feedback. Complete 28 conhecidos e pelo menos 10 desconhecidos humanos antes de exportar a avaliação ao vivo. As capturas automatizadas não são avaliação humana.
