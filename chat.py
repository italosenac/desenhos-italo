import unicodedata

from banco import consultar_estatisticas
from reconhecimento import NOMES_CATEGORIAS as CATEGORIAS


def responder_pergunta(pergunta, caminho, origem='demonstracao'):
    texto = ''.join(letra for letra in unicodedata.normalize('NFD', pergunta.lower())
                    if unicodedata.category(letra) != 'Mn')
    dados = consultar_estatisticas(caminho, origem)
    aviso = {'simulado': '[Dados simulados] ', 'demonstracao': '[Demonstração] ',
             'todos': '[Demonstração + simulados] '}[origem]
    if any(palavra in texto for palavra in ('nao soube', 'nao sabe', 'absten', 'sem resposta')):
        resposta = f"A IA não soube responder em {dados['abstencoes']} de {dados['total']} tentativas."
    elif any(palavra in texto for palavra in ('confund', 'confus')):
        if not dados['confusoes']:
            resposta = 'Ainda não há erros com categoria correta informada para comparar.'
        else:
            pares = [f"{CATEGORIAS.get(prevista, prevista)} com {CATEGORIAS.get(correta, 'Outro desenho')} ({quantidade})"
                     for (prevista, correta), quantidade in dados['confusoes'][:3]]
            resposta = 'Maiores confusões (palpite com categoria correta): ' + '; '.join(pares) + '.'
    elif any(palavra in texto for palavra in ('taxa', 'acerto', 'acertou')):
        resposta = ('Ainda não há previsões aceitas com feedback suficiente.' if dados['taxa_acerto'] is None
                    else f"A taxa de acerto relatada é de {dados['taxa_acerto']:.1%}, em {dados['avaliadas']} previsões aceitas com feedback.")
    elif any(palavra in texto for palavra in ('quantos', 'quantidade', 'total')):
        resposta = f"Foram registrados {dados['total']} desenhos (tentativas não vazias)."
    else:
        resposta = 'Pergunte quantos desenhos foram feitos, a taxa de acerto, as confusões ou quantas vezes a IA não soube responder.'
    return aviso + resposta
