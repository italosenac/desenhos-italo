import base64
import io
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw
import pytest

from app import criar_aplicacao
from banco import (consultar_estatisticas, iniciar_banco, registrar_feedback,
                   registrar_tentativa)
from chat import responder_pergunta
from reconhecimento import (CATEGORIAS, aceitar_previsoes, preparar_imagem,
                            reconhecer_desenho, extrair_medidas_pacote)


RAIZ = Path(__file__).resolve().parent


@pytest.fixture(scope='module', params=['mlp', 'cnn', 'cnn14'])
def pacote(request):
    if request.param in ('cnn', 'cnn14'):
        from cnn import carregar_cnn
        return carregar_cnn(RAIZ / 'dados' / f'{request.param}.json')
    return joblib.load(RAIZ / 'dados' / 'modelo.joblib')


@pytest.fixture
def banco(tmp_path):
    caminho = tmp_path / 'teste.sqlite3'
    iniciar_banco(caminho)
    return caminho


def inserir(caminho, prevista='house', correta='house', aceita=True, origem='demonstracao'):
    identificador = registrar_tentativa(caminho, {
        'categoria_prevista': prevista, 'confianca': 0.9, 'aceita': aceita,
    }, origem)
    feedback = 'acertou' if (aceita and prevista == correta) or (not aceita and correta == 'outro') else 'errou'
    registrar_feedback(caminho, identificador, feedback, correta, CATEGORIAS)
    return identificador


def test_imagem_vazia():
    with pytest.raises(ValueError, match='Desenhe'):
        preparar_imagem(Image.new('RGB', (560, 560), 'white'))


def test_conversao_28_por_28():
    imagem = Image.new('RGB', (560, 560), 'white')
    ImageDraw.Draw(imagem).rectangle((350, 100, 450, 300), outline='black', width=8)
    vetor = preparar_imagem(imagem)
    assert vetor.shape == (784,)
    assert vetor.reshape(28, 28).shape == (28, 28)
    assert 0 <= vetor.min() < vetor.max() <= 1
    y, x = np.where(vetor.reshape(28, 28) > 0.1)
    assert abs((x.min() + x.max()) / 2 - 13.5) <= 1
    assert abs((y.min() + y.max()) / 2 - 13.5) <= 1
    assert x.max() - x.min() < y.max() - y.min()


def test_reconhecimento_exemplos_reais(pacote):
    if pacote.get('arquivo_modelo') == 'modelo_cnn14.keras':
        with np.load(RAIZ / 'dados/divisoes14.npz') as dados:
            indices = np.concatenate([np.flatnonzero(dados['y_teste'] == i)[:5]
                                      for i in range(len(pacote['categorias']))])
            imagens = dados['x_teste'][indices]
            rotulos = np.array(pacote['categorias'])[dados['y_teste'][indices]]
    else:
        nome = 'exemplos_teste_cnn.npz' if pacote.get('tipo') == 'cnn' else 'exemplos_teste.npz'
        with np.load(RAIZ / 'dados' / nome) as exemplos:
            imagens, rotulos = exemplos['imagens'][:60], exemplos['rotulos'][:60]
    # Teste de integração com dados reais reservados, sem simular a rede.
    medidas = extrair_medidas_pacote(pacote, imagens)
    limite = 0.75 if pacote.get('tipo') == 'cnn' else 0.55
    assert (medidas['categorias'] == rotulos).mean() >= limite
    imagem = Image.fromarray(np.uint8(255 - imagens[0].reshape(28, 28) * 255)).resize((280, 280))
    resultado = reconhecer_desenho(imagem, pacote)
    assert resultado['categoria_prevista'] in pacote['categorias']
    assert 0 <= resultado['confianca'] <= 1


def test_rejeicao_baixa_confianca():
    medidas = {'confiancas': np.array([0.4]), 'margens': np.array([0.3]),
               'densidades': np.array([0.2]), 'distancias': np.array([0.1])}
    politica = {'confianca': 0.8, 'margem': 0.1, 'densidade_minima': 0.01,
                'densidade_maxima': 0.65, 'distancia_maxima': 2.0}
    assert not aceitar_previsoes(medidas, politica)[0]
    medidas['confiancas'] = np.array([0.6])
    medidas['desconhecida'] = np.array([0.35])
    politica.update(confianca=0.5, desconhecida_maxima=0.2)
    assert not aceitar_previsoes(medidas, politica)[0]


def test_feedback_unico(banco):
    identificador = inserir(banco)
    with pytest.raises(ValueError, match='já recebeu'):
        registrar_feedback(banco, identificador, 'errou', 'tree', CATEGORIAS)
    dados = consultar_estatisticas(banco, 'demonstracao')
    assert dados['total'] == 1 and dados['acertos'] == 1
    identificador = inserir(banco, aceita=False, correta='outro')
    assert consultar_estatisticas(banco, 'demonstracao')['abstencoes'] == 1


def test_taxa_acerto_e_filtro(banco):
    assert consultar_estatisticas(banco, 'demonstracao')['taxa_acerto'] is None
    inserir(banco)
    inserir(banco, correta='tree')
    inserir(banco, aceita=False, correta='outro')
    inserir(banco, origem='simulado')
    registrar_tentativa(banco, {'categoria_prevista': 'house', 'confianca': 0.9, 'aceita': True})
    dados = consultar_estatisticas(banco, 'demonstracao')
    assert dados['taxa_acerto'] == 0.5 and dados['avaliadas'] == 2
    assert dados['total'] == 4
    assert consultar_estatisticas(banco, 'simulado')['total'] == 1


def test_categorias_confundidas(banco):
    inserir(banco, 'apple', 'star')
    inserir(banco, 'apple', 'star')
    inserir(banco, 'house', 'tree')
    inserir(banco, 'house', 'outro', aceita=False)
    confusoes = consultar_estatisticas(banco, 'demonstracao')['confusoes']
    assert confusoes[0] == (('apple', 'star'), 2)
    assert len(confusoes) == 2


def test_chat_e_fluxo_flask(banco, pacote):
    aplicacao = criar_aplicacao(banco, pacote)
    cliente = aplicacao.test_client()
    assert cliente.get('/').status_code == 200
    assert cliente.get('/static/desenho.js').status_code == 200
    assert cliente.get('/static/estilo.css').status_code == 200
    with np.load(RAIZ / 'dados' / 'exemplos_teste.npz') as exemplos:
        vetor = exemplos['imagens'][0]
    imagem = Image.fromarray(np.uint8(255 - vetor.reshape(28, 28) * 255)).resize((280, 280))
    arquivo = io.BytesIO()
    imagem.save(arquivo, format='PNG')
    conteudo = 'data:image/png;base64,' + base64.b64encode(arquivo.getvalue()).decode()
    resposta = cliente.post('/adivinhar', json={'imagem': conteudo})
    assert resposta.status_code == 200
    resultado = resposta.get_json()
    correta = resultado['categoria_prevista'] if resultado['aceita'] else 'outro'
    feedback = {'id': resultado['id'], 'feedback': 'acertou', 'categoria_correta': correta}
    assert cliente.post('/feedback', json=feedback).status_code == 200
    assert cliente.post('/feedback', json=feedback).status_code == 400
    assert '1 desenhos' in responder_pergunta('Quantos desenhos foram feitos?', banco)
    inserir(banco, 'apple', 'star')
    inserir(banco, aceita=False, correta='outro')
    for pergunta, trecho in [
        ('Quantos desenhos foram feitos?', '3 desenhos'),
        ('Qual a taxa de acerto?', 'previsões aceitas'),
        ('Quais desenhos a IA mais confunde?', 'Maçã com Estrela'),
        ('Quantas vezes a IA não soube responder?', 'não soube responder'),
    ]:
        resposta = cliente.post('/chat', json={'pergunta': pergunta, 'origem': 'demonstracao'})
        assert resposta.status_code == 200 and trecho in resposta.get_json()['resposta']
    assert 'simulados' in cliente.post('/chat', json={
        'pergunta': 'Quantos desenhos?', 'origem': 'simulado'}).get_json()['resposta']
    assert cliente.post('/adivinhar', json={'imagem': 'invalida'}).status_code == 400
