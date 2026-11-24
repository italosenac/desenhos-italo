from pathlib import Path
import os

from flask import Flask, jsonify, render_template, request, send_from_directory, abort
from threadpoolctl import threadpool_limits

from banco import iniciar_banco, inserir_simulados, registrar_feedback, registrar_tentativa
from chat import responder_pergunta
from reconhecimento import NOMES_CATEGORIAS, carregar_modelo, decodificar_imagem, reconhecer_desenho


RAIZ = Path(__file__).resolve().parent


def criar_aplicacao(caminho_banco=None, pacote=None, apresentacao=False):
    aplicacao = Flask(__name__)
    aplicacao.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024
    caminho = caminho_banco or RAIZ / 'dados' / 'museu.sqlite3'
    if pacote is None:
        modelo = RAIZ / 'dados' / 'modelo.joblib'
        if not modelo.exists() and not (RAIZ/'dados/modelo_cnn14.onnx').exists():
            raise RuntimeError('Execute python treinamento.py antes de iniciar a aplicação.')
        pacote = carregar_modelo()
    categorias = {chave: NOMES_CATEGORIAS[chave] for chave in pacote['categorias']}
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    iniciar_banco(caminho)
    if not apresentacao:
        inserir_simulados(caminho, categorias)

    @aplicacao.get('/')
    def pagina_inicial():
        return render_template('index.html', categorias=categorias, apresentacao=apresentacao,
                               hospedado_aws=os.environ.get('HOSPEDADO_AWS') == '1')

    @aplicacao.get('/apresentacao/')
    @aplicacao.get('/apresentacao/<path:arquivo>')
    def material(arquivo='index.html'):
        if Path(arquivo).suffix.lower() not in ('.html', '.png', '.pdf', '.json', '.md'):
            abort(404)
        return send_from_directory(RAIZ/'resultados/apresentacao', arquivo)

    @aplicacao.get('/estado')
    def estado():
        return jsonify(modelo=pacote.get('arquivo_modelo', 'modelo.joblib'),
                       categorias=categorias, apresentacao=apresentacao, motor=pacote.get('tipo'))

    @aplicacao.post('/adivinhar')
    def adivinhar():
        dados = request.get_json(silent=True) or {}
        imagem = decodificar_imagem(dados.get('imagem'))
        with threadpool_limits(limits=2):
            resultado = reconhecer_desenho(imagem, pacote)
        resultado['id'] = registrar_tentativa(caminho, resultado,
                                            'simulado' if apresentacao else 'demonstracao')
        return jsonify(resultado)

    @aplicacao.post('/feedback')
    def salvar_feedback():
        dados = request.get_json(silent=True) or {}
        registrar_feedback(caminho, dados.get('id'), dados.get('feedback'),
                           dados.get('categoria_correta'), categorias)
        return jsonify(mensagem='Feedback registrado. Obrigado!')

    @aplicacao.post('/chat')
    def conversar():
        dados = request.get_json(silent=True) or {}
        pergunta = dados.get('pergunta', '')
        if not isinstance(pergunta, str) or not pergunta.strip() or len(pergunta) > 500:
            raise ValueError('Escreva uma pergunta de até 500 caracteres.')
        return jsonify(resposta=responder_pergunta(pergunta, caminho, dados.get('origem', 'demonstracao')))

    @aplicacao.errorhandler(ValueError)
    def erro_de_entrada(erro):
        return jsonify(erro=str(erro)), 400

    @aplicacao.errorhandler(413)
    def imagem_grande(erro):
        return jsonify(erro='Imagem grande demais.'), 413

    return aplicacao


if __name__ == '__main__':
    criar_aplicacao().run(host='127.0.0.1', port=5000, debug=False)
