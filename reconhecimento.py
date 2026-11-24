import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


CATEGORIAS = {
    'house': 'Casa', 'tree': 'Árvore', 'car': 'Carro', 'fish': 'Peixe',
    'circle': 'Círculo', 'star': 'Estrela', 'sun': 'Sol',
    'umbrella': 'Guarda-chuva', 'apple': 'Maçã', 'flower': 'Flor',
    'clock': 'Relógio', 'bicycle': 'Bicicleta',
}

# O MLP histórico mantém suas 12 saídas. Os nomes adicionais pertencem ao novo experimento.
NOMES_CATEGORIAS = {**CATEGORIAS, 'dog': 'Cachorro', 'heart': 'Coração'}


def carregar_modelo():
    import os
    if os.environ.get('INFERENCIA_ONNX') == '1':
        from inferencia_onnx import carregar
        return carregar(Path(__file__).resolve().parent/'dados/cnn14.json')
    import joblib

    pasta = Path(__file__).resolve().parent / 'dados'
    novo = pasta / 'cnn14.json'
    if novo.exists() and json.loads(novo.read_text(encoding='utf-8')).get('ativa'):
        from cnn import carregar_cnn
        return carregar_cnn(novo)
    metadados = pasta / 'cnn.json'
    if metadados.exists() and json.loads(metadados.read_text(encoding='utf-8')).get('ativa'):
        from cnn import carregar_cnn
        return carregar_cnn(metadados)
    return joblib.load(pasta / 'modelo.joblib')


def centralizar_desenho(imagem):
    """Recebe tinta clara sobre fundo preto, como os bitmaps Quick, Draw!."""
    caixa = imagem.point(lambda pixel: 255 if pixel > 20 else 0).getbbox()
    if caixa is None:
        raise ValueError('Desenhe alguma coisa antes de adivinhar.')
    recorte = imagem.crop(caixa)
    recorte.thumbnail((26, 26), Image.Resampling.LANCZOS)
    resultado = Image.new('L', (28, 28))
    resultado.paste(recorte, ((28 - recorte.width) // 2, (28 - recorte.height) // 2))
    return resultado


def preparar_imagem(imagem):
    if imagem.width > 2048 or imagem.height > 2048:
        raise ValueError('Imagem grande demais.')
    fundo = Image.new('RGBA', imagem.size, 'white')
    fundo.alpha_composite(imagem.convert('RGBA'))
    tinta = ImageOps.invert(fundo.convert('L'))
    return np.asarray(centralizar_desenho(tinta), dtype=np.float32).reshape(784) / 255


def decodificar_imagem(conteudo):
    if not isinstance(conteudo, str) or not conteudo.startswith('data:image/png;base64,'):
        raise ValueError('Envie uma imagem PNG do desenho.')
    try:
        dados = base64.b64decode(conteudo.split(',', 1)[1], validate=True)
        imagem = Image.open(io.BytesIO(dados))
        imagem.load()
    except Exception as erro:
        raise ValueError('Imagem inválida.') from erro
    return imagem


def extrair_medidas(modelo, imagens, vizinhos=None):
    probabilidades = modelo.predict_proba(imagens)
    ordenadas = np.sort(probabilidades, axis=1)
    distancias = np.zeros(len(imagens))
    if vizinhos is not None:
        distancias = vizinhos.kneighbors(imagens, return_distance=True)[0][:, 0] / np.sqrt(784)
    return {
        'categorias': modelo.classes_[probabilidades.argmax(axis=1)],
        'confiancas': ordenadas[:, -1],
        'margens': ordenadas[:, -1] - ordenadas[:, -2],
        'densidades': (imagens > 0.1).mean(axis=1),
        'distancias': distancias,
    }


def aceitar_previsoes(medidas, politica):
    return (
        (medidas['confiancas'] >= politica['confianca'])
        & (medidas['margens'] >= politica['margem'])
        & (medidas['densidades'] >= politica['densidade_minima'])
        & (medidas['densidades'] <= politica['densidade_maxima'])
        & (medidas['distancias'] <= politica['distancia_maxima'])
        & (medidas.get('desconhecida', np.zeros(len(medidas['confiancas'])))
           <= politica.get('desconhecida_maxima', 1.0))
    )


def extrair_medidas_pacote(pacote, imagens):
    if pacote.get('tipo') == 'onnx':
        from inferencia_onnx import medidas
        return medidas(pacote, imagens)
    if pacote.get('tipo') == 'cnn':
        from cnn import extrair_medidas_cnn
        return extrair_medidas_cnn(pacote, imagens)
    return extrair_medidas(pacote['modelo'], imagens, pacote.get('vizinhos'))


def reconhecer_desenho(imagem, pacote):
    vetor = preparar_imagem(imagem)
    medidas = extrair_medidas_pacote(pacote, vetor[None, :])
    aceita = bool(aceitar_previsoes(medidas, pacote['politica'])[0])
    categoria = str(medidas['categorias'][0])
    return {
        'categoria_prevista': categoria,
        'confianca': float(medidas['confiancas'][0]),
        'aceita': aceita,
        'mensagem': f'Acho que você desenhou: {NOMES_CATEGORIAS[categoria]}.' if aceita
        else 'Não sei o que você desenhou.',
    }
