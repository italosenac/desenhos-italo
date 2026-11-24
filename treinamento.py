import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import gzip
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import urlopen
from urllib.parse import quote
from urllib.error import URLError
import warnings

import joblib
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'dados' / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from reconhecimento import (CATEGORIAS, aceitar_previsoes, centralizar_desenho,
                            extrair_medidas, preparar_imagem)


RAIZ = Path(__file__).resolve().parent
SEMENTE = 42
DESCONHECIDAS = ['banana', 'airplane', 'mug']
URL_DADOS = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'


def baixar_categoria(categoria):
    destino = RAIZ / 'dados' / f'{categoria}.npy'
    if destino.with_suffix('.npy.gz').exists() or (RAIZ / 'dados' / f'{categoria}_amostra.npz').exists():
        return destino
    if destino.exists():
        np.load(destino, mmap_mode='r', allow_pickle=False)
        return destino
    temporario = destino.with_suffix('.parcial')
    print(f'Baixando {categoria}...', flush=True)
    for tentativa in range(3):
        try:
            with urlopen(URL_DADOS + quote(categoria) + '.npy', timeout=120) as resposta:
                with temporario.open('wb') as arquivo:
                    while bloco := resposta.read(1024 * 1024):
                        arquivo.write(bloco)
            break
        except (URLError, TimeoutError, OSError):
            if tentativa == 2:
                raise
            print(f'Retentando download de {categoria}...', flush=True)
    matriz = np.load(temporario, mmap_mode='r', allow_pickle=False)
    if matriz.ndim != 2 or matriz.shape[1] != 784 or matriz.dtype != np.uint8:
        raise ValueError(f'Formato inesperado: {categoria}')
    del matriz
    temporario.replace(destino)
    print(f'Dados locais: {categoria}', flush=True)
    return destino


def carregar_desenhos(categorias, quantidade, semente):
    gerador = np.random.default_rng(semente)
    imagens, rotulos, selecao = [], [], {}
    for categoria in categorias:
        matriz = carregar_arquivo(categoria)
        if quantidade > len(matriz):
            raise ValueError(f'{categoria} tem apenas {len(matriz)} exemplos.')
        indices = gerador.choice(len(matriz), quantidade, replace=False)
        selecao[categoria] = indices.tolist()
        imagens.append(np.asarray(matriz[indices]))
        rotulos.extend([categoria] * quantidade)
    return np.concatenate(imagens), np.asarray(rotulos), selecao


def carregar_arquivo(categoria):
    caminho = RAIZ / 'dados' / f'{categoria}.npy'
    if caminho.exists():
        return np.load(caminho, mmap_mode='r', allow_pickle=False)
    if caminho.with_suffix('.npy.gz').exists():
        with gzip.open(caminho.with_suffix('.npy.gz'), 'rb') as arquivo:
            return np.load(arquivo, allow_pickle=False)
    with np.load(RAIZ / 'dados' / f'{categoria}_amostra.npz', allow_pickle=False) as arquivo:
        return arquivo['imagens']


def preparar_base(imagens):
    preparadas = []
    for pixels in imagens:
        try:
            imagem = centralizar_desenho(Image.fromarray(pixels.reshape(28, 28)))
            preparadas.append(np.asarray(imagem, dtype=np.float32).reshape(784) / 255)
        except ValueError:
            preparadas.append(np.zeros(784, dtype=np.float32))
    return np.asarray(preparadas)


def gerar_rabiscos(quantidade, semente):
    gerador = np.random.default_rng(semente)
    imagens, tipos = [], []
    for tipo in ['rabisco', 'linhas_cruzadas', 'espiral', 'incompleto']:
        for _ in range(quantidade):
            imagem = Image.new('RGB', (280, 280), 'white')
            desenho = ImageDraw.Draw(imagem)
            largura = int(gerador.integers(3, 9))
            if tipo == 'rabisco':
                pontos = [tuple(map(int, ponto)) for ponto in gerador.integers(20, 260, (18, 2))]
                desenho.line(pontos, fill='black', width=largura)
            elif tipo == 'linhas_cruzadas':
                for _ in range(int(gerador.integers(2, 8))):
                    pontos = [tuple(map(int, ponto)) for ponto in gerador.integers(20, 260, (2, 2))]
                    desenho.line(pontos, fill='black', width=largura)
            elif tipo == 'espiral':
                angulos = np.linspace(0, float(gerador.uniform(8, 22)), 200)
                raios = np.linspace(3, float(gerador.uniform(70, 120)), 200)
                pontos = list(zip(140 + raios * np.cos(angulos), 140 + raios * np.sin(angulos)))
                desenho.line(pontos, fill='black', width=largura)
            else:
                caixa = tuple(map(int, [gerador.integers(20, 70), gerador.integers(20, 70),
                                       gerador.integers(180, 260), gerador.integers(180, 260)]))
                desenho.arc(caixa, int(gerador.integers(0, 180)), int(gerador.integers(190, 300)),
                            fill='black', width=largura)
            imagens.append(preparar_imagem(imagem))
            tipos.append(tipo)
    return np.asarray(imagens), np.asarray(tipos)


def avaliar(medidas, rotulos, desconhecidos, tipos, politica):
    aceitas = aceitar_previsoes(medidas, politica)
    corretas = medidas['categorias'] == rotulos
    rejeitadas = ~aceitar_previsoes(desconhecidos, politica)
    return {
        'total_conhecidos': len(rotulos),
        'acuracia_sem_rejeicao': float(corretas.mean()),
        'acuracia_todos_validos': float((corretas & aceitas).mean()),
        'acuracia_entre_aceitas': float(corretas[aceitas].mean()) if aceitas.any() else None,
        'aceitas': int(aceitas.sum()), 'abstencoes': int((~aceitas).sum()),
        'total_desconhecidos': len(tipos),
        'taxa_rejeicao_desconhecidos': float(rejeitadas.mean()),
        'rejeicao_por_tipo': {
            str(tipo): {'total': int((tipos == tipo).sum()),
                        'rejeitados': int(rejeitadas[tipos == tipo].sum()),
                        'taxa': float(rejeitadas[tipos == tipo].mean())}
            for tipo in np.unique(tipos)
        },
    }


def escolher_politica(conhecidos, rotulos, desconhecidos):
    densidades = conhecidos['densidades']
    inicial = {'confianca': 0.8, 'margem': 0.1, 'densidade_minima': 0.01,
               'densidade_maxima': 0.65, 'distancia_maxima': 2.0}
    melhor, melhor_nota = inicial.copy(), -1
    corretas = conhecidos['categorias'] == rotulos
    candidatos = []
    for confianca in (0.8, 0.9, 0.95):
        for margem in (0.1, 0.2):
            for quantil in (0.95, 0.99, 1.0):
                politica = {'confianca': confianca, 'margem': margem,
                            'densidade_minima': float(max(0.01, np.quantile(densidades, 0.005))),
                            'densidade_maxima': float(min(0.65, np.quantile(densidades, 0.995))),
                            'distancia_maxima': (float(np.quantile(conhecidos['distancias'], quantil))
                                                if quantil < 1 else 2.0)}
                acerto_total = (corretas & aceitar_previsoes(conhecidos, politica)).mean()
                rejeicao = (~aceitar_previsoes(desconhecidos, politica)).mean()
                nota = float((acerto_total + rejeicao) / 2)
                candidatos.append({'politica': politica, 'objetivo': nota})
                if nota > melhor_nota:
                    melhor, melhor_nota = politica, nota
    return inicial, melhor, candidatos


def treinar_modelo(categorias, quantidade, neuronios):
    inicio = time.time()
    (RAIZ / 'dados').mkdir(exist_ok=True)
    (RAIZ / 'resultados').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(baixar_categoria, [*categorias, *DESCONHECIDAS]))
    imagens, rotulos, selecao = carregar_desenhos(categorias, quantidade, SEMENTE)
    imagens = preparar_base(imagens)
    indices = np.arange(len(rotulos))
    treino, restantes = train_test_split(indices, test_size=0.3, stratify=rotulos, random_state=SEMENTE)
    validacao, teste = train_test_split(restantes, test_size=0.5,
                                      stratify=rotulos[restantes], random_state=SEMENTE)
    objetos, tipos_objetos, selecao_desconhecidos = carregar_desenhos(DESCONHECIDAS, 400, SEMENTE + 1)
    objetos = preparar_base(objetos)
    val_obj, teste_obj = train_test_split(np.arange(len(objetos)), test_size=0.5,
                                         stratify=tipos_objetos, random_state=SEMENTE)
    rabiscos_val, tipos_val = gerar_rabiscos(80, SEMENTE + 2)
    rabiscos_teste, tipos_teste = gerar_rabiscos(80, SEMENTE + 3)
    desconhecidos_val = np.concatenate([objetos[val_obj], rabiscos_val])
    tipos_val = np.concatenate([tipos_objetos[val_obj], tipos_val])
    desconhecidos_teste = np.concatenate([objetos[teste_obj], rabiscos_teste])
    tipos_teste = np.concatenate([tipos_objetos[teste_obj], tipos_teste])
    print(f'Treinando MLP ({neuronios} neurônios): {len(treino)} exemplos...', flush=True)
    modelo = MLPClassifier(hidden_layer_sizes=(neuronios,), max_iter=100,
                           random_state=SEMENTE, early_stopping=False, batch_size=128)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter('always', ConvergenceWarning)
        modelo.fit(imagens[treino], rotulos[treino])
    gerador = np.random.default_rng(SEMENTE)
    referencias = np.concatenate([gerador.choice(treino[rotulos[treino] == categoria],
                                                 min(200, sum(rotulos[treino] == categoria)),
                                                 replace=False) for categoria in categorias])
    vizinhos = NearestNeighbors(n_neighbors=1, algorithm='brute', n_jobs=1).fit(imagens[referencias])
    medidas_val = extrair_medidas(modelo, imagens[validacao], vizinhos)
    medidas_desconhecidos_val = extrair_medidas(modelo, desconhecidos_val, vizinhos)
    inicial, politica, candidatos = escolher_politica(medidas_val, rotulos[validacao], medidas_desconhecidos_val)
    pacote = {'modelo': modelo, 'vizinhos': vizinhos, 'politica': politica,
              'categorias': categorias, 'semente': SEMENTE}
    joblib.dump(pacote, RAIZ / 'dados' / 'modelo.joblib', compress=3)
    # A política já foi fixada: o teste entra somente na avaliação final.
    medidas_teste = extrair_medidas(modelo, imagens[teste], vizinhos)
    medidas_desconhecidos_teste = extrair_medidas(modelo, desconhecidos_teste, vizinhos)
    comparacao_val = {nome: avaliar(medidas_val, rotulos[validacao], medidas_desconhecidos_val,
                                  tipos_val, regra) for nome, regra in [('inicial', inicial), ('ajustada', politica)]}
    comparacao_teste = {nome: avaliar(medidas_teste, rotulos[teste], medidas_desconhecidos_teste,
                                    tipos_teste, regra) for nome, regra in [('inicial', inicial), ('ajustada', politica)]}
    matriz = confusion_matrix(rotulos[teste], medidas_teste['categorias'], labels=categorias)
    confusoes = sorted([{'correta': categorias[i], 'prevista': categorias[j], 'quantidade': int(matriz[i, j])}
                        for i in range(len(categorias)) for j in range(len(categorias))
                        if i != j and matriz[i, j]], key=lambda item: -item['quantidade'])[:8]
    fig, eixo = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(matriz, display_labels=[CATEGORIAS[c] for c in categorias]).plot(
        ax=eixo, xticks_rotation=45, colorbar=False, cmap='Blues')
    eixo.set_title('Teste independente — palpites antes da rejeição')
    eixo.set_xlabel('Categoria prevista')
    eixo.set_ylabel('Categoria correta')
    fig.tight_layout()
    fig.savefig(RAIZ / 'resultados' / 'matriz_confusao.png', dpi=140)
    plt.close(fig)
    aceitas = aceitar_previsoes(medidas_teste, politica)
    matriz_abstencoes = np.zeros((len(categorias), len(categorias) + 1), dtype=int)
    for indice, correta in enumerate(rotulos[teste]):
        coluna = categorias.index(str(medidas_teste['categorias'][indice])) if aceitas[indice] else len(categorias)
        matriz_abstencoes[categorias.index(str(correta)), coluna] += 1
    relatorio = {
        'semente': SEMENTE, 'categorias': categorias, 'exemplos_por_categoria': quantidade,
        'neuronios': neuronios, 'divisao': {'treino': len(treino), 'validacao': len(validacao), 'teste': len(teste)},
        'iteracoes': modelo.n_iter_, 'perda_final': float(modelo.loss_),
        'avisos_treinamento': [str(aviso.message) for aviso in avisos],
        'politica_inicial': inicial, 'politica_ajustada': politica,
        'criterio_selecao': 'Média entre acerto sobre TODOS os conhecidos e rejeição de desconhecidos na validação.',
        'validacao': comparacao_val, 'teste': comparacao_teste,
        'confusoes_sem_rejeicao': confusoes, 'matriz_sem_rejeicao': matriz.tolist(),
        'matriz_com_abstencoes': matriz_abstencoes.tolist(),
        'colunas_matriz_abstencoes': [*categorias, 'abstencao'],
        'segundos_preparacao_e_treinamento': round(time.time() - inicio, 2),
        'versoes': {'python': sys.version, 'numpy': np.__version__, 'sklearn': sklearn.__version__},
    }
    salvar_json('avaliacao_modelo.json', relatorio)
    salvar_json('avaliacao_rabiscos.json', {
        'nota': 'Exemplos sintéticos, NÃO desenhos humanos. Objetos externos: banana, airplane, mug.',
        'validacao': comparacao_val, 'teste_final': comparacao_teste,
    })
    salvar_json('selecao_treinamento.json', {
        'indices_origem_conhecidos': selecao, 'indices_origem_desconhecidos': selecao_desconhecidos,
        'treino': treino.tolist(), 'validacao': validacao.tolist(), 'teste': teste.tolist(),
        'objetos_validacao': val_obj.tolist(), 'objetos_teste': teste_obj.tolist(),
        'candidatos_politica': candidatos,
        'sha256_arquivos': {c: calcular_hash(RAIZ / 'dados' / f'{c}.npy')
                           for c in [*categorias, *DESCONHECIDAS]},
    }, pasta='dados')
    np.savez_compressed(RAIZ / 'dados' / 'exemplos_teste.npz', imagens=imagens[teste], rotulos=rotulos[teste])
    print(json.dumps(relatorio, ensure_ascii=False, indent=2), flush=True)


def salvar_json(nome, dados, pasta='resultados'):
    (RAIZ / pasta / nome).write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding='utf-8')


def calcular_hash(caminho):
    if not caminho.exists() and caminho.with_suffix('.npy.gz').exists():
        with gzip.open(caminho.with_suffix('.npy.gz'), 'rb') as arquivo:
            return hashlib.file_digest(arquivo, 'sha256').hexdigest()
    with caminho.open('rb') as arquivo:
        return hashlib.file_digest(arquivo, 'sha256').hexdigest()


if __name__ == '__main__':
    argumentos = argparse.ArgumentParser(description='Treina uma pequena rede neural local com Quick, Draw!.')
    argumentos.add_argument('--quantidade', type=int, default=2000)
    argumentos.add_argument('--categorias', nargs='+', choices=list(CATEGORIAS), default=list(CATEGORIAS))
    argumentos.add_argument('--neuronios', type=int, choices=[64, 128], default=64)
    opcoes = argumentos.parse_args()
    if opcoes.quantidade < 20 or len(set(opcoes.categorias)) < 2 or len(set(opcoes.categorias)) != len(opcoes.categorias):
        argumentos.error('Use pelo menos 20 exemplos e duas categorias diferentes, sem repetições.')
    with threadpool_limits(limits=2):
        treinar_modelo(opcoes.categorias, opcoes.quantidade, opcoes.neuronios)
