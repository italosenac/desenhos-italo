"""Amostras e divisões reproduzíveis para o experimento com a CNN."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from reconhecimento import CATEGORIAS
RAIZ = Path(__file__).resolve().parent
URL_DADOS = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'


NEGATIVAS = ['banana', 'airplane', 'mug', 'face', 'angel', 'mermaid', 'dog', 'chair']
NOVAS_DESCONHECIDAS = ['bear', 'guitar', 't-shirt']
SEMENTE_CNN = 20261124


def baixar_amostra(categoria, quantidade=6000):
    destino = RAIZ / 'dados' / f'{categoria}_amostra.npz'
    if destino.exists() or (RAIZ / 'dados' / f'{categoria}.npy.gz').exists():
        return
    # O servidor permite intervalos HTTP: evita baixar outra base inteira com o disco limitado.
    pedido = Request(URL_DADOS + categoria + '.npy', headers={'Range': f'bytes=0-{1024 + quantidade * 784}'})
    for tentativa in range(3):
        try:
            with urlopen(pedido, timeout=90) as resposta:
                conteudo = resposta.read(1025 + quantidade * 784)
            arquivo = io.BytesIO(conteudo)
            versao = np.lib.format.read_magic(arquivo)
            ler_cabecalho = (np.lib.format.read_array_header_1_0 if versao == (1, 0)
                            else np.lib.format.read_array_header_2_0)
            forma, fortran, tipo = ler_cabecalho(arquivo)
            if fortran or tipo != np.uint8 or forma[1] != 784:
                raise ValueError('Formato inesperado da amostra.')
            imagens = np.frombuffer(conteudo, dtype=np.uint8, count=quantidade * 784,
                                    offset=arquivo.tell()).reshape(quantidade, 784)
            np.savez_compressed(destino, imagens=imagens)
            print(f'Amostra pública local: {categoria} ({quantidade} desenhos).', flush=True)
            return
        except (OSError, ValueError):
            if tentativa == 2:
                raise


def selecionar_categoria(categoria, tamanhos, excluir, gerador):
    from treinamento import carregar_arquivo, preparar_base

    imagens = carregar_arquivo(categoria)
    disponiveis = np.setdiff1d(np.arange(len(imagens)), np.asarray(excluir, dtype=int))
    indices = gerador.choice(disponiveis, sum(tamanhos), replace=False)
    preparados = preparar_base(imagens[indices])
    cortes = np.cumsum(tamanhos)[:-1]
    return np.split(preparados, cortes), np.split(indices, cortes)


def preparar_dados_cnn(quantidade):
    from treinamento import gerar_rabiscos

    destino = RAIZ / 'dados' / 'divisoes_cnn.npz'
    if destino.exists():
        configuracao = json.loads((RAIZ / 'dados' / 'selecao_cnn.json').read_text(encoding='utf-8'))
        if configuracao['quantidade_treino_por_categoria_conhecida'] != quantidade:
            raise ValueError('A divisão armazenada usa outra quantidade. Preserve-a para manter a comparação independente.')
        with np.load(destino, allow_pickle=False) as arquivo:
            return {chave: arquivo[chave] for chave in arquivo.files}
    anterior = json.loads((RAIZ / 'dados' / 'selecao_treinamento.json').read_text(encoding='utf-8'))
    gerador = np.random.default_rng(SEMENTE_CNN)
    partes = {nome: [] for nome in ['treino', 'validacao', 'teste']}
    rotulos = {nome: [] for nome in partes}
    selecao = {}
    for codigo, categoria in enumerate(CATEGORIAS):
        imagens, indices = selecionar_categoria(categoria, [quantidade, 400, 500],
            anterior['indices_origem_conhecidos'][categoria], gerador)
        selecao[categoria] = dict(zip(partes, [item.tolist() for item in indices]))
        for nome, lote in zip(partes, imagens):
            partes[nome].append(lote)
            rotulos[nome].extend([codigo] * len(lote))
    tipos_val, tipos_teste = [], []
    for categoria in NEGATIVAS:
        excluir = anterior['indices_origem_desconhecidos'].get(categoria, [])
        imagens, indices = selecionar_categoria(categoria, [1200, 200, 200], excluir, gerador)
        selecao[categoria] = dict(zip(partes, [item.tolist() for item in indices]))
        for nome, lote in zip(partes, imagens):
            partes[nome].append(lote)
            rotulos[nome].extend([len(CATEGORIAS)] * len(lote))
        tipos_val.extend([categoria] * 200)
        tipos_teste.extend([categoria] * 200)
    for nome, quantidade_rabiscos, deslocamento in [('treino', 300, 1), ('validacao', 80, 2), ('teste', 100, 3)]:
        rabiscos, tipos = gerar_rabiscos(quantidade_rabiscos, SEMENTE_CNN + deslocamento)
        partes[nome].append(rabiscos)
        rotulos[nome].extend([len(CATEGORIAS)] * len(rabiscos))
        if nome == 'validacao':
            tipos_val.extend(tipos)
        elif nome == 'teste':
            tipos_teste.extend(tipos)
    for categoria in NOVAS_DESCONHECIDAS:
        imagens, indices = selecionar_categoria(categoria, [200], [], gerador)
        partes['teste'].append(imagens[0])
        rotulos['teste'].extend([len(CATEGORIAS)] * 200)
        tipos_teste.extend([categoria] * 200)
        selecao[categoria] = {'somente_teste': indices[0].tolist()}
    dados = {}
    for nome in partes:
        dados[f'x_{nome}'] = np.concatenate(partes[nome]).astype(np.float32)
        dados[f'y_{nome}'] = np.asarray(rotulos[nome], dtype=np.int64)
    dados['tipos_validacao'] = np.asarray(tipos_val)
    dados['tipos_teste'] = np.asarray(tipos_teste)
    np.savez_compressed(destino, **dados)
    (RAIZ / 'dados' / 'selecao_cnn.json').write_text(json.dumps({
        'semente': SEMENTE_CNN, 'indices': selecao,
        'nota': 'Todas as amostras antigas foram excluídas. Categorias adicionais usam um reservatório dos primeiros 6000 desenhos, por limite de disco. Seleção aleatória dentro desse reservatório.',
        'quantidade_treino_por_categoria_conhecida': quantidade,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return dados


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(baixar_amostra, [*NEGATIVAS, *NOVAS_DESCONHECIDAS]))
