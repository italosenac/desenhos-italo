import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import joblib
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

from cnn import criar_rede, keras, medidas_dos_logits, prever_logits
from dados_cnn import (NEGATIVAS, NOVAS_DESCONHECIDAS, SEMENTE_CNN,
                       baixar_amostra, preparar_dados_cnn)
from reconhecimento import CATEGORIAS, aceitar_previsoes, extrair_medidas
from treinamento import RAIZ, avaliar, plt, salvar_json, treinar_modelo


def ajustar_temperatura(logits, rotulos):
    def perda(temperatura):
        ajustados = logits / temperatura
        return float((logsumexp(ajustados, axis=1) - ajustados[np.arange(len(rotulos)), rotulos]).mean())
    ajuste = minimize_scalar(perda, bounds=(0.5, 5), method='bounded')
    return float(ajuste.x), {'nll_antes': perda(1.0), 'nll_depois': perda(ajuste.x)}


def separar_medidas(medidas, mascara):
    return {chave: valores[mascara] for chave, valores in medidas.items()}


def avaliar_cnn(medidas, rotulos, tipos, politica, categorias=None):
    categorias = list(categorias or CATEGORIAS)
    conhecidos = rotulos < len(categorias)
    nomes = np.asarray(categorias)[rotulos[conhecidos]]
    resultado = avaliar(separar_medidas(medidas, conhecidos), nomes,
                        separar_medidas(medidas, ~conhecidos), tipos, politica)
    resultado['taxa_rejeicao_categorias_ineditas'] = float(np.mean([
        resultado['rejeicao_por_tipo'][categoria]['taxa'] for categoria in NOVAS_DESCONHECIDAS
    ])) if all(categoria in tipos for categoria in NOVAS_DESCONHECIDAS) else None
    return resultado


def escolher_rejeicao(medidas, rotulos, categorias=None):
    categorias = list(categorias or CATEGORIAS)
    conhecidos = rotulos < len(categorias)
    corretas = medidas['categorias'][conhecidos] == np.asarray(categorias)[rotulos[conhecidos]]
    melhor, maior_nota = None, -1
    candidatos = []
    for confianca in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        for margem in (0.1, 0.2):
            for desconhecida_maxima in (0.15, 0.3, 0.5):
                politica = {'confianca': confianca, 'margem': margem,
                            'densidade_minima': 0.01, 'densidade_maxima': 0.7,
                            'distancia_maxima': 2.0, 'desconhecida_maxima': desconhecida_maxima}
                aceitas = aceitar_previsoes(medidas, politica)
                acerto_total = float((aceitas[conhecidos] & corretas).mean())
                rejeicao = float((~aceitas[~conhecidos]).mean())
                nota = (acerto_total + rejeicao) / 2
                candidatos.append({'politica': politica, 'acerto_total': acerto_total,
                                   'rejeicao': rejeicao, 'objetivo': nota})
                if acerto_total >= 0.78 and nota > maior_nota:
                    melhor, maior_nota = politica, nota
    if melhor is None:
        raise RuntimeError('A CNN ainda não atingiu 78% de acerto total na validação. Não foi ativada.')
    return melhor, candidatos


def treinar_rede(dados, epocas, categorias=None, arquivo_modelo='modelo_cnn.keras'):
    keras.utils.set_random_seed(SEMENTE_CNN)
    modelo = criar_rede(len(categorias or CATEGORIAS))
    imagens_treino = preparar_variacoes(dados['x_treino'])
    historico = modelo.fit(
        imagens_treino.reshape(-1, 28, 28, 1), dados['y_treino'],
        validation_data=(dados['x_validacao'].reshape(-1, 28, 28, 1), dados['y_validacao']),
        epochs=epocas, batch_size=128, shuffle=True, verbose=2,
        callbacks=[keras.callbacks.ModelCheckpoint(RAIZ / 'dados' / arquivo_modelo,
                                                  monitor='val_loss', save_best_only=True),
                   keras.callbacks.EarlyStopping(monitor='val_loss', patience=4,
                                                restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=2, factor=0.5)],
    )
    return modelo, {chave: [float(valor) for valor in valores] for chave, valores in historico.history.items()}


def preparar_variacoes(imagens):
    gerador = np.random.default_rng(SEMENTE_CNN)
    resultado = imagens.copy()
    indices = gerador.choice(len(imagens), len(imagens) // 2, replace=False)
    for indice in indices:
        imagem = Image.fromarray(np.uint8(imagens[indice].reshape(28, 28) * 255))
        imagem = imagem.rotate(float(gerador.uniform(-9, 9)), resample=Image.Resampling.BILINEAR,
                               translate=tuple(map(int, gerador.integers(-1, 2, 2))), fillcolor=0)
        resultado[indice] = np.asarray(imagem, dtype=np.float32).reshape(784) / 255
    return resultado


def avaliar_mlp(dados, pacote):
    imagens = dados['x_teste']
    medidas = extrair_medidas(pacote['modelo'], imagens, pacote['vizinhos'])
    return avaliar_cnn(medidas, dados['y_teste'], dados['tipos_teste'], pacote['politica'])


def gerar_matriz(medidas, rotulos, politica):
    categorias = list(CATEGORIAS)
    conhecidos = rotulos < len(categorias)
    nomes = np.asarray(categorias)[rotulos[conhecidos]]
    palpites = medidas['categorias'][conhecidos]
    matriz = confusion_matrix(nomes, palpites, labels=categorias)
    fig, eixo = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(matriz, display_labels=list(CATEGORIAS.values())).plot(
        ax=eixo, xticks_rotation=45, colorbar=False, cmap='Blues')
    eixo.set_title('CNN — novo teste independente, antes da rejeição')
    eixo.set_xlabel('Categoria prevista')
    eixo.set_ylabel('Categoria correta')
    fig.tight_layout()
    fig.savefig(RAIZ / 'resultados' / 'matriz_confusao_cnn.png', dpi=140)
    plt.close(fig)
    aceitas = aceitar_previsoes(medidas, politica)[conhecidos]
    com_abstencoes = np.zeros((len(categorias), len(categorias) + 1), dtype=int)
    for indice, correta in enumerate(rotulos[conhecidos]):
        coluna = categorias.index(palpites[indice]) if aceitas[indice] else len(categorias)
        com_abstencoes[correta, coluna] += 1
    confusoes = sorted([{'correta': categorias[i], 'prevista': categorias[j], 'quantidade': int(matriz[i, j])}
                        for i in range(len(categorias)) for j in range(len(categorias))
                        if i != j and matriz[i, j]], key=lambda item: -item['quantidade'])[:8]
    return matriz.tolist(), com_abstencoes.tolist(), confusoes


def treinar_cnn(quantidade, epocas):
    inicio = time.time()
    if not (RAIZ / 'dados' / 'modelo.joblib').exists():
        print('Preparando a referência MLP para comparação...', flush=True)
        treinar_modelo(list(CATEGORIAS), 2000, 64)
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(baixar_amostra, [*NEGATIVAS, *NOVAS_DESCONHECIDAS]))
    print('Preparando dados novos e excluindo todas as amostras do experimento anterior...', flush=True)
    dados = preparar_dados_cnn(quantidade)
    print({nome: list(dados[f'x_{nome}'].shape) for nome in ['treino', 'validacao', 'teste']}, flush=True)
    modelo, historico = treinar_rede(dados, epocas)
    logits_val = prever_logits(modelo, dados['x_validacao'])
    temperatura, calibracao = ajustar_temperatura(logits_val, dados['y_validacao'])
    medidas_val = medidas_dos_logits(logits_val, dados['x_validacao'], list(CATEGORIAS), temperatura)
    politica, candidatos = escolher_rejeicao(medidas_val, dados['y_validacao'])
    print('Política fixada apenas com a validação:', politica, flush=True)
    modelo.save(RAIZ / 'dados' / 'modelo_cnn.keras')
    metadados = {'tipo': 'cnn', 'arquivo_modelo': 'modelo_cnn.keras', 'categorias': list(CATEGORIAS),
                 'temperatura': temperatura, 'politica': politica, 'ativa': False}
    salvar_json('cnn.json', metadados, pasta='dados')
    # A comparação final só acontece após fixar pesos, temperatura e política.
    medidas_teste = medidas_dos_logits(prever_logits(modelo, dados['x_teste']),
                                      dados['x_teste'], list(CATEGORIAS), temperatura)
    resultado_cnn = avaliar_cnn(medidas_teste, dados['y_teste'], dados['tipos_teste'], politica)
    resultado_mlp = avaliar_mlp(dados, joblib.load(RAIZ / 'dados' / 'modelo.joblib'))
    melhor = (resultado_cnn['acuracia_todos_validos'] > resultado_mlp['acuracia_todos_validos']
              and resultado_cnn['taxa_rejeicao_desconhecidos'] > resultado_mlp['taxa_rejeicao_desconhecidos'])
    matriz, matriz_abstencoes, confusoes = gerar_matriz(medidas_teste, dados['y_teste'], politica)
    relatorio = {'semente': SEMENTE_CNN, 'categorias': list(CATEGORIAS),
        'divisao': {nome: len(dados[f'y_{nome}']) for nome in ['treino', 'validacao', 'teste']},
        'negativas_treino': NEGATIVAS, 'categorias_exclusivas_teste': NOVAS_DESCONHECIDAS,
        'historico': historico, 'parametros_rede': modelo.count_params(), 'calibracao': calibracao,
        'epocas_executadas': len(historico['loss']),
        'epoca_melhor_val_loss': int(np.argmin(historico['val_loss']) + 1),
        'backend': keras.backend.backend(),
        'variacoes_treino': {'fracao': 0.5, 'rotacao_maxima_graus': 9, 'deslocamento_maximo_pixels': 1,
                            'tipo': 'fixas, pré-calculadas, somente treino'},
        'temperatura': temperatura, 'politica': politica, 'candidatos_validacao': candidatos,
        'validacao': avaliar_cnn(medidas_val, dados['y_validacao'], dados['tipos_validacao'], politica),
        'teste_pareado': {'mlp': resultado_mlp, 'cnn': resultado_cnn}, 'cnn_melhor_nos_dois_criterios': melhor,
        'matriz_sem_rejeicao': matriz, 'matriz_com_abstencoes': matriz_abstencoes,
        'colunas_matriz_abstencoes': [*CATEGORIAS, 'abstencao'], 'confusoes_sem_rejeicao': confusoes,
        'segundos': round(time.time() - inicio, 2), 'keras': keras.__version__,
        'nota': 'Todos os desenhos da comparação são diferentes do experimento anterior. Nenhum desenho humano ao vivo foi gerado.',
    }
    salvar_json('avaliacao_cnn.json', relatorio)
    if melhor:
        metadados['ativa'] = True
        salvar_json('cnn.json', metadados, pasta='dados')
        print('CNN melhor nos dois critérios do teste pareado; ativada.', flush=True)
    print(json.dumps(relatorio['teste_pareado'], ensure_ascii=False, indent=2), flush=True)
    conhecidos = dados['y_teste'] < len(CATEGORIAS)
    np.savez_compressed(RAIZ / 'dados' / 'exemplos_teste_cnn.npz',
                        imagens=dados['x_teste'][conhecidos],
                        rotulos=np.asarray(list(CATEGORIAS))[dados['y_teste'][conhecidos]])


if __name__ == '__main__':
    argumentos = argparse.ArgumentParser(description='Treina e compara uma CNN local com o MLP original.')
    argumentos.add_argument('--quantidade', type=int, default=3500)
    argumentos.add_argument('--epocas', type=int, default=15)
    opcoes = argumentos.parse_args()
    if opcoes.quantidade < 500 or opcoes.epocas < 1:
        argumentos.error('Use ao menos 500 exemplos por categoria e uma época.')
    with threadpool_limits(limits=4):
        treinar_cnn(opcoes.quantidade, opcoes.epocas)
