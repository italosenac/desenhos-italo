"""Experimento local com 14 classes. Não usa pesos pré-treinados.

Reutiliza somente treino/validação do experimento anterior; reserva um NOVO teste.
Corações são sintéticos: sua métrica não representa desenhos humanos.
"""
import json
import hashlib
import time
import numpy as np
from PIL import Image, ImageDraw
from threadpoolctl import threadpool_limits
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from reconhecimento import (CATEGORIAS, NOMES_CATEGORIAS, preparar_imagem,
                            aceitar_previsoes)
from dados_cnn import selecionar_categoria, NEGATIVAS, NOVAS_DESCONHECIDAS
from treinamento import RAIZ, gerar_rabiscos, salvar_json, plt
from treinamento_cnn import (treinar_rede, ajustar_temperatura, escolher_rejeicao,
                             avaliar_cnn, prever_logits, medidas_dos_logits)

CATS = list(NOMES_CATEGORIAS)
SEMENTE = 20261125


def coracoes(quantidade, semente):
    rng = np.random.default_rng(semente)
    imagens = []
    for _ in range(quantidade):
        t = np.linspace(0, 2 * np.pi, 160)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2*t) - 2*np.cos(3*t) - np.cos(4*t))
        # Variação contínua de proporção, assimetria, inclinação, posição e traço.
        x = x * rng.uniform(7, 12) + y * rng.uniform(-0.18, 0.18)
        y *= rng.uniform(7, 12)
        x += rng.normal(0, rng.uniform(0, 1.8), len(t))
        y += rng.normal(0, rng.uniform(0, 1.8), len(t))
        pontos = list(zip(x + rng.uniform(220, 320), y + rng.uniform(210, 310)))
        imagem = Image.new('RGB', (560, 560), 'white')
        ImageDraw.Draw(imagem).line(pontos + [pontos[0]], fill='black',
                                   width=int(rng.integers(5, 20)), joint='curve')
        imagem = imagem.rotate(float(rng.uniform(-20, 20)), fillcolor='white')
        imagens.append(preparar_imagem(imagem))
    return np.asarray(imagens, dtype=np.float32)


def preparar():
    destino = RAIZ / 'dados' / 'divisoes14.npz'
    if destino.exists():
        with np.load(destino) as f:
            return {k: f[k] for k in f.files}
    antiga = json.loads((RAIZ / 'dados/selecao_cnn.json').read_text(encoding='utf8'))['indices']
    mlp = json.loads((RAIZ / 'dados/selecao_treinamento.json').read_text(encoding='utf8'))
    with np.load(RAIZ / 'dados/divisoes_cnn.npz') as f:
        base = {k: f[k] for k in f.files}
    rng = np.random.default_rng(SEMENTE)
    xs = {n: [] for n in ('treino', 'validacao', 'teste')}
    ys = {n: [] for n in xs}
    tipos = {'validacao': [], 'teste': []}
    indices = {}

    def adicionar(nome, lote, codigo):
        xs[nome].append(lote)
        ys[nome].extend([codigo] * len(lote))

    for codigo, categoria in enumerate(CATS):
        if categoria in CATEGORIAS:
            for nome in ('treino', 'validacao'):
                adicionar(nome, base['x_'+nome][base['y_'+nome] == codigo], codigo)
            excluir = [i for v in antiga[categoria].values() for i in v]
            excluir += mlp['indices_origem_conhecidos'][categoria]
            lotes, ids = selecionar_categoria(categoria, [500], excluir, rng)
            adicionar('teste', lotes[0], codigo)
            indices[categoria] = {'treino_validacao': 'selecao_cnn.json', 'teste': ids[0].tolist()}
        elif categoria == 'dog':
            excluir = [i for v in antiga['dog'].values() for i in v]
            lotes, ids = selecionar_categoria('dog', [3500, 400, 500], excluir, rng)
            for nome, lote in zip(xs, lotes):
                adicionar(nome, lote, codigo)
            indices['dog'] = dict(zip(xs, [i.tolist() for i in ids]))
        else:
            indices['heart'] = {'origem': 'gerador procedural próprio', 'sementes': [SEMENTE+i for i in (10,11,12)]}
            for i, (nome, n) in enumerate(zip(xs, (3500, 400, 500))):
                adicionar(nome, coracoes(n, SEMENTE+10+i), codigo)
    negativas = [c for c in NEGATIVAS if c != 'dog']
    for categoria in negativas:
        pos = NEGATIVAS.index(categoria)
        for nome, tamanho, inicio in [('treino', 1200, 42000), ('validacao', 200, 4800)]:
            adicionar(nome, base['x_'+nome][inicio+pos*tamanho:inicio+(pos+1)*tamanho], len(CATS))
            if nome == 'validacao':
                tipos[nome].extend([categoria]*tamanho)
        excluir = [i for v in antiga[categoria].values() for i in v]
        excluir += mlp['indices_origem_desconhecidos'].get(categoria, [])
        lotes, ids = selecionar_categoria(categoria, [200], excluir, rng)
        adicionar('teste', lotes[0], len(CATS))
        tipos['teste'].extend([categoria]*200)
        indices[categoria] = {'treino_validacao': 'selecao_cnn.json', 'teste': ids[0].tolist()}
    for i, (nome, n) in enumerate(zip(xs, (300, 80, 100))):
        rabiscos, nomes = gerar_rabiscos(n, SEMENTE+20+i)
        adicionar(nome, rabiscos, len(CATS))
        if nome in tipos:
            tipos[nome].extend(nomes)
    for categoria in NOVAS_DESCONHECIDAS:
        lotes, ids = selecionar_categoria(categoria, [200], antiga[categoria]['somente_teste'], rng)
        adicionar('teste', lotes[0], len(CATS))
        tipos['teste'].extend([categoria]*200)
        indices[categoria] = {'somente_teste': ids[0].tolist()}
    dados = {}
    for nome in xs:
        dados['x_'+nome] = np.concatenate(xs[nome])
        dados['y_'+nome] = np.asarray(ys[nome], dtype=np.int64)
    for nome in tipos:
        dados['tipos_'+nome] = np.asarray(tipos[nome])
    # Também evita duplicatas exatas entre os conjuntos, inclusive nos sintéticos.
    hashes = {}
    for nome in xs:
        hashes[nome] = {hashlib.sha256(x.tobytes()).hexdigest() for x in dados['x_'+nome]}
    # Desenhos simples como círculos podem ser idênticos após reduzir para 28px.
    # Remove do treino/validação qualquer bitmap igual ao teste final, sem olhar rótulos/palpites.
    removidos = {}
    for nome in ('treino', 'validacao'):
        manter = np.array([hashlib.sha256(x.tobytes()).hexdigest() not in hashes['teste']
                           for x in dados['x_'+nome]])
        removidos[nome] = int((~manter).sum())
        if nome == 'validacao':
            dados['tipos_validacao'] = dados['tipos_validacao'][manter[dados['y_validacao'] == len(CATS)]]
        dados['x_'+nome] = dados['x_'+nome][manter]
        dados['y_'+nome] = dados['y_'+nome][manter]
    np.savez_compressed(destino, **dados)
    salvar_json('selecao14.json', {'semente': SEMENTE, 'indices': indices,
        'duplicatas_iguais_ao_teste_removidas': removidos,
        'nota': 'Teste novo, excluído de todos os experimentos anteriores. Coração é sintético; não mede generalização humana.'}, pasta='dados')
    return dados


def executar(epocas=15):
    inicio = time.time()
    dados = preparar()
    print({n: len(dados['y_'+n]) for n in ('treino','validacao','teste')}, flush=True)
    modelo, historico = treinar_rede(dados, epocas, CATS, 'modelo_cnn14.keras')
    logits = prever_logits(modelo, dados['x_validacao'])
    temperatura, calibracao = ajustar_temperatura(logits, dados['y_validacao'])
    val = medidas_dos_logits(logits, dados['x_validacao'], CATS, temperatura)
    politica, candidatos = escolher_rejeicao(val, dados['y_validacao'], CATS)
    modelo.save(RAIZ / 'dados/modelo_cnn14.keras')
    medidas = medidas_dos_logits(prever_logits(modelo, dados['x_teste']), dados['x_teste'], CATS, temperatura)
    resultado = avaliar_cnn(medidas, dados['y_teste'], dados['tipos_teste'], politica, CATS)
    aceitas = aceitar_previsoes(medidas, politica)
    por_classe = {}
    for i, c in enumerate(CATS):
        mascara = dados['y_teste'] == i
        corretas = medidas['categorias'][mascara] == c
        por_classe[c] = {'total': int(mascara.sum()), 'acertos_com_rejeicao': int((corretas & aceitas[mascara]).sum()),
                        'acuracia_sem_rejeicao': float(corretas.mean()),
                        'acuracia_todos_validos': float((corretas & aceitas[mascara]).mean()),
                        'abstencoes': int((~aceitas[mascara]).sum()),
                        'origem': 'sintético próprio' if c == 'heart' else 'Quick, Draw! humano'}
    conhecidos = dados['y_teste'] < len(CATS)
    verdade = np.array(CATS)[dados['y_teste'][conhecidos]]
    matriz = confusion_matrix(verdade, medidas['categorias'][conhecidos], labels=CATS)
    fig, ax = plt.subplots(figsize=(12,10))
    ConfusionMatrixDisplay(matriz, display_labels=list(NOMES_CATEGORIAS.values())).plot(ax=ax,xticks_rotation=45,colorbar=False,cmap='Blues')
    ax.set_title('CNN própria — 14 classes, teste reservado (coração sintético)')
    fig.tight_layout();fig.savefig(RAIZ/'resultados/matriz_confusao14.png',dpi=130);plt.close(fig)
    confusoes = sorted([{'correta': CATS[i], 'prevista': CATS[j], 'quantidade': int(matriz[i,j])}
        for i in range(len(CATS)) for j in range(len(CATS)) if i != j and matriz[i,j]],key=lambda x:-x['quantidade'])[:10]
    relatorio = {'categorias': CATS, 'semente': SEMENTE, 'divisao': {n:len(dados['y_'+n]) for n in ('treino','validacao','teste')},
        'teste':resultado,'por_classe':por_classe,'politica':politica,'temperatura':temperatura,
        'calibracao':calibracao,'candidatos_validacao':candidatos,'historico':historico,
        'parametros':modelo.count_params(),'matriz_sem_rejeicao':matriz.tolist(),'confusoes':confusoes,
        'segundos':round(time.time()-inicio,2),'ao_vivo':None,
        'nota':'CNN Keras treinada do zero. Teste novo. Coração sintético; sua taxa não representa desenho humano. Avaliação humana ao vivo pendente.'}
    salvar_json('avaliacao14.json',relatorio)
    salvar_json('cnn14.json',{'tipo':'cnn','arquivo_modelo':'modelo_cnn14.keras','categorias':CATS,
        'temperatura':temperatura,'politica':politica,'ativa':True},pasta='dados')
    np.savez_compressed(RAIZ/'dados/predicoes14.npz',**medidas,aceitas=aceitas)
    print(json.dumps({'teste':resultado,'por_classe':por_classe},ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        executar()
