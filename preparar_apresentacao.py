"""Gera PNGs e PDF com previsões reais e captura a aplicação no Edge local.

As capturas usam banco separado e origem simulada. Nenhuma imagem é enviada à internet.
Instalação opcional: python -m pip install playwright (usa o Edge instalado).
"""
import base64
import html
import io
import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageOps
from werkzeug.serving import make_server

from app import criar_aplicacao
from reconhecimento import carregar_modelo, NOMES_CATEGORIAS, preparar_imagem

RAIZ = Path(__file__).resolve().parent
PASTA = RAIZ / 'resultados' / 'apresentacao'


def uri(imagem):
    arquivo = io.BytesIO(); imagem.save(arquivo, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(arquivo.getvalue()).decode()


CSS = '''
*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:#192f3d;font:20px 'Segoe UI',sans-serif}
main{width:1440px;padding:48px;margin:auto}h1{font-size:43px;margin:8px 0 10px;letter-spacing:-1px}
h2{font-size:27px;margin:8px 0 16px}p{line-height:1.5;margin:10px 0}.kicker{color:#23634f;font-size:16px;letter-spacing:2px;font-weight:700}
.sub{color:#506573;margin-bottom:26px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}
.box,.card{background:white;border:1px solid #d2dfe4;border-radius:18px;padding:25px;break-inside:avoid}
.card{padding:20px}.drawing{width:100%;height:205px;object-fit:contain;display:block;background:white;border-radius:12px;margin-bottom:14px}
.card h2{font-size:24px;margin:7px 0}.card p{font-size:17px;margin:7px 0}.small{font-size:15px;color:#596c77}
.badge{display:inline-block;padding:5px 11px;border-radius:20px;font-weight:700;font-size:14px;background:#e2f2eb;color:#205b46}
.erro{background:#fce9df;color:#993b16}.abstencao{background:#e7edf7;color:#385681}.num{font-size:49px;font-weight:750;color:#205d49}
.duas{display:grid;grid-template-columns:1fr 1fr;gap:24px}.steps{display:flex;gap:18px}.step{flex:1;text-align:center}
.step img{width:100%;height:240px;object-fit:contain;background:white}.step h2{font-size:23px}
footer{font-size:14px;color:#61747d;margin-top:24px;border-top:1px solid #cddae0;padding-top:14px}
table{border-collapse:collapse;width:100%;font-size:19px}td,th{text-align:left;border-bottom:1px solid #dce5e8;padding:12px}
code{background:#e9f0f2;padding:2px 5px;border-radius:4px;font-size:18px}li{line-height:1.5;margin:9px 0}
@media print{body{background:white}main{break-after:page;width:100%;padding:24px}.box,.card{border-color:#ccc}}
'''


def pagina(titulo, subtitulo, conteudo):
    return f'''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>{html.escape(titulo)}</title>
    <style>{CSS}</style><main><div class="kicker">DESENHO ITALO · MUSEU CIÊNCIA VIVA</div>
    <h1>{titulo}</h1><p class="sub">{subtitulo}</p>{conteudo}
    <footer>Ítalo Rodrigues Pereira · CNN treinada do zero · Processamento local · Exemplos preparados, não sessão humana ao vivo</footer></main></html>'''


def gerar():
    from playwright.sync_api import sync_playwright
    PASTA.mkdir(parents=True, exist_ok=True)
    pacote = carregar_modelo()
    if pacote.get('arquivo_modelo') != 'modelo_cnn14.keras':
        raise RuntimeError('Execute treinamento14.py antes de preparar as capturas.')
    rel = json.loads((RAIZ/'resultados/avaliacao14.json').read_text(encoding='utf8'))
    with np.load(RAIZ/'dados/divisoes14.npz') as f:
        imagens, rotulos, tipos = f['x_teste'], f['y_teste'], f['tipos_teste']
    with np.load(RAIZ/'dados/predicoes14.npz') as f:
        pred, aceitas = f['categorias'], f['aceitas']
    categorias = pacote['categorias']
    # Primeiro exemplo de cada classe na ordem do teste, sem escolher o mais confiante.
    escolhidos = [(c,int(np.flatnonzero(rotulos == i)[0]),'Primeiro exemplo da classe no teste')
                  for i,c in enumerate(categorias)]
    indices_desconhecidos = np.flatnonzero(rotulos == len(categorias))
    for tipo in ('rabisco','espiral','guitar'):
        encontrados = np.flatnonzero(tipos == tipo)
        if len(encontrados):
            escolhidos.append(('outro',int(indices_desconhecidos[encontrados[0]]),f'Exemplo de {tipo} reservado para teste'))
    verdade = np.asarray(categorias + ['outro'])[rotulos]
    for mascara, motivo in [(aceitas & (pred != verdade) & (rotulos < len(categorias)), 'Primeiro erro aceito no teste'),
                            ((~aceitas) & (rotulos < len(categorias)), 'Primeira abstenção em classe conhecida'),
                            (aceitas & (rotulos == len(categorias)), 'Primeiro desconhecido aceito indevidamente'),
                            (aceitas & (pred == 'dog') & (verdade == 'dog'), 'Primeiro cachorro aceito corretamente no teste')]:
        ids = np.flatnonzero(mascara)
        if len(ids):
            escolhidos.append((str(verdade[ids[0]]),int(ids[0]),motivo))
    banco = PASTA / 'registros_apresentacao.sqlite3'
    # Recria somente o banco produzido por este script, nunca o museu.sqlite3.
    if banco.exists():
        banco.unlink()
    app = criar_aplicacao(banco,pacote,apresentacao=True)
    cliente = app.test_client()
    casos, cards = [], []
    for n,(correta, indice, selecao) in enumerate(escolhidos,1):
        imagem = Image.fromarray(np.uint8(255-imagens[indice].reshape(28,28)*255)).resize((560,560),Image.Resampling.BILINEAR)
        entrada = uri(imagem)
        resposta = cliente.post('/adivinhar',json={'imagem':entrada})
        if resposta.status_code != 200:
            raise RuntimeError(resposta.get_json())
        resultado = resposta.get_json()
        acertou = (resultado['categoria_prevista'] == correta) if resultado['aceita'] else correta == 'outro'
        feedback = cliente.post('/feedback',json={'id':resultado['id'],'feedback':'acertou' if acertou else 'errou','categoria_correta':correta})
        if feedback.status_code != 200:
            raise RuntimeError(feedback.get_json())
        origem = ('Sintético próprio · coração' if correta == 'heart' else
                  'Sintético próprio · desconhecido' if indice in indices_desconhecidos and tipos[np.flatnonzero(indices_desconhecidos == indice)[0]] in ('rabisco','espiral','linhas_cruzadas','incompleto') else 'Quick, Draw! · desenho humano da base')
        status = ('ACERTO' if acertou else 'ERRO') if resultado['aceita'] else 'NÃO SEI'
        estilo = '' if status == 'ACERTO' else 'erro' if status == 'ERRO' else 'abstencao'
        nome = NOMES_CATEGORIAS.get(correta,'Outro desenho')
        palpite = NOMES_CATEGORIAS[resultado['categoria_prevista']] if resultado['aceita'] else 'Não sei o que você desenhou'
        conf = resultado['confianca']*100
        confianca = 'acima de 99,9%' if conf > 99.9 else f'{conf:.1f}%'.replace('.',',')
        card = f'''<article class="card"><span class="badge {estilo}">{status}</span>
        <img class="drawing" src="{entrada}"><h2>{html.escape(palpite)}</h2>
        <p>Confiança do maior palpite: <b>{confianca}</b></p><p>Categoria correta: <b>{nome}</b></p>
        <p class="small">{origem}<br>Teste #{indice} · {html.escape(selecao)}</p></article>'''
        cards.append(card)
        casos.append({'numero':n,'categoria_correta':correta,'indice_teste':indice,'origem':origem,
                      'criterio_selecao':selecao,'resultado_api':resultado,'entrada':entrada})
    paginas = []
    def adicionar(nome,titulo,sub,conteudo):
        caminho = PASTA / (nome+'.html')
        caminho.write_text(pagina(titulo,sub,conteudo),encoding='utf8')
        paginas.append(caminho)
    for i in range(0,len(cards),6):
        adicionar(f'0{i//6+1}_desenhos',f'Desenhos e resultados · {i//6+1}',
            'Saídas reais da API local. As imagens de 28 × 28 foram ampliadas; isso também testa a entrada da aplicação.',
            '<div class="grid">'+''.join(cards[i:i+6])+'</div>')
    nomes = ', '.join(NOMES_CATEGORIAS.values())
    adicionar('05_escolhas','O que a IA aprende?', 'Um repertório definido torna o projeto treinável, mensurável e explicável.',f'''
    <div class="duas"><div class="box"><h2>14 classes reconhecidas</h2><p>{nomes}.</p><p>“Outros desenhos” é uma saída auxiliar de rejeição, não uma promessa de reconhecimento universal.</p></div>
    <div class="box"><h2>De onde vêm as imagens?</h2><p><b>13 classes:</b> desenhos humanos do Google Quick, Draw!, licença CC BY 4.0.</p><p><b>Coração:</b> gerador próprio, com proporção, rotação, posição e traço variados. Essa taxa é apenas sintética.</p><p><b>Desconhecidos:</b> outras categorias públicas e rabiscos sintéticos.</p></div>
    <div class="box"><h2>Por que uma CNN?</h2><p>A MLP aprende a partir de 784 números. A CNN usa a vizinhança dos pixels para aprender traços e formas.</p><p>Keras + PyTorch local. Pesos iniciados do zero. Nenhum reconhecedor pronto.</p></div>
    <div class="box"><h2>Como foi treinada?</h2><p>Treino: <b>{rel['divisao']['treino']:,}</b> · validação: <b>{rel['divisao']['validacao']:,}</b> · teste: <b>{rel['divisao']['teste']:,}</b>.</p><p>Treino ajusta os pesos; validação escolhe pesos, temperatura e limites; teste mede o resultado final.</p><p class="small">Índices e sementes em dados/selecao14.json. Bitmaps do teste iguais aos do treino/validação foram removidos destes últimos.</p></div></div>''')
    # Exemplo deslocado e em baixa escala: preparação real, sem alterar o resultado do modelo.
    casa = int(np.flatnonzero(rotulos == categorias.index('house'))[0])
    desenho = Image.fromarray(np.uint8(255-imagens[casa].reshape(28,28)*255)).resize((210,210),Image.Resampling.BILINEAR)
    original = Image.new('RGB',(560,560),'white');original.paste(desenho,(315,35))
    tinta = ImageOps.invert(original.convert('L'))
    caixa = tinta.point(lambda p:255 if p>20 else 0).getbbox()
    recorte = tinta.crop(caixa)
    final = Image.fromarray(np.uint8(preparar_imagem(original).reshape(28,28)*255))
    adicionar('06_preparacao','Como o desenho vira entrada da rede','A mesma preparação é aplicada aos exemplos da base e à imagem do Canvas.',f'''
    <div class="box steps"><div class="step"><img src="{uri(original)}"><h2>1 · Imagem recebida</h2><p>Fundo branco e desenho fora do centro.</p></div>
    <div class="step"><img src="{uri(recorte)}"><h2>2 · Cinza, inversão e recorte</h2><p>Ignora margens com pixels até 20. Não remove detalhes internos.</p></div>
    <div class="step"><img style="image-rendering:pixelated" src="{uri(final)}"><h2>3 · 28 × 28 centralizado</h2><p>Preserva proporção, cabe em 26 × 26; pixels divididos por 255.</p></div></div>
    <div class="box" style="margin-top:24px"><h2>O que isso resolve — e o que ainda exige dados</h2><p>Reduz o efeito de tamanho e posição. Treinar com pequenas rotações ajuda com inclinação. Traços muito diferentes e estilos novos continuam sendo um desafio; a avaliação ao vivo verifica esse efeito.</p></div>''')
    p = rel['politica']
    adicionar('07_nao_sei','Quando a IA responde “não sei”?','Confiança é uma estimativa, não uma garantia. A política foi escolhida na validação.',f'''
    <div class="duas"><div class="box"><h2>Para aceitar, todas as regras precisam passar</h2><p>Confiança ≥ <b>{p['confianca']:.0%}</b></p><p>Distância entre os dois maiores palpites ≥ <b>{p['margem']:.0%}</b></p><p>Saída “outros desenhos” ≤ <b>{p['desconhecida_maxima']:.0%}</b></p><p>Pixels ativos entre <b>{p['densidade_minima']:.0%}</b> e <b>{p['densidade_maxima']:.0%}</b></p></div>
    <div class="box"><h2>O compromisso</h2><p>Ser mais exigente rejeita mais rabiscos, mas também pode recusar desenhos válidos.</p><p>A rede viu exemplos de “outros” no treino. O teste também tem urso, guitarra e camiseta: categorias ausentes do treino e da validação.</p><p><b>Uma entrada vazia é bloqueada antes da rede.</b> Nem todo desconhecido é detectado; os erros são registrados.</p></div></div>''')
    t=rel['teste']; humano=[v for k,v in rel['por_classe'].items() if k!='heart']
    total_h=sum(v['total'] for v in humano);acertos_h=sum(v['acertos_com_rejeicao'] for v in humano)
    linhas=''.join(f'<tr><td>{NOMES_CATEGORIAS[c]}</td><td>{v["acertos_com_rejeicao"]}/{v["total"]}</td><td>{v["acuracia_todos_validos"]:.1%}</td><td>{v["abstencoes"]}</td></tr>' for c,v in rel['por_classe'].items())
    confusoes='; '.join(f'{NOMES_CATEGORIAS[c["correta"]]} → {NOMES_CATEGORIAS[c["prevista"]]} ({c["quantidade"]})' for c in rel['confusoes'][:4])
    adicionar('08_qualidade','Prova de qualidade · teste separado','Abstenções em desenhos conhecidos contam como falha no acerto total. Resultado humano da base e sintético são separados.',f'''
    <div class="grid"><div class="box"><div class="num">{acertos_h/total_h:.1%}</div><p>Acerto total nas 13 classes humanas da base<br><b>{acertos_h}/{total_h}</b> · inclui abstenções</p></div>
    <div class="box"><div class="num">{t['taxa_rejeicao_desconhecidos']:.1%}</div><p>Desconhecidos rejeitados<br>{t['total_desconhecidos']} exemplos independentes</p></div>
    <div class="box"><div class="num">Pendente</div><p>Desenhos humanos ao vivo<br>28 conhecidos + pelo menos 10 desconhecidos; não há taxa inventada.</p></div></div>
    <div class="box" style="margin-top:22px"><table><tr><th>Classe</th><th>Acertos / total</th><th>Acerto total</th><th>Não sei</th></tr>{linhas}</table>
    <p>Confusões antes da rejeição: {confusoes}.</p><p><b>Limite:</b> nas três categorias ausentes do treino, a rejeição foi {t['taxa_rejeicao_categorias_ineditas']:.1%}. A taxa geral não garante rejeitar qualquer desenho novo.</p><p class="small">Coração: somente teste sintético. Fonte: resultados/avaliacao14.json. A precisão entre respostas aceitas no conjunto misto é {t['acuracia_entre_aceitas']:.1%}; usa outro denominador.</p></div>''')
    adicionar('09_codigo_tela','Da tela às estatísticas','Uma página local, uma rede própria e um registro por tentativa.', '''
    <div class="duas"><div class="box"><h2>Tela de desenho</h2><p><code>templates/index.html</code> organiza Canvas, palpite, feedback e chat.</p><p><code>static/desenho.js</code> usa Pointer Events para mouse/toque e envia PNG somente ao Flask local.</p><p>“Adivinhar” mostra palpite, confiança e ID. “Acertou/Errou” registra uma única avaliação.</p></div>
    <div class="box"><h2>Fluxo local</h2><p>Canvas → <code>app.py</code> → <code>reconhecimento.py</code> → <code>cnn.py</code> → palpite ou abstenção.</p><p>Feedback → <code>banco.py</code> → SQLite → <code>chat.py</code>.</p><p>O chat consulta totais, acertos, abstenções e confusões por palavras-chave. Não é um chatbot externo.</p></div>
    <div class="box"><h2>Treino e avaliação</h2><p><code>treinamento14.py</code>: seleção, coração sintético, treino próprio e teste novo.</p><p><code>treinamento_cnn.py</code>: treino, temperatura e política de rejeição reutilizáveis.</p><p><code>resultados/avaliacao14.json</code>: medidas completas, inclusive erros.</p></div>
    <div class="box"><h2>Teste ao vivo</h2><p>Faça dois desenhos de cada classe e dez desconhecidos, dando feedback em todos.</p><p>Compare acerto total ao vivo com o da base. Traço, estilo e proporção podem causar diferença.</p><p>O feedback alimenta as estatísticas; não retreina a rede automaticamente.</p></div></div>''')
    manifesto=[{k:v for k,v in c.items() if k!='entrada'} for c in casos]
    (PASTA/'manifesto.json').write_text(json.dumps({'modelo':pacote['arquivo_modelo'],'casos':manifesto,
        'nota':'Ilustrações escolhidas por critérios determinísticos; não representam taxa ao vivo. Resultados dos cards vêm da API após ampliação e nova preparação.'},ensure_ascii=False,indent=2),encoding='utf8')
    servidor=make_server('127.0.0.1',5002,app,threaded=True)
    thread=threading.Thread(target=servidor.serve_forever,daemon=True);thread.start()
    screenshots=[]
    capturas_interface={}
    try:
        with sync_playwright() as pw:
            navegador=pw.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',headless=True,
                args=['--disable-gpu','--no-first-run'])
            page=navegador.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
            for caminho in paginas:
                page.goto(caminho.as_uri());page.locator('img').evaluate_all('(imgs)=>Promise.all(imgs.map(i=>i.decode()))')
                destino=caminho.with_suffix('.png');page.screenshot(path=str(destino),full_page=True);screenshots.append(destino)
            for n,card in enumerate(cards,1):
                page.set_content(f'<meta charset="utf-8"><style>{CSS}body{{width:460px;padding:16px}}.drawing{{height:250px}}</style>{card}')
                page.locator('img').evaluate_all('(imgs)=>Promise.all(imgs.map(i=>i.decode()))')
                page.locator('article').screenshot(path=str(PASTA/f'desenho_{n:02}.png'))
            # Capturas da interface verdadeira, com inferência e feedback pelo navegador.
            for codigo in ('house','dog','heart','outro','dog_acerto'):
                caso=(next(c for c in casos if c['criterio_selecao']=='Primeiro cachorro aceito corretamente no teste')
                      if codigo=='dog_acerto' else next(c for c in casos if c['categoria_correta']==codigo))
                correta=caso['categoria_correta']
                page.goto('http://127.0.0.1:5002')
                page.evaluate('''async (src)=>{let i=new Image();i.src=src;await i.decode();document.querySelector('#tela').getContext('2d').drawImage(i,0,0,560,560)}''',caso['entrada'])
                with page.expect_response('**/adivinhar') as resposta:
                    page.locator('#adivinhar').click()
                resultado=resposta.value.json()
                capturas_interface[codigo] = resultado
                page.locator('#confianca').filter(has_text='Confiança estimada').wait_for()
                page.add_style_tag(content='.chat{display:none}header,.introducao,footer{display:none}main{padding-top:22px}')
                page.locator('#categoria').select_option(correta)
                page.locator('.conhecidas').evaluate('(el, texto)=>{let p=document.createElement("p");p.textContent=texto;p.style.fontWeight="600";el.after(p)}',
                    'EXEMPLO PREPARADO — '+caso['origem']+'. Categoria correta: '+NOMES_CATEGORIAS.get(correta,'Outro desenho')+'. '+caso['criterio_selecao']+'.')
                page.locator('.colunas').screenshot(path=str(PASTA/f'tela_{codigo}.png'))
                correto=(resultado['categoria_prevista']==correta) if resultado['aceita'] else correta=='outro'
                page.locator('#acertou' if correto else '#errou').click()
                page.locator('#aviso').filter(has_text='Feedback registrado').wait_for()
            page.goto('http://127.0.0.1:5002');page.locator('#origem').select_option('simulado')
            for pergunta in ('Quantos desenhos foram feitos?','Qual a taxa de acerto?','Quais desenhos a IA mais confunde?'):
                page.locator('#pergunta').fill(pergunta)
                with page.expect_response('**/chat'):
                    page.locator('#form-chat button').click()
                page.wait_for_function("!document.querySelector('#form-chat button').disabled")
            page.add_style_tag(content='#mensagens{max-height:none;height:auto;overflow:visible}.chat{width:720px}')
            page.locator('.chat').screenshot(path=str(PASTA/'10_chat.png'));screenshots.append(PASTA/'10_chat.png')
            navegador.close()
    finally:
        servidor.shutdown()
    (PASTA/'manifesto.json').write_text(json.dumps({'modelo':pacote['arquivo_modelo'],'casos':manifesto,
        'capturas_interface':capturas_interface,
        'nota':'Exemplos preparados; não medem taxa humana ao vivo. Cartões e capturas geram tentativas reais no banco separado, todas de origem simulada.'},ensure_ascii=False,indent=2),encoding='utf8')
    # PDF compartilhável, uma prancha por página, sem depender de software de slides.
    paginas_pdf=[]
    for arquivo in screenshots:
        imagem=Image.open(arquivo).convert('RGB')
        pagina_pdf=Image.new('RGB',(1600,1800),'white')
        imagem.thumbnail((1500,1700),Image.Resampling.LANCZOS)
        pagina_pdf.paste(imagem,((1600-imagem.width)//2,40));paginas_pdf.append(pagina_pdf)
    paginas_pdf[0].save(PASTA/'apresentacao.pdf',save_all=True,append_images=paginas_pdf[1:],resolution=130)
    links=''.join(f'<li><a href="{p.name}">{p.stem}</a> · <a href="{p.stem}.png">PNG</a></li>' for p in paginas)
    (PASTA/'index.html').write_text(pagina('Material para apresentação','Abra as pranchas, os PNGs ou o PDF. Os cards individuais estão em desenho_01.png a desenho_%02d.png.'%len(cards),
        f'<div class="box"><ul>{links}<li><a href="10_chat.png">Chat real da aplicação — banco de apresentação</a></li><li><a href="apresentacao.pdf">PDF completo</a></li><li><a href="https://github.com/italosenac/desenhos-italo" target="_blank" rel="noopener noreferrer">GitHub — código-fonte do projeto</a> (repositório privado; acesso autorizado necessário)</li><li><a href="manifesto.json">Origem e resultados dos exemplos</a></li></ul><p>tela_house.png, tela_dog.png, tela_dog_acerto.png, tela_heart.png e tela_outro.png mostram a interface real. Cachorro aparece com um erro e um acerto; a taxa vem do teste completo.</p></div>'),encoding='utf8')
    print(f'Gerados {len(cards)} cards, {len(screenshots)} pranchas, 5 capturas da interface e PDF em {PASTA}',flush=True)


if __name__=='__main__':
    gerar()
