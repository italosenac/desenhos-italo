import sqlite3
from contextlib import closing
from datetime import datetime, timezone


def conectar(caminho):
    conexao = sqlite3.connect(caminho)
    conexao.row_factory = sqlite3.Row
    return conexao


def iniciar_banco(caminho):
    with closing(conectar(caminho)) as conexao, conexao:
        conexao.execute('''CREATE TABLE IF NOT EXISTS tentativas (
            id INTEGER PRIMARY KEY,
            categoria_prevista TEXT,
            confianca REAL NOT NULL,
            aceita INTEGER NOT NULL CHECK (aceita IN (0, 1)),
            categoria_correta TEXT,
            feedback TEXT CHECK (feedback IN ('acertou', 'errou')),
            data_hora TEXT NOT NULL,
            origem TEXT NOT NULL CHECK (origem IN ('simulado', 'demonstracao'))
        )''')


def registrar_tentativa(caminho, resultado, origem='demonstracao'):
    with closing(conectar(caminho)) as conexao, conexao:
        cursor = conexao.execute('''INSERT INTO tentativas
            (categoria_prevista, confianca, aceita, data_hora, origem)
            VALUES (?, ?, ?, ?, ?)''', (
                resultado['categoria_prevista'], resultado['confianca'],
                int(resultado['aceita']), datetime.now(timezone.utc).isoformat(), origem,
            ))
        return cursor.lastrowid


def registrar_feedback(caminho, identificador, feedback, categoria_correta, categorias):
    if feedback not in ('acertou', 'errou'):
        raise ValueError('Feedback inválido.')
    with closing(conectar(caminho)) as conexao, conexao:
        tentativa = conexao.execute('SELECT * FROM tentativas WHERE id = ?', (identificador,)).fetchone()
        if tentativa is None:
            raise ValueError('Tentativa não encontrada.')
        if tentativa['feedback'] is not None:
            raise ValueError('Esta tentativa já recebeu feedback.')
        if tentativa['aceita'] and feedback == 'acertou':
            categoria_correta = tentativa['categoria_prevista']
        if categoria_correta not in [*categorias, 'outro']:
            raise ValueError('Informe a categoria correta ou Outro desenho.')
        if not tentativa['aceita']:
            feedback_esperado = 'acertou' if categoria_correta == 'outro' else 'errou'
            if feedback != feedback_esperado:
                raise ValueError('Na abstenção, Acertou significa desconhecido; Errou significa categoria conhecida.')
        elif feedback == 'errou' and categoria_correta == tentativa['categoria_prevista']:
            raise ValueError('A categoria correta deve ser diferente do palpite.')
        cursor = conexao.execute('''UPDATE tentativas SET feedback = ?, categoria_correta = ?
            WHERE id = ? AND feedback IS NULL''', (feedback, categoria_correta, identificador))
        if cursor.rowcount != 1:
            raise ValueError('Esta tentativa já recebeu feedback.')


def consultar_estatisticas(caminho, origem):
    if origem not in ('simulado', 'demonstracao', 'todos'):
        raise ValueError('Origem inválida.')
    filtro = '' if origem == 'todos' else ' WHERE origem = ?'
    parametros = () if origem == 'todos' else (origem,)
    with closing(conectar(caminho)) as conexao:
        linhas = conexao.execute('SELECT * FROM tentativas' + filtro, parametros).fetchall()
    aceitas = [linha for linha in linhas if linha['aceita'] and linha['feedback']]
    acertos = sum(linha['feedback'] == 'acertou' for linha in aceitas)
    confusoes = {}
    for linha in linhas:
        if linha['aceita'] and linha['feedback'] == 'errou' and linha['categoria_correta']:
            par = (linha['categoria_prevista'], linha['categoria_correta'])
            confusoes[par] = confusoes.get(par, 0) + 1
    return {
        'total': len(linhas), 'abstencoes': sum(not linha['aceita'] for linha in linhas),
        'avaliadas': len(aceitas), 'acertos': acertos,
        'taxa_acerto': acertos / len(aceitas) if aceitas else None,
        'confusoes': sorted(confusoes.items(), key=lambda item: (-item[1], item[0])),
    }


def inserir_simulados(caminho, categorias):
    if consultar_estatisticas(caminho, 'simulado')['total']:
        return
    exemplos = [('house', True, 'house'), ('apple', True, 'star'),
                ('tree', True, 'tree'), ('fish', False, 'outro')]
    for prevista, aceita, correta in exemplos:
        if prevista not in categorias or (correta != 'outro' and correta not in categorias):
            continue
        identificador = registrar_tentativa(caminho, {
            'categoria_prevista': prevista, 'confianca': 0.9 if aceita else 0.4,
            'aceita': aceita,
        }, 'simulado')
        feedback = 'acertou' if prevista == correta or not aceita else 'errou'
        registrar_feedback(caminho, identificador, feedback, correta, categorias)


def avaliar_ao_vivo(caminho, inicio, fim):
    import csv
    import json
    from pathlib import Path
    from reconhecimento import carregar_modelo

    categorias = carregar_modelo()['categorias']

    with closing(conectar(caminho)) as conexao:
        linhas = conexao.execute('''SELECT * FROM tentativas WHERE origem = 'demonstracao'
            AND id BETWEEN ? AND ? ORDER BY id''', (inicio, fim)).fetchall()
    if not linhas or any(linha['feedback'] is None for linha in linhas):
        raise ValueError('Complete o feedback de todas as tentativas do intervalo.')
    contagens = {categoria: sum(linha['categoria_correta'] == categoria for linha in linhas)
                 for categoria in categorias}
    desconhecidos = [linha for linha in linhas if linha['categoria_correta'] == 'outro']
    if any(total != 2 for total in contagens.values()) or len(desconhecidos) < 10:
        raise ValueError('O protocolo requer exatamente 2 desenhos de cada categoria disponível e pelo menos 10 desconhecidos.')
    validos = [linha for linha in linhas if linha['categoria_correta'] != 'outro']
    taxa = sum(linha['aceita'] and linha['categoria_prevista'] == linha['categoria_correta']
               for linha in validos) / len(validos)
    raiz = Path(__file__).resolve().parent
    avaliacao_teste = json.loads((raiz / 'resultados' / 'avaliacao_modelo.json').read_text(encoding='utf-8'))
    taxa_teste = avaliacao_teste['teste']['ajustada']['acuracia_todos_validos']
    caminho_cnn = raiz / 'dados' / 'cnn.json'
    if caminho_cnn.exists() and json.loads(caminho_cnn.read_text(encoding='utf-8')).get('ativa'):
        avaliacao_cnn = json.loads((raiz / 'resultados' / 'avaliacao_cnn.json').read_text(encoding='utf-8'))
        taxa_teste = avaliacao_cnn['teste_pareado']['cnn']['acuracia_todos_validos']
    caminho14 = raiz / 'dados' / 'cnn14.json'
    if caminho14.exists() and json.loads(caminho14.read_text(encoding='utf-8')).get('ativa'):
        taxa_teste = json.loads((raiz / 'resultados/avaliacao14.json').read_text(encoding='utf8'))['teste']['acuracia_todos_validos']
    resumo = {
        'origem': 'Desenhos humanos identificados pelo operador ao executar o protocolo do README.',
        'intervalo_ids': [inicio, fim], 'validos': len(validos), 'desconhecidos': len(desconhecidos),
        'acuracia_todos_validos_ao_vivo': taxa,
        'acuracia_todos_validos_teste': taxa_teste,
        'abstencoes_validos': sum(not linha['aceita'] for linha in validos),
        'rejeicao_desconhecidos': sum(not linha['aceita'] for linha in desconhecidos) / len(desconhecidos),
    }
    with (raiz / 'resultados' / 'testes_ao_vivo.csv').open('w', encoding='utf-8-sig', newline='') as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(['id', 'categoria_pretendida', 'categoria_prevista', 'confianca', 'resultado', 'data_hora'])
        for linha in linhas:
            resultado = ('abstencao' if not linha['aceita'] else
                         'acerto' if linha['categoria_prevista'] == linha['categoria_correta'] else 'erro')
            escritor.writerow([linha['id'], linha['categoria_correta'], linha['categoria_prevista'],
                               linha['confianca'], resultado, linha['data_hora']])
    (raiz / 'resultados' / 'testes_ao_vivo.json').write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    argumentos = argparse.ArgumentParser(description='Avalia somente o protocolo humano já realizado.')
    argumentos.add_argument('--avaliar-ao-vivo', nargs=2, type=int, required=True, metavar=('ID_INICIAL', 'ID_FINAL'))
    opcoes = argumentos.parse_args()
    try:
        avaliar_ao_vivo(Path(__file__).resolve().parent / 'dados' / 'museu.sqlite3', *opcoes.avaliar_ao_vivo)
    except ValueError as erro:
        argumentos.error(str(erro))
