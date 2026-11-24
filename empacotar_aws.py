"""Inclui apenas código de execução, modelo próprio e material público."""
from pathlib import Path
import tarfile

raiz=Path(__file__).resolve().parent
nomes=['app.py','banco.py','chat.py','reconhecimento.py','inferencia_onnx.py','wsgi.py',
       'requirements-aws.txt','dados/cnn14.json','dados/modelo_cnn14.onnx']
for pasta in ['templates','static','resultados/apresentacao']:
    nomes.extend(str(p.relative_to(raiz)) for p in (raiz/pasta).rglob('*')
                 if p.is_file() and p.suffix.lower() in ('.html','.css','.js','.png','.pdf','.md','.json'))
destino=raiz/'dados/deploy-apresentacao.tar.gz'
with tarfile.open(destino,'w:gz') as t:
    for nome in nomes:
        t.add(raiz/nome,arcname=Path(nome).as_posix())
print('Arquivo:',destino,'bytes:',destino.stat().st_size,'arquivos:',len(nomes))
