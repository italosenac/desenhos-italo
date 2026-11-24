"""Compacta somente os dados públicos baixados por este projeto, sem perda."""
import gzip
import hashlib
from pathlib import Path
import shutil


RAIZ = Path(__file__).resolve().parent


def compactar_dados():
    for origem in sorted((RAIZ / 'dados').glob('*.npy'), key=lambda caminho: caminho.stat().st_size):
        origem = origem.resolve()
        if not origem.is_relative_to(RAIZ / 'dados'):
            raise ValueError('O arquivo deve estar dentro de dados/.')
        destino = origem.with_suffix('.npy.gz')
        print(f'Compactando {origem.name}...', flush=True)
        with origem.open('rb') as entrada, gzip.open(destino, 'wb', compresslevel=1) as saida:
            shutil.copyfileobj(entrada, saida, length=1024 * 1024)
        with origem.open('rb') as arquivo:
            hash_original = hashlib.file_digest(arquivo, 'sha256').hexdigest()
        with gzip.open(destino, 'rb') as arquivo:
            hash_compactado = hashlib.file_digest(arquivo, 'sha256').hexdigest()
        if hash_original != hash_compactado:
            raise ValueError(f'Falha na integridade de {origem.name}. O original foi preservado.')
        origem.unlink()
        print(f'Integridade confirmada: {destino.name}. Livre: {shutil.disk_usage(RAIZ).free // 1024**2} MB', flush=True)


if __name__ == '__main__':
    compactar_dados()
