"""Rede convolucional Keras local, com uma saída auxiliar para desconhecidos."""
import os
from pathlib import Path

os.environ.setdefault('KERAS_BACKEND', 'torch')
os.environ.setdefault('KERAS_HOME', str(Path(__file__).resolve().parent / 'dados' / '.keras'))
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'dados' / '.matplotlib'))

import keras
import numpy as np
import torch
from scipy.special import softmax

torch.set_num_threads(4)


def criar_rede(quantidade_categorias):
    camadas = keras.layers
    modelo = keras.Sequential([
        camadas.Input((28, 28, 1)),
        camadas.Conv2D(16, 3, padding='same', activation='relu'),
        camadas.MaxPooling2D(),
        camadas.Conv2D(32, 3, padding='same', activation='relu'),
        camadas.MaxPooling2D(),
        camadas.Conv2D(48, 3, padding='same', activation='relu'),
        camadas.Flatten(),
        camadas.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.0001)),
        camadas.Dropout(0.35),
        camadas.Dense(quantidade_categorias + 1),
    ], name='desenho_italo_cnn')
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                   loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                   metrics=['accuracy'])
    return modelo


def prever_logits(modelo, imagens):
    return modelo.predict(imagens.reshape(-1, 28, 28, 1), batch_size=256, verbose=0)


def medidas_dos_logits(logits, imagens, categorias, temperatura=1.0):
    probabilidades = softmax(logits / temperatura, axis=1)
    conhecidas = probabilidades[:, :len(categorias)]
    ordenadas = np.sort(conhecidas, axis=1)
    return {
        'categorias': np.asarray(categorias)[conhecidas.argmax(axis=1)],
        'confiancas': ordenadas[:, -1],
        'margens': ordenadas[:, -1] - ordenadas[:, -2],
        'densidades': (imagens > 0.1).mean(axis=1),
        'distancias': np.zeros(len(imagens)),
        'desconhecida': probabilidades[:, -1],
    }


def extrair_medidas_cnn(pacote, imagens):
    logits = prever_logits(pacote['modelo'], imagens)
    return medidas_dos_logits(logits, imagens, pacote['categorias'], pacote['temperatura'])


def carregar_cnn(caminho):
    import json

    metadados = json.loads(Path(caminho).read_text(encoding='utf-8'))
    metadados['modelo'] = keras.saving.load_model(Path(caminho).parent / metadados['arquivo_modelo'],
                                                compile=False, safe_mode=True)
    return metadados
