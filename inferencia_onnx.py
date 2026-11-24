"""Executa a CNN própria exportada, sem dependências de treinamento."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.special import softmax


def carregar(caminho):
    caminho=Path(caminho)
    pacote=json.loads(caminho.read_text(encoding='utf8'))
    opcoes=ort.SessionOptions();opcoes.intra_op_num_threads=2;opcoes.inter_op_num_threads=1
    pacote['sessao']=ort.InferenceSession(str(caminho.parent/'modelo_cnn14.onnx'),sess_options=opcoes,
                                        providers=['CPUExecutionProvider'])
    pacote['tipo']='onnx'
    return pacote


def medidas(pacote,imagens):
    logits=pacote['sessao'].run(None,{'entrada':imagens.astype('float32').reshape(-1,1,28,28)})[0]
    probabilidades=softmax(logits/pacote['temperatura'],axis=1)
    conhecidas=probabilidades[:,:len(pacote['categorias'])]
    ordenadas=np.sort(conhecidas,axis=1)
    return {'categorias':np.asarray(pacote['categorias'])[conhecidas.argmax(1)],
            'confiancas':ordenadas[:,-1],'margens':ordenadas[:,-1]-ordenadas[:,-2],
            'densidades':(imagens>0.1).mean(1),'distancias':np.zeros(len(imagens)),
            'desconhecida':probabilidades[:,-1]}
