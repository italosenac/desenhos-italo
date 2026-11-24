"""Exporta os pesos próprios para inferência leve, sem alterar o treino."""
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from cnn import carregar_cnn, prever_logits

RAIZ = Path(__file__).resolve().parent


def exportar():
    pacote = carregar_cnn(RAIZ/'dados/cnn14.json')
    nodes, pesos = [], []
    atual = 'entrada'
    conv = 0
    for i, camada in enumerate(pacote['modelo'].layers):
        tipo = camada.__class__.__name__
        saida = f's{i}'
        if tipo in ('Conv2D', 'Dense'):
            w,b = camada.get_weights()
            if tipo == 'Conv2D':
                w = w.transpose(3,2,0,1)
            for sufixo,valor in [('w',w),('b',b)]:
                pesos.append(numpy_helper.from_array(valor.astype('float32'),f'{saida}_{sufixo}'))
            if tipo == 'Conv2D':
                nodes.append(helper.make_node('Conv',[atual,saida+'_w',saida+'_b'],[saida],pads=[1,1,1,1]))
                conv += 1
            else:
                nodes.append(helper.make_node('Gemm',[atual,saida+'_w',saida+'_b'],[saida]))
            atual=saida
            if camada.activation.__name__=='relu':
                nodes.append(helper.make_node('Relu',[atual],[saida+'_relu']));atual=saida+'_relu'
        elif tipo=='MaxPooling2D':
            nodes.append(helper.make_node('MaxPool',[atual],[saida],kernel_shape=[2,2],strides=[2,2]));atual=saida
        elif tipo=='Flatten':
            # Keras Flatten preserva NHWC; as convoluções ONNX usam NCHW.
            nodes.append(helper.make_node('Transpose',[atual],[saida+'_nhwc'],perm=[0,2,3,1]))
            nodes.append(helper.make_node('Flatten',[saida+'_nhwc'],[saida],axis=1));atual=saida
        elif tipo!='Dropout':
            raise ValueError('Camada não prevista: '+tipo)
    nodes.append(helper.make_node('Identity',[atual],['logits']))
    grafo=helper.make_graph(nodes,'desenho_italo_cnn',
        [helper.make_tensor_value_info('entrada',TensorProto.FLOAT,['N',1,28,28])],
        [helper.make_tensor_value_info('logits',TensorProto.FLOAT,['N',15])],pesos)
    modelo=helper.make_model(grafo,opset_imports=[helper.make_opsetid('',17)]);modelo.ir_version=9
    onnx.checker.check_model(modelo)
    destino=RAIZ/'dados/modelo_cnn14.onnx';onnx.save(modelo,destino)
    sessao=ort.InferenceSession(str(destino),providers=['CPUExecutionProvider'])
    with np.load(RAIZ/'dados/divisoes14.npz') as f:
        x=f['x_teste']
    original=prever_logits(pacote['modelo'],x)
    novo=sessao.run(None,{'entrada':x.reshape(-1,1,28,28)})[0]
    erro=float(np.abs(original-novo).max())
    np.testing.assert_allclose(original,novo,rtol=1e-4,atol=5e-5)
    assert np.array_equal(original.argmax(1),novo.argmax(1))
    resultado={'imagens_comparadas':len(x),'erro_absoluto_maximo_logits':erro,
               'palpites_identicos':True,'origem':'modelo_cnn14.keras, pesos próprios'}
    (RAIZ/'resultados/equivalencia_onnx.json').write_text(json.dumps(resultado,indent=2,ensure_ascii=False),encoding='utf8')
    print(resultado,flush=True)


if __name__=='__main__':
    exportar()
