const tela = document.querySelector('#tela');
const contexto = tela.getContext('2d');
const obter = (id) => document.getElementById(id);
let desenhando = false;
let tentativa = null;
let ocupado = false;

function limparTela() {
  contexto.fillStyle = 'white';
  contexto.fillRect(0, 0, tela.width, tela.height);
  contexto.strokeStyle = 'black';
  contexto.fillStyle = 'black';
  contexto.lineWidth = 9;
  contexto.lineCap = 'round';
  contexto.lineJoin = 'round';
  tentativa = null;
  obter('feedback').disabled = true;
  obter('categoria').value = '';
  obter('titulo-palpite').textContent = 'O que vai aparecer por aqui?';
  obter('confianca').textContent = 'Faça um desenho e toque em Adivinhar.';
  obter('aviso').textContent = '';
}

function posicao(evento) {
  const caixa = tela.getBoundingClientRect();
  return [(evento.clientX - caixa.left) * tela.width / caixa.width,
          (evento.clientY - caixa.top) * tela.height / caixa.height];
}

tela.addEventListener('pointerdown', (evento) => {
  if (ocupado) return;
  evento.preventDefault();
  tela.setPointerCapture(evento.pointerId);
  desenhando = true;
  tentativa = null;
  obter('feedback').disabled = true;
  obter('aviso').textContent = '';
  const [x, y] = posicao(evento);
  contexto.beginPath();
  contexto.arc(x, y, contexto.lineWidth / 2, 0, Math.PI * 2);
  contexto.fill();
  contexto.beginPath();
  contexto.moveTo(x, y);
});
tela.addEventListener('pointermove', (evento) => {
  if (!desenhando) return;
  contexto.lineTo(...posicao(evento));
  contexto.stroke();
});
['pointerup', 'pointercancel', 'lostpointercapture'].forEach((nome) => {
  tela.addEventListener(nome, () => { desenhando = false; });
});

async function enviar(caminho, dados) {
  const resposta = await fetch(caminho, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(dados)});
  const conteudo = await resposta.json();
  if (!resposta.ok) throw new Error(conteudo.erro || 'Não foi possível concluir a solicitação.');
  return conteudo;
}

obter('limpar').addEventListener('click', limparTela);
obter('adivinhar').addEventListener('click', async () => {
  ocupado = true;
  obter('adivinhar').disabled = true;
  obter('limpar').disabled = true;
  obter('feedback').disabled = true;
  obter('aviso').textContent = 'Analisando o desenho…';
  try {
    tentativa = await enviar('/adivinhar', {imagem: tela.toDataURL('image/png')});
    obter('titulo-palpite').textContent = tentativa.mensagem;
    const confianca = tentativa.confianca > 0.999 ? 'acima de 99,9%' : `${(tentativa.confianca * 100).toFixed(1)}%`;
    obter('confianca').textContent = `Confiança estimada do maior palpite: ${confianca}. Tentativa ${tentativa.id}.`;
    obter('feedback').disabled = false;
    obter('categoria').value = '';
    obter('ajuda-feedback').textContent = tentativa.aceita ? 'Se errou, informe a categoria correta.' : 'Acertou: era Outro desenho. Errou: selecione a categoria conhecida que você desenhou.';
    obter('aviso').textContent = '';
  } catch (erro) { obter('aviso').textContent = erro.message; }
  finally { ocupado = false; obter('adivinhar').disabled = false; obter('limpar').disabled = false; }
});

async function registrarFeedback(feedback) {
  if (!tentativa) return;
  obter('feedback').disabled = true;
  try {
    const resposta = await enviar('/feedback', {id: tentativa.id, feedback,
      categoria_correta: obter('categoria').value});
    obter('aviso').textContent = resposta.mensagem;
  } catch (erro) { obter('aviso').textContent = erro.message; obter('feedback').disabled = false; }
}
obter('acertou').addEventListener('click', () => registrarFeedback('acertou'));
obter('errou').addEventListener('click', () => registrarFeedback('errou'));

function adicionarMensagem(texto, visitante = false) {
  const mensagem = document.createElement('p');
  mensagem.className = visitante ? 'balao visitante' : 'balao';
  mensagem.textContent = texto;
  obter('mensagens').appendChild(mensagem);
  obter('mensagens').scrollTop = obter('mensagens').scrollHeight;
}

obter('form-chat').addEventListener('submit', async (evento) => {
  evento.preventDefault();
  const pergunta = obter('pergunta').value.trim();
  if (!pergunta) return;
  const botao = evento.currentTarget.querySelector('button');
  botao.disabled = true;
  adicionarMensagem(pergunta, true);
  obter('pergunta').value = '';
  try {
    const resposta = await enviar('/chat', {pergunta, origem: obter('origem').value});
    adicionarMensagem(resposta.resposta);
  } catch (erro) { adicionarMensagem(erro.message); }
  finally { botao.disabled = false; }
});
limparTela();
