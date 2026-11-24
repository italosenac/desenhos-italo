# Página pública de apresentação

- Aplicação pública HTTPS: https://d1l16t5w3eezyn.cloudfront.net
- Prints e PDF: https://d1l16t5w3eezyn.cloudfront.net/apresentacao/
- Estado do modelo: https://d1l16t5w3eezyn.cloudfront.net/estado
- CloudFront: `EADVJCRL9FFDT`, IPv4/IPv6, certificado AWS, redirecionamento HTTP para HTTPS e cache desativado para preservar respostas dinâmicas.
- Origem HTTP temporária: `ec2-44-223-109-144.compute-1.amazonaws.com` (44.223.109.144). O HTTPS termina no CloudFront; a conexão CloudFront–origem permanece HTTP nesta implantação rápida de apresentação.
- Console CloudFront: https://us-east-1.console.aws.amazon.com/cloudfront/v4/home?region=us-east-1#/distributions/EADVJCRL9FFDT
- Região: us-east-1.
- Instância: `i-012166d394073d1a2`, nome `desenho-italo-apresentacao`, tipo `t3.small`.
- Disco: 12 GB gp3 criptografado. HTTP público; SSH fechado. IMDSv2 obrigatório.
- Grupo de segurança: `sg-0994ce3e6c6ea8461`.
- Pacote privado: bucket `desenho-italo-deploy-133857165798-20261124`, objeto `deploy-apresentacao.tar.gz`.

O servidor usa Nginx, Gunicorn e systemd. Serviço: `desenho.service`. Arquivos: `/opt/desenho`. SQLite próprio da hospedagem: `/opt/desenho/dados/museu.sqlite3`; o banco local não foi enviado. Os arquivos de treinamento, ambientes virtuais e bancos de apresentação também não foram enviados. Prints, HTMLs e PDF estão disponíveis na galeria pública.

O modelo próprio Keras foi exportado para ONNX para evitar instalar as dependências de treinamento no servidor. Os logits foram comparados nas 9.400 imagens de teste: erro absoluto máximo de 0,0000191 e todos os palpites idênticos. Evidência: `resultados/equivalencia_onnx.json`. Pesos, política de rejeição e temperatura foram preservados. Não foi usado um modelo pronto. `INFERENCIA_ONNX=1` ativa esse motor; sem essa variável, a versão local continua usando Keras.

A página identifica o modo AWS: o navegador envia o desenho ao servidor do projeto para classificação. Portanto, a versão hospedada não é inteiramente local; a versão original continua disponível para cumprir o requisito acadêmico offline. Não há API externa de IA.

A validação pública inclui tentativas automáticas de casa, sem feedback. Esses registros técnicos não medem acerto humano. Para a avaliação humana, use um intervalo novo de IDs, conforme o README. Evidências: `resultados/validacao_aws.json` e `resultados/aws_publicado.png`.

## Operação e custos

A instância, o IPv4 público, o disco e o armazenamento S3 geram cobrança. Depois da apresentação, pare a instância pelo console EC2 para interromper cobrança de computação; o disco continua cobrado. Para encerrar definitivamente, termine apenas `i-012166d394073d1a2` e exclua o pacote/bucket privado e o grupo de segurança deste projeto quando não forem mais necessários. Nenhum recurso da loja de roupas foi alterado.

O IP público pode mudar após parar e iniciar a instância. O serviço volta automaticamente no boot, sem precisar do link temporário usado na instalação. Consulte o novo IPv4 no console EC2 se isso ocorrer.

## Arquivos de implantação

`exportar_onnx.py` exporta e confere o modelo. `inferencia_onnx.py` executa a rede exportada. `requirements-aws.txt` lista apenas dependências de execução. `wsgi.py` cria a aplicação para Gunicorn. `empacotar_aws.py` monta o pacote com uma lista explícita de arquivos, sem credenciais nem bancos locais.
