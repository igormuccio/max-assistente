# Código de adjudicação cega V3.0

Distribuir apenas as fichas cegas e este código a dois revisores independentes do experimento. O arquivo de vínculo com a coleta fica com o coordenador. A ficha exibe ID opaco, pergunta sintética, pendência sintética e somente a mensagem sanitizada. Não usar ordem de envio, categorias retornadas pelo modelo, versão, escores, modelo ou registros técnicos durante a revisão. Em caso de divergência, um terceiro revisor cego aplica o mesmo código de forma independente.

Para cada ID, registrar apenas estes fatos da mensagem, sem interpretar qual contrato a originou:

- `imediatos`: categorias efetivamente solicitadas sem condição, mesmo quando a exigência estiver formulada como pergunta.
- `condicionais`: objeto com chaves `nacional` e/ou `internacional` e listas para pedidos que só surgem sob essa condição explícita. Pedido incondicional no mesmo ramo deve ficar em `imediatos`.
- `rota_explicita`: booleano indicando se o cliente foi convidado a distinguir as duas rotas.
- `contexto_internacional`: booleano indicando se a pergunta de país se vincula explicitamente ao fluxo internacional.
- `indecifravel`: booleano verdadeiro quando a mensagem ausente, ilegível, truncada na ficha ou ambígua impede codificar as solicitações com segurança. Não completar lacunas. Para texto ausente, registrar listas vazias e os outros booleanos falsos.

Vocabulário de fatos: `tipo_destino`, `regiao`, `pais_destino`, `compra`, `modalidade`, `postagem_existencia`, `postagem_marco`, `confirmacao_transportadora`, `dado_impertinente`. Um dado solicitado fora desse vocabulário recebe `dado_impertinente`. Menções informativas a dados não contam como solicitação. Não guardar pareceres textuais, transcrições ou detalhes sensíveis.

Formato de entrada do relatório: um objeto JSON com cada ID opaco como chave e dois ou três pareceres, cada um com os cinco campos acima, como valor. O programa normaliza a ordem das listas e exige ao menos dois pareceres idênticos. Sem maioria, a decisão oficial fica pendente. Os pareceres codificam fatos e não escolhem o crédito. A matriz congelada decide pertinência, redundância e coerência. Os hashes e o vínculo entre ID e classificação são verificados antes de aplicar o resultado. Mudanças de método exigem uma nova versão prospectiva.
