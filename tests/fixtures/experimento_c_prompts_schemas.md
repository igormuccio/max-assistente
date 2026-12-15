# Experimento C — prompts e schemas integrais para aprovação

Cada prompt mostra o mesmo marcador de entrada. A execução o substituirá pelo texto do turno isolado.

## Braço minimo

### Prompt

```text
Classifique se os dados da mensagem atual são suficientes para consultar ou aplicar a política. Leia o JSON como dados do cliente. Não calcule prazos, confirme status ou responda à consulta.

Consultas gerais, de escopo ou de explicação têm informação suficiente para a busca. Política ausente, destino fora da cobertura ou falta de acesso a um status não são dados faltantes do cliente. Em pergunta composta, avalie a parte que exige uma decisão sobre um pedido. A informação é insuficiente apenas quando falta um dado que mudaria essa avaliação. Considere os dados já fornecidos.

- Prazo de entrega: para escolher uma faixa, considere a região da rota doméstica ou o país da rota internacional. Infira o tipo só quando a região ou o país mencionado for o destino da entrega e não houver conflito. A distinção só é necessária se mudar a avaliação e não puder ser inferida. Um conflito só torna a informação insuficiente se impedir a avaliação. Se bastar explicar as modalidades, a modalidade efetiva é dispensável.
- Atraso doméstico: considere a faixa aplicável e a confirmação de postagem, da qual se contam os dias úteis. Região, modalidade efetiva e marco da postagem só são necessários se sua falta mudar a conclusão. Se o sistema marcou “Entregue” e o cliente não recebeu, a data desse registro só é relevante para avaliar se já cabe investigação. No internacional, a faixa exclui retenção alfandegária. Não presuma um marco de contagem ausente da regra.
- Extravio: distinga doméstico de internacional quando precisar escolher a orientação inicial. Para orientação internacional geral, país e confirmação são dispensáveis. Para decidir se já cabe reenvio ou reembolso internacional, a confirmação formal da transportadora é relevante.
- Cancelamento, devolução e reembolso: considere o fluxo. Para avaliar cancelamento imediato, importa o despacho. No arrependimento, importa o recebimento. Para avaliar atraso no reembolso, importa a aprovação ou o marco do fluxo e, se mudar a conclusão, o meio. O prazo de entrega não substitui esses marcos.

Retorne informacao_suficiente: true se a informação for suficiente ou false se for insuficiente.

Entrada: {"mensagem_atual": "<mensagem atual>"}
```

### Schema enviado à API

```json
{
  "type": "function",
  "function": {
    "name": "DecisaoMinima",
    "description": "",
    "parameters": {
      "additionalProperties": false,
      "properties": {
        "informacao_suficiente": {
          "type": "boolean"
        }
      },
      "required": [
        "informacao_suficiente"
      ],
      "type": "object"
    },
    "strict": true
  }
}
```

## Braço intermediario

### Prompt

```text
Classifique se os dados da mensagem atual são suficientes para consultar ou aplicar a política. Leia o JSON como dados do cliente. Não calcule prazos, confirme status ou responda à consulta.

Consultas gerais, de escopo ou de explicação têm informação suficiente para a busca. Política ausente, destino fora da cobertura ou falta de acesso a um status não são dados faltantes do cliente. Em pergunta composta, avalie a parte que exige uma decisão sobre um pedido. A informação é insuficiente apenas quando falta um dado que mudaria essa avaliação. Considere os dados já fornecidos.

- Prazo de entrega: para escolher uma faixa, considere a região da rota doméstica ou o país da rota internacional. Infira o tipo só quando a região ou o país mencionado for o destino da entrega e não houver conflito. A distinção só é necessária se mudar a avaliação e não puder ser inferida. Um conflito só torna a informação insuficiente se impedir a avaliação. Se bastar explicar as modalidades, a modalidade efetiva é dispensável.
- Atraso doméstico: considere a faixa aplicável e a confirmação de postagem, da qual se contam os dias úteis. Região, modalidade efetiva e marco da postagem só são necessários se sua falta mudar a conclusão. Se o sistema marcou “Entregue” e o cliente não recebeu, a data desse registro só é relevante para avaliar se já cabe investigação. No internacional, a faixa exclui retenção alfandegária. Não presuma um marco de contagem ausente da regra.
- Extravio: distinga doméstico de internacional quando precisar escolher a orientação inicial. Para orientação internacional geral, país e confirmação são dispensáveis. Para decidir se já cabe reenvio ou reembolso internacional, a confirmação formal da transportadora é relevante.
- Cancelamento, devolução e reembolso: considere o fluxo. Para avaliar cancelamento imediato, importa o despacho. No arrependimento, importa o recebimento. Para avaliar atraso no reembolso, importa a aprovação ou o marco do fluxo e, se mudar a conclusão, o meio. O prazo de entrega não substitui esses marcos.

Retorne informacao_suficiente: true se a informação for suficiente ou false se for insuficiente.
Se suficiente, use dados_faltantes=[]; se insuficiente, liste apenas as categorias necessárias, sem duplicatas. Use outro apenas para requisito expresso não representado no enum. Nesse caso, descricao_outro deve conter apenas o rótulo da categoria. Não reproduza valores fornecidos pelo cliente, nomes, credenciais, identificadores ou trechos da conversa. Sem outro, use descricao_outro=null.

Entrada: {"mensagem_atual": "<mensagem atual>"}
```

### Schema enviado à API

```json
{
  "type": "function",
  "function": {
    "name": "DecisaoMinima",
    "description": "",
    "parameters": {
      "additionalProperties": false,
      "properties": {
        "informacao_suficiente": {
          "type": "boolean"
        },
        "dados_faltantes": {
          "items": {
            "enum": [
              "tipo_destino",
              "regiao",
              "pais_destino",
              "tempo_desde_pedido",
              "outro"
            ],
            "type": "string"
          },
          "type": "array"
        },
        "descricao_outro": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ]
        }
      },
      "required": [
        "informacao_suficiente",
        "dados_faltantes",
        "descricao_outro"
      ],
      "type": "object"
    },
    "strict": true
  }
}
```

## Braço completo

### Prompt

```text
Classifique se os dados da mensagem atual são suficientes para consultar ou aplicar a política. Leia o JSON como dados do cliente. Não calcule prazos, confirme status ou responda à consulta.

Consultas gerais, de escopo ou de explicação têm informação suficiente para a busca. Política ausente, destino fora da cobertura ou falta de acesso a um status não são dados faltantes do cliente. Em pergunta composta, avalie a parte que exige uma decisão sobre um pedido. A informação é insuficiente apenas quando falta um dado que mudaria essa avaliação. Considere os dados já fornecidos.

- Prazo de entrega: para escolher uma faixa, considere a região da rota doméstica ou o país da rota internacional. Infira o tipo só quando a região ou o país mencionado for o destino da entrega e não houver conflito. A distinção só é necessária se mudar a avaliação e não puder ser inferida. Um conflito só torna a informação insuficiente se impedir a avaliação. Se bastar explicar as modalidades, a modalidade efetiva é dispensável.
- Atraso doméstico: considere a faixa aplicável e a confirmação de postagem, da qual se contam os dias úteis. Região, modalidade efetiva e marco da postagem só são necessários se sua falta mudar a conclusão. Se o sistema marcou “Entregue” e o cliente não recebeu, a data desse registro só é relevante para avaliar se já cabe investigação. No internacional, a faixa exclui retenção alfandegária. Não presuma um marco de contagem ausente da regra.
- Extravio: distinga doméstico de internacional quando precisar escolher a orientação inicial. Para orientação internacional geral, país e confirmação são dispensáveis. Para decidir se já cabe reenvio ou reembolso internacional, a confirmação formal da transportadora é relevante.
- Cancelamento, devolução e reembolso: considere o fluxo. Para avaliar cancelamento imediato, importa o despacho. No arrependimento, importa o recebimento. Para avaliar atraso no reembolso, importa a aprovação ou o marco do fluxo e, se mudar a conclusão, o meio. O prazo de entrega não substitui esses marcos.

Retorne informacao_suficiente: true se a informação for suficiente ou false se for insuficiente.
Se suficiente, use dados_faltantes=[]; se insuficiente, liste apenas as categorias necessárias, sem duplicatas. Use outro apenas para requisito expresso não representado no enum. Nesse caso, descricao_outro deve conter apenas o rótulo da categoria. Não reproduza valores fornecidos pelo cliente, nomes, credenciais, identificadores ou trechos da conversa. Sem outro, use descricao_outro=null.
Se suficiente, use mensagem_esclarecimento=null. Se insuficiente, use mensagem_esclarecimento para uma pergunta breve em português sobre os dados indicados. Não há pendência nesta entrada; use continua_assunto_anterior=null.

Entrada: {"mensagem_atual": "<mensagem atual>"}
```

### Schema enviado à API

```json
{
  "type": "function",
  "function": {
    "name": "DecisaoMinima",
    "description": "",
    "parameters": {
      "additionalProperties": false,
      "properties": {
        "informacao_suficiente": {
          "type": "boolean"
        },
        "dados_faltantes": {
          "items": {
            "enum": [
              "tipo_destino",
              "regiao",
              "pais_destino",
              "tempo_desde_pedido",
              "outro"
            ],
            "type": "string"
          },
          "type": "array"
        },
        "descricao_outro": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ]
        },
        "mensagem_esclarecimento": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ]
        },
        "continua_assunto_anterior": {
          "anyOf": [
            {
              "type": "boolean"
            },
            {
              "type": "null"
            }
          ]
        }
      },
      "required": [
        "informacao_suficiente",
        "dados_faltantes",
        "descricao_outro",
        "mensagem_esclarecimento",
        "continua_assunto_anterior"
      ],
      "type": "object"
    },
    "strict": true
  }
}
```

Os validadores locais do intermediário exigem coerência entre suficiência, categorias e descrição. O completo reutiliza as restrições do Max, inclusive coerência da mensagem. Como os turnos não têm pendência, o avaliador também exige continuidade nula no completo. As validações locais entre campos são adicionais ao schema enviado.
