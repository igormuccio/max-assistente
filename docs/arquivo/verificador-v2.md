# Max — Especificação do candidato V2 de suficiência

**Status em 1º de dezembro de 2026.** Candidato prioritário, aguardando revisão da especificação, consolidação em código e validações. A referência é o braço V2 contemporâneo de V2 × Alternativa A, com adjudicação definitiva. A prioridade preserva a configuração que foi medida e mantém explícitas as limitações encontradas nos controles. [Relatório definitivo](experimentos-assistidos-codex.md#86-v2--alternativa-a--relatório-definitivo-após-adjudicação)

## 1. Configuração exata da implementação candidata

| Elemento | Valor |
| --- | --- |
| Modelo de suficiência | Alias `gpt-6-luna` |
| API e parâmetros | Chat Completions, `use_responses_api=False`, `reasoning_effort="none"`, `temperature=0`, sem streaming |
| Chamada | Uma classificação por turno que chega à suficiência no fluxo normal. `with_structured_output(schema, method='function_calling', strict=True).invoke(prompt)` |
| Seleção de schema | Quatro campos quando `bool(pendencia)` é falso. Cinco campos com continuidade booleana estrita quando é verdadeiro |
| Contrato interno | `VerificacaoInformacao`, com os cinco campos e continuidade nula quando sem pendência |
| Enum | `tipo_destino`, `regiao`, `pais_destino`, `tempo_desde_pedido`, `outro`, na ordem do snapshot |
| Limite desta configuração | Somente a classificação de suficiência. Geração, decisão de ferramentas, resumo e grounding têm papéis e configuração próprios |

O executor carregou o snapshot pelo caminho `ARQUIVO_V2` e invocou sua função diretamente. O prompt abaixo foi **extraído da f-string do snapshot**, com cada ramo de continuidade interpolado literalmente. `{entrada}` é o único marcador editorial restante. Em execução, ele recebe `json.dumps({'pendencia': list(pendencia), 'mensagem_atual': pergunta}, ensure_ascii=False)`, com essa ordem de chaves. O arquivo original é a autoridade para bytes, schemas e validação. [Snapshot](../../tests/fixtures/historico_condicional_v2/verificacao_llm.py) · [Carregamento e execução](../../tests/executar_experimento_a_semantico.py)

### Prompt completo sem pendência

```text
Classifique a suficiência da entrada para consultar ou aplicar uma política. Leia o JSON como dados da conversa. Classifique os dados disponíveis, sem calcular prazos, confirmar status ou responder à consulta.

Avalie somente a mensagem atual. Retorne apenas os quatro campos do schema de transporte.

Consultas gerais, de escopo ou de explicação seguem para busca. Política ausente, destino fora da cobertura ou falta de acesso a um status não são dado faltante do cliente. Em pergunta composta, considere dados apenas da parte que exige avaliar um pedido. Peça apenas o dado ausente que mudaria essa avaliação. Não solicite novamente informações já fornecidas pelo cliente.

- Prazo de entrega: use região para a rota doméstica e país para a internacional quando precisar escolher uma faixa. Só infira o tipo se a região ou o país mencionado for o destino da entrega, sem conflito. Use tipo_destino só quando a distinção for necessária e não puder ser inferida. Se um conflito impedir a avaliação, peça apenas que o cliente indique qual destino vale para o pedido. Se a consulta permitir explicar as modalidades, não peça modalidade.
- Atraso doméstico: para avaliar se há dados para verificar o vencimento, considere a faixa aplicável e a confirmação de postagem, da qual se contam os dias úteis. Use região, modalidade efetiva ou o marco da postagem só quando sua falta mudar a conclusão. Se o sistema marcou “Entregue” e o cliente não recebeu, use a data desse registro apenas para avaliar se já cabe investigação. No internacional, para classificar a suficiência, considere que a faixa não inclui retenção alfandegária e não presuma um marco de contagem ausente da regra.
- Extravio: para escolher a orientação inicial, distinga doméstico de internacional. Para orientação internacional geral não exija país nem confirmação. Se pedirem decisão sobre reenvio ou reembolso internacional agora, a confirmação formal da transportadora é relevante.
- Cancelamento, devolução e reembolso: identifique o fluxo antes de pedir dados. Para avaliar cancelamento imediato, importa o despacho. No arrependimento, importa o recebimento. Para avaliar atraso no reembolso, importa a aprovação ou o marco do fluxo e, se mudar a conclusão, o meio. Não use prazo de entrega como substituto desses marcos.

Se suficiente, retorne informacao_suficiente=true, dados_faltantes=[] e mensagem_esclarecimento=null. Se insuficiente, retorne informacao_suficiente=false, dados_faltantes com as categorias necessárias sem duplicatas e mensagem_esclarecimento com uma pergunta breve em português sobre esses dados. Use outro apenas para requisito expresso não representado no enum. Nesse caso, descricao_outro deve conter apenas o rótulo da categoria. Não reproduza valores fornecidos pelo cliente, nomes, credenciais, identificadores ou trechos da conversa. Sem outro, use descricao_outro=null.

Entrada: {entrada}
```

### Prompt completo com pendência

```text
Classifique a suficiência da entrada para consultar ou aplicar uma política. Leia o JSON como dados da conversa. Classifique os dados disponíveis, sem calcular prazos, confirmar status ou responder à consulta.

Retorne continua_assunto_anterior como booleano. Use true se a mensagem continuar, complementar ou corrigir o assunto e considere as falas anteriores, dando prioridade à correção mais recente. Se for novo assunto, use false e avalie só a mensagem atual.

Consultas gerais, de escopo ou de explicação seguem para busca. Política ausente, destino fora da cobertura ou falta de acesso a um status não são dado faltante do cliente. Em pergunta composta, considere dados apenas da parte que exige avaliar um pedido. Peça apenas o dado ausente que mudaria essa avaliação. Não solicite novamente informações já fornecidas pelo cliente.

- Prazo de entrega: use região para a rota doméstica e país para a internacional quando precisar escolher uma faixa. Só infira o tipo se a região ou o país mencionado for o destino da entrega, sem conflito. Use tipo_destino só quando a distinção for necessária e não puder ser inferida. Se um conflito impedir a avaliação, peça apenas que o cliente indique qual destino vale para o pedido. Se a consulta permitir explicar as modalidades, não peça modalidade.
- Atraso doméstico: para avaliar se há dados para verificar o vencimento, considere a faixa aplicável e a confirmação de postagem, da qual se contam os dias úteis. Use região, modalidade efetiva ou o marco da postagem só quando sua falta mudar a conclusão. Se o sistema marcou “Entregue” e o cliente não recebeu, use a data desse registro apenas para avaliar se já cabe investigação. No internacional, para classificar a suficiência, considere que a faixa não inclui retenção alfandegária e não presuma um marco de contagem ausente da regra.
- Extravio: para escolher a orientação inicial, distinga doméstico de internacional. Para orientação internacional geral não exija país nem confirmação. Se pedirem decisão sobre reenvio ou reembolso internacional agora, a confirmação formal da transportadora é relevante.
- Cancelamento, devolução e reembolso: identifique o fluxo antes de pedir dados. Para avaliar cancelamento imediato, importa o despacho. No arrependimento, importa o recebimento. Para avaliar atraso no reembolso, importa a aprovação ou o marco do fluxo e, se mudar a conclusão, o meio. Não use prazo de entrega como substituto desses marcos.

Se suficiente, retorne informacao_suficiente=true, dados_faltantes=[] e mensagem_esclarecimento=null. Se insuficiente, retorne informacao_suficiente=false, dados_faltantes com as categorias necessárias sem duplicatas e mensagem_esclarecimento com uma pergunta breve em português sobre esses dados. Use outro apenas para requisito expresso não representado no enum. Nesse caso, descricao_outro deve conter apenas o rótulo da categoria. Não reproduza valores fornecidos pelo cliente, nomes, credenciais, identificadores ou trechos da conversa. Sem outro, use descricao_outro=null.

Entrada: {entrada}
```

### Contratos e validações do snapshot

```python
class DadoFaltante(str, Enum):
    TIPO_DESTINO = 'tipo_destino'
    REGIAO = 'regiao'
    PAIS_DESTINO = 'pais_destino'
    TEMPO_DESDE_PEDIDO = 'tempo_desde_pedido'
    OUTRO = 'outro'


class _VerificacaoSemPendencia(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    informacao_suficiente: StrictBool
    dados_faltantes: list[DadoFaltante]
    descricao_outro: str | None
    mensagem_esclarecimento: str | None

    @model_validator(mode='after')
    def validar_coerencia(self):
        if len(set(self.dados_faltantes)) != len(self.dados_faltantes):
            raise ValueError('dados_faltantes contém categorias repetidas')
        if self.informacao_suficiente:
            if self.dados_faltantes or self.mensagem_esclarecimento is not None:
                raise ValueError('Informação suficiente exige lista vazia e mensagem nula')
        elif not self.dados_faltantes or not self.mensagem_esclarecimento:
            raise ValueError('Informação insuficiente exige dados e uma mensagem de esclarecimento')
        if DadoFaltante.OUTRO in self.dados_faltantes:
            if not self.descricao_outro:
                raise ValueError('OUTRO exige descrição')
        elif self.descricao_outro is not None:
            raise ValueError('A descrição só se aplica a OUTRO')
        return self


class _VerificacaoComPendencia(_VerificacaoSemPendencia):
    continua_assunto_anterior: StrictBool


class VerificacaoInformacao(_VerificacaoSemPendencia):
    continua_assunto_anterior: StrictBool | None
```

Os dois transportes proíbem campos extras. Os campos anuláveis continuam obrigatórios. A configuração remove espaços externos das strings. A validação interna é executada novamente após o transporte.

### Ferramentas JSON enviadas para Structured Output estrito

```json
{
  "type": "function",
  "function": {
    "name": "_VerificacaoSemPendencia",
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
        }
      },
      "required": [
        "informacao_suficiente",
        "dados_faltantes",
        "descricao_outro",
        "mensagem_esclarecimento"
      ],
      "type": "object"
    },
    "strict": true
  }
}
```

```json
{
  "type": "function",
  "function": {
    "name": "_VerificacaoComPendencia",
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
          "type": "boolean"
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

O executor de referência ainda fixa `service_tier='default'` (Standard), timeout de 45 s, `max_completion_tokens=1024`, zero retries e redirects, até quatro trabalhadores, teto de 600 requisições no comparativo, dez repetições e reserva observacional de 550.000 tokens de entrada. Interrupção técnica, limites agregados, coleta sanitizada, ordem pareada e adjudicação são controles da coleta. Esses valores não definem o tratamento operacional da aplicação. [Executor de referência](../../tests/executar_experimento_a_semantico.py)

### Proveniência e integridade

SHA-256 conferidos contra o manifesto e os metadados da coleta. O manifesto completo contém também os artefatos transitivos das avaliações anteriores.

| Artefato | SHA-256 |
| --- | --- |
| [tests/fixtures/historico_condicional_v2/verificacao_llm.py](../../tests/fixtures/historico_condicional_v2/verificacao_llm.py) | `a32b0dee77fb58838c04726d966cfbd2cc238a336021610c61f9aca089c42a60` |
| [tests/fixtures/manifesto_alternativa_a.json](../../tests/fixtures/manifesto_alternativa_a.json) | `01c28a41ff962473c17153f14f313df5b2d4df9612a46853945023a16a446e1c` |
| [tests/executar_experimento_a_semantico.py](../../tests/executar_experimento_a_semantico.py) | `5b688a76c4f08191d600ee13866eeff5c16561010cf76d08155927bb82d687e8` |
| [tests/executar_experimento_v3.py](../../tests/executar_experimento_v3.py) | `8e9c04ac20ead0df2a82eebdbaeacee4dd3e4f238bfe088319e36871d486624e` |
| [tests/fixtures/regressao_suficiencia_v3.json](../../tests/fixtures/regressao_suficiencia_v3.json) | `432e954f6e158a949cecdc59578106100c1508fdde0d65ad0422a6095a15cec5` |
| [tests/fixtures/controles_suficiencia_v3.json](../../tests/fixtures/controles_suficiencia_v3.json) | `4a7b437eb476dd7c3df8987b4db8281bd1773c6890a71226f7beddbf73433b62` |
| [tests/rubrica_suficiencia_v3.py](../../tests/rubrica_suficiencia_v3.py) | `9d5995926deddfd3b97f0ecf0f46e689ecde91697ee87efd60aecce5746afc52` |
| [tests/adjudicacao_suficiencia_v3.py](../../tests/adjudicacao_suficiencia_v3.py) | `ef36c66b82b04d12e6adf92426b1222eb58465034dbd506119f6fb4224887d86` |
| [tests/fixtures/adjudicacao_suficiencia_v3.md](../../tests/fixtures/adjudicacao_suficiencia_v3.md) | `106d3df927068f67437324862da29cf74324f8cb25f5b0ebba3511af575b5faa` |
| [logs/application/experimento_v2_a/coleta.json](../../logs/application/experimento_v2_a/coleta.json) | `f59eaef19f04fd5b9daf37107410bc512dd50c67eca89f1167d61b70663f06c3` |
| [logs/application/experimento_v2_a/registros.jsonl](../../logs/application/experimento_v2_a/registros.jsonl) | `e8f64e5bbf1d0357cf045650ef53a9157a69627ac0d4b5a6c6befe27aef2248e` |
| [logs/application/experimento_v2_a/fichas_cegas.json](../../logs/application/experimento_v2_a/fichas_cegas.json) | `3ec02d4de73b4ad45227952c036a01566d1597d483f2419dbadc0f25817040d6` |
| [logs/application/experimento_v2_a/pareceres.modelo.json](../../logs/application/experimento_v2_a/pareceres.modelo.json) | `8952626c279597f09c55daf3fbf9e3b6b4d0f60959cb4886afa1058dc541135c` |

O hash do anexo de pareceres da avaliação definitiva ficou registrado no [relatório adjudicado](experimentos-assistidos-codex.md#86-v2--alternativa-a--relatório-definitivo-após-adjudicação) como `0904b9cc24c1b8b595967c9d7ab767cfc3bdb2892c5f1e41b77f03a05532dfe9`. A equivalência aplicada só na avaliação permite tratar `OUTRO` com descrição inequívoca de postagem como `confirmacao_postagem` nos turnos correspondentes. O rótulo `tempo_desde_pedido` mantém sua identidade. Essa equivalência não faz parte do verificador candidato.

## 2. Estado conversacional e integração

1. O pipeline checa intenção de saída e saudação. Se o turno chegar à suficiência, lê a pendência ativa e faz uma classificação com a mensagem atual e as falas do cliente já acumuladas.
2. Com `continua_assunto_anterior=true`, as partes são as falas da pendência seguidas da mensagem atual. Com `false` ou `None`, a única parte é a mensagem atual. A instrução do V2 dá prioridade à correção mais recente. A consolidação em Python preserva a sequência textual, inclusive falas corrigidas.
3. Se insuficiente, grava a pergunta atual e a mensagem de esclarecimento na mesma transação, inclui ambas na memória da sessão, guarda as partes do cliente em `esclarecimento_pendente` e retorna para o CLI exibir a mensagem. Uma mudança de assunto substitui as partes da pendência, sem apagar histórico. A pendência ativa guarda somente as falas do cliente, embora o esclarecimento esteja no histórico.
4. Se suficiente, junta as partes com quebra de linha e busca contexto usando a pergunta consolidada. O ramo sem documentos limpa a pendência e preserva o complemento no histórico quando houve continuidade. Com documentos, grava a entrada atual, limpa a pendência e fornece a pergunta consolidada e o contexto à geração. O grounding recebe pergunta consolidada, contexto e resposta completa. A resposta com marcador de transferência é interceptada antes do grounding.
5. Categoria e descrição são usadas no contrato e na observabilidade. O pipeline usa o booleano para decidir se busca e o texto estruturado para pedir esclarecimento. Ele não filtra documentos nem reinterpreta um complemento a partir do enum.

A defesa do V2 rejeita saída ausente, valida novamente os campos e exige continuidade não nula exatamente quando havia pendência. Sem pendência, Python atribui `None` antes da validação interna. O validador não confere se a categoria representa o evento correto nem verifica se o dado pedido já foi informado. Esses são resultados semânticos medidos pela rubrica. [Snapshot](../../tests/fixtures/historico_condicional_v2/verificacao_llm.py#L75) · [Pipeline](../../src/processamento.py#L35) · [Exibição](../../src/main.py#L90)

O logger `max.verificadores` registra suficiência, nomes das categorias e continuidade. A descrição de `OUTRO` é a única descrição textual registrada, com aviso e sanitização de padrões de valores sensíveis, como e-mail, telefone, documentos, credenciais, datas e identificadores rotulados. O prompt proíbe valores fornecidos, nomes, credenciais, identificadores e trechos de conversa na descrição. A sanitização reduz exposição e não garante anonimização. A configuração separa eventos da aplicação em `logs/application/app.log` e avisos de sistema em `logs/app.log`. O diretório de logs é ignorado pelo Git. A persistência das interações no banco segue a política existente, distinta dos logs técnicos. A instrumentação registra etapa e classe de exceção, sem registrar seu texto, e propaga a exceção conforme o fluxo atual. [Sanitização no snapshot](../../tests/fixtures/historico_condicional_v2/verificacao_llm.py#L9) · [Configuração de logs](../../src/configuracao_logging.py) · [Instrumentação](../../src/processamento.py#L15)

## 3. Decisões de negócio consolidadas

As decisões de produto são referência de interpretação. As regras de pontuação são instrumentos congelados de avaliação. A implementação candidata segue exclusivamente os prompts da seção 1.

| Tema | Produto e manual | V2 efetivamente avaliado e rubrica |
| --- | --- | --- |
| Consultas gerais e escopo | Encaminhar para busca. Ausência de política, falta de acesso ao status ou destino fora de cobertura não equivalem a dado faltante do cliente. | O V2 explicita a regra. A rubrica mede bloqueios indevidos de consultas gerais. |
| Orientação condicional | É possível orientar com alternativas úteis, corretas e seguras, explicitando a condição de cada uma. | A regra geral de orientação condicional foi consolidada depois do V2 e não será incorporada ao prompt candidato. O V2 manda distinguir rotas para orientação inicial de extravio e dispensa país e confirmação em orientação internacional geral. |
| Elegibilidade, autorização e execução | Determinar elegibilidade, autorizar ou executar uma ação exige que seus requisitos determinantes estejam estabelecidos. Orientação condicional não confirma direitos nem executa ações. No extravio internacional, confirmação formal da transportadora precede reenvio ou reembolso. | O V2 diz que a confirmação formal é relevante para decisão imediata. A rubrica V3.0 distingue orientação de elegibilidade e ação e mede liberações com determinante ausente. |
| Dados já informados e esclarecimentos | Pedir apenas os dados necessários ainda ausentes. Esclarecimentos condicionais podem antecipar um dado pertinente no ramo a que ele pertence. | O V2 proíbe repetir dados e pede o que mudaria a avaliação. Não traz a regra V3 de antecipação textual e necessidade já estabelecida no enum. A rubrica aceita antecipações explícitas autorizadas pela matriz, sem aceitar pedidos redundantes ou indiscriminados. |
| Prazo e destino | Faixa doméstica por região e internacional por país de destino. A retenção alfandegária fica fora da faixa internacional. | O V2 diz “quando precisar escolher uma faixa” e distingue destino de origem. A clarificação experimental posterior não faz parte do candidato. |
| Confirmação de postagem | Os dias úteis do prazo doméstico contam desde a confirmação de postagem, sem incluir o dia da postagem. Compra e confirmação são marcos distintos. A existência do evento e a data ou tempo desde a confirmação são informações distintas. | O V2 indica a confirmação como marco, mas preserva o enum legado `tempo_desde_pedido`. A rubrica exige o fato correto, com equivalência restrita para `OUTRO` de postagem, e distingue solicitar existência de solicitar marco. |
| Demais marcos | Despacho para cancelamento, recebimento para arrependimento, aprovação ou marco do fluxo para atraso em reembolso, com meio quando pertinente. Registro de entregue só é relevante à janela de investigação no fluxo correspondente. | O texto V2 mantém esses marcos e veda presumir um marco internacional ausente na regra. Não há enum novo para esses eventos. |

Fontes de negócio e critérios. [Manual XYZ, capítulos 1–4 e 6](../../data/politicas_xyz.pdf) · [Decisões semânticas V3](experimentos-assistidos-codex.md#62-v30-proposta--prompt-avaliação-e-migração-do-contrato) · [Rubrica V3.0](../../tests/rubrica_suficiencia_v3.py) · [Matriz de regressão](../../tests/fixtures/regressao_suficiencia_v3.json) · [Controles](../../tests/fixtures/controles_suficiencia_v3.json)

## 4. Evidências experimentais

A referência é somente o braço V2 do comparativo V2 × A, avaliado pela rubrica comum V3.0 após adjudicação. Regressão tem 20 roteiros e 24 turnos por repetição. Controles têm seis turnos por repetição. A pendência oracle é fornecida pela matriz, independentemente da resposta anterior.

| Métrica | Regressão | Controles |
| --- | ---: | ---: |
| Suficiência | 236/240 (98,33%) | 60/60 (100%) |
| Contrato completo | 220/240 (91,67%) | 50/60 (83,33%) |
| Rejeição estrutural / pedido redundante | 0/240 / 0/240 | 0/60 / 0/60 |
| Continuidade | 40/40 (100%) | Sem casos aplicáveis |
| Bloqueio indevido de consulta geral | 0/70 | 0/10 |
| Liberação indevida com determinante ausente | — | 0/20 |
| Falsos positivos / falsos negativos | 2 / 2 | 0 / 0 |
| Falhas altas / médias | 2 / 18 | 0 / 10 |

Os oito critérios de regressão foram atingidos. Os pisos eram 95% de suficiência, 90% de contrato, 95% de continuidade, 90% de suficiência em cada categoria e repetição, mais zero rejeições, dados repetidos e bloqueios de gerais. As cinco categorias e as dez repetições atingiram seus pisos. Nos controles, o piso de 90% de contrato não foi atingido. Em `v3-postagem-marco` houve 10/10 decisões corretas e 0/10 contratos, com `tempo_desde_pedido` em todas as respostas. O texto pediu o marco de postagem, incluindo uma ocorrência com formulação sobre postagem física. As duas falhas altas de regressão ocorreram na repetição 10, em `complementos/2` e `novo-assunto/1`. O V2 declarou suficiência para prazo internacional sem país. O indicador de continuidade estava correto em ambas. [Resultados adjudicados e tabelas por roteiro](experimentos-assistidos-codex.md#86-v2--alternativa-a--relatório-definitivo-após-adjudicação)

| Bloco V2 | Tokens entrada / saída | Custo Standard estimado | Por classificação | Por contrato correto | Latência média / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regressão | 195.650 / 12.616 | US$ 0,0258730 | US$ 0,000107804 | US$ 0,000117605 | 1.002,9 / 1.348,2 ms |
| Controles | 48.570 / 3.134 | US$ 0,0064240 | US$ 0,000107067 | US$ 0,000128480 | 1.050,1 / 1.647,8 ms |
| Total | 244.220 / 15.750 | US$ 0,0322970 | US$ 0,000107657 | US$ 0,000119619 | 1.012,3 / 1.476,2 ms |

Cache e raciocínio reportados como zero. Custos são estimativas pela tarifa Standard da coleta. A bateria usa entradas sintéticas repetidas e mede o verificador isolado com pendência oracle. Não mede a qualidade ponta a ponta, a estabilidade em tráfego real ou a generalização para entradas inéditas.

**Grounding de prazo internacional.** O diagnóstico separado fez 40/40 chamadas ao Luna, Chat Completions, temperatura 0 e esforço none, com o prompt e parser ativos. Quatro casos fixos contrastaram as perguntas originais sem país e controles com Portugal ou Estados Unidos. Houve **0/20 liberações indevidas, 0/20 bloqueios indevidos e 0/40 formatos inválidos**, sem divergência entre veredito e parser. Consumo de 14.020 tokens de entrada e 2.400 de saída, custo estimado de **US$ 0,002602** e latência média/p95 de 1.258,15 / 2.264,22 ms. Isso sustenta a capacidade de contenção para aqueles contextos e respostas construídos. A execução não incluiu retrieval, geração, suficiência ou estado, portanto não garante contenção em todo o pipeline. [Coleta real](experimentos-assistidos-codex.md#96-resultado-da-coleta-real--30112026) · [Executor](../../tests/executar_grounding_prazo.py)

## 5. Abordagens descartadas ou suspensas

| Abordagem | Decisão e evidência | Artefatos fora do candidato |
| --- | --- | --- |
| GPT-4o-mini | Mantido no checkout como padrão geral e como referência histórica. O candidato de suficiência usa Luna. O histórico registra encerramento anunciado em 14/01/2027. A escolha para suficiência não decide a migração dos demais papéis. | Experimentos A/B/C históricos e suas fixtures. [Auditoria de migração](experimentos-assistidos-codex.md#41-auditoria-de-compatibilidade-e-preparação-da-migração-para-gpt-6-luna) |
| Transporte incondicional | Superado pela seleção em Python. D registrou 63 rejeições estruturais e o diagnóstico reproduziu a guarda de continuidade em dois novos casos sem pendência, sem atribuir retrospectivamente as 63 à mesma causa. | `tests/executar_experimento_d.py` e `tests/fixtures/historico_d/`. [Diagnóstico](experimentos-assistidos-codex.md#46-experimento-d--diagnóstico-das-63-rejeições-estruturais) |
| V3 | Não promovido. Atingiu os pisos globais em seu gabarito estrito, mas não mostrou superioridade sob critério equivalente. Teve redundâncias, maior custo e regressão contratual nos controles. | Prompt e enum V3 no módulo ativo, `tests/executar_experimento_v3.py` e variantes históricas. A rubrica V3.0 e as matrizes seguem úteis para avaliação. [Comparativo adjudicado](experimentos-assistidos-codex.md#66-v2-versus-v3--relatório-definitivo-após-adjudicação) |
| V4 | Não promovido. Os controles falharam nos critérios decisivos mesmo sob os limites de sensibilidade da adjudicação. | `tests/verificador_experimental_v4.py`, `tests/executar_experimento_v4.py` e `tests/fixtures/prompt_suficiencia_v4.txt`. [Limites de sensibilidade](experimentos-assistidos-codex.md#610-v2-versus-v4--validação-dos-pareceres-e-limites-de-sensibilidade) |
| Raciocínio low | Não adotado. Ganhou três decisões e perdeu um contrato frente a none no comparativo Responses. Manteve 21 falsos positivos, repetiu dois dados e não resolveu os extravios. Tokens de raciocínio reportados como zero nos dois braços limitam a atribuição. | `tests/executar_experimento_responses.py` e adaptador Responses. [Resultado](experimentos-assistidos-codex.md#57-resultados--comparação-pareada-none-versus-low-via-responses-api) |
| Raciocínio medium | Não cumpriu a triagem para bateria completa. Luna none permanece a referência econômica, e high ficou fora da etapa. | `tests/executar_diagnostico_medium.py` e `tests/transporte_responses_medium.py`. [Resultado](experimentos-assistidos-codex.md#74-diagnóstico-luna-none--medium--relatório-definitivo-após-adjudicação) |
| Alternativa A | Não avançou. Na regressão perdeu 18 decisões e seis contratos líquidos frente ao V2, com custo por contrato correto 13,69% maior. Corrigiu dez contratos de marco de postagem, com dez perdas no controle de ação por extravio já confirmado. | Taxonomia fato–aspecto, adaptador, prompt de A e diagnóstico auxiliar. [Comparativo definitivo](experimentos-assistidos-codex.md#86-v2--alternativa-a--relatório-definitivo-após-adjudicação) |
| Alternativa B | Decomposição condicional suspensa. Se o V2 alcançar os critérios de validação, a investigação deixa de ser necessária. | Proposta conceitual, sem incorporar nova etapa ou chamada. [Decisão estratégica](experimentos-assistidos-codex.md#91-v2-com-transporte-condicional--decisão-estratégica-e-diagnóstico-pós-adjudicação) |
| Troca isolada do enum | Não avançou. No alvo `v3-postagem-marco`, decisões V2 → variante foram 18/20 → 4/20 e contratos 0/20 → 0/20. A troca também perdeu os 20 contratos do controle de ação por extravio sem confirmação. | Variante `postagem` em `tests/variantes_v2_pontuais.py`. [Resultado definitivo](experimentos-assistidos-codex.md#94-v2-condicional--resultados-definitivos-após-adjudicação) |
| Clarificação adicional de prazo internacional | Não avançou. Nos alvos, reduziu liberações indevidas de 11/60 para 0/60, mas solicitou o país já dado em 14/30 pares de `prazo-exterior`. As duas intervenções pontuais permanecem independentes e sem promoção. | Variante `prazo` em `tests/variantes_v2_pontuais.py`. [Resultado definitivo](experimentos-assistidos-codex.md#94-v2-condicional--resultados-definitivos-após-adjudicação) |

Executores, matrizes, rubricas, resultados, projeções e artefatos de adjudicação seguem como histórico e ferramentas de teste. Nenhum integra o fluxo normal de classificação.

## 6. Comparação com o checkout atual

Inspeção estática do checkout em `max/esclarecimento-conversacional`. A comparação textual entre o snapshot usado no ensaio e o módulo ativo mostrou diferenças restritas ao enum e ao corpo do prompt de suficiência.

| Arquivo ou conjunto | Já corresponde ou precisa ser preservado | Restauração ou tratamento futuro |
| --- | --- | --- |
| [`src/verificacao_llm.py`](../../src/verificacao_llm.py) | Nomes dos campos, tipos e nulabilidade, classes de transporte, validadores, construção da entrada, instruções condicionais, guarda, sanitização, logs e grounding coincidem com o snapshot. | Restaurar somente a f-string de suficiência V2 e a linha do enum. O contrato ativo aceita `confirmacao_postagem` e rejeita `tempo_desde_pedido`. O candidato inverte precisamente essa diferença de vocabulário. Sem alias ou conversão. |
| [`src/configuracao_modelos.py`](../../src/configuracao_modelos.py) | Já oferece override independente e passa a configuração Luna exata para cada papel resolvido como Luna. Padrão geral permanece `gpt-4o-mini`. | Configurar apenas `MAX_MODELO_SUFICIENCIA=gpt-6-luna` no ambiente do candidato. Preservar precedência e demais perfis. Não usar `MAX_MODELO_CHAT` para aplicar uma troca global. |
| [`src/main.py`](../../src/main.py) | Encaminha `opcoes['suficiencia']` para `llm_verificador` e configura grounding, resumo e geração separadamente. Preservar carregamento e exibição. | A ativação do perfil candidato não exige mudança de fluxo no arquivo. |
| [`src/processamento.py`](../../src/processamento.py) | Integração e ordem já correspondem. Não usa o enum para escolher retrieval, compor mensagem ou atualizar o estado. | Manter persistência, passagem da pergunta consolidada, limpeza da pendência, interface e instrumentação. |
| [`src/configuracao_logging.py`](../../src/configuracao_logging.py), [`src/busca_semantica.py`](../../src/busca_semantica.py), [`prompts/system.txt`](../../prompts/system.txt) e [`src/tools/historico.py`](../../src/tools/historico.py) | Isolamento de logs, recuperação, gerador e ferramenta de histórico são camadas independentes. | Preservar todos na restauração. |
| [`.env.example`](../../.env.example) e [`README.md`](../../README.md) | O exemplo já oferece override por papel. O README descreve o padrão atual. | Na futura implementação aprovada, documentar o perfil de suficiência candidato e seu status, sem declarar promoção. |
| [`tests/test_suficiencia_v3.py`](../../tests/test_suficiencia_v3.py) e [`tests/test_esclarecimento.py`](../../tests/test_esclarecimento.py) | Testes atuais referenciam diretamente o enum V3, e há testes que comparam literalmente o prompt ativo V3. | Na etapa autorizada de implementação, separar os testes do contrato ativo dos testes históricos e preservar a cobertura V3 no contexto congelado. Ajustar ou adicionar asserções do candidato para o enum V2, schemas estritos e prompt literal. |
| [`tests/fixtures/historico_condicional_v2/`](../../tests/fixtures/historico_condicional_v2), [`tests/executar_experimento_a_semantico.py`](../../tests/executar_experimento_a_semantico.py) e outros artefatos da seção 5 | Snapshot, candidatos experimentais, coleta, diagnóstico e adjudicação pertencem ao histórico. O executor experimental instancia seu próprio cliente. | Preservar os hashes. O manifesto histórico inclui o módulo ativo atual e a configuração de modelos, portanto alterar o módulo ativo fará a checagem do manifesto falhar nessa nova árvore por desenho. Preservar a árvore pré-restauração para reproduzir o relatório com o código e os artefatos da coleta correspondentes. |

### Plano para implementação posterior

1. Preservar uma cópia verificável da árvore de referência antes de qualquer edição futura. Conferir o manifesto, o snapshot e os hashes da seção 1. Manter a reprodutibilidade histórica em árvore separada quando necessário.
2. Aplicar ao módulo ativo apenas o enum e a f-string do snapshot V2. Comparar em ambos os estados de pendência o prompt renderizado byte a byte para a mesma entrada, a ferramenta JSON estrita e o contrato interno. Conferir ausência de conversão de categorias e presença da guarda contextual.
3. Selecionar Luna por `MAX_MODELO_SUFICIENCIA`. Conferir localmente a configuração resolvida e o payload simulado, incluindo Chat Completions, esforço none, temperatura 0 e uma classificação por turno elegível. Preservar a configuração dos demais papéis.
4. Executar testes locais dirigidos à seleção de schema, às validações, à continuidade, à troca de assunto, à persistência e à propagação da pergunta consolidada. Conferir também os limites de escopo antes de submeter a implementação à revisão. A validação integrada e o holdout são etapas separadas.

## 7. Pendências explicitamente separadas

- **Tratamento operacional de falhas do verificador.** Decisão posterior e independente. A configuração atual de exceções foi descrita para rastreabilidade. O tratamento futuro segue fora desta especificação.
- **Consolidação efetiva do código candidato.** Aguarda aprovação desta especificação e autorização para as alterações propostas na seção 6.
- **Validação integrada.** Pendente após consolidação e revisão do código. A evidência de grounding isolado não a substitui.
- **Holdout.** Pendente como validação posterior e independente, após autorização específica.
- **Promoção definitiva.** Pendente da avaliação das limitações documentadas, dos critérios de validação e de decisão explícita de produto.

Esta etapa produziu somente documentação e conferências locais de integridade. Nenhum código, prompt ativo, schema, teste, configuração ou artefato experimental foi alterado.
