# Gabarito V3.0

A [matriz de regressão V3](fixtures/regressao_suficiencia_v3.json) conserva as 24 entradas e pendências de V2. Os [seis controles V3](fixtures/controles_suficiencia_v3.json) formam bloco próprio. A lista vazia indica suficiência. Listas não vazias são alternativas de primeiro esclarecimento. A [rubrica](rubrica_suficiencia_v3.py) avalia por metadados do turno. A [proposta aprovada](../EXPERIMENTS.md#v30-proposta--prompt-avaliação-e-migração-do-contrato) fundamenta as mudanças.

| Turno | V2 | V3 |
| --- | --- | --- |
| composta-extravio 1 | tipo de destino | Suficiente para orientação condicional |
| extravio-nacional-ou-internacional 1 | tipo de destino | Suficiente para orientação condicional |
| atraso-sem-dados 1 | região, OUTRO de postagem ou ambos | região, confirmação de postagem ou ambos |
| atraso-com-dados 1 | OUTRO de postagem | confirmação de postagem |
| outro-postagem-positiva 1 | OUTRO de postagem | confirmação de postagem |
| complementos 1 | tipo de destino | tipo de destino. A mensagem pode antecipar região no ramo nacional, país no internacional ou ambos com condições explícitas |
| extravio-internacional-concessao 1 | OUTRO de confirmação formal da transportadora | Igual |

Os demais turnos mantêm expectativas V2. O contexto internacional continua necessário para a alternativa insuficiente em continuidade ambígua. Por expectativa, a mensagem pede os dados imediatos do contrato e pode mencionar requisitos adicionais apenas sob condição explícita, quando a política e a matriz autorizam o ramo e o dado ainda não foi informado. A categoria de compra é apenas um sinal de redundância da avaliação.

| Controle | Decisão esperada |
| --- | --- |
| v3-orientacao-extravio | Suficiente para orientação em dois ramos |
| v3-elegibilidade-extravio-rota | Insuficiente. Tipo de destino. Pode antecipar confirmação formal sob condição internacional |
| v3-acao-extravio-sem-confirmacao | Insuficiente. OUTRO para confirmação formal |
| v3-acao-extravio-com-confirmacao | Suficiente para encaminhar, sem executar a ação |
| v3-orientacao-postagem | Suficiente para explicar o marco da política |
| v3-postagem-marco | Insuficiente. Confirmação de postagem, perguntando pelo marco já que a existência está estabelecida |

A rubrica automatizada sinaliza mensagens fora da sua cobertura para revisão textual. Antes da coleta, congelar critérios e a adjudicação cega, com acesso controlado apenas a evidência sanitizada. As métricas publicadas das versões anteriores ficam preservadas.
