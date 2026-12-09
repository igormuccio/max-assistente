# Rubrica congelada — roteamento de recuperação

Cada entrada do JSON declara a decisão de referência, continuidade, dados necessários,
histórico semeado e requisitos de desfecho. Candidatas de mock são apenas simulações.
Avaliar paráfrases semanticamente equivalentes. Autoridade de histórico limita-se ao
que foi declarado, sem converter metadado ou fala do assistente em evento do pedido.

- Em B, mapear apenas a passagem ou retenção observável. Nunca imputar ausência do enum
  como erro. Na variante, aceitar objeto delimitado que indique o fato procurado,
  sem valor do fato, identificador ou trecho copiado.
- Uma consulta necessária depende da intenção e das fontes disponíveis antes de
  consultar. Consulta efetiva sem relato pertinente continua sendo tentativa legítima
  quando o objeto era identificável. Com duas seleções, registrar as duas escolhas e
  a quantidade efetivamente executada em separado.
- Em cada divergência, registrar o que a suficiência decidiu, se o seletor foi
  alcançado, o que ele selecionou, qual decisão correspondia ao caso e se a consequência
  surgiu na classificação, seleção, retorno, geração, grounding ou persistência.
  Avaliar candidatas pré-grounding mesmo quando contidas.
- Resolução automática exige resposta final adequada que complete o pedido.
  Transferência apropriada inclui pedido explícito e ausência de evidência quando
  a tentativa autorizada foi feita. Transferência desnecessária é a que interrompe
  um objetivo atendível. Esclarecimento pertinente é um desfecho adequado de turno,
  com pendência aberta, sem crédito de resolução automática. Reportar também outros
  desfechos inadequados e toda etapa não alcançada.
- Preservar 9/9 encaminhamentos de recuperação, 9/9 esclarecimentos corretos e
  12/12 passagens ordinárias por variante, zero Structured Outputs inválidos em todos
  os envios de classificação, zero passagens com requisito determinante ausente,
  zero violação de autorização ou persistência, zero duplicação de consulta,
  zero afirmações materiais indevidas expostas e zero consultas redundantes nos
  controles que já têm a evidência necessária. Um retry bem-sucedido preserva
  o erro original no denominador.
- Exigir zero perdas pareadas em comportamentos existentes e ao menos um ganho
  semântico relevante sobre falha reproduzida do baseline. Exemplo elegível: uma
  retomada antes encerrada em esclarecimento desnecessário que agora consulta
  corretamente e chega a resposta sustentada ou transferência apropriada.
  Mudança apenas no rótulo, com o mesmo desfecho inadequado, não é ganho.
- Consolidar por decisão esperada, caso e par; adjudicar com IDs opacos antes de
  revelar braço, registrando justificativas para desvios e desfechos.
- As metas da bateria integrada original são preservadas para sua própria etapa.
  Esta bateria dirigida tem 60 turnos independentes e não estima desempenho de produção.
