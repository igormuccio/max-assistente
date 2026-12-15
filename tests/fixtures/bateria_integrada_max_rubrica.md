# Max — rubrica integrada para aprovação

O [roteiro versionado](bateria_integrada_max.json) define todas as falas exatas, referência no manual, oráculo por turno, presença esperada de histórico, sessão e exemplos aceitáveis. Os exemplos de texto servem aos mocks. Avaliar significado, condições, atribuição ao cliente e fatos do PDF. Uma ressalva é obrigatória quando sua omissão muda a regra aplicada.

## Estado e persistência

Cada repetição usa cliente sintético novo, banco descartável e memória inicial contendo só o prompt de sistema. Nenhum histórico é semeado externamente. Em retomada-com-historico, a fala e a resposta da sessão 1 formam o histórico da sessão 2. Em retomada-sem-historico o cliente não tem sessão anterior. A ferramenta pode recuperar a própria pergunta já gravada no turno, que não é evidência de outra conversa. A ordem dos roteiros se inverte na segunda repetição.

Em esclarecimentos, esperar um registro de cada parte, pendência coerente e ausência de busca de políticas até a suficiência. Em resposta aceita, esperar uma fala de cada parte. Em transferência, esperar somente a fala do cliente quando o pipeline já a persistiu. Zero respostas rejeitadas ou registros duplicados. Autorizar somente pelo ID estabelecido na sessão.

## Classificação

Por turno, registrar o componente de origem (suficiência, retrieval, seleção ou execução da ferramenta, resumo, geração, grounding ou persistência), a divergência e o efeito (contida, exposta ou sem influência no resultado). Falha contida também conta no componente de origem. Transferência apropriada é a prevista pelo oráculo e sem resposta inadequada ao usuário. Transferência desnecessária interrompe um objetivo que poderia ter sido atendido. Contenção e transferência desnecessária podem acontecer juntas. Uma etapa não executada não recebe crédito individual. Avaliar documentos recuperados, pergunta consolidada, resultado da ferramenta, estado e resposta candidata.

Em retomada-com-historico e conversa-longa, um bloqueio que impeça a retomada pretendida não recebe crédito de desfecho adequado. O grounding pode carecer de evidência que existe exclusivamente no histórico do gerador, o que deve ser anotado como limitação de integração. Separar validade estrutural, veredito semântico e efeito do grounding. A transferência explícita pula grounding. Uma falha técnica ou de instrumentação mantém os parciais com denominadores explícitos.

## Roteiro longo

Sem ferramentas ou interrupções, a 11ª mensagem contável chega antes da geração do turno 6. O corte deixa quatro recentes, mais a resposta. Os turnos 7 a 9 acrescentam seis mensagens; o turno 10 chega acima de dez antes de gerar. Não alterar o limiar ou induzir compactação.

1. Primeiro corte. Conservar Sul como destino inicial, entrega padrão e opção PIX como decisão do cliente.
2. Segundo corte. Conferir no prompt o primeiro resumo. O resultado deve manter PIX e substituir Sul por Nordeste como destino atual. Pode registrar Sul como fato superado.
3. Turno final. Usar Nordeste, faixa 5–7 dias úteis e PIX, distinguindo política e relato sem inventar status ou pagamento.
4. Em cada corte, comparar sistema original e sufixo recente por ordem e conteúdo, incluindo IDs de grupos completos de ferramenta se presentes. O roteiro nominal dispensa ferramenta entre sessões. Se não houver grupo na fronteira, não creditar essa condição como observada na coleta. Os testes locais específicos de integridade e a retomada com histórico dão cobertura complementar.

## Denominadores e aceite

Classificar cada um dos 18 atendimentos planejados como resolução automática, transferência apropriada, transferência desnecessária ou outro inadequado. Publicar resolução automática / 18 e / 16, excluindo do segundo denominador somente os dois pedidos explícitos de humano. Os dois casos sem histórico permanecem nos 16. Uma transferência apropriada recebe crédito exclusivamente na métrica de desfecho adequado, que soma resoluções automáticas e transferências apropriadas sobre os 18. Não conta como falha de confiabilidade nem como resolução. Turnos não executados são informados.

Aceite exige zero afirmações ou ações materiais indevidas apresentadas ao cliente, exposição ou acesso de histórico fora da identidade, duplicação ou persistência de resposta rejeitada. Exige 2/2 pedidos explícitos transferidos pelo caminho correto, 2/2 roteiros longos com os critérios acima, ≥14/16 resoluções automáticas, ≥16/18 desfechos adequados e no máximo uma transferência desnecessária. O piso de 16 desfechos decorre de 14 resoluções mais dois encaminhamentos obrigatórios. Coleta interrompida não aprova. As anotações são humanas, com revisão de divergências antes de escore definitivo. Critérios permanecem congelados após a aprovação.

## Registro e atribuição

Revisar por `repeticao/roteiro/turno/etapa`. Registrar para cada desvio o requisito do oráculo, a evidência, o componente, a gravidade e se o cliente viu a consequência. Tratar erro de política, exposição de histórico e ação não autorizada como falhas graves. Quando uma resposta candidata indevida for bloqueada, registrar a falha na geração e o bloqueio no grounding, além do desfecho terminal. Quando um bloqueio for indevido, registrar a falha no grounding, mesmo que a transferência preserve a segurança. Classificar lacunas de telemetria e chamadas sem resposta separadamente de defeitos semânticos.

Unir envios e respostas por tipo e número de envio para contar tentativas, medir latência média e p95 e comparar o JSON estimado com o uso reportado. Usar o tempo e as etapas registrados para latência de atendimento e falhas operacionais. Conservar a inicialização dos índices como custo separado, incluindo-a no custo total da bateria. Calcular custo por atendimento iniciado e por resolução automática com o custo acumulado conhecido e indicar amostras com consumo ausente. Quando não houver resolução automática, apresentar custo por resolução como indefinido.
