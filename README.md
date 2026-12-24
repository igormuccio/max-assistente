# Max — Assistente de atendimento para entregas

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--6_Luna-black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-hist%C3%B3rico-336791)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-ORM-red)
![FAISS](https://img.shields.io/badge/FAISS-busca%20vetorial-blue)
![Pydantic](https://img.shields.io/badge/Pydantic-sa%C3%ADda%20estruturada-e92063)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-yellow)

O Max é um assistente de terminal para a XYZ Entregas, uma empresa fictícia. Ele consulta um PDF de políticas, pede os dados que faltam para aplicar uma regra, mantém o contexto da conversa e sinaliza quando o atendimento deve passar a uma pessoa. O projeto estuda como testar e depurar um pipeline de RAG (*Retrieval-Augmented Generation*) com políticas parecidas, perguntas ambíguas e respostas que precisam ser fundamentadas.

## Arquitetura e fluxo padrão (V2)

```mermaid
flowchart TD
    A[Mensagem do cliente] --> B{Saída ou saudação?}
    B -->|Sim| C[Resposta de controle]
    B -->|Não| V{Identidade consistente?}
    V -->|Não| T
    D -->|Falha operacional| T
    V -->|Sim| D{Informação suficiente?}
    D -->|Não| E[Registrar e pedir esclarecimento]
    E --> A
    D -->|Sim| F[Consultar índice FAISS]
    F --> G{Contexto recuperado?}
    G -->|Não| H[Reformular ou sinalizar transferência]
    G -->|Sim| I[Registrar entrada e preparar memória]
    I --> J[Decidir se consulta o histórico]
    J -->|Consultar| P[(PostgreSQL)]
    P --> K
    J -->|Sem consulta| K[Gerar e acumular resposta]
    K --> L{Marcador de transferência?}
    L -->|Sim| T[Sinalizar transferência]
    L -->|Não| M{Grounding aprovado?}
    M -->|Não| T
    M -->|Sim| N[Gravar e exibir resposta]
```

1. **Controles de conversa.** Índices compactos de embeddings identificam intenção de encerramento e saudação antes da classificação de suficiência. Ambos usam embeddings da OpenAI e limiar de 0,85. Para as demais entradas, o Max valida a identidade da sessão antes de avaliar a suficiência.
2. **Suficiência e esclarecimento.** O verificador V2 retorna uma saída estruturada validada com Pydantic. Antes de buscar, o verificador identifica os dados necessários para a regra e, quando há uma pendência, decide na mesma chamada se a mensagem continua o assunto. O Max pede os dados faltantes, mantém a pergunta original e os complementos, e descarta a pendência ativa se o cliente mudar de assunto. Uma vez suficiente, a pergunta consolidada segue para busca, geração e grounding.
3. **Retrieval pai-filho.** O pdfplumber extrai texto e metadados tipográficos do PDF. Títulos, subseções e linhas de tabela ajudam a formar os trechos. O FAISS busca até quatro filhos e filtra por relevância mínima de `0.70`. As seções-pai correspondentes, sem duplicatas, fornecem o contexto. O índice e os pais são reutilizados em disco quando a data de modificação do PDF coincide com a registrada. Os índices de saudação e saída são montados a cada inicialização. Sem contexto, o Max pede reformulação na primeira ocorrência e sinaliza transferência na segunda busca vazia. Uma busca com contexto zera o contador.
4. **Geração e grounding.** O modelo decide se precisa consultar o histórico pela ferramenta disponível. A geração final acumula a resposta antes de mostrá-la. O marcador `TRANSFER_HUMANO` aciona a transferência primeiro. Para as demais respostas, o grounding recebe a pergunta consolidada, os documentos recuperados e a resposta candidata. Só uma resposta aprovada é exibida e gravada. A transferência é simulada no terminal.

### Contratos de saída

A **suficiência** usa saída estruturada (*structured output*) via `function_calling` com `strict=True`. O Pydantic valida `informacao_suficiente`, `dados_faltantes`, `descricao_outro` e `mensagem_esclarecimento`. Com pendência, exige também o booleano `continua_assunto_anterior`. Categorias repetidas são inválidas. A descrição é obrigatória e exclusiva de `OUTRO`. Uma decisão de insuficiência exige dados faltantes e uma mensagem de esclarecimento. A validação de formato e coerência interna não garante a decisão correta.

O **grounding** usa texto em duas linhas, com raciocínio e veredito sobre a presença de afirmações sem fundamento. Só libera `Veredito: NÃO` com formato válido e término normal (`stop`). Reprovação, formato inválido ou término anormal levam à transferência simulada.

## Histórico e memória

- **Sessão ativa.** Cada execução abre uma conversa. O contexto inclui as mensagens da conversa, os pedidos de esclarecimento e os resultados das ferramentas. Quando a etapa de geração encontra mais de dez mensagens de cliente e assistente, o Max tenta resumir as antigas, incorporando o resumo anterior e preservando a instrução de sistema, as quatro mensagens mais recentes e os grupos de chamadas de ferramenta. O resumo tem limite de 768 tokens. Em caso de falha, o Max conserva a memória original. Se a entrada estimada exceder 12.288 tokens na decisão de ferramentas ou na geração, o Max encaminha o atendimento. A pendência de esclarecimento tem estado próprio e vive na sessão atual.
- **PostgreSQL.** SQLAlchemy e psycopg2 armazenam clientes, conversas e mensagens. O CLI simula a identificação pelo e-mail do cliente, sem autenticação real. Existindo contexto, a entrada é gravada antes da geração, e a resposta final só é gravada quando liberada. As perguntas incompletas e os esclarecimentos são gravados juntos. Um complemento que resolve a pendência fica registrado mesmo se a busca vier vazia. Saudações, saídas e perguntas avulsas sem contexto ficam fora da persistência.
- **Identidade e histórico.** O ID do cliente deve ser um inteiro positivo e coincidir com o proprietário da conversa. Uma divergência aciona a transferência. Quando o modelo solicita `buscar_historico_anterior`, a aplicação injeta o ID validado e ignora qualquer ID sugerido pelo modelo. A consulta inclui até 150 mensagens de ambos os interlocutores dos últimos 30 dias, inclusive da conversa atual. O orçamento provisório de 6000 caracteres prioriza as mais recentes, preserva a primeira linha inteira e devolve as selecionadas em ordem cronológica. A decisão de chamar a ferramenta e a geração da resposta são etapas distintas.

## Modo experimental B

Ative com `python src/main.py --experimental-b`. O modo B mantém a decisão binária de suficiência e a busca pela pergunta consolidada. As diferenças estão na entrada e no uso do contexto.

- **Entrada.** Após validar a identidade, o [classificador](src/classificador_entrada.py) recebe a mensagem atual e a última fala registrada na conversa, quando disponível. Pode saudar sem limpar a pendência, transferir ou prosseguir para o filtro de saída. Substitui o índice de saudação. Uma falha operacional pode levar à transferência por contingência, distinta de um pedido confirmado. Ambas encerram o turno antes da suficiência.
- **Contexto.** A suficiência recebe um [recorte](src/contexto_experimental.py) de até 16 falas originais do cliente na conversa atual, limitado a 600 tokens adicionais. Esse recorte não é anexado à busca vetorial. A geração recebe apoio temporário e instruções para associar relatos. Se a ferramenta for chamada, a projeção do histórico exclui a inserção corrente e evita repetir falas já projetadas.
- **Grounding.** O mesmo verificador pode receber documentos, falas e histórico autorizado identificados por origem, com até 1.000 tokens adicionais de evidências. O Max verifica o orçamento antes e depois da geração.

## Estrutura

| Caminho | Responsabilidade |
| --- | --- |
| [src/main.py](src/main.py) | CLI, configuração de logging e sessão de conversa |
| [src/processamento.py](src/processamento.py) | Orquestração do turno, esclarecimento, gravação, geração e transferência |
| [src/verificacao_llm.py](src/verificacao_llm.py) | Contrato de suficiência, continuidade e verificação de grounding |
| [src/extracao_pdf.py](src/extracao_pdf.py), [src/inicializacao.py](src/inicializacao.py), [src/busca_semantica.py](src/busca_semantica.py) | Extração estrutural, índices FAISS, recuperação e detecção de controles |
| [src/memoria_sessao.py](src/memoria_sessao.py) | Resumo progressivo e janela de mensagens da sessão |
| [src/db/](src/db/), [src/tools/](src/tools/) | Schema, modelos, sessões SQLAlchemy e ferramenta de histórico |
| [data/](data/), [prompts/](prompts/) | PDF de políticas e instruções do assistente. O arquivo de políticas em texto vem da versão anterior |
| [tests/](tests/) | Testes locais, avaliação com modelos e scripts de diagnóstico |

## Instalação e execução

Use Python 3.12 ou superior, PostgreSQL acessível em `localhost:5432` e uma chave da API da OpenAI com acesso ao modelo de chat e embeddings. Os comandos abaixo usam Bash e devem ser executados na raiz do projeto.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Configure a base local uma vez. O código usa o banco `max_db` e o usuário `postgres`. Execute o segundo comando após criar o banco, em um schema ainda vazio.

```bash
psql -h localhost -U postgres -c 'CREATE DATABASE max_db;'
psql -h localhost -U postgres -d max_db -v ON_ERROR_STOP=1 -f src/db/schema.sql
```

Copie [.env.example](.env.example) para `.env` se ainda não tiver configuração local. Preencha `OPENAI_API_KEY` e `DB_PASSWORD`, a senha do usuário PostgreSQL. O arquivo é ignorado pelo Git. A contagem local de tokens usa o vocabulário `o200k_base` do tiktoken, que pode exigir download no primeiro uso.

### Modelos e execução

[GPT-6 Luna é o padrão](src/configuracao_modelos.py) para geração, suficiência, grounding e resumo. O perfil `gpt-6-luna` usa Chat Completions com `reasoning_effort="none"`. Geração e decisão de ferramentas compartilham o modelo com temperatura 0,3. Os demais papéis usam temperatura zero.

- `MAX_MODELO_CHAT` substitui a base. `MAX_MODELO_GERACAO`, `MAX_MODELO_SUFICIENCIA`, `MAX_MODELO_GROUNDING` e `MAX_MODELO_RESUMO` têm precedência em seus respectivos papéis. Os embeddings usam `OpenAIEmbeddings` separadamente.
- `MAX_TIMEOUT_SUFICIENCIA` define o timeout de I/O por tentativa (padrão de 10 segundos, valor positivo e finito). O cliente de suficiência tem repetições automáticas desativadas. A [política operacional](src/suficiencia_operacional.py) permite até uma nova tentativa em falhas elegíveis. Sem classificação válida, o Max sinaliza transferência e encerra a sessão sem gravar as mensagens desse turno.

Para iniciar o V2 padrão, execute na raiz do projeto.

```bash
python src/main.py
```

A inicialização usa a API para embeddings, inclusive quando a base de políticas já tem índice local. Informe um e-mail fictício no CLI para iniciar a conversa.

## Logs técnicos

O CLI grava decisões e falhas instrumentadas do Max em `logs/application/app.log`. Ocorrências de `OUTRO` incluem o rótulo da categoria faltante com mascaramento de padrões sensíveis reconhecíveis. O mascaramento preserva categorias novas e não garante anonimização. O arquivo `logs/app.log` recebe avisos técnicos de sistema, Python e dependências. Cada destino tem seu próprio handler. Os eventos do Max omitem entradas e respostas brutas, identificadores e detalhes de exceção. O Git ignora ambos os arquivos.

## Testes e avaliação

Use Bash na raiz com o ambiente virtual ativo. Para os testes que importam módulos diretamente de `src`, execute `export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"`.

### Verificações sem chamadas à API

| Comando | O que verifica | Requisitos |
| --- | --- | --- |
| `python -m unittest discover -s tests -p test_esclarecimento.py -v` | Contrato Pydantic, continuidade, consolidação e registro técnico | Mocks e transporte HTTP simulado |
| `python -m unittest discover -s tests -p test_logging.py` | Isolamento dos handlers e descrição filtrada de `OUTRO` | Eventos sintéticos |
| `python -m unittest discover -s tests -p test_perfil_luna.py` | Configuração dos modelos e compatibilidade simulada | Mocks |
| `python -m unittest discover -s tests -p test_classificador_entrada.py` | Classificador do modo B | Simulações locais |
| `MAX_TEST_POSTGRES=1 python -m unittest discover -s tests -p test_esclarecimento.py` | Esclarecimento e persistência pelo schema real, com reversão da transação de teste | PostgreSQL local e modelos simulados |
| `python tests/avaliar_esclarecimento.py` | Prévia dos roteiros de avaliação dirigidos | Leitura local, sem API |
| `python tests/test_historico.py` | Janela, orçamento, ordem e recuperação entre conversas | PostgreSQL local |

### Avaliações opcionais com chamadas reais

Estes scripts legados fixam `gpt-4o-mini` e podem gerar custos. Seus resultados não validam o perfil Luna do CLI.

| Comando | O que verifica | Requisitos |
| --- | --- | --- |
| `python tests/test_eval_set.py` | 30 casos de saudação, busca, suficiência, grounding, interceptação e trechos da resposta | Chamadas reais à OpenAI |
| `python tests/test_persistencia.py` | Gravação nos diferentes caminhos do pipeline | PostgreSQL e chamadas reais à OpenAI |

Use um PostgreSQL de desenvolvimento. As suítes legadas de histórico e persistência deixam dados de teste na base. A avaliação dirigida só usa a API com `--api` e tem plano separado em [docs/arquivo/experimentos-assistidos-codex.md](docs/arquivo/experimentos-assistidos-codex.md#21-avaliação-com-o-modelo-real). O eval set reporta limitações conhecidas e falhas inesperadas separadamente.

## Limitações e evolução

- O verificador ainda pode associar uma consulta sobre a existência de uma política a um dado que ela não exige. A pergunta sobre seguro contra roubo permanece no eval set como limitação conhecida.
- O Max pode perder a continuidade, omitir consultas ao histórico ou associar um relato ao pedido errado. O grounding pode liberar respostas com omissões relevantes, inclusive financeiras. Os experimentos não estimam a confiabilidade em produção.
- A detecção de saudação em inglês tem cobertura limitada. O CLI simula identificação e transferência. A intenção de usar uma ferramenta e a decisão de grounding dependem do modelo.
- O Max abre o índice FAISS local com suporte à desserialização de pickle. Use apenas artefatos gerados pelo próprio projeto em uma fonte confiável.

Entre os próximos passos em avaliação estão políticas estruturadas no RAG, verificação de omissões, testes multilíngues e de resiliência, autenticação real e uma interface web. A [especificação do candidato V2](docs/arquivo/verificador-v2.md) registra a proposta histórica. A [consolidação técnica](docs/arquivo/experimentos-assistidos-codex.md#23-consolidação-técnica-final-da-fase-de-desenvolvimento) e a [atualização dos modelos](docs/arquivo/experimentos-assistidos-codex.md#24-consolidação-do-modelo-padrão-e-portabilidade) documentam as decisões posteriores.

O [roadmap consolidado](docs/arquivo/experimentos-assistidos-codex.md#22-roadmap-consolidado) está no registro da fase assistida, e o [EXPERIMENTS.md](EXPERIMENTS.md) reúne experimentos, métricas, hipóteses e decisões descartadas. Toda implementação, alteração relevante, experimento ou decisão arquitetural deve ser registrada ali.