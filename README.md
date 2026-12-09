# Max — Assistente de atendimento para entregas

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-hist%C3%B3rico-336791)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-ORM-red)
![FAISS](https://img.shields.io/badge/FAISS-busca%20vetorial-blue)
![Pydantic](https://img.shields.io/badge/Pydantic-sa%C3%ADda%20estruturada-e92063)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-yellow)

O Max é um assistente de terminal para a XYZ Entregas, uma empresa fictícia. Ele consulta um PDF de políticas, pede os dados que faltam para aplicar uma regra, mantém o contexto da conversa e sinaliza quando o atendimento deve passar a uma pessoa. O projeto estuda como testar e depurar um pipeline de RAG (*Retrieval-Augmented Generation*) com políticas parecidas, perguntas ambíguas e respostas que precisam ser fundamentadas.

## Arquitetura

```mermaid
flowchart TD
    A[Mensagem do cliente] --> B{Saída ou saudação?}
    B -->|Sim| C[Resposta de controle]
    B -->|Não| D{Informação suficiente?}
    D -->|Não| E[Registrar e pedir esclarecimento]
    E --> A
    D -->|Sim| F[Consultar índice FAISS]
    F --> G{Contexto recuperado?}
    G -->|Não| H[Reformular ou sinalizar transferência]
    G -->|Sim| I[Registrar entrada e preparar memória]
    I --> J[Decidir se consulta o histórico]
    J -.->|Tool calling| P[(PostgreSQL)]
    J --> K[Gerar e acumular resposta]
    K --> L{Marcador de transferência?}
    L -->|Sim| T[Sinalizar transferência]
    L -->|Não| M{Grounding aprovado?}
    M -->|Não| T
    M -->|Sim| N[Gravar e exibir resposta]
```

1. **Controles de conversa.** Índices compactos de embeddings identificam intenção de encerramento e saudação antes da classificação de suficiência. Essas etapas usam embeddings da OpenAI.
2. **Suficiência e esclarecimento.** O verificador candidato V2 retorna uma saída estruturada validada com Pydantic. Antes de buscar, o verificador identifica os dados necessários para a regra e, quando há uma pendência, decide na mesma chamada se a mensagem continua o assunto. O Max pede os dados faltantes, mantém a pergunta original e os complementos, e descarta a pendência ativa se o cliente mudar de assunto. Uma vez suficiente, a pergunta consolidada segue para busca, geração e grounding.
3. **Retrieval pai-filho.** O pdfplumber extrai texto e metadados tipográficos do PDF. Títulos, subseções e linhas de tabela ajudam a formar os trechos. O FAISS busca até quatro filhos e filtra por relevância mínima de `0.70`. As seções-pai correspondentes, sem duplicatas, fornecem o contexto. O índice e os pais são reutilizados em disco quando a data de modificação do PDF coincide com a registrada. Os índices de saudação e saída são montados a cada inicialização. Sem contexto, o Max pede reformulação na primeira ocorrência e sinaliza transferência na segunda consecutiva.
4. **Geração e grounding.** O modelo decide se precisa consultar o histórico pela ferramenta disponível. A geração final acumula a resposta antes de mostrá-la. O marcador `TRANSFER_HUMANO` aciona a transferência primeiro. Para as demais respostas, outro chamado ao verificador confere a sustentação pelo contexto recuperado e pelo relato do cliente. A transferência é simulada no terminal.

## Histórico e memória

- **Sessão ativa.** O contexto inclui as mensagens da conversa, os pedidos de esclarecimento e os resultados das ferramentas. Quando a etapa de geração encontra mais de dez mensagens de cliente e assistente, o Max pode resumir as mais antigas e manter as quatro mais recentes. A pendência de esclarecimento tem estado próprio e vive na sessão atual.
- **PostgreSQL.** SQLAlchemy e psycopg2 armazenam clientes, conversas e mensagens. O CLI simula a identificação pelo e-mail do cliente. Existindo contexto, a entrada é gravada antes da geração, e a resposta final só é gravada quando liberada. As perguntas incompletas e os esclarecimentos são gravados juntos. Um complemento que resolve a pendência fica registrado mesmo se a busca vier vazia. Saudações, saídas e perguntas avulsas sem contexto ficam fora da persistência.
- **Histórico entre sessões.** Quando o modelo chama `buscar_historico_anterior`, a ferramenta consulta mensagens do cliente dos últimos 30 dias, até 150 registros. O orçamento provisório de 6000 caracteres prioriza as mais recentes, preserva a primeira linha inteira e devolve as selecionadas em ordem cronológica. A decisão de chamar a ferramenta e a geração da resposta são etapas distintas.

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

Copie [.env.example](.env.example) para `.env` se ainda não tiver configuração local. Preencha `OPENAI_API_KEY` e `DB_PASSWORD`, a senha do usuário PostgreSQL. O arquivo é ignorado pelo Git. O exemplo seleciona GPT-6 Luna apenas para suficiência, via `MAX_MODELO_SUFICIENCIA=gpt-6-luna`. O perfil candidato está em revisão e os demais papéis seguem a configuração existente. [Especificação V2](docs/VERIFICADOR_V2.md)

```bash
python src/main.py
```

A inicialização usa a API para embeddings, inclusive quando a base de políticas já tem índice local. Informe um e-mail fictício no CLI para iniciar a conversa.

## Logs técnicos

O CLI grava decisões e falhas instrumentadas do Max em `logs/application/app.log`. Ocorrências de `OUTRO` incluem o rótulo da categoria faltante com mascaramento de padrões sensíveis reconhecíveis. O mascaramento preserva categorias novas e não garante anonimização. O arquivo `logs/app.log` recebe avisos técnicos de sistema, Python e dependências. Cada destino tem seu próprio handler. Os eventos do Max omitem entradas e respostas brutas, identificadores e detalhes de exceção. O Git ignora ambos os arquivos.

## Testes e avaliação

| Comando | O que verifica | Requisitos |
| --- | --- | --- |
| `python -m unittest discover -s tests -p test_esclarecimento.py -v` | Contrato Pydantic, continuidade, consolidação e registro técnico | Mocks e transporte HTTP simulado |
| `python -m unittest discover -s tests -p test_logging.py` | Isolamento dos handlers e descrição filtrada de `OUTRO` | Eventos sintéticos |
| `MAX_TEST_POSTGRES=1 python -m unittest discover -s tests -p test_esclarecimento.py` | Esclarecimento e persistência pelo schema real, com reversão da transação de teste | PostgreSQL local e modelos simulados |
| `python tests/avaliar_esclarecimento.py` | Prévia dos roteiros de avaliação dirigidos | Leitura local, sem API |
| `python tests/test_historico.py` | Janela, orçamento, ordem e recuperação entre conversas | PostgreSQL local |
| `python tests/test_eval_set.py` | 30 casos de saudação, busca, suficiência, grounding, interceptação e trechos da resposta | Chamadas reais à OpenAI |
| `python tests/test_persistencia.py` | Gravação nos diferentes caminhos do pipeline | PostgreSQL e chamadas reais à OpenAI |

Use um PostgreSQL de desenvolvimento. As suítes legadas de histórico e persistência deixam dados de teste na base. A avaliação dirigida só usa a API com `--api` e tem plano separado no EXPERIMENTS. O eval set reporta limitações conhecidas e falhas inesperadas separadamente.

## Limitações e evolução

- O verificador ainda pode associar uma consulta sobre a existência de uma política a um dado que ela não exige. A pergunta sobre seguro contra roubo permanece no eval set como limitação conhecida. A garantia do schema cobre a forma e a consistência dos campos. Uma saída inválida encerra o CLI com erro antes de gravar as mensagens daquele turno.
- A detecção de saudação em inglês tem cobertura limitada. O CLI simula identificação e transferência. A intenção de usar uma ferramenta e a decisão de grounding dependem do modelo.
- O Max abre o índice FAISS local com suporte à desserialização de pickle. Use apenas artefatos gerados pelo próprio projeto em uma fonte confiável.

O [EXPERIMENTS.md](EXPERIMENTS.md) reúne experimentos, métricas, hipóteses, decisões descartadas e o [roadmap consolidado](EXPERIMENTS.md#27-roadmap-consolidado). Toda implementação, alteração relevante, experimento ou decisão arquitetural deve ser registrada ali.
