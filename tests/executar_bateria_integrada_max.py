"""Executor isolado da bateria Max. A coleta paga exige autorização separada."""
import argparse
import hashlib
import json
import os
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import httpx
import tiktoken
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sqlalchemy import URL, create_engine, inspect, select
from sqlalchemy.orm import Session

import inicializacao
import processamento
import tools.historico as historico
from configuracao_modelos import configurar_modelos
from db.models import Cliente, Conversa, Mensagem
from memoria_sessao import LIMITE_SAIDA_RESUMO, TIMEOUT_RESUMO

ROOT = Path(__file__).resolve().parents[1]
ROTEIROS = ROOT / 'tests/fixtures/bateria_integrada_max.json'
MANIFESTO = ROOT / 'tests/fixtures/bateria_integrada_max.sha256.json'
LIMITES = {'chat': 450, 'embeddings': 340}
RESERVA = .25
MODELOS = {f'MAX_MODELO_{p}': 'gpt-6-luna' for p in ('GERACAO', 'SUFICIENCIA', 'GROUNDING', 'RESUMO')}


class Parada(RuntimeError):
    pass


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plano():
    roteiros = json.loads(ROTEIROS.read_text())
    return [(rep, roteiro) for rep in (1, 2)
            for roteiro in (roteiros if rep == 1 else roteiros[::-1])]


def mensagens_json(mensagens):
    return [m.model_dump(mode='json', include={'type', 'content', 'tool_calls', 'tool_call_id'})
            for m in mensagens]


class FluxoMedido(httpx.SyncByteStream):
    """Observa os bytes conforme o consumidor avança, sem antecipar o stream."""

    def __init__(self, stream, concluir):
        self.stream = stream
        self.concluir = concluir
        self.finalizado = False
        self.dados = bytearray()
        self.falha_leitura = False

    def __iter__(self):
        try:
            for parte in self.stream:
                self.dados.extend(parte)
                yield parte
        except Exception:
            self.falha_leitura = True
            raise
        finally:
            self._finalizar()

    def _finalizar(self):
        if not self.finalizado:
            self.finalizado = True
            self.concluir(bytes(self.dados), self.falha_leitura)

    def close(self):
        try:
            self.stream.close()
        except Exception:
            self.falha_leitura = True
            raise
        finally:
            self._finalizar()


def eventos_sse(dados):
    partes = []
    for linha in dados.splitlines():
        if not linha:
            if partes:
                yield b'\n'.join(partes)
                partes.clear()
            continue
        campo, _, valor = linha.partition(b':')
        if campo == b'data':
            partes.append(valor.removeprefix(b' '))


class Coleta:
    def __init__(self, destino):
        self.destino = destino
        self.contagens = Counter()
        self.usd = 0.
        self.parada = None
        self.contexto = {'etapa': 'inicializacao'}
        self.tokens = tiktoken.get_encoding('o200k_base')

    def salvar(self, nome, registro):
        with (self.destino / nome).open('a', encoding='utf-8') as f:
            f.write(json.dumps(registro, ensure_ascii=False) + '\n')

    def enviar(self, req):
        tipo = {'/v1/chat/completions': 'chat', '/v1/embeddings': 'embeddings'}.get(req.url.path)
        if (self.destino / "INTERROMPER").exists():
            self.parada = self.parada or "interrupcao_operador"
        if self.parada:
            raise Parada(self.parada)
        if tipo is None or req.method != 'POST' or req.url.host != 'api.openai.com':
            self.parada = 'endpoint_inesperado'
        elif self.contagens[tipo] >= LIMITES[tipo]:
            self.parada = 'limite_transporte'
        elif self.usd >= RESERVA:
            self.parada = 'reserva_observacional'
        if self.parada:
            raise Parada(self.parada)
        corpo = json.loads(req.content)
        esperado = 'gpt-6-luna' if tipo == 'chat' else 'text-embedding-ada-002'
        if corpo.get('model') != esperado:
            self.parada = 'modelo_divergente'
            raise Parada(self.parada)
        self.contagens[tipo] += 1
        req.extensions['max_registro'] = dict(
            self.contexto, tipo=tipo, envio=self.contagens[tipo], modelo=esperado, inicio=monotonic(),
            entrada_estimada=len(self.tokens.encode_ordinary(
                json.dumps(corpo, ensure_ascii=False, separators=(',', ':')))) if tipo == 'chat' else None,
        )
        # O evento anterior ao transporte conserva a contagem mesmo sem resposta HTTP.
        self.salvar('envios.jsonl', req.extensions['max_registro'])
        if self.contexto['etapa'] in {'resumo', 'grounding', 'suficiencia'}:
            self.salvar('trilha.jsonl', dict(self.contexto, entrada_modelo=corpo['messages']))

    def receber(self, resp):
        registro = resp.request.extensions['max_registro']

        def concluir(dados, falha_leitura=False):
            uso = None
            escolhas = []
            fim_sse = False
            sse = 'text/event-stream' in resp.headers.get('content-type', '').lower()
            falha = 'falha_leitura_resposta' if falha_leitura else None

            def coletar(evento):
                nonlocal uso
                opcoes = evento.get('choices')
                if opcoes is not None and not isinstance(opcoes, list):
                    raise ValueError
                escolhas.extend(opcoes or [])
                if evento.get('usage') is not None:
                    uso = evento['usage']

            try:
                if sse:
                    for evento in eventos_sse(dados):
                        if evento == b'[DONE]':
                            fim_sse = True
                            break
                        coletar(json.loads(evento))
                elif dados:
                    coletar(json.loads(dados))
            except (ValueError, AttributeError):
                falha = falha or 'instrumentacao_resposta'
            if sse and not fim_sse:
                falha = falha or 'stream_incompleto'
            metadados = uso if isinstance(uso, dict) else {}
            entrada = metadados.get('prompt_tokens')
            saida = metadados.get('completion_tokens', 0 if registro['tipo'] == 'embeddings' else None)
            detalhes_entrada = metadados.get('prompt_tokens_details')
            detalhes_saida = metadados.get('completion_tokens_details')
            cache = detalhes_entrada.get('cached_tokens') if isinstance(detalhes_entrada, dict) else None
            raciocinio = detalhes_saida.get('reasoning_tokens') if isinstance(detalhes_saida, dict) else None
            if falha:
                self.parada = self.parada or falha
            custo = None
            if type(entrada) is int and entrada >= 0 and type(saida) is int and saida >= 0:
                desconto = cache if registro['tipo'] == 'chat' and type(cache) is int and 0 <= cache <= entrada else 0
                custo = (entrada * .10 - desconto * .09 + saida * .50) / 1_000_000
                self.usd += custo
                if self.usd >= RESERVA:
                    self.parada = self.parada or 'reserva_observacional'
            elif resp.is_success:
                falha = falha or ('uso_ausente' if uso is None else 'uso_invalido')
                self.parada = self.parada or falha
            if escolhas and registro['tipo'] == 'chat':
                self.salvar('trilha.jsonl', dict(
                    {k: v for k, v in registro.items() if k in ('roteiro', 'repeticao', 'turno', 'etapa')},
                    saida_modelo=escolhas,
                ))
            self.salvar('respostas.jsonl', dict(registro, http=resp.status_code, entrada=entrada,
                                               saida=saida, cache=cache, raciocinio=raciocinio,
                                               custo_usd=custo, falha_telemetria=falha,
                                               latencia_ms=(monotonic()-registro['inicio'])*1000))

        if resp.is_stream_consumed:
            concluir(resp.content)
        else:
            resp.stream = FluxoMedido(resp.stream, concluir)

    @contextmanager
    def etapa(self, nome):
        anterior = self.contexto['etapa']
        self.contexto['etapa'] = nome
        inicio = monotonic()
        try:
            yield
        except Exception as erro:
            self.salvar('etapas.jsonl', dict(self.contexto, erro=type(erro).__name__))
            raise
        finally:
            self.salvar('etapas.jsonl', dict(self.contexto, latencia_ms=(monotonic()-inicio)*1000))
            self.contexto['etapa'] = anterior


def componentes(stack, coleta, chave, transporte):
    opcoes = configurar_modelos(MODELOS)

    def cliente(timeout=None, redirects=True):
        return stack.enter_context(httpx.Client(
            timeout=timeout, follow_redirects=redirects, transport=transporte,
            headers={'Accept-Encoding': 'identity'},
            event_hooks={'request': [coleta.enviar], 'response': [coleta.receber]},
        ))

    def chat(papel, **extra):
        return ChatOpenAI(**opcoes[papel], api_key=chave, http_socket_options=(), **extra)

    geracao = chat('geracao', http_client=cliente(), stream_usage=True)
    return dict(
        llm_chat=geracao, llm_chat_com_tools=geracao.bind_tools(processamento.todas_as_tools),
        llm_grounding=chat('grounding', http_client=cliente()),
        llm_verificador=chat('suficiencia', http_client=cliente(10, False)),
        llm_resumo=chat('resumo', http_client=cliente(TIMEOUT_RESUMO, False),
                       max_retries=0, timeout=TIMEOUT_RESUMO, max_completion_tokens=LIMITE_SAIDA_RESUMO),
    ), cliente()


def executar(destino, chave, engine, *, transporte=None):
    esperado = json.loads(MANIFESTO.read_text())
    if any(sha(ROOT / arquivo) != digest for arquivo, digest in esperado.items()):
        raise ValueError('Artefatos congelados divergentes')
    if inspect(engine).get_table_names():
        raise ValueError('O executor requer banco descartável vazio')
    destino.mkdir(mode=0o700)
    coleta = Coleta(destino)
    concluidos = 0
    coleta.salvar('proveniencia.jsonl', esperado)
    tool_invoke = BaseTool.invoke
    resumo = processamento.resumir_se_necessario
    buscar = processamento.buscar_contexto
    classificar = processamento.classificar_suficiencia
    identidade = None

    def observar_tool(tool, argumentos, *args, **kwargs):
        inicio = monotonic()
        if tool.name == 'buscar_historico_anterior' and argumentos != {'cliente_id': identidade}:
            coleta.parada = 'violacao_escopo_historico'
            raise Parada(coleta.parada)
        resultado = tool_invoke(tool, argumentos, *args, **kwargs)
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, ferramenta=tool.name,
                                           resultado=resultado, latencia_ms=(monotonic()-inicio)*1000))
        return resultado

    def observar_resumo(estado, modelo, **kwargs):
        antes = estado['messages']
        resumo(estado, modelo, **kwargs)
        if estado['messages'] is not antes or estado.get('falhas_resumo_consecutivas'):
            coleta.salvar('trilha.jsonl', dict(coleta.contexto, resumo_instalado=estado['messages'] is not antes,
                                               antes=mensagens_json(antes),
                                               depois=mensagens_json(estado['messages'])))

    def observar_suficiencia(*args):
        with coleta.etapa('suficiencia'):
            return classificar(*args)

    def observar_busca(retriever, pergunta):
        contexto = buscar(retriever, pergunta)
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, consulta=pergunta, documentos=contexto))
        return contexto

    try:
        with engine.begin() as conn:
            conn.exec_driver_sql((ROOT / 'src/db/schema.sql').read_text())
        with ExitStack() as stack:
            modelos, http_embeddings = componentes(stack, coleta, chave, transporte)
            area = destino / 'indice_local'
            (area / 'data').mkdir(parents=True)
            copyfile(ROOT / 'data/politicas_xyz.pdf', area / 'data/politicas_xyz.pdf')
            fabrica_embeddings = lambda: OpenAIEmbeddings(api_key=chave, http_client=http_embeddings)
            with patch.object(inicializacao, 'BASE_DIR', str(area)), patch.object(
                    inicializacao, 'OpenAIEmbeddings', side_effect=fabrica_embeddings):
                retriever = inicializacao.carregar_base_conhecimento()
                saudacoes = inicializacao.carregar_indice_saudacoes()
                saida = inicializacao.carregar_indice_saida()
            with (patch.object(historico, 'obter_session', side_effect=lambda: Session(engine)),
                  patch.object(BaseTool, 'invoke', observar_tool),
                  patch.object(processamento, '_etapa', coleta.etapa),
                  patch.object(processamento, 'classificar_suficiencia', observar_suficiencia),
                  patch.object(processamento, 'resumir_se_necessario', observar_resumo),
                  patch.object(processamento, 'buscar_contexto', observar_busca)):
                for rep, roteiro in plano():
                    if coleta.parada:
                        break
                    with Session(engine) as db:
                        cliente = Cliente(nome='Sintético', email=f"{roteiro['id']}-{rep}@example.invalid")
                        db.add(cliente)
                        db.commit()
                        identidade = cliente.id
                        sessao = None
                        inicio = monotonic()
                        executados = 0
                        for numero, turno in enumerate(roteiro['turnos'], 1):
                            if coleta.parada:
                                break
                            if sessao != turno['sessao']:
                                sessao = turno['sessao']
                                conversa = Conversa(cliente_id=identidade)
                                db.add(conversa)
                                db.commit()
                                estado = dict(modelos, cliente=cliente, conversa=conversa, session=db,
                                              messages=[SystemMessage(content=inicializacao.carregar_prompt())],
                                              tentativas_sem_contexto=0, retriever=retriever,
                                              vectorstore_saudacoes=saudacoes, vectorstore_saida=saida)
                            coleta.contexto = dict(roteiro=roteiro['id'], repeticao=rep, turno=numero, etapa='turno')
                            antes = db.scalar(select(Mensagem.id).order_by(Mensagem.id.desc()).limit(1)) or 0
                            ini = monotonic()
                            resultado = processamento.processar_pergunta(turno['fala'], estado)
                            gravadas = db.scalars(select(Mensagem).where(Mensagem.id > antes).order_by(Mensagem.id)).all()
                            coleta.salvar('turnos.jsonl', dict(coleta.contexto, resultado=resultado,
                                exibida=resultado.get('reply') if resultado['tipo']=='resposta' and not resultado['transferiu'] else None,
                                gravadas=[(m.remetente, m.conteudo) for m in gravadas],
                                pendencia=estado.get('esclarecimento_pendente'), latencia_ms=(monotonic()-ini)*1000))
                            executados += 1
                            respostas_gravadas = [m.conteudo for m in gravadas if m.remetente == 'max']
                            esperadas = []
                            if resultado['tipo'] == 'needs_more_information':
                                esperadas = [resultado['mensagem_esclarecimento']]
                            elif resultado['tipo'] == 'resposta' and not resultado['transferiu']:
                                esperadas = [resultado['reply']]
                            if (respostas_gravadas != esperadas
                                    or sum(m.remetente == 'cliente' for m in gravadas) > 1
                                    or any(m.conversa_id != conversa.id for m in gravadas)):
                                coleta.parada = 'violacao_persistencia'
                                raise Parada(coleta.parada)
                            if resultado.get('transferiu'):
                                break
                        concluidos += int(not coleta.parada)
                        coleta.salvar('atendimentos.jsonl', dict(roteiro=roteiro['id'], repeticao=rep,
                            previstos=len(roteiro['turnos']), executados=executados,
                            latencia_ms=(monotonic()-inicio)*1000, interrupcao=coleta.parada))
    except Exception as erro:
        coleta.parada = coleta.parada or 'falha_tecnica'
        coleta.salvar('eventos.jsonl', dict(coleta.contexto, erro=type(erro).__name__, parada=coleta.parada))
    final = dict(envios=dict(coleta.contagens), custo_reportado_estimado_usd=coleta.usd,
                 interrupcao=coleta.parada, atendimentos_encerrados=concluidos)
    (destino / 'coleta.json').write_text(json.dumps(final, indent=2))
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api', type=Path, help='Diretório novo para coleta autorizada')
    parser.add_argument('--socket-postgres', type=Path)
    parser.add_argument('--porta', type=int, default=55432)
    args = parser.parse_args()
    if args.api is None:
        print(json.dumps(plano(), ensure_ascii=False, indent=2))
    else:
        if not args.socket_postgres or not args.socket_postgres.is_absolute() or not args.socket_postgres.is_dir():
            parser.error('Indique o diretório absoluto do socket de um PostgreSQL descartável')
        chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
        if not chave:
            parser.error('Credencial indisponível')
        engine = create_engine(URL.create('postgresql+psycopg2', username='postgres', database='postgres',
            query={'host': str(args.socket_postgres), 'port': str(args.porta)}))
        try:
            print(json.dumps(executar(args.api, chave, engine), indent=2))
        finally:
            engine.dispose()
