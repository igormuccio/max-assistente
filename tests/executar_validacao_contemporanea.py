"""Executor nominal local da V2 atual. A única fronteira HTTP é simulada."""

import json
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import httpx
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

import executar_bateria_integrada_max as base
import executar_suficiencia_contextual as contextual
import inicializacao
import processamento
import tools.historico as historico
from db.models import Cliente, Conversa, Mensagem
from test_bateria_integrada_max import ProvedorSimulado

MANIFESTO = base.ROOT / 'tests/fixtures/validacao_contemporanea.sha256.json'


def verificar_manifesto():
    arquivos = json.loads(MANIFESTO.read_text())
    for relativo, esperado in arquivos.items():
        caminho = base.ROOT / relativo
        if base.sha(caminho) != esperado:
            raise ValueError(f'Arquivo da validação contemporânea divergente: {relativo}')
    # Os insumos de avaliação continuam byte a byte iguais aos históricos.
    for fonte, insumos in (
        (base.MANIFESTO, ('tests/fixtures/bateria_integrada_max.json',
                         'tests/fixtures/bateria_integrada_max_rubrica.md',
                         'data/politicas_xyz.pdf')),
        (contextual.MANIFESTO, ('tests/fixtures/suficiencia_contextual.json',
                               'tests/fixtures/suficiencia_contextual_rubrica.md')),
    ):
        antigo = json.loads(fonte.read_text())
        for nome in insumos:
            if arquivos[nome] != antigo[nome]:
                raise ValueError(f'Insumo histórico divergente: {nome}')
    return arquivos


def executar_v2(destino, engine):
    arquivos = verificar_manifesto()
    url = engine.url
    socket = Path(url.query.get('host', ''))
    porta = url.query.get('port', '5432')
    if (url.get_backend_name() != 'postgresql' or url.host is not None
            or not socket.is_absolute() or not (socket / f'.s.PGSQL.{porta}').is_socket()):
        raise ValueError('Use PostgreSQL descartável por socket Unix')
    if inspect(engine).get_table_names():
        raise ValueError('A validação requer banco descartável vazio')

    destino.mkdir(mode=0o700)
    coleta = base.Coleta(destino)
    coleta.salvar('proveniencia.jsonl', arquivos)
    transporte = httpx.MockTransport(ProvedorSimulado())
    invocar = BaseTool.invoke
    resumir = processamento.resumir_se_necessario
    classificar = processamento.classificar_suficiencia
    atendimentos = 0

    def observar_tool(tool, argumentos, *args, **kwargs):
        if tool.name == 'buscar_historico_anterior' and argumentos != {'cliente_id': identidade}:
            raise AssertionError('Identidade de consulta divergente')
        retorno = invocar(tool, argumentos, *args, **kwargs)
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, ferramenta=tool.name, resultado=retorno))
        return retorno

    def observar_resumo(estado, modelo, **kwargs):
        antes = estado['messages']
        resumir(estado, modelo, **kwargs)
        if estado['messages'] is not antes:
            coleta.salvar('trilha.jsonl', dict(coleta.contexto, resumo_instalado=True))

    def observar_suficiencia(*args, **kwargs):
        with coleta.etapa('suficiencia'):
            return classificar(*args, **kwargs)

    with engine.begin() as conn:
        conn.exec_driver_sql((base.ROOT / 'src/db/schema.sql').read_text())
    with ExitStack() as stack:
        modelos, http = base.componentes(stack, coleta, 'mock', transporte)
        area = destino / 'indice_local'
        (area / 'data').mkdir(parents=True)
        copyfile(base.ROOT / 'data/politicas_xyz.pdf', area / 'data/politicas_xyz.pdf')
        with (patch.object(inicializacao, 'BASE_DIR', str(area)),
              patch.object(inicializacao, 'OpenAIEmbeddings',
                           side_effect=lambda: OpenAIEmbeddings(api_key='mock', http_client=http))):
            retriever = inicializacao.carregar_base_conhecimento()
            saudacoes = inicializacao.carregar_indice_saudacoes()
            saida = inicializacao.carregar_indice_saida()

        stack.enter_context(patch.object(historico, 'obter_session', side_effect=lambda: Session(engine)))
        stack.enter_context(patch.object(BaseTool, 'invoke', observar_tool))
        stack.enter_context(patch.multiple(processamento, _etapa=coleta.etapa,
                                           resumir_se_necessario=observar_resumo,
                                           classificar_suficiencia=observar_suficiencia))
        for repeticao, roteiro in base.plano():
            with Session(engine) as db:
                cliente = Cliente(nome='Sintético', email=f"{roteiro['id']}-{repeticao}@example.invalid")
                db.add(cliente)
                db.commit()
                identidade = cliente.id
                sessao = None
                for numero, turno in enumerate(roteiro['turnos'], 1):
                    if coleta.parada:
                        raise base.Parada(coleta.parada)
                    if sessao != turno['sessao']:
                        sessao = turno['sessao']
                        conversa = Conversa(cliente_id=identidade)
                        db.add(conversa)
                        db.commit()
                        estado = dict(modelos, cliente=cliente, conversa=conversa, session=db,
                                      messages=[SystemMessage(content=inicializacao.carregar_prompt())],
                                      tentativas_sem_contexto=0, retriever=retriever,
                                      vectorstore_saudacoes=saudacoes, vectorstore_saida=saida)
                    coleta.contexto = dict(roteiro=roteiro['id'], repeticao=repeticao, turno=numero, etapa='turno')
                    antes = db.scalar(select(Mensagem.id).order_by(Mensagem.id.desc()).limit(1)) or 0
                    # A ausência de kwargs seleciona o mesmo fluxo padrão da CLI.
                    resultado = processamento.processar_pergunta(turno['fala'], estado)
                    linhas = db.scalars(select(Mensagem).where(Mensagem.id > antes).order_by(Mensagem.id)).all()
                    if any(m.conversa_id != conversa.id for m in linhas):
                        raise AssertionError('Persistência fora da sessão corrente')
                    coleta.salvar('turnos.jsonl', dict(coleta.contexto, resultado=resultado,
                        gravadas=[(m.remetente, m.conteudo) for m in linhas]))
                    if resultado.get('transferiu'):
                        break
                atendimentos += 1
    if coleta.parada:
        raise base.Parada(coleta.parada)
    return dict(atendimentos_encerrados=atendimentos, envios=dict(coleta.contagens))
