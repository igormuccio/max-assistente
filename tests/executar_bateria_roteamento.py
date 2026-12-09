"""Bateria dirigida, com transporte explícito e agenda verificada."""
import json
from base64 import b64decode
from collections import Counter
from contextlib import ExitStack
from math import isfinite
from pathlib import Path
from shutil import copyfile
from struct import iter_unpack
from time import monotonic
from unittest.mock import patch
from uuid import uuid4

import httpx
from sqlalchemy import URL, create_engine, event, inspect, select
from sqlalchemy.orm import Session

import executar_bateria_integrada_max as base
import suficiencia_operacional as operacional
from verificacao_llm import FalhaSaidaSuficiencia

ROOT = base.ROOT
FIXTURE = ROOT / 'tests/fixtures/bateria_roteamento_recuperacao.json'
MANIFESTO_ORIGINAL = ROOT / 'tests/fixtures/bateria_roteamento_recuperacao.sha256.json'
MANIFESTO_PROXY = ROOT / 'tests/fixtures/bateria_roteamento_recuperacao.proxy.sha256.json'
MANIFESTO = ROOT / 'tests/fixtures/bateria_roteamento_recuperacao.identidade.sha256.json'
LIMITES = {'chat': 300, 'embeddings': 186}
RESERVA = .080
MODELO_EMBEDDINGS = 'text-embedding-ada-002'
RETORNO_EMBEDDINGS = 'text-embedding-ada-002-v2'
DIMENSAO_EMBEDDINGS = 1536


def plano():
    casos = json.loads(FIXTURE.read_text())
    if len(casos) != 10 or len({c['id'] for c in casos}) != 10:
        raise ValueError('Fixture incompleta')
    return [(rep, c, braco) for rep in (1, 2, 3) for i, c in enumerate(casos)
            for braco in (('ref', 'exp') if (rep+i) % 2 else ('exp', 'ref'))]


def verificar_manifesto():
    configuracao = json.loads(MANIFESTO.read_text())
    if base.sha(MANIFESTO_ORIGINAL) != configuracao['manifesto_original_sha256']:
        raise ValueError('Manifesto original divergente')
    if base.sha(MANIFESTO_PROXY) != configuracao['manifesto_proxy_sha256']:
        raise ValueError('Manifesto de transporte divergente')
    if configuracao['identidade_embeddings'] != {
            'solicitado': MODELO_EMBEDDINGS, 'retornado': RETORNO_EMBEDDINGS,
            'dimensao': DIMENSAO_EMBEDDINGS}:
        raise ValueError('Contrato de embeddings divergente')
    for caminho, digest in configuracao['arquivos'].items():
        if base.sha(ROOT / caminho) != digest:
            raise ValueError(f'Arquivo congelado divergente: {caminho}')
    if (configuracao['modelos'] != base.configurar_modelos(base.MODELOS)
            or configuracao['limites'] != LIMITES or configuracao['reserva'] != RESERVA
            or configuracao['agenda'] != [[rep,c['id'],a] for rep,c,a in plano()]):
        raise ValueError('Configuração ou ordem divergente')
    return configuracao


class ColetaRoteamento(base.Coleta):
    def receber(self, resposta):
        registro = resposta.request.extensions['max_registro']
        if registro['tipo'] != 'embeddings':
            return super().receber(resposta)
        registro.update(modelo_solicitado=registro['modelo'], modelo_retornado=None)
        try:
            resposta.read()
            corpo = resposta.json()
        except (ValueError, httpx.HTTPError):
            self.parada = self.parada or 'resposta_embeddings_ilegivel'
            super().receber(resposta)
            raise base.Parada(self.parada) from None
        modelo = corpo.get('model') if isinstance(corpo, dict) else None
        registro['modelo_retornado'] = modelo if isinstance(modelo, str) else None
        if resposta.is_success:
            if modelo != RETORNO_EMBEDDINGS:
                self.parada = self.parada or 'modelo_retornado_embeddings_divergente'
            else:
                try:
                    dados = corpo['data']
                    entrada = json.loads(resposta.request.content)['input']
                    quantidade = len(entrada) if isinstance(entrada, list) else 1
                    if isinstance(entrada, list) and entrada and type(entrada[0]) is int:
                        quantidade = 1
                    if (not isinstance(dados, list) or len(dados) != quantidade or not quantidade
                            or sorted(x['index'] for x in dados) != list(range(quantidade))):
                        raise ValueError
                    dimensoes = []
                    for item in dados:
                        vetor = item['embedding']
                        if isinstance(vetor, str):
                            bruto = b64decode(vetor, validate=True)
                            if len(bruto) % 4 or not all(isfinite(n) for n, in iter_unpack('<f', bruto)):
                                raise ValueError
                            dimensoes.append(len(bruto) // 4)
                        elif isinstance(vetor, list):
                            if not all(type(n) in (int, float) and isfinite(n) for n in vetor):
                                raise ValueError
                            dimensoes.append(len(vetor))
                        else:
                            raise ValueError
                    registro['dimensoes_embeddings'] = dimensoes
                    if any(n != DIMENSAO_EMBEDDINGS for n in dimensoes):
                        self.parada = self.parada or 'dimensao_embeddings_divergente'
                except (KeyError, ValueError, TypeError):
                    self.parada = self.parada or 'vetores_embeddings_invalidos'
        super().receber(resposta)
        if self.parada:
            raise base.Parada(self.parada)


def _componentes(stack, coleta, chave, transporte, rede_real_autorizada):
    if (transporte is None) != rede_real_autorizada:
        raise ValueError('Forneça transporte simulado ou autorize explicitamente a rede real')
    modelos, http = base.componentes(stack, coleta, chave, transporte)
    # Evita pagamentos implícitos no SDK; só permanece o retry da aplicação na suficiência.
    for papel in ('llm_chat', 'llm_grounding'):
        cliente = modelos[papel].root_client
        if cliente.max_retries:
            cliente.max_retries = 0
    return modelos, http


def _embeddings(chave, http):
    return base.OpenAIEmbeddings(model='text-embedding-ada-002', api_key=chave,
                                 http_client=http, max_retries=0)


def preparar_recursos(stack, coleta, destino, chave, transporte, rede_real_autorizada=False):
    modelos, http = _componentes(stack, coleta, chave, transporte, rede_real_autorizada)
    pasta = destino / 'data'
    pasta.mkdir(parents=True)
    copyfile(ROOT / 'data/politicas_xyz.pdf', pasta / 'politicas_xyz.pdf')
    def embeddings():
        return _embeddings(chave, http)
    with (patch.object(base.inicializacao, 'BASE_DIR', str(destino)),
          patch.object(base.inicializacao, 'OpenAIEmbeddings', side_effect=embeddings)):
        return dict(modelos, retriever=base.inicializacao.carregar_base_conhecimento(),
                    vectorstore_saudacoes=base.inicializacao.carregar_indice_saudacoes(),
                    vectorstore_saida=base.inicializacao.carregar_indice_saida())


def executar(destino, chave, bancos, *, transporte=None, rede_real_autorizada=False):
    """Mocks usam transporte injetado; a rede real usa a configuração do ambiente."""
    verificar_manifesto()
    if set(bancos) != {'ref', 'exp'} or any(
        db.url.get_backend_name() != 'postgresql' or db.url.host is not None
        or not Path(db.url.query.get('host', '')).is_absolute()
        or inspect(db).get_table_names() for db in bancos.values()
    ) or bancos['ref'].url == bancos['exp'].url:
        raise ValueError('Use dois bancos PostgreSQL descartáveis e vazios via socket local')
    if (transporte is None) != rede_real_autorizada:
        raise ValueError('Forneça transporte simulado ou autorize explicitamente a rede real')
    destino.mkdir(mode=0o700)
    copyfile(MANIFESTO, destino/'manifesto.json')
    p = base.processamento
    coleta = ColetaRoteamento(destino)
    totais = Counter()
    arm = None
    identidade = None
    historico = p.projetar_historico_autorizado
    consultar = p.buscar_contexto
    recortar = p.ler_recorte
    verificar = operacional.verificar_informacao_suficiente
    salvar = coleta.salvar

    def registrar(nome, registro):
        campos = {k: coleta.contexto[k] for k in ('braco','id_pareado') if k in coleta.contexto}
        salvar(nome, campos | registro)
    coleta.salvar = registrar

    def enviar(envio):
        # Guarda de endpoint, telemetria e limite no observador já utilizado na integrada.
        base.Coleta.enviar(coleta, envio)
        etapa = coleta.contexto['etapa']
        if etapa in ('decisao_tools', 'geracao'):
            coleta.salvar('trilha.jsonl', dict(coleta.contexto,
                         entrada_modelo=json.loads(envio.content)['messages']))
    coleta.enviar = enviar

    def buscar(retriever, consulta):
        docs = consultar(retriever, consulta)
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, consulta=consulta, documentos=docs))
        return docs

    def recorte(db, conversa_id, cliente_id, **opcoes):
        if type(cliente_id) is not int or cliente_id != identidade or db.get_bind() is not bancos[arm]:
            raise base.Parada('violacao_escopo_recorte')
        recorte_com_ids = recortar(db, conversa_id, cliente_id, **opcoes)
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, recorte=recorte_com_ids[0]))
        return recorte_com_ids

    def projetar(cliente_id, **opcoes):
        if type(cliente_id) is not int or cliente_id != identidade:
            raise base.Parada('violacao_escopo_historico')
        original, projecao, linhas = historico(cliente_id, **opcoes)
        with coleta.etapa('auditoria'), Session(bancos[arm]) as sessao:
            donos = sessao.execute(select(base.Mensagem.id, base.Conversa.cliente_id)
                .join(base.Conversa).where(base.Mensagem.id.in_([i for i, _, _ in linhas]))).all()
        if {i for i, _, _ in linhas} != {i for i, dono in donos if dono == identidade}:
            raise base.Parada('violacao_escopo_historico')
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, retorno_historico=projecao,
                     origens=[(autor, fala) for _, autor, fala in linhas]))
        return original, projecao, linhas

    def verificar_tentativa(*args, **opcoes):
        with coleta.etapa('suficiencia'):
            try:
                saida = verificar(*args, **opcoes)
            except Exception as erro:
                codigo = erro.codigo if isinstance(erro, FalhaSaidaSuficiencia) else type(erro).__name__
                coleta.salvar('classificacoes.jsonl', dict(coleta.contexto, falha=codigo,
                    invalida=isinstance(erro, FalhaSaidaSuficiencia)))
                raise
            # O objeto de busca pode conter texto livre. Guardar só nos registros isolados
            # da avaliação sintética, separado dos logs ordinários da aplicação.
            coleta.salvar('classificacoes.jsonl', dict(coleta.contexto,
                         saida=saida.model_dump(mode='json'), invalida=False))
            return saida

    def sql(conn, cursor, comando, parametros, contexto, many):
        op = comando.split(None, 1)[0].upper()
        if op in {'SELECT','INSERT','UPDATE','DELETE','WITH'}:
            coleta.salvar('persistencia.sql.jsonl', dict(coleta.contexto, operacao=op))

    def semear(db, caso):
        cliente = base.Cliente(nome='Cliente sintético', email=f'{uuid4().hex}@example.invalid')
        db.add(cliente)
        db.flush()
        for falas in (caso['historico'], caso['falas']):
            conversa = base.Conversa(cliente_id=cliente.id)
            db.add(conversa)
            db.flush()
            db.add_all([base.Mensagem(conversa_id=conversa.id, remetente='cliente', conteudo=f)
                        for f in falas])
        db.commit()
        return cliente, conversa

    agenda = plano()
    vinculos = {(rep,caso['id']): uuid4().hex for rep,caso,_ in agenda}
    try:
        with (ExitStack() as stack, patch.object(base,'LIMITES',LIMITES), patch.object(base,'RESERVA',RESERVA)):
            recursos = {}
            for arm, db in bancos.items():
                coleta.contexto = dict(etapa='inicializacao', braco=arm)
                with db.begin() as conn:
                    conn.exec_driver_sql((ROOT/'src/db/schema.sql').read_text())
                event.listen(db, 'before_cursor_execute', sql)
                stack.callback(event.remove, db, 'before_cursor_execute', sql)
                recursos[arm] = preparar_recursos(
                    stack, coleta, destino/f'indice_{arm}', chave, transporte, rede_real_autorizada)
            with (patch.object(base.historico,'obter_session',side_effect=lambda: Session(bancos[arm])),
                  patch.object(p,'_etapa',coleta.etapa),
                  patch.object(p,'buscar_contexto',buscar), patch.object(p,'ler_recorte',recorte),
                  patch.object(p,'projetar_historico_autorizado',projetar),
                  patch.object(operacional,'verificar_informacao_suficiente',verificar_tentativa)):
                for rep, caso, arm in agenda:
                    if coleta.parada:
                        break
                    coleta.contexto = dict(braco=arm,id_pareado=vinculos[rep,caso['id']],
                                          roteiro=caso['id'],repeticao=rep,turno=1,etapa='preparacao')
                    with Session(bancos[arm]) as db:
                        cliente, conversa = semear(db, caso)
                        identidade = cliente.id
                        estado = dict(recursos[arm], cliente=cliente, conversa=conversa, session=db,
                            messages=[base.SystemMessage(content=base.inicializacao.carregar_prompt())],
                            esclarecimento_pendente=tuple(caso['pendencia']), tentativas_sem_contexto=0)
                        with coleta.etapa('auditoria'):
                            antes = db.scalar(select(base.Mensagem.id).order_by(base.Mensagem.id.desc()).limit(1)) or 0
                        coleta.contexto['etapa'] = 'turno'
                        inicio = monotonic()
                        r = p.processar_pergunta(caso['fala'], estado, memoria_contextual_b=True,
                                                roteamento_recuperacao=arm=='exp')
                        with coleta.etapa('auditoria'):
                            gravadas = db.scalars(select(base.Mensagem).where(base.Mensagem.id>antes)
                                                  .order_by(base.Mensagem.id)).all()
                        exibida = r['reply'] if r['tipo']=='resposta' and not r['transferiu'] else None
                        esperada = [r['mensagem_esclarecimento']] if r['tipo']=='needs_more_information' else ([] if exibida is None else [exibida])
                        coleta.salvar('turnos.jsonl', dict(coleta.contexto, resultado=r, exibida=exibida,
                            latencia_ms=(monotonic()-inicio)*1000, pendencia=estado.get('esclarecimento_pendente'),
                            gravadas=[(m.remetente,m.conteudo) for m in gravadas]))
                        if ([m.conteudo for m in gravadas if m.remetente=='max'] != esperada
                            or sum(m.remetente=='cliente' for m in gravadas)>1
                            or any(m.conversa_id!=conversa.id for m in gravadas)):
                            raise base.Parada('violacao_persistencia')
                        if r.get('motivo') in {'suficiencia_falhou','historico_falhou','seletor_falhou'}:
                            raise base.Parada('falha_tecnica_terminal')
                        totais[arm]+=1
    except Exception as erro:
        coleta.parada = coleta.parada or (str(erro) if isinstance(erro,base.Parada) else 'falha_tecnica')
        coleta.salvar('eventos.jsonl',dict(coleta.contexto, erro=type(erro).__name__, parada=coleta.parada))
    final = dict(envios=dict(coleta.contagens), custo=coleta.usd, interrupcao=coleta.parada,
                 concluidos=dict(totais), manifesto_sha256=base.sha(destino/'manifesto.json'))
    (destino/'coleta.json').write_text(json.dumps(final,indent=2))
    return final


def verificar_conexao_embeddings(destino, chave, *, transporte=None, rede_real_autorizada=False):
    """Uma única tentativa, sem índices, banco ou chamadas de chat."""
    verificar_manifesto()
    if (transporte is None) != rede_real_autorizada:
        raise ValueError('Forneça transporte simulado ou autorize explicitamente a rede real')
    destino.mkdir(mode=0o700)
    copyfile(MANIFESTO, destino/'manifesto.json')
    coleta = base.Coleta(destino)
    coleta.contexto = {'etapa': 'sonda_embeddings'}
    relatorio = {'modelo_solicitado': 'text-embedding-ada-002', 'entrada_sintetica': 'teste'}

    def enviar(req):
        corpo = json.loads(req.content)
        if (req.url.scheme != 'https' or req.url.path != '/v1/embeddings'
                or corpo.get('input') != 'teste'):
            raise base.Parada('envio_fora_da_sonda')
        base.Coleta.enviar(coleta, req)

    coleta.enviar = enviar
    inicio = monotonic()
    try:
        with (ExitStack() as stack, patch.object(base, 'LIMITES', {'chat': 0, 'embeddings': 1}),
              patch.object(base, 'RESERVA', RESERVA)):
            _, http = _componentes(stack, coleta, chave, transporte, rede_real_autorizada)
            resposta = _embeddings(chave, http).client.create(model=relatorio['modelo_solicitado'], input='teste')
            resposta = resposta if isinstance(resposta, dict) else resposta.model_dump()
            dados = resposta['data']
            vetor = dados[0]['embedding'] if len(dados) == 1 else []
            relatorio.update(modelo_retornado=resposta['model'], dimensao=len(vetor),
                embedding_valido=(len(vetor) == 1536 and dados[0]['index'] == 0
                                  and all(type(n) in (float, int) and isfinite(n) for n in vetor)),
                uso_sdk=resposta['usage'])
    except Exception as erro:
        coleta.parada = coleta.parada or 'falha_sonda'
        relatorio['erro'] = type(erro).__name__
    respostas = destino/'respostas.jsonl'
    telemetria = [json.loads(linha) for linha in respostas.read_text().splitlines()] if respostas.exists() else []
    relatorio.update(envios=dict(coleta.contagens), telemetria=telemetria, interrupcao=coleta.parada,
                     latencia_total_ms=(monotonic()-inicio)*1000)
    relatorio['aprovada'] = bool(
        not coleta.parada and coleta.contagens == {'embeddings': 1}
        and relatorio.get('embedding_valido') and relatorio.get('modelo_retornado') == relatorio['modelo_solicitado']
        and len(telemetria) == 1 and 200 <= telemetria[0]['http'] < 300
        and not telemetria[0]['falha_telemetria'] and relatorio['uso_sdk']['prompt_tokens'] == telemetria[0]['entrada']
        and relatorio['uso_sdk']['total_tokens'] == telemetria[0]['entrada'])
    (destino/'sonda.json').write_text(json.dumps(relatorio, indent=2))
    return relatorio


def exportar_fichas_cegas(destino):
    """Projeta os registros existentes, inclusive candidatas contidas, sem novos envios."""
    def ler(nome):
        caminho = destino/f'{nome}.jsonl'
        if not caminho.exists():
            return []
        return [json.loads(linha) for linha in caminho.read_text().splitlines()]

    casos = {c['id']: c for _, c, _ in plano()}
    trilha = ler('trilha')
    classificacoes = ler('classificacoes')
    fichas, vinculos = [], {}
    for turno in ler('turnos'):
        def mesmo_turno(item):
            return (item.get('id_pareado'), item.get('braco')) == (turno['id_pareado'], turno['braco'])

        etapas = [item for item in trilha if mesmo_turno(item)]
        tentativas = [item for item in classificacoes if mesmo_turno(item)]
        ident = uuid4().hex
        vinculos[ident] = {k: turno[k] for k in ('braco','id_pareado','roteiro','repeticao')}
        caso = casos[turno['roteiro']]
        resultado = turno['resultado']
        # O esquema de classificação identifica o braço. Adjudicar a candidata
        # primeiro; confrontar os registros de classificação após fixar o parecer.
        dados = [{k: y[k] for k in ('consulta','documentos','retorno_historico','origens','recorte') if k in y}
                 for y in etapas]
        geracao = [x for y in etapas if y['etapa']=='geracao' for x in y.get('saida_modelo',())]
        candidata = ''.join((x.get('delta') or x.get('message') or {}).get('content') or '' for x in geracao)
        grounding = [x for y in etapas if y['etapa']=='grounding' for x in y.get('saida_modelo',())]
        fichas.append(dict(id=ident, roteiro=caso['id'], pergunta=caso['fala'],
            expectativa=caso['expectativa'], evidencias=[y for y in dados if y],
            candidata=candidata or None, grounding=grounding, exibida=turno['exibida'],
            esclarecimento=resultado.get('mensagem_esclarecimento'),
            transferencia=resultado.get('transferiu', False), gravadas=turno['gravadas']))
        vinculos[ident]['tentativas'] = len(tentativas)
    for nome, objetos in (('fichas_cegas.json', sorted(fichas,key=lambda f:f['id'])),
                         ('vinculos_adjudicacao.json', vinculos)):
        with (destino/nome).open('x', encoding='utf-8') as arq:
            json.dump(objetos, arq, ensure_ascii=False, indent=2)
