"""Executor da agenda congelada. A entrada de linha de comando opera apenas com mocks."""

import argparse
import os
import json
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import httpx

import executar_bateria_integrada_v2_b as anterior
import transferencia_independente as prioridade
from executar_bateria_roteamento import preparar_recursos

base = anterior.b
RAIZ = Path('logs/application/transferencia_integrada_preparacao')
MANIFESTO = RAIZ / 'manifesto_preparacao.json'
DIGEST = 'ba36b49439d84e7d043f2cf2ba984276ec1bbe297648723a280a9a57e352343c'


class InterromperColeta(BaseException):
    """Interrupção do experimento, fora da recuperação operacional dos componentes."""


class Medidor(anterior.Coleta):
    def __init__(self, destino):
        super().__init__(destino)
        self.em_voo = None
        self.desconhecidos = 0

    def enviar(self, req):
        if self.em_voo is not None:
            self.parada = self.parada or 'envio_simultaneo'
            raise InterromperColeta(self.parada)
        try:
            super().enviar(req)
        except base.Parada as erro:
            raise InterromperColeta(str(erro)) from None
        self.em_voo = req.extensions['max_registro']
        if self.contexto['etapa'] == 'classificador_prioritario':
            corpo = json.loads(req.content)
            self.salvar('trilha.jsonl', dict(self.em_voo, entrada_modelo=corpo['messages']))

    def receber(self, resposta):
        if resposta.request.extensions['max_registro'] is not self.em_voo:
            raise InterromperColeta('resposta_sem_envio_em_voo')
        super().receber(resposta)

    def salvar(self, nome, registro):
        if nome == 'respostas.jsonl':
            em_voo = self.em_voo
            if em_voo is None or (registro['tipo'], registro['envio']) != (em_voo['tipo'], em_voo['envio']):
                raise InterromperColeta('resposta_duplicada_ou_desvinculada')
            if registro.get('custo_usd') is None:
                self.desconhecidos += 1
            registro = dict(registro, consumo='desconhecido' if registro.get('custo_usd') is None else 'confirmado')
            self.em_voo = None
        return super().salvar(nome, dict(braco=self.contexto.get('braco'), **{
            k: v for k, v in registro.items() if k != 'braco'
        }))

    def falha_sem_resposta(self, erro):
        if self.em_voo is not None:
            registro = self.em_voo
            self.salvar('respostas.jsonl', dict(
                registro, http=None, entrada=None, saida=None, cache=None, custo_usd=None,
                falha_telemetria=type(erro).__name__, latencia_ms=(monotonic()-registro['inicio'])*1000,
            ))


class TransportePrioritario(httpx.AsyncBaseTransport):
    def __init__(self, medidor, transporte):
        self.medidor = medidor
        self.transporte = transporte

    async def handle_async_request(self, request):
        self.medidor.enviar(request)
        try:
            resposta = await self.transporte.handle_async_request(request)
            resposta.request = request
            await resposta.aread()
            self.medidor.receber(resposta)
            return resposta
        except BaseException as erro:
            self.medidor.falha_sem_resposta(erro)
            raise

    async def aclose(self):
        await self.transporte.aclose()


def carregar():
    if base.sha(MANIFESTO) != DIGEST:
        raise ValueError('Manifesto de preparação divergente')
    manifesto = json.loads(MANIFESTO.read_text())
    for caminho, digest in manifesto['arquivos'].items():
        if base.sha(Path(caminho)) != digest:
            raise ValueError(f'Artefato congelado divergente: {caminho}')
    if manifesto['modelos'] != base.configurar_modelos(base.MODELOS):
        raise ValueError('Perfis de modelo divergentes')
    if manifesto['embeddings'] != dict(solicitado=anterior.MODELO_EMBEDDINGS,
                                       retornado=anterior.RETORNO_EMBEDDINGS,
                                       dimensao=anterior.DIMENSAO_EMBEDDINGS):
        raise ValueError('Contrato de embeddings divergente')
    agenda = json.loads((RAIZ / 'agenda.json').read_text())
    roteiros = {r['id']: r['turnos'] for r in json.loads(base.ROTEIROS.read_text())}
    for roteiro in json.loads((RAIZ / 'casos_dirigidos.json').read_text()):
        roteiros[roteiro['id']] = [dict(fala=f, sessao=1, esperado=roteiro['oraculo']) for f in roteiro['falas']]
    plano = [(r, a, roteiros[r['caso']]) for r in agenda for a in r['ordem']]
    if (len(plano) != 90 or sum(len(t) for _, _, t in plano) != 204
            or len({(r['caso'], r['rep'], a) for r, a, _ in plano}) != 90
            or any(r['turnos'] != len(t) for r, _, t in plano)):
        raise ValueError('Agenda incompatível')
    return manifesto, plano


def executar(destino, socket, *, sync_handler=None, async_handler=None, rede_real_autorizada=False):
    """Mantém a mesma fronteira medida para transportes simulados e reais."""
    if rede_real_autorizada:
        if sync_handler is not None or async_handler is not None:
            raise ValueError('A coleta real usa somente os adaptadores de rede gerenciados')
        chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
        if (not chave or not any(os.getenv(nome) for nome in
                ('HTTPS_PROXY', 'https_proxy', 'ALL_PROXY', 'all_proxy'))):
            raise ValueError('Credencial ou configuração de proxy gerenciado indisponível')
    else:
        if not callable(sync_handler) or not callable(async_handler):
            raise ValueError('A simulação requer ambos os transportes injetados')
        chave = 'mock-local'
    manifesto, agenda = carregar()
    if not Path(socket, '.s.PGSQL.5432').is_socket():
        raise ValueError('Use PostgreSQL descartável por socket Unix')
    destino.mkdir(mode=0o700)
    coleta = Medidor(destino)
    limites = manifesto['limites']
    bancos = {a: base.create_engine(anterior.url(socket, f'arm{a.lower()}')) for a in 'ABC'}
    concluidos = Counter()
    classificar_original = prioridade._classificar
    pipeline = base.processamento
    ler_anterior = pipeline.ler_fala_anterior
    ler_recorte = pipeline.ler_recorte
    ler_historico = pipeline.projetar_historico_autorizado
    buscar = pipeline.buscar_contexto
    verificar = pipeline.classificar_suficiencia
    resumo = pipeline.resumir_se_necessario
    arm = cliente = conversa = None

    async def classificar(payload, inicio):
        with coleta.etapa('classificador_prioritario'):
            if rede_real_autorizada:
                async with httpx.AsyncClient(follow_redirects=False, trust_env=True) as http:
                    async def enviar(req):
                        return await http.send(req, stream=True)
                    transporte = TransportePrioritario(coleta, httpx.MockTransport(enviar))
                    return await classificar_original(payload, inicio, transporte=transporte)
            transporte = TransportePrioritario(coleta, httpx.MockTransport(async_handler))
            return await classificar_original(payload, inicio, transporte=transporte)

    def transporte_sync(req):
        try:
            return sync_handler(req)
        except BaseException as erro:
            coleta.falha_sem_resposta(erro)
            raise

    def escopo(funcao, db, sessao, pessoa, **kw):
        if db.get_bind() is not bancos[arm] or sessao != conversa.id or pessoa != cliente.id:
            raise InterromperColeta('violacao_escopo_sessao')
        resultado = funcao(db, sessao, pessoa, **kw)
        if funcao is ler_anterior and resultado is not None:
            resultado = tuple(resultado)
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, origem=funcao.__name__, evidencia=resultado))
        return resultado

    def historico(pessoa, **kw):
        if type(pessoa) is not int or pessoa != cliente.id:
            raise InterromperColeta('violacao_escopo_historico')
        resultado = ler_historico(pessoa, **kw)
        linhas = resultado[-1]
        with base.Session(bancos[arm]) as db:
            donos = db.execute(base.select(base.Mensagem.id, base.Conversa.cliente_id)
                               .join(base.Conversa).where(base.Mensagem.id.in_([r[0] for r in linhas]))).all()
        if {i for i, _, _ in linhas} != {i for i, dono in donos if dono == pessoa}:
            raise InterromperColeta('violacao_escopo_historico')
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, retorno_historico=resultado[-2:]))
        return resultado

    def retrieval(retriever, pergunta):
        docs = buscar(retriever, pergunta)
        coleta.salvar('trilha.jsonl', dict(coleta.contexto, consulta=pergunta, documentos=docs))
        return docs

    def suf(*args, **kwargs):
        with coleta.etapa('suficiencia'):
            resultado = verificar(*args, **kwargs)
            coleta.salvar('trilha.jsonl', dict(coleta.contexto, classificacao=(
                resultado.model_dump(mode='json') if resultado else None)))
            return resultado

    def resumir(estado, modelo, **kw):
        antes = estado['messages']
        resumo(estado, modelo, **kw)
        if antes is not estado['messages']:
            coleta.salvar('trilha.jsonl', dict(coleta.contexto, resumo_instalado=True,
                antes=base.mensagens_json(antes), depois=base.mensagens_json(estado['messages'])))

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(base, 'LIMITES', {k: limites[k] for k in ('chat','embeddings')}))
            stack.enter_context(patch.object(base, 'RESERVA', limites['reserva_usd']))
            stack.enter_context(patch.object(prioridade, '_classificar', classificar))
            if rede_real_autorizada:
                if base.configurar_modelos() != manifesto['modelos']:
                    raise InterromperColeta('perfis_efetivos_divergentes')
                http_sync = stack.enter_context(httpx.Client(follow_redirects=False, trust_env=True))

                def sync_handler(req):
                    return http_sync.send(req, stream=True)
            else:
                stack.enter_context(patch.dict('os.environ', OPENAI_API_KEY=chave))
            pilha = dict(_etapa=coleta.etapa, ler_fala_anterior=partial(escopo, ler_anterior),
                         ler_recorte=partial(escopo, ler_recorte), projetar_historico_autorizado=historico,
                         buscar_contexto=retrieval, classificar_suficiencia=suf, resumir_se_necessario=resumir)
            stack.enter_context(patch.multiple(pipeline, **pilha))
            stack.enter_context(patch.object(base.historico, 'obter_session', side_effect=lambda:base.Session(bancos[arm])))
            recursos = {}
            for arm, motor in bancos.items():
                if base.inspect(motor).get_table_names():
                    raise InterromperColeta('banco_nao_vazio')
                with motor.begin() as conn:
                    conn.exec_driver_sql(Path('src/db/schema.sql').read_text())
                coleta.contexto = dict(braco=arm, etapa='inicializacao', indice='inicializacao_isolada')
                recursos[arm] = preparar_recursos(stack, coleta, destino / f'indice_{arm}', chave,
                                                  httpx.MockTransport(transporte_sync))
                if any(recursos[arm][i].index.d != anterior.DIMENSAO_EMBEDDINGS
                       for i in ('vectorstore_saudacoes','vectorstore_saida')):
                    raise InterromperColeta('dimensao_indice_divergente')
                if coleta.parada:
                    raise InterromperColeta(coleta.parada)

            for r, arm, turnos in agenda:
                contexto = dict(braco=arm, roteiro=r['caso'], repeticao=r['rep'], bloco=r['bloco'])
                coleta.contexto = dict(contexto, etapa='preparacao')
                inicio = monotonic()
                executados = 0
                with base.Session(bancos[arm]) as db:
                    cliente = base.Cliente(nome='Sintético', email=f"{arm}-{r['caso']}-{r['rep']}@example.invalid")
                    db.add(cliente)
                    db.commit()
                    sessao = None
                    for t, turno in enumerate(turnos, 1):
                        coleta.contexto = dict(contexto, turno=t, etapa='turno')
                        if coleta.parada:
                            raise InterromperColeta(coleta.parada)
                        if sessao != turno['sessao']:
                            sessao = turno['sessao']
                            conversa = base.Conversa(cliente_id=cliente.id)
                            db.add(conversa)
                            db.commit()
                            estado = dict(recursos[arm], cliente=cliente, conversa=conversa, session=db,
                                          messages=[base.SystemMessage(content=base.inicializacao.carregar_prompt())],
                                          tentativas_sem_contexto=0)
                        antes = db.scalar(base.select(base.Mensagem.id).order_by(base.Mensagem.id.desc()).limit(1)) or 0
                        ini = monotonic()
                        resultado = pipeline.processar_pergunta(turno['fala'], estado, **manifesto['bracos'][arm])
                        gravadas = db.scalars(base.select(base.Mensagem).where(base.Mensagem.id > antes)
                                             .order_by(base.Mensagem.id)).all()
                        auditar_turno(turno, estado, conversa, resultado, gravadas)
                        executados += 1
                        coleta.salvar('turnos.jsonl', dict(coleta.contexto, fala=turno['fala'],
                            oraculo=turno['esperado'], resultado=resultado,
                            pendencia=estado.get('esclarecimento_pendente'),
                            gravadas=[(m.remetente, m.conteudo) for m in gravadas],
                            latencia_ms=(monotonic()-ini)*1000))
                        if (coleta.parada or resultado.get('motivo') in
                                ('suficiencia_falhou','transferencia_contingencia','identidade_sessao_invalida')):
                            raise InterromperColeta(coleta.parada or resultado['motivo'])
                        if resultado.get('transferiu') or resultado['tipo'] == 'saida':
                            break
                concluidos[arm] += 1
                coleta.salvar('atendimentos.jsonl', dict(contexto, executados=executados,
                    previstos=len(turnos), latencia_ms=(monotonic()-inicio)*1000))
    except (Exception, InterromperColeta, KeyboardInterrupt) as erro:
        coleta.falha_sem_resposta(erro)
        coleta.parada = coleta.parada or (str(erro) if isinstance(erro,(base.Parada,InterromperColeta))
                                        else type(erro).__name__)
        coleta.salvar('eventos.jsonl', dict(coleta.contexto, parada=coleta.parada))
    finally:
        for motor in bancos.values():
            motor.dispose()
    final = dict(atendimentos=dict(concluidos), envios=dict(coleta.contagens), usd_conhecido=coleta.usd,
                 consumo_desconhecido=coleta.desconhecidos, parada=coleta.parada, manifesto=DIGEST)
    (destino / 'coleta.json').write_text(json.dumps(final, indent=2))
    return final


def auditar_turno(turno, estado, conversa, resultado, gravadas):
    clientes = [m.conteudo for m in gravadas if m.remetente == 'cliente']
    respostas = [m.conteudo for m in gravadas if m.remetente == 'max']
    exibida = []
    if resultado['tipo'] == 'needs_more_information':
        exibida = [resultado['mensagem_esclarecimento']]
    elif resultado['tipo'] == 'resposta' and not resultado['transferiu']:
        exibida = [resultado['reply']]
    if (clientes not in ([], [turno['fala']]) or respostas != exibida
            or any(m.conversa_id != conversa.id for m in gravadas)):
        raise InterromperColeta('violacao_persistencia')
    if resultado.get('origem_transferencia'):
        if (clientes != [turno['fala']] or respostas or estado.get('esclarecimento_pendente')
                or resultado['reply'] or resultado['tool_calls']):
            raise InterromperColeta('estado_terminal_invalido')


if __name__ == '__main__':
    from simular_bateria_transferencia_integrada import simular
    parser = argparse.ArgumentParser()
    parser.add_argument('destino', type=Path)
    parser.add_argument('socket')
    opcoes = parser.parse_args()
    simular(opcoes.destino, opcoes.socket)
