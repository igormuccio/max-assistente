"""Provedor sintético e verificações independentes da simulação nominal."""
import asyncio
import json
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

import httpx

import executar_bateria_transferencia_integrada as executor
from test_bateria_integrada_max import ProvedorSimulado


class Provedor:
    def __init__(self):
        self.provedores = {a: ProvedorSimulado() for a in 'ABC'}
        _, plano = executor.carregar()
        for provedor in self.provedores.values():
            for r, _, turnos in plano:
                if r['bloco'] != 'dirigido':
                    continue
                id_ = r['caso']
                resultados = []
                for t, turno in enumerate(turnos, 1):
                    prefixo = id_ == 'D5' and t == 1
                    positivo = self.positivo(id_, t)
                    resultados.append(dict(turno, dados=['tipo_destino'] if prefixo else [],
                        historico=False, resultado='esclarecimento' if prefixo else 'resposta',
                        exemplo='TRANSFER_HUMANO' if positivo else 'Resposta sintética de controle.'))
                provedor.roteiros[id_] = dict(turnos=resultados)
        self.tentativas = []
        self.pendencia_retry = None
        self.injetou_retry = False

    @staticmethod
    def positivo(caso, turno):
        return caso in ('D3', 'D4') or (caso == 'D5' and turno == 2)

    def sync(self, req):
        r = req.extensions['max_registro']
        resposta = self.provedores[r['braco']](req)
        if r['tipo'] == 'chat':
            return resposta
        corpo = resposta.json()
        corpo['model'] = executor.anterior.RETORNO_EMBEDDINGS
        for item in corpo['data']:
            if r.get('roteiro') == 'D1' and r['etapa'] == 'saudacao':
                item['embedding'] = [.5, .8660254]
            item['embedding'] += [0.] * (executor.anterior.DIMENSAO_EMBEDDINGS - 2)
        return httpx.Response(200, json=corpo)

    async def async_(self, req):
        r = req.extensions['max_registro']
        self.tentativas.append(r['envio'])
        if not self.injetou_retry:
            self.injetou_retry = True
            self.pendencia_retry = req.content
            raise httpx.ReadError('conexão simulada sem resposta', request=req)
        if self.pendencia_retry is not None:
            assert req.content == self.pendencia_retry
            self.pendencia_retry = None
        provedor = self.provedores[r['braco']]
        turno = provedor.roteiros[r['roteiro']]['turnos'][r['turno'] - 1]
        positivo = turno['exemplo'] == 'TRANSFER_HUMANO' or turno['resultado'] == 'transferencia'
        chamada = dict(id='mock-transferencia', type='function', function=dict(name='classificar',
            arguments=json.dumps(dict(solicita_atendimento_humano=positivo))))
        return httpx.Response(200, json=dict(id='mock', model='gpt-6-luna', created=1,
            choices=[dict(index=0, finish_reason='tool_calls',
                message=dict(role='assistant', content=None, tool_calls=[chamada]))],
            usage=dict(prompt_tokens=300, completion_tokens=24, total_tokens=324)))


def linhas(destino, n):
    return [json.loads(l) for l in (destino / n).read_text().splitlines()]


def testar_travas(destino):
    async def caso(nome, limites, reserva, usd, n, motivo):
        pasta = destino / nome
        pasta.mkdir()
        m = executor.Medidor(pasta)
        m.contexto = dict(etapa='classificador_prioritario', braco='B')
        m.usd = usd
        atingidos = []

        async def fake(req):
            atingidos.append(req)
            raise httpx.ReadError('simulado', request=req)

        transport = executor.TransportePrioritario(m, httpx.MockTransport(fake))
        req = lambda: httpx.Request('POST','https://api.openai.com/v1/chat/completions',
                                    json=dict(model='gpt-6-luna', messages=[]))
        with patch.object(executor.base,'LIMITES',limites), patch.object(executor.base,'RESERVA',reserva):
            for _ in range(n):
                try:
                    await transport.handle_async_request(req())
                except httpx.ReadError:
                    pass
            try:
                await transport.handle_async_request(req())
            except executor.InterromperColeta as erro:
                assert str(erro) == motivo
            else:
                raise AssertionError('admissão indevida')
        assert len(atingidos) == m.contagens['chat'] == m.desconhecidos == n
        assert m.em_voo is None
    asyncio.run(caso('limite_chat', {'chat':1,'embeddings':650}, .25, 0, 1, 'limite_transporte'))
    asyncio.run(caso('reserva', {'chat':850,'embeddings':650}, .25, .25, 0, 'reserva_observacional'))
    pasta = destino / 'limite_embeddings'
    pasta.mkdir()
    m = executor.Medidor(pasta)
    m.contexto = dict(etapa='inicializacao', braco='A')
    m.contagens['embeddings'] = 650
    with patch.object(executor.base,'LIMITES',{'chat':850,'embeddings':650}):
        try:
            m.enviar(httpx.Request('POST','https://api.openai.com/v1/embeddings',
                                  json=dict(model='text-embedding-ada-002', input=['mock'])))
        except executor.InterromperColeta:
            assert m.parada == 'limite_transporte' and m.contagens['embeddings'] == 650
        else:
            raise AssertionError('admissão indevida de embeddings')


def simular(destino, socket, *, adaptadores=False):
    provedor = Provedor()
    with ExitStack() as stack:
        if adaptadores:
            # Simula a fronteira de rede dos clientes internos, mantendo ativos
            # os adaptadores e todos os controles de admissão da rota real.
            for cliente, handler in ((httpx.Client, provedor.sync), (httpx.AsyncClient, provedor.async_)):
                resolver = cliente._transport_for_url
                mock = httpx.MockTransport(handler)

                def resolver_simulado(self, url, resolver=resolver, mock=mock):
                    transporte = resolver(self, url)
                    return transporte if isinstance(transporte, (httpx.MockTransport, executor.TransportePrioritario)) else mock

                stack.enter_context(patch.object(cliente, '_transport_for_url', resolver_simulado))
            stack.enter_context(patch.dict('os.environ', dict(executor.base.MODELOS, OPENAI_API_KEY='mock-local',
                                                             HTTPS_PROXY='http://localhost:1')))
            final = executor.executar(destino, socket, rede_real_autorizada=True)
        else:
            final = executor.executar(destino, socket, sync_handler=provedor.sync, async_handler=provedor.async_)
    assert not final['parada'], (final, linhas(destino,'eventos.jsonl'))
    _, plano = executor.carregar()
    atendimentos = linhas(destino, 'atendimentos.jsonl')
    assert final['atendimentos'] == dict.fromkeys('ABC',30)
    assert [(x['roteiro'],x['repeticao'],x['braco']) for x in atendimentos] == [
        (r['caso'],r['rep'],a) for r,a,_ in plano]
    envios, respostas = (linhas(destino,n) for n in ('envios.jsonl','respostas.jsonl'))
    chaves = lambda lista: {(r['tipo'],r['envio']) for r in lista}
    assert len(envios) == len(respostas) == len(chaves(envios)) == len(chaves(respostas))
    assert chaves(envios) == chaves(respostas)
    assert abs(sum(r['custo_usd'] or 0 for r in respostas)-final['usd_conhecido']) < 1e-12
    prior = [r for r in envios if r['etapa']=='classificador_prioritario']
    assert [r['envio'] for r in prior] == provedor.tentativas
    assert all(r['braco'] in 'BC' for r in prior)
    assert final['consumo_desconhecido'] == 1 and provedor.pendencia_retry is None
    turnos = linhas(destino,'turnos.jsonl')
    grupo = lambda r: (r['braco'],r.get('roteiro'),r.get('repeticao'),r.get('turno'))
    terminal = [r for r in turnos if r['resultado'].get('origem_transferencia')=='intencao_confirmada']
    assert Counter(r['braco'] for r in terminal)=={'B':8,'C':8}
    for r in terminal:
        assert [e['etapa'] for e in envios if grupo(e)==grupo(r)] == ['classificador_prioritario']
        assert len(r['gravadas']) == 1 and r['gravadas'][0][0] == 'cliente'
        assert not r['pendencia'] and r['resultado']['transferiu']
    saudacoes = [r for r in envios if r['etapa']=='saudacao']
    assert {r['braco'] for r in saudacoes} == {'A','B'}
    assert all(r['resultado']['tipo'] == ('resposta' if r['braco']=='C' else 'saudacao')
               for r in turnos if r['roteiro']=='D1')
    testar_travas(destino)
    print(final, 'turnos',len(turnos), 'terminais prioritários',len(terminal))
