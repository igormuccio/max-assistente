"""Retomada autorizada por atendimento, externa à execução funcional do Max."""
import argparse
import json
from collections import Counter
from decimal import Decimal
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import patch

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.sql import text

import coletar_transferencia_decimal as anterior
import executar_bateria_integrada_v2_b as bancos_legados
from medidor_transferencia_decimal import MedidorDecimal, dumps_decimal, receber_decimal
from transporte_retry_embeddings import RESERVA, provisao_luna, transporte_medido

ex = anterior.executor
MANIFESTO = anterior.MANIFESTO.with_name('manifesto_execucao_reinicio.json')
INICIAL = dict(envios=dict(chat=103, embeddings=106), usd_conhecido='0.01421258',
               provisao_pendente_usd='0.03450870', consumo_desconhecido=3)


def linhas(pasta, nome):
    arquivo = pasta / f'{nome}.jsonl'
    return [json.loads(linha) for linha in arquivo.read_text().splitlines()] if arquivo.exists() else []


def chave(registro):
    return registro['roteiro'], registro['repeticao'], registro['braco']


def chave_agenda(item):
    r, arm, _ = item
    return r['caso'], r['rep'], arm


def verificar_segmento(pasta, agenda, saldo, final):
    """Reconcilia a trilha antes de permitir uma segunda tentativa."""
    atendimentos = linhas(pasta, 'atendimentos')
    completas = [chave(r) for r in atendimentos]
    if completas != [chave_agenda(a) for a in agenda[:len(completas)]]:
        raise ValueError('ordem_de_atendimentos_divergente')
    if Counter(r['braco'] for r in atendimentos) != final['atendimentos']:
        raise ValueError('totais_de_atendimentos_divergentes')
    envios = linhas(pasta, 'envios')
    respostas = linhas(pasta, 'respostas')
    ids = lambda rows: [(r['tipo'], r['envio']) for r in rows]
    e, r = ids(envios), ids(respostas)
    if len(e) != len(set(e)) or e != r:
        raise ValueError('envios_e_respostas_divergentes')
    for tipo, teto in [('chat', 850), ('embeddings', 650)]:
        inicial, fim = saldo['envios'][tipo], final['envios'][tipo]
        if fim > teto or [i for t, i in e if t == tipo] != list(range(inicial+1, fim+1)):
            raise ValueError('contagem_cumulativa_divergente')
    conhecidos = sum((Decimal(r['custo_usd']) for r in respostas
                      if r['custo_usd'] is not None), Decimal(0))
    incertos = [r for r in respostas if r['custo_usd'] is None]
    provisoes = sum((Decimal(r['provisao_usd']) for r in incertos), Decimal(0))
    if (conhecidos + Decimal(saldo['usd_conhecido']) != Decimal(final['usd_conhecido'])
            or provisoes + Decimal(saldo['provisao_pendente_usd']) != Decimal(final['provisao_pendente_usd'])
            or len(incertos) + saldo['consumo_desconhecido'] != final['consumo_desconhecido']):
        raise ValueError('contabilizacao_cumulativa_divergente')
    return len(completas), respostas


def elegivel(pasta, item, final, respostas, reiniciados):
    if final['parada'] != 'stream_incompleto' or not respostas:
        return False
    alvo = chave_agenda(item)
    eventos = linhas(pasta, 'eventos')
    ultimo = respostas[-1]
    if (alvo in reiniciados or len(eventos) != 1 or chave(eventos[0]) != alvo
            or eventos[0]['parada'] != 'stream_incompleto'
            or ultimo['falha_telemetria'] != 'stream_incompleto'
            or ultimo['http'] != 200 or ultimo['tipo'] != 'chat'
            or ultimo['etapa'] not in ('geracao', 'decisao_tools')
            or chave(ultimo) != alvo or ultimo['turno'] != eventos[0]['turno']):
        return False
    return (all(final['envios'][k] < teto for k, teto in [('chat',850),('embeddings',650)])
            and Decimal(final['usd_conhecido']) + Decimal(final['provisao_pendente_usd']) < RESERVA)


def rodada(pasta, socket, config, sufixo, saldo):
    preparar = ex.preparar_recursos
    url = bancos_legados.url
    etiqueta = uuid4().hex[:12]
    motores = create_engine(url(socket, 'postgres'), isolation_level='AUTOCOMMIT')
    try:
        with motores.connect() as conn:
            for arm in 'abc':
                conn.execute(text(f'CREATE DATABASE arm{arm}_{etiqueta}'))
    finally:
        motores.dispose()

    def recursos(stack, m, destino, chave_api, transporte):
        return preparar(stack, m, destino, chave_api, transporte_medido(m, transporte.handler))

    medidores = []

    def medidor(destino):
        m = MedidorDecimal(destino, limite_chat=None)
        m.limite_chat = partial(provisao_luna, encoding=m.tokens)
        m.contagens.update(saldo['envios'])
        m.usd = Decimal(saldo['usd_conhecido'])
        m.provisao_pendente = Decimal(saldo['provisao_pendente_usd'])
        m.desconhecidos = saldo['consumo_desconhecido']
        medidores.append(m)
        return m

    with (patch.object(ex, 'carregar', return_value=(config, sufixo)),
          patch.object(ex, 'Medidor', medidor),
          patch.object(ex, 'preparar_recursos', recursos),
          patch.object(bancos_legados, 'url', lambda socket, db: url(socket, f'{db}_{etiqueta}')),
          patch.object(ex.base.Coleta, 'receber', receber_decimal),
          patch.object(ex, 'json', SimpleNamespace(loads=json.loads, dumps=dumps_decimal))):
        final = ex.executar(pasta, socket, rede_real_autorizada=True)
    anterior.exportar_evidencias(pasta)
    final.update(provisao_pendente_usd=str(medidores[0].provisao_pendente),
                 arquivo_manifesto=ex.base.sha(MANIFESTO), destino=str(pasta))
    (pasta/'segmento_revisado.json').write_text(dumps_decimal(final, indent=2))
    arquivos = sorted(p for p in pasta.iterdir() if p.is_file())
    (pasta/'SHA256SUMS').write_text(''.join(f'{ex.base.sha(p)}  {p.name}\n' for p in arquivos))
    return final


def controlar(destino, agenda, executar_rodada, saldo, reiniciados):
    destino.mkdir(mode=0o700)
    posicao, passos = 0, []
    while posicao < len(agenda):
        pasta = destino / f'segmento_{len(passos)+1:02d}'
        final = executar_rodada(pasta, agenda[posicao:], saldo)
        try:
            n, respostas = verificar_segmento(pasta, agenda[posicao:], saldo, final)
        except ValueError as erro:
            final = dict(final, parada_integridade=str(erro))
            n, respostas = 0, []
        posicao += n
        alvo = chave_agenda(agenda[posicao]) if posicao < len(agenda) else None
        reiniciar = alvo is not None and respostas and elegivel(
            pasta, agenda[posicao], final, respostas, reiniciados)
        passos.append(dict(base=saldo, acumulado=final, novos_atendimentos=n,
                           interrompido=alvo, reinicio_autorizado=bool(reiniciar)))
        (destino/'consolidado.json').write_text(dumps_decimal(
            dict(novos_atendimentos=posicao, passos=passos), indent=2))
        print(dumps_decimal(dict(novos=posicao, parada=final['parada'], reiniciar=bool(reiniciar))), flush=True)
        if not reiniciar:
            break
        reiniciados.add(alvo)
        saldo = final
    return dict(novos_atendimentos=posicao, passos=passos)


def prevalidar():
    config, agenda = ex.carregar()
    manifesto = json.loads(MANIFESTO.read_text())
    for p, esperado in manifesto['arquivos'].items():
        if ex.base.sha(Path(p)) != esperado:
            raise ValueError(f'Hash divergente: {p}')
    nomes = [*anterior.SEGMENTOS, 'transferencia_integrada_decimal_real']
    historico = []
    for nome in nomes:
        pasta = anterior.RAIZ / nome
        for linha in (pasta/'SHA256SUMS').read_text().splitlines():
            h, n = linha.split('  ', 1)
            if ex.base.sha(pasta/n) != h:
                raise ValueError('Hash histórico divergente')
        historico.extend(chave(a) for a in linhas(pasta, 'atendimentos'))
    if historico != [chave_agenda(a) for a in agenda[:14]]:
        raise ValueError('Prefixo histórico divergente')
    pasta = anterior.RAIZ / nomes[-1]
    final = json.loads((pasta/'segmento_revisado.json').read_text(), parse_float=Decimal)
    if any(final[k] != v for k,v in INICIAL.items()):
        raise ValueError('Acumulado histórico divergente')
    sufixo = agenda[14:]
    alvo = chave_agenda(sufixo[0])
    if alvo != ('extravio-internacional', 1, 'B') or not elegivel(
            pasta, sufixo[0], final, linhas(pasta, 'respostas'), set()):
        raise ValueError('Retomada histórica inelegível')
    config['limites']['reserva_usd'] = RESERVA
    return config, sufixo, alvo


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('destino', type=Path)
    p.add_argument('socket')
    p.add_argument('--autorizar-rede-real', action='store_true', required=True)
    args = p.parse_args()
    if not Path(args.socket, '.s.PGSQL.5432').is_socket():
        raise ValueError('É necessário PostgreSQL descartável por socket local')
    config, agenda, alvo = prevalidar()
    load_dotenv('.env')
    if ex.base.configurar_modelos() != config['modelos']:
        raise ValueError('Perfis efetivos divergentes')
    controlar(args.destino, agenda, lambda pasta, sufixo, saldo: rodada(pasta, args.socket, config, sufixo, saldo),
              INICIAL, {alvo})
