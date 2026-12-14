"""Derivação do executor para retomar com os totais efetivamente enviados."""
import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

import coletar_transferencia_reinicio as anterior
from medidor_transferencia_decimal import (
    MedidorDecimal,
    TARIFA_CACHE,
    TARIFA_ENTRADA,
    TARIFA_SAIDA,
)
from transporte_retry_embeddings import RESERVA

ex = anterior.ex
MANIFESTO = anterior.MANIFESTO.with_name('manifesto_execucao_saldo.json')
ORIGEM = anterior.anterior.RAIZ
ULTIMO = ORIGEM / 'transferencia_integrada_reinicio_real/segmento_01'
SALDO = dict(envios=dict(chat=388, embeddings=278), usd_conhecido='0.06100152',
             provisao_pendente_usd='0.03451060', consumo_desconhecido=4)
DESLOCAMENTO = 86  # Espaço já ocupado pelos IDs brutos da rodada anterior.


class MedidorSaldo(MedidorDecimal):
    def __init__(self, destino, *, limite_chat):
        super().__init__(destino, limite_chat=limite_chat)
        # A rodada hospedeira carrega o saldo cumulativo após criar o medidor.
        self.contagens.clear()

    def salvar(self, nome, registro):
        if nome == 'envios.jsonl':
            registro['envio_logico'] = registro['envio']
            registro['envio'] += DESLOCAMENTO
        return super().salvar(nome, registro)


def verificar_segmento(pasta, agenda, saldo, final):
    """Confere a trilha sem reescrever IDs brutos nem usá-los como contadores."""
    ler = anterior.linhas

    def linhas_logicas(pasta, nome):
        linhas = ler(pasta, nome)
        if nome not in ('envios', 'respostas'):
            return linhas
        for registro in linhas:
            if registro['envio'] != registro['envio_logico'] + DESLOCAMENTO:
                raise ValueError('identificador_bruto_divergente')
        return [dict(r, envio=r['envio_logico']) for r in linhas]

    with patch.object(anterior, 'linhas', linhas_logicas):
        return VERIFICADOR_ANTERIOR(pasta, agenda, saldo, final)


VERIFICADOR_ANTERIOR = anterior.verificar_segmento


def prevalidar():
    config, agenda = ex.carregar()
    congelado = json.loads(MANIFESTO.read_text())
    for path, h in congelado['arquivos'].items():
        if ex.base.sha(Path(path)) != h:
            raise ValueError(f'Hash divergente: {path}')
    nomes = [*anterior.anterior.SEGMENTOS, 'transferencia_integrada_decimal_real']
    pastas = [*(ORIGEM / nome for nome in nomes), ULTIMO]
    atendimentos, ids = [], set()
    contagens = Counter()
    custo = Decimal(0)
    desconhecidos = 0
    provisao = Decimal('0.01761270')  # Chat 54 e embedding 85.
    maximos = Counter()
    for pasta in pastas:
        for linha in (pasta/'SHA256SUMS').read_text().splitlines():
            h, nome = linha.split('  ', 1)
            if ex.base.sha(pasta/nome) != h:
                raise ValueError('Hash histórico divergente')
        atendimentos.extend(anterior.chave(a) for a in anterior.linhas(pasta, 'atendimentos'))
        envios = anterior.linhas(pasta, 'envios')
        respostas = anterior.linhas(pasta, 'respostas')
        chave = lambda r: (r['tipo'], r['envio'])
        es = [chave(r) for r in envios]
        if (es != [chave(r) for r in respostas] or len(set(es)) != len(es) or ids.intersection(es)):
            raise ValueError('Histórico com envios repetidos ou sem vínculo')
        ids.update(es)
        for r in respostas:
            tipo = r['tipo']
            contagens[tipo] += 1
            maximos[tipo] = max(maximos[tipo], r['envio'])
            if r['custo_usd'] is None:
                desconhecidos += 1
                if chave(r) not in {('chat', 54), ('embeddings', 85)}:
                    provisao += Decimal(r['provisao_usd'])
                continue
            cache = r.get('cache') or 0 if tipo == 'chat' else 0
            custo += ((r['entrada'] - cache) * TARIFA_ENTRADA + cache * TARIFA_CACHE
                      + r['saida'] * TARIFA_SAIDA)
    if (contagens != SALDO['envios'] or custo != Decimal(SALDO['usd_conhecido'])
            or provisao != Decimal(SALDO['provisao_pendente_usd'])
            or desconhecidos != SALDO['consumo_desconhecido']
            or any(maximos[t] - contagens[t] != DESLOCAMENTO for t in contagens)):
        raise ValueError('Saldo reconciliado divergente')
    if (len(atendimentos) != 28 or atendimentos != [anterior.chave_agenda(a) for a in agenda[:28]]
            or sum(n == 3 for n in Counter((r,s) for r,s,_ in atendimentos).values()) != 9):
        raise ValueError('Prefixo da agenda divergente')
    alvo = anterior.chave_agenda(agenda[28])
    eventos = anterior.linhas(ULTIMO, 'eventos')
    if (alvo != ('conversa-longa', 2, 'C') or len(eventos) != 1
            or anterior.chave(eventos[0]) != alvo or eventos[0]['parada'] != 'http_503_espera_fora_do_limite'):
        raise ValueError('Ponto autorizado de retomada divergente')
    config['limites']['reserva_usd'] = RESERVA
    return config, agenda[28:]


def executar(destino, socket):
    if not Path(socket, '.s.PGSQL.5432').is_socket():
        raise ValueError('É necessário PostgreSQL descartável por socket local')
    config, agenda = prevalidar()
    load_dotenv('.env')
    if ex.base.configurar_modelos() != config['modelos']:
        raise ValueError('Perfis efetivos divergentes')
    with (patch.object(anterior, 'MedidorDecimal', MedidorSaldo),
          patch.object(anterior, 'verificar_segmento', verificar_segmento),
          patch.object(anterior, 'MANIFESTO', MANIFESTO)):
        return anterior.controlar(
            destino, agenda, lambda pasta, sufixo, saldo: anterior.rodada(pasta, socket, config, sufixo, saldo),
            SALDO, {('correcao-novo-assunto', 1, 'A'), ('extravio-internacional', 1, 'B')})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('destino', type=Path)
    p.add_argument('socket')
    p.add_argument('--autorizar-rede-real', action='store_true', required=True)
    args = p.parse_args()
    executar(args.destino, args.socket)
