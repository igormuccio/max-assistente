"""Segmento autorizado após os dois primeiros resultados parciais."""
import argparse
import json
from functools import partial
from types import SimpleNamespace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

import executar_bateria_transferencia_integrada as executor
from coletar_transferencia_integrada import CONGELAMENTO, exportar_evidencias
from transporte_retry_embeddings import provisao_luna, transporte_medido
from medidor_transferencia_decimal import CUSTO_INICIAL, MedidorDecimal, receber_decimal, dumps_decimal

RAIZ = Path('logs/application')
MANIFESTO = RAIZ / 'transferencia_integrada_preparacao/manifesto_execucao_decimal.json'
SEGMENTOS = ['transferencia_integrada_real', 'transferencia_integrada_extensao_real', 'transferencia_integrada_retry503_real']


def prevalidar():
    revisado = json.loads(MANIFESTO.read_text())
    congelado = json.loads(CONGELAMENTO.read_text())
    for m in (revisado, congelado):
        for arquivo, digest in m['arquivos'].items():
            if executor.base.sha(Path(arquivo)) != digest:
                raise ValueError(f'Instrumentação divergente: {arquivo}')
    config, plano = executor.carregar()
    prefixo = []
    for segmento in SEGMENTOS:
        raiz = RAIZ / segmento
        for linha in (raiz / 'SHA256SUMS').read_text().splitlines():
            digest, nome = linha.split('  ', 1)
            if executor.base.sha(raiz / nome) != digest:
                raise ValueError('Registros anteriores divergentes')
        atendimentos = raiz / 'atendimentos.jsonl'
        for linha in atendimentos.read_text().splitlines() if atendimentos.exists() else ():
            a = json.loads(linha)
            prefixo.append((a['roteiro'], a['repeticao'], a['braco']))
    if len(prefixo) != 11 or prefixo != [(r['caso'], r['rep'], a) for r, a, _ in plano[:11]]:
        raise ValueError('Prefixo não confere com agenda')
    roteiro, arm, _ = plano[11]
    if (roteiro['caso'], roteiro['rep'], arm) != ('orientacao-condicional', 1, 'A'):
        raise ValueError('Reinício não autorizado para este ponto')
    extensao = json.loads((RAIZ / SEGMENTOS[-1] / 'coleta.json').read_text(), parse_float=Decimal)
    if (extensao['envios'] != dict(chat=86, embeddings=86) or extensao['consumo_desconhecido'] != 2
            or extensao['usd_conhecido'] != CUSTO_INICIAL):
        raise ValueError('Contabilização histórica divergente')
    return config, plano[11:]


def executar(destino, socket):
    config, sufixo = prevalidar()
    config['limites']['reserva_usd'] = Decimal('0.25')
    load_dotenv('.env')
    if executor.base.configurar_modelos() != config['modelos']:
        raise ValueError('Perfis efetivos divergentes')
    preparar_original = executor.preparar_recursos
    medidores = []

    def recursos(stack, medidor, destino, chave, transporte):
        return preparar_original(stack, medidor, destino, chave,
                                 transporte_medido(medidor, transporte.handler))

    def medidor(pasta):
        m = MedidorDecimal(pasta, limite_chat=None)
        m.limite_chat = partial(provisao_luna, encoding=m.tokens)
        medidores.append(m)
        return m

    with (patch.object(executor, 'carregar', return_value=(config, sufixo)),
          patch.object(executor, 'Medidor', medidor),
          patch.object(executor, 'preparar_recursos', recursos),
          patch.object(executor.base.Coleta, 'receber', receber_decimal),
          patch.object(executor, 'json', SimpleNamespace(loads=json.loads, dumps=dumps_decimal))):
        final = executor.executar(destino, socket, rede_real_autorizada=True)
    exportar_evidencias(destino)
    provisao = str(medidores[0].provisao_pendente)
    registro = dict(final, provisao_pendente_usd=provisao, prefixo_atendimentos=11,
                    primeira_posicao=11, inicio='A/orientacao-condicional/R1/T1',
                    manifesto_revisado=executor.base.sha(MANIFESTO))
    (destino / 'segmento_revisado.json').write_text(json.dumps(registro, indent=2))
    return registro


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('destino', type=Path)
    p.add_argument('socket')
    p.add_argument('--autorizar-rede-real', action='store_true', required=True)
    args = p.parse_args()
    print(executar(args.destino, args.socket), flush=True)
