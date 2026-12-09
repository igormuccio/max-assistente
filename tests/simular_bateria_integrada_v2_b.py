"""Simulação local, sem clientes HTTP reais, da comparação contemporânea."""
import argparse
import json
from hashlib import sha256
from collections import Counter
from pathlib import Path

import httpx

import executar_bateria_integrada_v2_b as coleta
from test_bateria_integrada_max import ProvedorSimulado


class ProvedorPorBraco:
    def __init__(self):
        self.provedores = {a: ProvedorSimulado() for a in (1, 2)}

    def __call__(self, request):
        registro = request.extensions['max_registro']
        provedor = self.provedores[registro['braco']]
        resposta = provedor(request)
        if registro['tipo'] == 'chat':
            return resposta
        corpo = resposta.json()
        corpo['model'] = coleta.RETORNO_EMBEDDINGS
        for item in corpo['data']:
            item['embedding'] += [0.] * (coleta.DIMENSAO_EMBEDDINGS - 2)
        return httpx.Response(200, json=corpo)


def registros(destino, nome):
    return [json.loads(linha) for linha in (destino / nome).read_text().splitlines()]


def simular(destino, socket):
    meta = coleta.executar(destino, socket, 'mock', httpx.MockTransport(ProvedorPorBraco()))
    assert meta['interrupcao'] is None, (meta, registros(destino, 'eventos.jsonl'))
    assert meta['atendimentos_encerrados'] == {1: 18, 2: 18}
    assert len(registros(destino, 'turnos.jsonl')) == 104
    envios = registros(destino, 'envios.jsonl')
    respostas = registros(destino, 'respostas.jsonl')
    chaves = lambda linhas: {(r['tipo'],r['envio'],r['braco']) for r in linhas}
    assert len(chaves(envios)) == len(envios) == len(respostas) == len(chaves(respostas))
    assert chaves(envios) == chaves(respostas)
    assert all(r['custo_usd'] is not None and not r['falha_telemetria'] for r in respostas)
    assert abs(sum(r['custo_usd'] for r in respostas) - meta['custo_reportado_estimado_usd']) < 1e-12
    for r in respostas:
        if r['tipo'] == 'embeddings':
            assert r['modelo_solicitado'] == coleta.MODELO_EMBEDDINGS
            assert r['modelo_retornado'] == coleta.RETORNO_EMBEDDINGS
            assert set(r['dimensoes_embeddings']) == {1536}
            assert r['indice']
    indices = registros(destino, 'indices.jsonl')
    assert {r['braco'] for r in indices} == {1, 2}
    assert indices[0]['documentos_sha256'] == indices[1]['documentos_sha256']
    assert indices[0]['indices'] == indices[1]['indices']
    assert set(indices[0]['arquivos']).isdisjoint(indices[1]['arquivos'])
    for indice in indices:
        for nome, digest in indice['arquivos'].items():
            assert coleta.b.sha(destino / nome) == digest
    trilha = registros(destino, 'trilha.jsonl')
    for arm in (1, 2):
        subset = [r for r in trilha if r['braco'] == arm]
        entradas = [r for r in subset if 'entrada_modelo' in r]
        geracoes = [r for r in entradas if r['etapa'] == 'geracao']
        assert geracoes
        for r in geracoes:
            texto = r['entrada_modelo'][0]['content']
            esperado = ('d11805a2333df2b9f5ad12171eee2a757dc9d21c693b69d1a42a7c52adbc265c'
                        if arm == 1 else '8bfa6c66773b713ad3752d58cc646b91dadcd07330c581d0bbd39e602b6176f5')
            assert sha256(texto.encode()).hexdigest() == esperado
        for r in (r for r in entradas if r['etapa']=='suficiencia'):
            texto = json.dumps(r['entrada_modelo'], ensure_ascii=False)
            assert ('contexto_sessao' in texto) == (arm == 2)
            assert 'recuperar_relato' not in texto
        assert all('## Correspondência de relatos do histórico' not in r['entrada_modelo'][0]['content']
                   for r in entradas if r['etapa'] == 'decisao_tools')
        assert any('recorte' in r for r in subset) == (arm == 2)
        assert sum(r.get('resumo_instalado', False) for r in subset if r['roteiro'] == 'conversa-longa') == 4
    print(meta)
    print(Counter((r['braco'],r['tipo']) for r in envios))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destino', type=Path)
    parser.add_argument('socket')
    args = parser.parse_args()
    simular(args.destino, args.socket)
