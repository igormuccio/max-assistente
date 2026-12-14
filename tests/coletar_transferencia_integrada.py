"""Entrada explícita da bateria real, com verificação da instrumentação congelada."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from executar_bateria_transferencia_integrada import DIGEST, MANIFESTO, base, carregar, executar

CONGELAMENTO = MANIFESTO.with_name('manifesto_instrumentacao.json')


def exportar_evidencias(destino):
    """Preserva evidências por atendimento, sem publicar o vínculo junto das fichas."""
    grupos = defaultdict(lambda: dict(turnos=[], trilha=[]))
    for arquivo in ('turnos', 'trilha'):
        caminho = destino / f'{arquivo}.jsonl'
        if not caminho.exists():
            continue
        for linha in caminho.read_text().splitlines():
            dado = json.loads(linha)
            if not all(chave in dado for chave in ('braco', 'roteiro', 'repeticao')):
                continue
            if dado.get('etapa') == 'classificador_prioritario':
                continue
            chave = tuple(dado.pop(c) for c in ('braco', 'roteiro', 'repeticao'))
            resultado = dado.get('resultado')
            if isinstance(resultado, dict):
                resultado.pop('origem_transferencia', None)
                if resultado.get('transferiu'):
                    resultado.pop('motivo', None)
            for campo in ('envio', 'inicio', 'entrada_estimada', 'modelo', 'latencia_ms'):
                dado.pop(campo, None)
            grupos[chave][arquivo].append(dado)
    fichas, vinculos = [], {}
    for (braco, roteiro, repeticao), registros in grupos.items():
        id_ = uuid4().hex
        fichas.append(dict(id=id_, roteiro=roteiro, **registros))
        vinculos[id_] = dict(braco=braco, roteiro=roteiro, repeticao=repeticao)
    for nome, dados in (('fichas_cegas', sorted(fichas, key=lambda f:f['id'])),
                        ('vinculos_adjudicacao', vinculos)):
        with (destino / f'{nome}.json').open('x') as arquivo:
            json.dump(dados, arquivo, ensure_ascii=False, indent=2)


def principal():
    parser = argparse.ArgumentParser()
    parser.add_argument('--api', type=Path, required=True)
    parser.add_argument('--socket', required=True)
    parser.add_argument('--autorizar-rede-real', action='store_true', required=True)
    args = parser.parse_args()
    manifesto, _ = carregar()
    congelado = json.loads(CONGELAMENTO.read_text())
    if (congelado['manifesto_preparacao'] != DIGEST
            or any(base.sha(Path(path)) != digest for path, digest in congelado['arquivos'].items())):
        raise SystemExit('Instrumentação divergente do congelamento')
    load_dotenv('.env')
    if base.configurar_modelos() != manifesto['modelos']:
        raise SystemExit('Perfis efetivos divergentes')
    try:
        final = executar(args.api, args.socket, rede_real_autorizada=args.autorizar_rede_real)
    finally:
        if args.api.is_dir() and (args.api / 'coleta.json').exists():
            exportar_evidencias(args.api)
    print(final, flush=True)


if __name__ == '__main__':
    principal()
