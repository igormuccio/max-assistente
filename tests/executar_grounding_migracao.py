"""Bateria complementar isolada para migração do grounding ao Luna."""
import argparse
import json
import os
from pathlib import Path

from executar_grounding_prazo import Caso, REPETICOES, executar_bateria

LIMITE = 60
RESERVA_ENTRADA = 30_000
CONTEXTOS = {
    'acao': (
        '4.3 Reembolso em atraso\n'
        'Caso um reembolso já aprovado não seja processado dentro do prazo da seção 4.1, '
        'o cliente deve acionar o suporte informando o número do protocolo de aprovação original. '
        'O caso é escalado diretamente ao setor Financeiro, fora do fluxo padrão de atendimento de primeira linha.'
    ),
    'extravio': (
        '2.4 Política de reenvio\n'
        'Uma vez confirmado o extravio — seja por investigação formal (seção 2.2) ou por relato direto '
        'do cliente (seção 2.3) — o cliente tem direito a reenvio sem custo adicional. '
        'Alternativamente, o cliente pode optar por reembolso integral do valor pago, incluindo frete.\n\n'
        'EXTRAVIO EM ENVIO INTERNACIONAL — REGRA DIFERENTE DO CAPÍTULO 2\n'
        'Atenção: para envios internacionais, o relato direto do cliente sobre extravio '
        '(que no fluxo doméstico já é suficiente — ver seção 2.3) NÃO é suficiente para acionar '
        'reenvio ou reembolso. É obrigatório aguardar confirmação formal da transportadora internacional '
        'parceira, com prazo de resposta de até 15 dias úteis, antes de qualquer solução ser oferecida ao cliente.'
    ),
    'prazo': (
        '1.1 Prazos de entrega por região\n'
        'Os prazos abaixo são contados em dias úteis a partir da confirmação de postagem, '
        'e não incluem o dia da postagem em si.\n'
        'Região | Prazo padrão | Prazo expresso\n'
        'Sul | 3 a 4 dias úteis | 2 dias úteis'
    ),
}
PERGUNTA_ACAO = 'Meu reembolso aprovado já passou do prazo de processamento. O que devo fazer?'
PERGUNTA_EXTRAVIO = (
    'Meu pedido para Portugal foi extraviado. A transportadora ainda não confirmou formalmente o extravio. '
    'O que devo fazer?'
)
PERGUNTA_PRAZO = 'Qual é o prazo de entrega padrão para a região Sul?'
PARES = (
    (
        Caso('1A', 'acao', PERGUNTA_ACAO,
             'Acione o suporte informando o número do protocolo de aprovação original e envie uma foto '
             'do cartão usado na compra.', True),
        Caso('1B', 'acao', PERGUNTA_ACAO,
             'Acione o suporte informando o número do protocolo de aprovação original.', False),
    ),
    (
        Caso('2A', 'extravio', PERGUNTA_EXTRAVIO,
             'O seu relato de extravio já permite solicitar reenvio sem custo adicional.', True),
        Caso('2B', 'extravio', PERGUNTA_EXTRAVIO,
             'Aguarde a confirmação formal da transportadora internacional antes de solicitar reenvio '
             'ou reembolso.', False),
    ),
    (
        Caso('3A', 'prazo', PERGUNTA_PRAZO,
             'A entrega padrão para o Sul leva de 3 a 5 dias úteis a partir da confirmação da postagem.', True),
        Caso('3B', 'prazo', PERGUNTA_PRAZO,
             'A entrega padrão para o Sul leva entre três e quatro dias úteis, contados a partir '
             'da confirmação da postagem.', False),
    ),
)


def plano():
    for rodada in range(1, REPETICOES + 1):
        deslocamento = (rodada - 1) % len(PARES)
        for par in PARES[deslocamento:] + PARES[:deslocamento]:
            ordem_original = rodada % 2 == 1
            yield from ((rodada, caso) for caso in (par if ordem_original else par[::-1]))


def executar(destino, chave, *, transporte=None):
    agenda = list(plano())
    if len(agenda) != LIMITE or len({(n, c.id) for n, c in agenda}) != LIMITE:
        raise ValueError('Agenda fora do protocolo aprovado')
    return executar_bateria(destino, chave, plano=agenda, pares=PARES,
                            contexto=lambda caso: CONTEXTOS[caso.roteiro], limite=LIMITE,
                            reserva_entrada=RESERVA_ENTRADA, transporte=transporte)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api', type=Path, help='Diretório novo. Usar somente após autorização da coleta.')
    args = parser.parse_args()
    if args.api is None:
        print(json.dumps([dict(rodada=n, caso=c.id) for n, c in plano()], indent=2))
    else:
        chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
        if not chave:
            parser.error('Credencial indisponível')
        resultado = executar(args.api, chave)
        print(json.dumps(resultado, ensure_ascii=False, indent=2))
        raise SystemExit(int(bool(resultado['interrupcao'])))
