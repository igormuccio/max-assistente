from math import isfinite
from os import environ

MODELO_PADRAO = 'gpt-4o-mini'
MODELO_LUNA = 'gpt-6-luna'
TIMEOUT_SUFICIENCIA_PADRAO = 10.0


def opcoes_modelo(modelo, *, temperature, streaming=False):
    opcoes = {'model': modelo, 'temperature': temperature}
    if streaming:
        opcoes['streaming'] = True
    if modelo == MODELO_LUNA:
        opcoes.update(use_responses_api=False, reasoning_effort='none')
    return opcoes


def configurar_modelos(ambiente=None):
    ambiente = environ if ambiente is None else ambiente
    base = ambiente.get('MAX_MODELO_CHAT', '').strip() or MODELO_PADRAO
    opcoes = {
        papel: opcoes_modelo(
            ambiente.get(f'MAX_MODELO_{papel.upper()}', '').strip() or base,
            temperature=0.3 if papel == 'geracao' else 0,
            streaming=papel == 'geracao',
        )
        for papel in ('geracao', 'suficiencia', 'grounding', 'resumo')
    }
    valor = ambiente.get('MAX_TIMEOUT_SUFICIENCIA', '').strip()
    try:
        timeout = float(valor) if valor else TIMEOUT_SUFICIENCIA_PADRAO
    except ValueError:
        raise ValueError('MAX_TIMEOUT_SUFICIENCIA deve ser um número positivo e finito') from None
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError('MAX_TIMEOUT_SUFICIENCIA deve ser um número positivo e finito')
    opcoes['suficiencia'].update(max_retries=0, timeout=timeout, include_response_headers=True)
    return opcoes
