"""Variantes experimentais independentes do snapshot V2 condicional."""
from pathlib import Path
from types import ModuleType

SNAPSHOT = Path(__file__).parent / 'fixtures/historico_condicional_v2/verificacao_llm.py'
REGRA_ORIGINAL = (
    '- Prazo de entrega: use região para a rota doméstica e país para a internacional quando precisar escolher uma faixa.'
)
REGRA_PROPOSTA = (
    REGRA_ORIGINAL + ' Para determinar o prazo aplicável a um pedido internacional específico, '
    'exija o país de destino se ainda não informado, inclusive quando a rota internacional vier como complemento.'
)


def carregar(variante):
    fonte = SNAPSHOT.read_text(encoding='utf-8')
    if variante == 'postagem':
        original = "    TEMPO_DESDE_PEDIDO = 'tempo_desde_pedido'"
        proposta = "    CONFIRMACAO_POSTAGEM = 'confirmacao_postagem'"
    elif variante == 'prazo':
        original, proposta = REGRA_ORIGINAL, REGRA_PROPOSTA
    elif variante != 'v2':
        raise ValueError(f'Variante experimental desconhecida: {variante}')
    if variante != 'v2':
        if fonte.count(original) != 1:
            raise ValueError('Trecho esperado não encontrado de forma única no snapshot V2')
        fonte = fonte.replace(original, proposta, 1)
    modulo = ModuleType(f'verificador_v2_{variante}')
    exec(compile(fonte, str(SNAPSHOT), 'exec', dont_inherit=True), vars(modulo))
    return modulo
