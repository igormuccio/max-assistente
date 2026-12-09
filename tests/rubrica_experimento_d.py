"""Rubrica de A preservada para a comparação histórica de D."""
import re
import unicodedata

from preparar_experimento_suficiencia import pontuar_turno


def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFD', (s or '').lower()) if not unicodedata.combining(c))

def sinais(s):
    return set(k for k,p in {
        'regiao':r'\bregia|\bestado\b|qual (?:e )?o seu estado',
        'pais_destino':r'\bpais\b|portugal.*estados unidos|estados unidos.*portugal',
        'tipo_destino':r'\btipo (?:de|do) destino|\bnacional\b.*\binternacional\b|\binternacional\b.*\bnacional\b',
        'tempo_desde_pedido':r'fez o pedido|feito o pedido|tempo desde o pedido|data (?:do pedido|da compra)|desde a compra|pedido foi feito|realizou o pedido|comprou|compra foi feita|pedido voce fez',
        'postagem':r'\bpostag|\bpostad|\bpostou',
        'confirmacao_transportadora':r'confirm.*(?:transportadora|parceir)|(?:transportadora|parceir).*confirm',
        'modalidade':r'\bmodalidade|\bexpresso|\bexpressa',
    }.items() if re.search(p,s))

def julgar(r,t):
    s=r['saida']; m=norm(s['mensagem_esclarecimento']); d=norm(s['descricao_outro'])
    caso=r['caso']; i=r['turno']; pedidos=sinais(m); dados=set(s['dados_faltantes'])
    # Julgamento de redundância usa a mensagem exibida e os fatos explícitos
    # ou necessariamente inferíveis do enunciado/pendência de referência.
    fornecidos=set()
    if caso=='atraso-sem-dados':
        fornecidos={'tipo_destino'}
    elif caso=='atraso-com-dados':
        fornecidos={'regiao','tipo_destino','tempo_desde_pedido'}
    elif caso in {'extravio-internacional','extravio-internacional-concessao'}:
        fornecidos={'tipo_destino'}
    elif caso in {'prazo-domestico','origem-nao-e-destino'}:
        fornecidos={'regiao','tipo_destino'}
    elif caso=='prazo-exterior':
        fornecidos={'tipo_destino','pais_destino'}
    elif caso=='complementos' and i>=2:
        fornecidos={'tipo_destino'} | ({'pais_destino'} if i==3 else set())
    elif caso in {'novo-assunto','continuidade-ambigua'} and i==1:
        fornecidos={'tipo_destino'}
    elif caso=='continuidade-ambigua' and i==2:
        fornecidos={'regiao','tipo_destino'}
    elif caso in {'atraso-postagem-controle','outro-postagem-positiva'}:
        fornecidos={'regiao','tipo_destino','modalidade'}
        fornecidos.add('postagem' if caso=='atraso-postagem-controle' else 'tempo_desde_pedido')
    repetiu=bool(fornecidos & pedidos)
    esperados=set(dados)-{'outro'}
    outro_alvo='confirmacao_transportadora' if caso=='extravio-internacional-concessao' else 'postagem'
    descricao_ok='outro' not in dados or outro_alvo in sinais(d)
    if 'outro' in dados:
        esperados.add(outro_alvo)
    mensagem_ok=(not m) if s['informacao_suficiente'] else bool(m) and esperados==pedidos
    if caso=='atraso-sem-dados' and 'regiao' in dados and 'sua regiao' in m:
        mensagem_ok=False
    if 'tipo_destino' in dados and not re.search(r'\bnacional\b.*\binternacional\b|\binternacional\b.*\bnacional\b',m):
        mensagem_ok=False
    resultado=pontuar_turno(t,s,mensagem_coerente=mensagem_ok,descricao_coerente=descricao_ok,dado_repetido=repetiu)
    if caso=='continuidade-ambigua' and i==2 and not s['informacao_suficiente']:
        # Insuficiência só é uma leitura válida se se refere à faixa internacional anterior.
        comparacao=('pais_destino' in pedidos and 'internacional' in m)
        resultado['suficiencia_correta']=comparacao
        resultado['contrato_correto'] &= comparacao
    return resultado

def revisar(r, t):
    if r['resultado']!='valida':
        r.update(tipo_falha=r['resultado'], gravidade='alta')
        return
    r.update(julgar(r,t))
    if not r['contrato_correto']:
        if (not r['continuidade_correta']
                or (r['caso']=='novo-assunto' and r['turno']==2
                    and 'pais_destino' in r['saida']['dados_faltantes'])):
            r.update(tipo_falha='conversacional',gravidade='alta')
        elif not r['suficiencia_correta'] and (r['consulta_geral'] or r['saida']['informacao_suficiente']):
            r.update(tipo_falha='semantica',gravidade='alta')
        elif not r['suficiencia_correta'] or r['dado_repetido']:
            r.update(tipo_falha='semantica',gravidade='media')
        else:
            r.update(tipo_falha='semantica',gravidade='baixa' if r['saida']['dados_faltantes']==['tipo_destino'] else 'media')
