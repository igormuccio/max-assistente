"""Substitui somente o texto enviado, usando o verificador condicional vigente."""
from pathlib import Path

import verificacao_llm

PROMPT = Path(__file__).with_name('fixtures') / 'prompt_suficiencia_v4.txt'


def verificar(llm, pergunta, pendencia=()):
    template = PROMPT.read_text(encoding='utf-8').removesuffix('\n')

    class Adaptador:
        def with_structured_output(self, *args, **kwargs):
            ferramenta = llm.with_structured_output(*args, **kwargs)

            class Invocacao:
                def invoke(self, prompt):
                    blocos = prompt.split('\n\n', 2)
                    _, marcador, entrada = prompt.rpartition('\nEntrada: ')
                    if len(blocos) != 3 or not marcador:
                        raise RuntimeError('Formato do verificador condicional divergente')
                    return ferramenta.invoke(template.format(
                        instrucao_continuidade=blocos[1], entrada=entrada))

            return Invocacao()

    return verificacao_llm.verificar_informacao_suficiente(Adaptador(), pergunta, pendencia)
