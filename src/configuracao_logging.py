import logging
from logging.config import dictConfig
from pathlib import Path


def configurar_logging(diretorio: Path) -> None:
    (diretorio / 'application').mkdir(parents=True, exist_ok=True)

    def handler(arquivo, nivel):
        return {
            'class': 'logging.FileHandler',
            'filename': str(arquivo),
            'level': nivel,
            'encoding': 'utf-8',
            'formatter': 'tecnico',
        }

    dictConfig({
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'tecnico': {'format': '%(asctime)s - %(levelname)s - %(name)s - %(message)s'},
        },
        'handlers': {
            'sistema': handler(diretorio / 'app.log', 'WARNING'),
            'aplicacao': handler(diretorio / 'application' / 'app.log', 'INFO'),
        },
        'root': {'level': 'WARNING', 'handlers': ['sistema']},
        'loggers': {
            'max': {'level': 'INFO', 'handlers': ['aplicacao'], 'propagate': False},
        },
    })
    logging.captureWarnings(True)
