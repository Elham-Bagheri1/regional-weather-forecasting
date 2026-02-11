# logger.py
from pathlib import Path
import logging
from logging.handlers import RotatingFileHandler

def get_logger(name: str, logfile: Path = None, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logfile:
        handler = RotatingFileHandler(logfile, maxBytes=5_000_000, backupCount=3)
        handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        logger.addHandler(handler)
    return logger
