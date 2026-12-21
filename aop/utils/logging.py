import logging
from logging.handlers import RotatingFileHandler

logger = logging.getLogger()

def init_logger(log_file=None, log_file_level=logging.NOTSET):
    formatter = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s")
    logger.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.handlers = [console_handler]
    if log_file:
        file_handler = RotatingFileHandler(log_file, maxBytes=1000000, backupCount=3)
        file_handler.setLevel(log_file_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger
