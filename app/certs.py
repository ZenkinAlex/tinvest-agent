"""Сертификаты для доменов *.tbank.ru.

Часть серверов Т-Инвестиций (в том числе MCP) использует сертификаты Национального
удостоверяющего центра (Russian Trusted Root CA), которых нет в стандартном наборе Python.
Если указать в .env путь к файлу корневого сертификата (TINVEST_CA_FILE), мы соберём
общий файл: стандартные сертификаты certifi + сертификат Минцифры.
"""

import ssl

import certifi

from app import config


def ca_bundle_path():
    """Возвращает путь к набору сертификатов для проверки HTTPS.

    Если дополнительный сертификат не задан, возвращает стандартный набор certifi.
    """
    extra = config.TINVEST_CA_FILE
    if not extra:
        return certifi.where()
    bundle = config.DATA_DIR / "ca_bundle.pem"
    with open(certifi.where(), encoding="utf-8") as f:
        base = f.read()
    with open(extra, encoding="utf-8") as f:
        extra_pem = f.read()
    # убираем переводы строк Windows и гарантируем перенос между сертификатами
    bundle.write_text((base.strip() + "\n" + extra_pem.strip() + "\n").replace("\r", ""), encoding="utf-8")
    return str(bundle)


def ssl_context():
    """SSL-контекст с тем же набором сертификатов (нужен асинхронному HTTP-клиенту MCP)."""
    return ssl.create_default_context(cafile=ca_bundle_path())
