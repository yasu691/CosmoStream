"""
CosmoStream 共通ロガー設定モジュール

python_logger_rule に従い、アプリケーション全体のロギング設定を一元管理する。
エントリポイント（main.py）で configure_logging を一度呼び出すことで、
全モジュールで一貫した構造化ログが利用可能になる。
"""
import logging
import logging.handlers
import os
from typing import Optional
from pythonjsonlogger import jsonlogger

# ログ設定定数
LOG_DIR = "logs"
LOG_FILE_PATH = os.path.join(LOG_DIR, "cosmostream.log")
MAX_BYTES = 5 * 1024 * 1024  # 5MB
BACKUP_COUNT = 10
DEFAULT_LOG_LEVEL = logging.INFO

# 構造化ログフォーマット
JSON_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def configure_logging(
    level: int = DEFAULT_LOG_LEVEL,
    log_file_path: str = LOG_FILE_PATH,
    console_enabled: bool = True
) -> None:
    """
    アプリケーション全体のロギング設定を行う
    
    Args:
        level: ログレベル（デフォルト: INFO）
        log_file_path: ログファイルパス
        console_enabled: コンソール出力の有無（開発時True）
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 既存ハンドラをクリア
    if root_logger.hasHandlers():
        for handler in root_logger.handlers[:]:
            handler.close()
            root_logger.removeHandler(handler)

    # JSONフォーマッタ作成
    json_formatter = jsonlogger.JsonFormatter(JSON_FORMAT)

    # コンソールハンドラ（開発時）
    if console_enabled:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(json_formatter)
        root_logger.addHandler(console_handler)

    # ログディレクトリ作成
    log_dir = os.path.dirname(log_file_path)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # ローテーションファイルハンドラ
    file_handler = logging.handlers.RotatingFileHandler(
        log_file_path, 
        maxBytes=MAX_BYTES, 
        backupCount=BACKUP_COUNT,
        encoding="utf-8"
    )
    file_handler.setFormatter(json_formatter)
    root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    モジュール用ロガーを取得する便利関数
    
    Args:
        name: ロガー名（通常は __name__ を渡す）
        
    Returns:
        設定済みロガーインスタンス
    """
    return logging.getLogger(name)
