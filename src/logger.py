"""
CosmoStream 構造化ログヘルパーモジュール

各機能モジュールで使用する構造化ログ出力を簡単にするヘルパー関数群。
設計方針に従い、エントリ・エグジット・エラー・主要分岐でのログを統一形式で出力する。
"""
import logging
import time
from typing import Dict, Any, Optional
from contextlib import contextmanager


class StructuredLogger:
    """構造化ログ出力を簡単にするヘルパークラス"""
    
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        
    def log_entry(self, event: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        """処理開始ログを出力"""
        self._log(logging.INFO, event, message, data)
    
    def log_exit(self, event: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        """処理終了ログを出力"""
        self._log(logging.INFO, event, message, data)
        
    def log_branch(self, event: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        """主要分岐ログを出力"""
        self._log(logging.INFO, event, message, data)
        
    def log_error(self, event: str, message: str, error: Optional[Exception] = None, 
                  data: Optional[Dict[str, Any]] = None) -> None:
        """エラーログを出力"""
        error_data = data or {}
        if error:
            error_data["error_type"] = type(error).__name__
            error_data["error_message"] = str(error)
        self._log(logging.ERROR, event, message, error_data, exc_info=error is not None)
        
    def log_debug(self, event: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        """デバッグログを出力"""
        self._log(logging.DEBUG, event, message, data)
        
    def log_warning(self, event: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        """警告ログを出力"""
        self._log(logging.WARNING, event, message, data)
        
    def _log(self, level: int, event: str, message: str, 
             data: Optional[Dict[str, Any]] = None, exc_info: bool = False) -> None:
        """内部ログ出力関数"""
        extra = {
            "event": event,
        }
        if data:
            extra["data"] = data
            
        self.logger.log(level, message, extra=extra, exc_info=exc_info)


@contextmanager
def log_performance(logger: StructuredLogger, event: str, message: str):
    """
    処理時間を計測してログ出力するコンテキストマネージャ
    
    使用例:
    with log_performance(logger, "audio_convert", "音声変換処理"):
        # 何らかの重い処理
        convert_audio()
    """
    start_time = time.time()
    logger.log_entry(f"{event}_start", f"{message}開始")
    
    try:
        yield
        elapsed = time.time() - start_time
        logger.log_exit(
            f"{event}_complete", 
            f"{message}完了", 
            {"elapsed_seconds": round(elapsed, 3)}
        )
    except Exception as e:
        elapsed = time.time() - start_time
        logger.log_error(
            f"{event}_error", 
            f"{message}失敗", 
            error=e,
            data={"elapsed_seconds": round(elapsed, 3)}
        )
        raise


def get_structured_logger(name: str) -> StructuredLogger:
    """
    構造化ログ用ロガーを取得する便利関数
    
    使用例:
    logger = get_structured_logger(__name__)
    logger.log_entry("audio_record_start", "音声録音開始", {"device": "default"})
    """
    return StructuredLogger(name)


# よく使われるデータ項目のヘルパー関数群

def audio_data(duration_sec: float, file_size_bytes: int) -> Dict[str, Any]:
    """音声関連ログデータ"""
    return {
        "audio_duration_sec": round(duration_sec, 2),
        "file_size_bytes": file_size_bytes
    }


def text_data(text_length: int, word_count: int) -> Dict[str, Any]:
    """テキスト関連ログデータ（機密情報を含まない）"""
    return {
        "text_length": text_length,
        "word_count": word_count
    }


def performance_data(elapsed_seconds: float, success: bool) -> Dict[str, Any]:
    """パフォーマンス関連ログデータ"""
    return {
        "elapsed_seconds": round(elapsed_seconds, 3),
        "success": success
    }
