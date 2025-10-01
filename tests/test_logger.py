"""
CosmoStream ロガーモジュールのテスト

正常系（ハッピーパス）のみをテストし、基本的な構造化ログ出力が動作することを確認する。
"""
import json
import logging
import tempfile
import os
import shutil
from unittest.mock import patch
import pytest

from src.logger_config import configure_logging, get_logger
from src.logger import (
    StructuredLogger, 
    get_structured_logger, 
    log_performance,
    audio_data,
    text_data,
    performance_data
)


class TestLoggerConfig:
    """logger_config.py の正常系テスト"""
    
    def test_configure_logging_basic(self):
        """基本的なロギング設定が正常に動作することを確認"""
        # Arrange
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "test.log")
            
            # Act
            configure_logging(level=logging.INFO, log_file_path=log_file)
            logger = get_logger("test_module")
            logger.info("テストメッセージ", extra={"event": "test", "data": {"key": "value"}})
            
            # Assert - ログファイルが作成されることを確認
            assert os.path.exists(log_file)
            
            # ログファイルの内容を確認
            with open(log_file, "r", encoding="utf-8") as f:
                log_line = f.read().strip()
                log_data = json.loads(log_line)
                
            assert log_data["levelname"] == "INFO"
            assert log_data["name"] == "test_module"
            assert log_data["message"] == "テストメッセージ"
            assert log_data["event"] == "test"
    
    def test_get_logger(self):
        """get_logger が適切なロガーインスタンスを返すことを確認"""
        # Arrange & Act
        logger = get_logger("test_logger")
        
        # Assert
        assert isinstance(logger, logging.Logger)
        assert logger.name == "test_logger"


class TestStructuredLogger:
    """StructuredLogger クラスの正常系テスト"""
    
    def setup_method(self):
        """各テストメソッド実行前に呼び出される"""
        self.temp_dir = tempfile.mkdtemp()
        self.log_file = os.path.join(self.temp_dir, "test_structured.log")
        configure_logging(level=logging.DEBUG, log_file_path=self.log_file)
        self.logger = StructuredLogger("test_structured")
    
    def teardown_method(self):
        """各テストメソッド実行後に呼び出される"""
        shutil.rmtree(self.temp_dir)
    
    def _get_latest_log_entry(self) -> dict:
        """最新のログエントリを取得するヘルパー"""
        with open(self.log_file, "r", encoding="utf-8") as f:
            lines = f.read().strip().split("\n")
            return json.loads(lines[-1])
    
    def test_log_entry(self):
        """log_entry が正常に動作することを確認"""
        # Arrange & Act
        test_data = {"operation": "start", "value": 123}
        self.logger.log_entry("process_start", "処理開始", test_data)
        
        # Assert
        log_entry = self._get_latest_log_entry()
        assert log_entry["levelname"] == "INFO"
        assert log_entry["message"] == "処理開始"
        assert log_entry["event"] == "process_start"
        assert log_entry["data"] == test_data
    
    def test_log_exit(self):
        """log_exit が正常に動作することを確認"""
        # Arrange & Act
        test_data = {"result_count": 5}
        self.logger.log_exit("process_complete", "処理完了", test_data)
        
        # Assert
        log_entry = self._get_latest_log_entry()
        assert log_entry["levelname"] == "INFO"
        assert log_entry["message"] == "処理完了"
        assert log_entry["event"] == "process_complete"
        assert log_entry["data"] == test_data
    
    def test_log_error_with_exception(self):
        """例外付きのlog_errorが正常に動作することを確認"""
        # Arrange
        test_exception = ValueError("テストエラー")
        test_data = {"input_value": "invalid"}
        
        # Act
        self.logger.log_error("validation_error", "バリデーションエラー", test_exception, test_data)
        
        # Assert
        log_entry = self._get_latest_log_entry()
        assert log_entry["levelname"] == "ERROR"
        assert log_entry["message"] == "バリデーションエラー"
        assert log_entry["event"] == "validation_error"
        assert log_entry["data"]["error_type"] == "ValueError"
        assert log_entry["data"]["error_message"] == "テストエラー"
        assert log_entry["data"]["input_value"] == "invalid"
    
    def test_log_debug(self):
        """log_debug が正常に動作することを確認"""
        # Arrange & Act
        self.logger.log_debug("debug_info", "デバッグ情報", {"step": 1})
        
        # Assert
        log_entry = self._get_latest_log_entry()
        assert log_entry["levelname"] == "DEBUG"
        assert log_entry["message"] == "デバッグ情報"


class TestLogPerformance:
    """log_performance コンテキストマネージャーのテスト"""
    
    def setup_method(self):
        """各テストメソッド実行前に呼び出される"""
        self.temp_dir = tempfile.mkdtemp()
        self.log_file = os.path.join(self.temp_dir, "test_performance.log")
        configure_logging(level=logging.INFO, log_file_path=self.log_file)
        self.logger = get_structured_logger("test_performance")
    
    def teardown_method(self):
        """各テストメソッド実行後に呼び出される"""
        shutil.rmtree(self.temp_dir)
    
    def test_performance_success(self):
        """正常処理時のパフォーマンス測定ログを確認"""
        # Arrange & Act
        with log_performance(self.logger, "test_operation", "テスト処理"):
            # 何らかの処理をシミュレート
            pass
        
        # Assert - 開始と完了の2つのログエントリがあることを確認
        with open(self.log_file, "r", encoding="utf-8") as f:
            log_lines = f.read().strip().split("\n")
            
        assert len(log_lines) == 2
        
        start_log = json.loads(log_lines[0])
        complete_log = json.loads(log_lines[1])
        
        # 開始ログ確認
        assert start_log["event"] == "test_operation_start"
        assert start_log["message"] == "テスト処理開始"
        
        # 完了ログ確認
        assert complete_log["event"] == "test_operation_complete" 
        assert complete_log["message"] == "テスト処理完了"
        assert "elapsed_seconds" in complete_log["data"]
        assert isinstance(complete_log["data"]["elapsed_seconds"], (int, float))


class TestDataHelpers:
    """ログデータ生成ヘルパー関数のテスト"""
    
    def test_audio_data(self):
        """audio_data が正しい構造のデータを返すことを確認"""
        # Arrange & Act
        data = audio_data(duration_sec=3.14159, file_size_bytes=1024)
        
        # Assert
        assert data["audio_duration_sec"] == 3.14
        assert data["file_size_bytes"] == 1024
    
    def test_text_data(self):
        """text_data が正しい構造のデータを返すことを確認"""
        # Arrange & Act
        data = text_data(text_length=100, word_count=15)
        
        # Assert
        assert data["text_length"] == 100
        assert data["word_count"] == 15
    
    def test_performance_data(self):
        """performance_data が正しい構造のデータを返すことを確認"""
        # Arrange & Act
        data = performance_data(elapsed_seconds=2.5678, success=True)
        
        # Assert
        assert data["elapsed_seconds"] == 2.568
        assert data["success"] is True


class TestGetStructuredLogger:
    """get_structured_logger 関数のテスト"""
    
    def test_returns_structured_logger_instance(self):
        """StructuredLoggerインスタンスを返すことを確認"""
        # Arrange & Act
        logger = get_structured_logger("test_module")
        
        # Assert
        assert isinstance(logger, StructuredLogger)
        assert logger.logger.name == "test_module"
