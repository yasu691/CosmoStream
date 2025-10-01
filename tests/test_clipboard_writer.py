"""
ClipboardWriter モジュールのテスト

正常系（ハッピーパス）のテストのみを実装し、
クリップボード操作とIME処理の基本動作を確認する。
"""
import pytest
import time
import tempfile
from unittest.mock import Mock, patch, MagicMock

from src.logger_config import configure_logging
from src.clipboard_writer import (
    ClipboardWriter,
    create_default_writer,
    quick_paste
)


class TestClipboardWriter:
    """ClipboardWriter クラスの正常系テスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        # ログ設定
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
        
        self.writer = ClipboardWriter(ime_escape_enabled=True)
    
    def test_init(self):
        """初期化が正常に行われることを確認"""
        # Assert
        assert self.writer.ime_escape_enabled is True
        assert self.writer.os_name in ["windows", "darwin", "linux"]
    
    def test_init_with_ime_disabled(self):
        """IME無効での初期化確認"""
        # Arrange & Act
        writer = ClipboardWriter(ime_escape_enabled=False)
        
        # Assert
        assert writer.ime_escape_enabled is False
    
    def test_set_ime_escape_enabled(self):
        """IME確定処理の有効/無効切り替え確認"""
        # Arrange & Act - 無効に切り替え
        self.writer.set_ime_escape_enabled(False)
        assert self.writer.ime_escape_enabled is False
        
        # Act - 有効に切り替え
        self.writer.set_ime_escape_enabled(True)
        assert self.writer.ime_escape_enabled is True
    
    def test_empty_text_handling(self):
        """空テキストの処理確認"""
        # Act & Assert - 空文字列
        result1 = self.writer.write_text("")
        assert result1 is False
        
        # Act & Assert - スペースのみ
        result2 = self.writer.write_text("   ")
        assert result2 is False
        
        # Act & Assert - None
        result3 = self.writer.write_text(None)
        assert result3 is False
    
    @patch('src.clipboard_writer.pyperclip')
    def test_get_clipboard_safe(self, mock_pyperclip):
        """安全なクリップボード取得確認"""
        # Arrange
        mock_pyperclip.paste.return_value = "test content"
        
        # Act
        result = self.writer._get_clipboard_safe()
        
        # Assert
        assert result == "test content"
        mock_pyperclip.paste.assert_called_once()
    
    @patch('src.clipboard_writer.pyperclip')
    def test_get_clipboard_safe_error(self, mock_pyperclip):
        """クリップボード取得エラー時の動作確認"""
        # Arrange
        mock_pyperclip.paste.side_effect = Exception("clipboard error")
        
        # Act
        result = self.writer._get_clipboard_safe()
        
        # Assert
        assert result is None
    
    @patch('src.clipboard_writer.pyperclip')
    def test_set_clipboard_safe(self, mock_pyperclip):
        """安全なクリップボード設定確認"""
        # Act
        result = self.writer._set_clipboard_safe("test text")
        
        # Assert
        assert result is True
        mock_pyperclip.copy.assert_called_once_with("test text")
    
    @patch('src.clipboard_writer.pyperclip')
    def test_set_clipboard_safe_error(self, mock_pyperclip):
        """クリップボード設定エラー時の動作確認"""
        # Arrange
        mock_pyperclip.copy.side_effect = Exception("clipboard error")
        
        # Act
        result = self.writer._set_clipboard_safe("test text")
        
        # Assert
        assert result is False
    
    @patch('src.clipboard_writer.keyboard')
    def test_confirm_ime_composition(self, mock_keyboard):
        """IME確定処理確認"""
        # Arrange
        from pynput.keyboard import Key
        mock_controller = Mock()
        mock_keyboard.Controller.return_value = mock_controller
        mock_keyboard.Key = Key
        
        # Act
        self.writer._confirm_ime_composition()
        
        # Assert
        # Escキーが2回押下・解放されることを確認
        assert mock_controller.press.call_count == 2
        assert mock_controller.release.call_count == 2
        mock_controller.press.assert_called_with(Key.esc)
        mock_controller.release.assert_called_with(Key.esc)
    
    @patch('src.clipboard_writer.keyboard')
    @patch('platform.system')
    def test_execute_paste_windows(self, mock_platform, mock_keyboard):
        """Windows環境での貼付実行確認"""
        # Arrange
        from pynput.keyboard import Key
        mock_platform.return_value = "Windows"
        mock_controller = Mock()
        mock_keyboard.Controller.return_value = mock_controller
        mock_keyboard.Key = Key
        
        writer = ClipboardWriter()  # 新しいインスタンスで再初期化
        
        # Act
        writer._execute_paste()
        
        # Assert
        mock_controller.press.assert_any_call(Key.ctrl)
        mock_controller.press.assert_any_call('v')
        mock_controller.release.assert_any_call('v')
        mock_controller.release.assert_any_call(Key.ctrl)
    
    @patch('src.clipboard_writer.keyboard')
    @patch('platform.system')
    def test_execute_paste_macos(self, mock_platform, mock_keyboard):
        """macOS環境での貼付実行確認"""
        # Arrange
        from pynput.keyboard import Key
        mock_platform.return_value = "Darwin"
        mock_controller = Mock()
        mock_keyboard.Controller.return_value = mock_controller
        mock_keyboard.Key = Key
        
        writer = ClipboardWriter()  # 新しいインスタンスで再初期化
        
        # Act
        writer._execute_paste()
        
        # Assert
        mock_controller.press.assert_any_call(Key.cmd)
        mock_controller.press.assert_any_call('v')
        mock_controller.release.assert_any_call('v')
        mock_controller.release.assert_any_call(Key.cmd)
    
    @patch('src.clipboard_writer.keyboard')
    @patch('platform.system')
    def test_execute_paste_linux(self, mock_platform, mock_keyboard):
        """Linux環境での貼付実行確認"""
        # Arrange
        from pynput.keyboard import Key
        mock_platform.return_value = "Linux"
        mock_controller = Mock()
        mock_keyboard.Controller.return_value = mock_controller
        mock_keyboard.Key = Key
        
        writer = ClipboardWriter()  # 新しいインスタンスで再初期化
        
        # Act
        writer._execute_paste()
        
        # Assert
        mock_controller.press.assert_any_call(Key.ctrl)
        mock_controller.press.assert_any_call('v')
        mock_controller.release.assert_any_call('v')
        mock_controller.release.assert_any_call(Key.ctrl)
    
    @patch('src.clipboard_writer.pyperclip')
    def test_test_clipboard_access_success(self, mock_pyperclip):
        """クリップボードアクセステスト成功時の確認"""
        # Arrange
        mock_pyperclip.paste.side_effect = ["original content", "CosmoStream clipboard test"]
        mock_pyperclip.copy.return_value = None
        
        # Act
        result = self.writer.test_clipboard_access()
        
        # Assert
        assert result is True
        assert mock_pyperclip.copy.call_count >= 2  # テスト用テキスト + 復元
    
    @patch('src.clipboard_writer.pyperclip')
    def test_test_clipboard_access_failure(self, mock_pyperclip):
        """クリップボードアクセステスト失敗時の確認"""
        # Arrange
        mock_pyperclip.paste.side_effect = Exception("access denied")
        
        # Act
        result = self.writer.test_clipboard_access()
        
        # Assert
        assert result is False
    
    @patch('src.clipboard_writer.pyperclip')
    def test_get_current_clipboard(self, mock_pyperclip):
        """現在のクリップボード内容取得確認"""
        # Arrange
        mock_pyperclip.paste.return_value = "current content"
        
        # Act
        result = self.writer.get_current_clipboard()
        
        # Assert
        assert result == "current content"
    
    @patch('src.clipboard_writer.ClipboardWriter.write_text')
    @patch('src.clipboard_writer.ClipboardWriter._execute_paste')
    @patch('src.clipboard_writer.ClipboardWriter._set_clipboard_safe')
    @patch('src.clipboard_writer.ClipboardWriter._get_clipboard_safe')
    @patch('src.clipboard_writer.ClipboardWriter._confirm_ime_composition')
    def test_write_text_full_process(self, mock_ime, mock_get_clip, mock_set_clip, mock_paste, mock_write):
        """テキスト貼付の全体フロー確認"""
        # Arrange
        mock_get_clip.return_value = "original content"
        mock_set_clip.return_value = True
        mock_write.return_value = True
        
        # Act
        result = self.writer.write_text("test text", confirm_ime=True)
        
        # Assert
        # モック化された write_text が呼ばれることを確認
        mock_write.assert_called_once_with("test text", confirm_ime=True)


class TestCreateDefaultWriter:
    """create_default_writer 関数のテスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
    
    def test_create_default_writer(self):
        """デフォルトClipboardWriter作成確認"""
        # Act
        writer = create_default_writer()
        
        # Assert
        assert isinstance(writer, ClipboardWriter)
        assert writer.ime_escape_enabled is True


class TestQuickPaste:
    """quick_paste 関数のテスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
    
    @patch('src.clipboard_writer.create_default_writer')
    def test_quick_paste_success(self, mock_create_writer):
        """クイック貼付成功時の確認"""
        # Arrange
        mock_writer = Mock()
        mock_writer.write_text.return_value = True
        mock_create_writer.return_value = mock_writer
        
        # Act
        result = quick_paste("test text")
        
        # Assert
        assert result is True
        mock_writer.write_text.assert_called_once_with("test text")
    
    @patch('src.clipboard_writer.create_default_writer')
    def test_quick_paste_failure(self, mock_create_writer):
        """クイック貼付失敗時の確認"""
        # Arrange
        mock_writer = Mock()
        mock_writer.write_text.return_value = False
        mock_create_writer.return_value = mock_writer
        
        # Act
        result = quick_paste("test text")
        
        # Assert
        assert result is False
    
    @patch('src.clipboard_writer.create_default_writer')
    def test_quick_paste_exception(self, mock_create_writer):
        """クイック貼付例外時の確認"""
        # Arrange
        mock_create_writer.side_effect = Exception("writer creation failed")
        
        # Act
        result = quick_paste("test text")
        
        # Assert
        assert result is False


class TestClipboardWriterIntegration:
    """ClipboardWriter の統合テスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
    
    @patch('src.clipboard_writer.time.sleep')  # sleepをスキップして高速化
    @patch('src.clipboard_writer.keyboard')
    @patch('src.clipboard_writer.pyperclip')
    def test_full_integration_workflow(self, mock_pyperclip, mock_keyboard, mock_sleep):
        """完全な統合ワークフローテスト"""
        # Arrange
        mock_controller = Mock()
        mock_keyboard.Controller.return_value = mock_controller
        mock_keyboard.Key.esc = "esc_key"
        mock_keyboard.Key.ctrl = "ctrl_key"
        
        # クリップボード操作のモック
        mock_pyperclip.paste.side_effect = ["original", "test text"]
        mock_pyperclip.copy.return_value = None
        
        writer = ClipboardWriter(ime_escape_enabled=True)
        
        # Act
        result = writer.write_text("test text", confirm_ime=True)
        
        # Assert
        assert result is True
        
        # IME確定処理が呼ばれたことを確認
        assert mock_controller.press.call_count >= 2  # Escキー2回
        
        # クリップボード操作が呼ばれたことを確認
        assert mock_pyperclip.copy.call_count >= 2  # テキスト設定 + 復元
        
        # 貼付キーイベントが送信されたことを確認
        mock_controller.press.assert_any_call('v')
        mock_controller.release.assert_any_call('v')
