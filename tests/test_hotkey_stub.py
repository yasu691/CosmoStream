"""
HotkeyStub モジュールのテスト

正常系（ハッピーパス）のテストのみを実装し、
ホットキー制御とAudioRecorderの連携動作を確認する。
"""
import pytest
from unittest.mock import Mock, patch
import tempfile

from src.logger_config import configure_logging
from src.hotkey_stub import HotkeyStub, create_test_session
from src.audio_recorder import AudioRecorder


class TestHotkeyStub:
    """HotkeyStub クラスの正常系テスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        # ログ設定
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
        
        # モックAudioRecorderを作成
        self.mock_audio_recorder = Mock(spec=AudioRecorder)
        self.hotkey_stub = HotkeyStub(self.mock_audio_recorder)
    
    def teardown_method(self):
        """各テストメソッド実行後のクリーンアップ"""
        if self.hotkey_stub:
            self.hotkey_stub.cleanup()
    
    def test_init(self):
        """初期化が正常に行われることを確認"""
        # Assert
        assert self.hotkey_stub.audio_recorder == self.mock_audio_recorder
        assert not self.hotkey_stub.is_running
        assert self.hotkey_stub._listener is None
        assert self.hotkey_stub.on_start_callback is None
        assert self.hotkey_stub.on_stop_callback is None
    
    def test_set_callbacks(self):
        """コールバック設定が正常に動作することを確認"""
        # Arrange
        start_callback = Mock()
        stop_callback = Mock()
        
        # Act
        self.hotkey_stub.set_callbacks(on_start=start_callback, on_stop=stop_callback)
        
        # Assert
        assert self.hotkey_stub.on_start_callback == start_callback
        assert self.hotkey_stub.on_stop_callback == stop_callback
    
    @patch('pynput.keyboard.GlobalHotKeys')
    def test_start_listening(self, mock_global_hotkeys):
        """ホットキー監視開始が正常に動作することを確認"""
        # Arrange
        mock_listener = Mock()
        mock_global_hotkeys.return_value = mock_listener
        
        # Act
        self.hotkey_stub.start_listening()
        
        # Assert
        assert self.hotkey_stub.is_running
        assert self.hotkey_stub._listener == mock_listener
        mock_global_hotkeys.assert_called_once()
        mock_listener.start.assert_called_once()
        
        # ホットキー設定の確認
        call_args = mock_global_hotkeys.call_args[0][0]  # 引数の辞書
        assert '<alt>+m' in call_args
        assert '<alt>+M' in call_args
        assert call_args['<alt>+m'] == self.hotkey_stub._on_alt_m_pressed
    
    @patch('pynput.keyboard.GlobalHotKeys')
    def test_stop_listening(self, mock_global_hotkeys):
        """ホットキー監視停止が正常に動作することを確認"""
        # Arrange
        mock_listener = Mock()
        mock_global_hotkeys.return_value = mock_listener
        
        # 監視を開始してから停止
        self.hotkey_stub.start_listening()
        
        # Act
        self.hotkey_stub.stop_listening()
        
        # Assert
        assert not self.hotkey_stub.is_running
        assert self.hotkey_stub._listener is None
        mock_listener.stop.assert_called_once()
    
    def test_on_alt_m_pressed_start_recording(self):
        """Alt+M押下で録音開始が正常に動作することを確認"""
        # Arrange
        self.mock_audio_recorder.toggle_recording.return_value = True  # 録音開始
        start_callback = Mock()
        self.hotkey_stub.set_callbacks(on_start=start_callback)
        
        # Act
        self.hotkey_stub._on_alt_m_pressed()
        
        # Assert
        self.mock_audio_recorder.toggle_recording.assert_called_once()
        start_callback.assert_called_once()
    
    def test_on_alt_m_pressed_stop_recording(self):
        """Alt+M押下で録音停止が正常に動作することを確認"""
        # Arrange
        self.mock_audio_recorder.toggle_recording.return_value = False  # 録音停止
        stop_callback = Mock()
        self.hotkey_stub.set_callbacks(on_stop=stop_callback)
        
        # Act
        self.hotkey_stub._on_alt_m_pressed()
        
        # Assert
        self.mock_audio_recorder.toggle_recording.assert_called_once()
        stop_callback.assert_called_once_with(None)
    
    def test_cleanup(self):
        """クリーンアップが正常に動作することを確認"""
        # Arrange
        with patch('pynput.keyboard.GlobalHotKeys'):
            self.hotkey_stub.start_listening()
        
        # Act
        self.hotkey_stub.cleanup()
        
        # Assert
        assert not self.hotkey_stub.is_running
        self.mock_audio_recorder.cleanup.assert_called_once()


class TestCreateTestSession:
    """create_test_session 関数のテスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        # ログ設定
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
    
    @patch('src.hotkey_stub.AudioRecorder')
    def test_create_test_session(self, mock_audio_recorder_class):
        """テストセッション作成が正常に動作することを確認"""
        # Arrange
        mock_audio_recorder = Mock()
        mock_audio_recorder_class.return_value = mock_audio_recorder
        
        # Act
        hotkey_stub = create_test_session()
        
        # Assert
        assert isinstance(hotkey_stub, HotkeyStub)
        assert hotkey_stub.audio_recorder == mock_audio_recorder
        
        # AudioRecorderが作成されていることを確認
        mock_audio_recorder_class.assert_called_once()
        
        # AudioRecorderのコールバックが設定されていることを確認
        mock_audio_recorder.set_callbacks.assert_called_once()
        call_kwargs = mock_audio_recorder.set_callbacks.call_args[1]
        assert 'on_level' in call_kwargs
        assert callable(call_kwargs['on_level'])
        
        # HotkeyStubのコールバックが設定されていることを確認
        assert hotkey_stub.on_stop_callback is not None
        
        # クリーンアップ
        hotkey_stub.cleanup()


class TestHotkeyStubIntegration:
    """HotkeyStub の統合テスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        # ログ設定
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
    
    @patch('pynput.keyboard.GlobalHotKeys')
    @patch('sounddevice.InputStream')
    def test_full_workflow(self, mock_stream_class, mock_global_hotkeys):
        """ホットキー → 録音 → 停止の統合テスト"""
        # Arrange
        mock_listener = Mock()
        mock_global_hotkeys.return_value = mock_listener
        mock_stream = Mock()
        mock_stream_class.return_value = mock_stream
        
        # 実際のAudioRecorderを使用
        audio_recorder = AudioRecorder()
        hotkey_stub = HotkeyStub(audio_recorder)
        
        callbacks_called = {"start": False, "stop": False}
        
        def on_start():
            callbacks_called["start"] = True
        
        def on_stop(audio_data):
            callbacks_called["stop"] = True
        
        hotkey_stub.set_callbacks(on_start=on_start, on_stop=on_stop)
        
        try:
            # Act
            # ホットキー監視開始
            hotkey_stub.start_listening()
            assert hotkey_stub.is_running
            
            # Alt+M押下シミュレート（録音開始）
            hotkey_stub._on_alt_m_pressed()
            assert audio_recorder.is_recording
            assert callbacks_called["start"]
            
            # Alt+M押下シミュレート（録音停止）
            hotkey_stub._on_alt_m_pressed()
            assert not audio_recorder.is_recording
            assert callbacks_called["stop"]
            
        finally:
            hotkey_stub.cleanup()
