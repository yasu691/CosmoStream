"""
AudioRecorder モジュールのテスト

正常系（ハッピーパス）のテストのみを実装し、
基本的な録音開始/停止、設定機能の動作を確認する。
"""
import pytest
import numpy as np
import time
from unittest.mock import Mock, patch
import tempfile

from src.logger_config import configure_logging
from src.audio_recorder import AudioRecorder, AudioConfig


class TestAudioConfig:
    """AudioConfig データクラスのテスト"""
    
    def test_default_config(self):
        """デフォルト設定値の確認"""
        # Arrange & Act
        config = AudioConfig()
        
        # Assert
        assert config.sample_rate == 16000
        assert config.channels == 1
        assert config.dtype == np.float32
        assert config.chunk_size == 1024
        assert config.max_duration_sec == 30
        assert config.vad_threshold == 0.01
        assert config.silence_timeout_sec == 2.0
    
    def test_custom_config(self):
        """カスタム設定の確認"""
        # Arrange & Act
        config = AudioConfig(
            sample_rate=8000,
            channels=2,
            max_duration_sec=60
        )
        
        # Assert
        assert config.sample_rate == 8000
        assert config.channels == 2
        assert config.max_duration_sec == 60
        # デフォルト値は維持されること
        assert config.vad_threshold == 0.01


class TestAudioRecorder:
    """AudioRecorder クラスの正常系テスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        # ログ設定
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
        
        # テスト用設定（短時間）
        self.config = AudioConfig(
            max_duration_sec=1,
            silence_timeout_sec=0.5,
            vad_threshold=0.001
        )
        
        self.recorder = AudioRecorder(self.config)
    
    def teardown_method(self):
        """各テストメソッド実行後のクリーンアップ"""
        if self.recorder:
            self.recorder.cleanup()
    
    def test_init(self):
        """初期化が正常に行われることを確認"""
        # Assert
        assert self.recorder.config == self.config
        assert not self.recorder.is_recording
        assert self.recorder._recorded_chunks == []
    
    def test_set_callbacks(self):
        """コールバック設定が正常に動作することを確認"""
        # Arrange
        start_callback = Mock()
        stop_callback = Mock()
        level_callback = Mock()
        
        # Act
        self.recorder.set_callbacks(
            on_start=start_callback,
            on_stop=stop_callback,
            on_level=level_callback
        )
        
        # Assert
        assert self.recorder._on_start_callback == start_callback
        assert self.recorder._on_stop_callback == stop_callback
        assert self.recorder._on_level_callback == level_callback
    
    @patch('sounddevice.InputStream')
    def test_start_recording(self, mock_stream_class):
        """録音開始が正常に動作することを確認"""
        # Arrange
        mock_stream = Mock()
        mock_stream_class.return_value = mock_stream
        start_callback = Mock()
        self.recorder.set_callbacks(on_start=start_callback)
        
        # Act
        self.recorder.start_recording()
        
        # Assert
        assert self.recorder.is_recording
        mock_stream_class.assert_called_once()
        mock_stream.start.assert_called_once()
        start_callback.assert_called_once()
    
    @patch('sounddevice.InputStream')
    def test_stop_recording(self, mock_stream_class):
        """録音停止が正常に動作することを確認"""
        # Arrange
        mock_stream = Mock()
        mock_stream_class.return_value = mock_stream
        stop_callback = Mock()
        self.recorder.set_callbacks(on_stop=stop_callback)
        
        # 録音を開始してからデータを追加
        self.recorder.start_recording()
        
        # 模擬録音データを追加
        test_audio = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
        self.recorder._recorded_chunks = [test_audio]
        
        # Act
        result = self.recorder.stop_recording()
        
        # Assert
        assert not self.recorder.is_recording
        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()
        stop_callback.assert_called_once()
        assert result is not None
        np.testing.assert_array_equal(result, test_audio)
    
    @patch('sounddevice.InputStream')
    def test_toggle_recording(self, mock_stream_class):
        """トグル録音制御が正常に動作することを確認"""
        # Arrange
        mock_stream = Mock()
        mock_stream_class.return_value = mock_stream
        
        # Act & Assert - 開始
        result1 = self.recorder.toggle_recording()
        assert result1 is True
        assert self.recorder.is_recording
        
        # Act & Assert - 停止
        result2 = self.recorder.toggle_recording()
        assert result2 is False
        assert not self.recorder.is_recording
    
    @patch('sounddevice.query_devices')
    def test_get_available_devices(self, mock_query_devices):
        """利用可能デバイス一覧取得が正常に動作することを確認"""
        # Arrange
        mock_devices = [
            {'name': 'Device 1', 'max_input_channels': 2, 'default_samplerate': 44100},
            {'name': 'Device 2', 'max_input_channels': 0, 'default_samplerate': 48000},  # 出力専用
            {'name': 'Device 3', 'max_input_channels': 1, 'default_samplerate': 16000},
        ]
        mock_query_devices.return_value = mock_devices
        
        # Act
        devices = self.recorder.get_available_devices()
        
        # Assert
        assert len(devices) == 2  # 入力可能デバイスのみ
        assert devices[0]['name'] == 'Device 1'
        assert devices[0]['channels'] == 2
        assert devices[1]['name'] == 'Device 3'
        assert devices[1]['channels'] == 1
    
    @patch('sounddevice.check_input_settings')
    @patch('sounddevice.default')
    def test_set_device(self, mock_default, mock_check):
        """デバイス設定が正常に動作することを確認"""
        # Arrange
        device_index = 2
        mock_check.return_value = None  # 設定OK
        
        # Act
        result = self.recorder.set_device(device_index)
        
        # Assert
        assert result is True
        # モックの場合、実際の代入確認は困難なため、呼び出し確認のみ行う
        mock_check.assert_called_once_with(
            device=device_index,
            samplerate=self.config.sample_rate,
            channels=self.config.channels
        )
    
    def test_audio_callback_basic(self):
        """音声コールバックの基本動作確認"""
        # Arrange
        self.recorder.is_recording = True
        level_callback = Mock()
        self.recorder.set_callbacks(on_level=level_callback)
        
        # テスト音声データ（無音）
        test_data = np.zeros((1024, 1), dtype=np.float32)
        
        # Act
        self.recorder._audio_callback(test_data, 1024, time.time(), None)
        
        # Assert
        assert len(self.recorder._recorded_chunks) == 1
        np.testing.assert_array_equal(self.recorder._recorded_chunks[0], test_data)
        level_callback.assert_called_once()
        
        # RMSレベルが計算されていることを確認
        call_args = level_callback.call_args[0]
        assert isinstance(call_args[0], float)
        assert call_args[0] >= 0.0  # RMSは非負値
    
    def test_audio_callback_with_voice(self):
        """音声ありのコールバック動作確認"""
        # Arrange
        self.recorder.is_recording = True
        
        # テスト音声データ（音声あり）
        test_data = np.full((1024, 1), 0.1, dtype=np.float32)  # 振幅0.1の信号
        
        initial_time = self.recorder._last_voice_time
        
        # Act
        self.recorder._audio_callback(test_data, 1024, time.time(), None)
        
        # Assert
        # 音声検出により _last_voice_time が更新されること
        assert self.recorder._last_voice_time > initial_time
    
    def test_cleanup(self):
        """クリーンアップが正常に動作することを確認"""
        # Act - クリーンアップは例外を発生させない
        self.recorder.cleanup()
        
        # Assert - 録音が停止されていること
        assert not self.recorder.is_recording


class TestAudioRecorderIntegration:
    """AudioRecorder の統合テスト（モック最小限）"""
    
    def test_short_recording_cycle(self):
        """短時間録音サイクルの統合テスト"""
        # Arrange
        config = AudioConfig(max_duration_sec=0.1, silence_timeout_sec=5.0)
        recorder = AudioRecorder(config)
        
        callbacks_called = {"start": False, "stop": False}
        
        def on_start():
            callbacks_called["start"] = True
        
        def on_stop(audio_data):
            callbacks_called["stop"] = True
            assert isinstance(audio_data, np.ndarray)
        
        recorder.set_callbacks(on_start=on_start, on_stop=on_stop)
        
        try:
            # Act
            with patch('sounddevice.InputStream') as mock_stream_class:
                mock_stream = Mock()
                mock_stream_class.return_value = mock_stream
                
                # 録音開始
                recorder.start_recording()
                assert recorder.is_recording
                assert callbacks_called["start"]
                
                # 模擬データ追加
                test_audio = np.random.random((100, 1)).astype(np.float32)
                recorder._recorded_chunks = [test_audio]
                
                # 録音停止
                result = recorder.stop_recording()
                assert not recorder.is_recording
                assert callbacks_called["stop"]
                assert result is not None
                
        finally:
            recorder.cleanup()
