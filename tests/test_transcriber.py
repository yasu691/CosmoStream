"""
AudioTranscriber モジュールのテスト

正常系（ハッピーパス）のテストのみを実装し、
音声→テキスト変換の基本動作を確認する。
"""
import pytest
import numpy as np
import tempfile
import soundfile as sf
from unittest.mock import Mock, patch
from pathlib import Path

from src.logger_config import configure_logging
from src.transcriber import (
    AudioTranscriber,
    TranscriberConfig,
    TranscriptionResult,
    TranscriptionSegment,
    create_default_transcriber
)


class TestTranscriberConfig:
    """TranscriberConfig データクラスのテスト"""
    
    def test_default_config(self):
        """デフォルト設定値の確認"""
        # Arrange & Act
        config = TranscriberConfig()
        
        # Assert
        assert config.model_size == "small"
        assert config.device == "cpu"
        assert config.compute_type == "int8"
        assert config.language == "ja"
        assert config.vad_filter is True
        assert config.vad_min_silence_ms == 500
        assert config.beam_size == 1
        assert config.best_of == 1
        assert config.temperature == 0.0
    
    def test_custom_config(self):
        """カスタム設定の確認"""
        # Arrange & Act
        config = TranscriberConfig(
            model_size="medium",
            language="en",
            beam_size=5
        )
        
        # Assert
        assert config.model_size == "medium"
        assert config.language == "en"
        assert config.beam_size == 5
        # デフォルト値は維持されること
        assert config.vad_filter is True


class TestTranscriptionResult:
    """TranscriptionResult データクラスのテスト"""
    
    def test_transcription_result_creation(self):
        """TranscriptionResult の作成テスト"""
        # Arrange
        segments = [
            TranscriptionSegment(start=0.0, end=2.0, text="こんにちは"),
            TranscriptionSegment(start=2.0, end=4.0, text="世界")
        ]
        
        # Act
        result = TranscriptionResult(
            text="こんにちは 世界",
            segments=segments,
            language="ja",
            language_probability=0.99,
            duration=4.0,
            processing_time=1.5
        )
        
        # Assert
        assert result.text == "こんにちは 世界"
        assert len(result.segments) == 2
        assert result.language == "ja"
        assert result.language_probability == 0.99
        assert result.duration == 4.0
        assert result.processing_time == 1.5
        assert result.vad_applied is True  # デフォルト値


class TestAudioTranscriber:
    """AudioTranscriber クラスの正常系テスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        # ログ設定
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
        
        # テスト用設定
        self.config = TranscriberConfig(
            model_size="small",
            beam_size=1,
            temperature=0.0
        )
        
        self.transcriber = AudioTranscriber(self.config)
    
    def teardown_method(self):
        """各テストメソッド実行後のクリーンアップ"""
        if self.transcriber:
            self.transcriber.cleanup()
    
    def test_init(self):
        """初期化が正常に行われることを確認"""
        # Assert
        assert self.transcriber.config == self.config
        assert not self.transcriber._model_loaded
        assert self.transcriber.model is None
    
    def test_is_model_loaded(self):
        """モデルロード状態確認が正常に動作することを確認"""
        # Arrange & Act & Assert - 初期状態
        assert not self.transcriber.is_model_loaded()
        
        # モデルロード後の状態をシミュレート
        self.transcriber._model_loaded = True
        assert self.transcriber.is_model_loaded()
    
    def test_get_model_info(self):
        """モデル情報取得が正常に動作することを確認"""
        # Act
        info = self.transcriber.get_model_info()
        
        # Assert
        assert info["model_size"] == "small"
        assert info["device"] == "cpu"
        assert info["compute_type"] == "int8"
        assert info["language"] == "ja"
        assert info["loaded"] is False
        assert info["vad_enabled"] is True
    
    @patch('src.transcriber.WhisperModel')
    def test_load_model(self, mock_whisper_model):
        """モデルロードが正常に動作することを確認"""
        # Arrange
        mock_model = Mock()
        mock_whisper_model.return_value = mock_model
        
        # Act
        self.transcriber.load_model()
        
        # Assert
        assert self.transcriber._model_loaded
        assert self.transcriber.model == mock_model
        mock_whisper_model.assert_called_once()
    
    def _create_test_audio(self, duration: float = 1.0, sample_rate: int = 16000) -> np.ndarray:
        """テスト用音声データを生成するヘルパー"""
        t = np.linspace(0, duration, int(sample_rate * duration))
        # 440Hzのサイン波（ラ音）
        audio = 0.3 * np.sin(2 * np.pi * 440 * t)
        return audio.astype(np.float32)
    
    @patch('src.transcriber.WhisperModel')
    def test_transcribe_audio(self, mock_whisper_model):
        """音声変換が正常に動作することを確認"""
        # Arrange
        mock_model = Mock()
        mock_whisper_model.return_value = mock_model
        
        # モックの転写結果
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 2.0
        mock_segment.text = "こんにちは"
        mock_segment.avg_logprob = 0.9
        
        mock_info = Mock()
        mock_info.language = "ja"
        mock_info.language_probability = 0.99
        mock_info.duration = 2.0
        
        mock_model.transcribe.return_value = ([mock_segment], mock_info)
        
        # テスト音声データ
        test_audio = self._create_test_audio(2.0)
        
        # Act
        result = self.transcriber.transcribe_audio(test_audio, 16000)
        
        # Assert
        assert isinstance(result, TranscriptionResult)
        assert result.text == "こんにちは"
        assert len(result.segments) == 1
        assert result.segments[0].text == "こんにちは"
        assert result.segments[0].start == 0.0
        assert result.segments[0].end == 2.0
        assert result.language == "ja"
        assert result.language_probability == 0.99
        assert result.duration == 2.0
        assert result.vad_applied is True
        
        # モデルが呼び出されたことを確認
        mock_model.transcribe.assert_called_once()
        call_args = mock_model.transcribe.call_args
        assert call_args[1]["language"] == "ja"
        assert call_args[1]["vad_filter"] is True
    
    @patch('src.transcriber.WhisperModel')
    @patch('soundfile.read')
    def test_transcribe_file(self, mock_sf_read, mock_whisper_model):
        """ファイル音声変換が正常に動作することを確認"""
        # Arrange
        mock_model = Mock()
        mock_whisper_model.return_value = mock_model
        
        # サウンドファイル読み込みのモック
        test_audio = self._create_test_audio(1.0)
        mock_sf_read.return_value = (test_audio, 16000)
        
        # モックの転写結果
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 1.0
        mock_segment.text = "テストです"
        mock_segment.avg_logprob = 0.8
        
        mock_info = Mock()
        mock_info.language = "ja"
        mock_info.language_probability = 0.95
        mock_info.duration = 1.0
        
        mock_model.transcribe.return_value = ([mock_segment], mock_info)
        
        # Act
        result = self.transcriber.transcribe_file("test_audio.wav")
        
        # Assert
        assert isinstance(result, TranscriptionResult)
        assert result.text == "テストです"
        assert len(result.segments) == 1
        assert result.language == "ja"
        
        # ファイル読み込みが呼び出されたことを確認
        mock_sf_read.assert_called_once_with("test_audio.wav")
    
    @patch('src.transcriber.WhisperModel')
    def test_transcribe_empty_result(self, mock_whisper_model):
        """音声なし（空結果）の場合の動作確認"""
        # Arrange
        mock_model = Mock()
        mock_whisper_model.return_value = mock_model
        
        # 音声セグメントなしの結果
        mock_info = Mock()
        mock_info.language = "ja"
        mock_info.language_probability = 0.5
        mock_info.duration = 1.0
        
        mock_model.transcribe.return_value = ([], mock_info)  # 空セグメント
        
        # 無音のテスト音声データ
        test_audio = np.zeros(16000, dtype=np.float32)  # 1秒の無音
        
        # Act
        result = self.transcriber.transcribe_audio(test_audio, 16000)
        
        # Assert
        assert result.text == ""  # 空のテキスト
        assert len(result.segments) == 0
        assert result.language == "ja"
        assert result.duration == 1.0
    
    def test_cleanup(self):
        """クリーンアップが正常に動作することを確認"""
        # Arrange - モデルロード状態をシミュレート
        self.transcriber.model = Mock()
        self.transcriber._model_loaded = True
        
        # Act
        self.transcriber.cleanup()
        
        # Assert
        assert self.transcriber.model is None
        assert not self.transcriber._model_loaded


class TestCreateDefaultTranscriber:
    """create_default_transcriber 関数のテスト"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
    
    def test_create_default_transcriber(self):
        """デフォルトTranscriber作成が正常に動作することを確認"""
        # Act
        transcriber = create_default_transcriber()
        
        try:
            # Assert
            assert isinstance(transcriber, AudioTranscriber)
            assert transcriber.config.model_size == "small"
            assert transcriber.config.language == "ja"
            assert transcriber.config.vad_filter is True
            assert transcriber.config.beam_size == 1
            assert transcriber.config.temperature == 0.0
            assert not transcriber.is_model_loaded()  # 初期は未ロード
            
            # モデル情報の確認
            info = transcriber.get_model_info()
            assert info["device"] == "cpu"
            assert info["compute_type"] == "int8"
            assert info["vad_enabled"] is True
            
        finally:
            transcriber.cleanup()


class TestTranscriberIntegration:
    """Transcriber の統合テスト（実際のファイルI/O含む）"""
    
    def setup_method(self):
        """各テストメソッド実行前の準備"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = f"{temp_dir}/test.log"
            configure_logging(log_file_path=log_file)
    
    def test_file_transcription_workflow(self):
        """実際のファイル操作を含む統合テスト"""
        # Arrange
        transcriber = AudioTranscriber()
        
        # テスト用音声ファイル作成
        test_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        test_audio = test_audio.astype(np.float32)
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            sf.write(tmp_file.name, test_audio, 16000)
            temp_audio_path = tmp_file.name
        
        try:
            with patch('src.transcriber.WhisperModel') as mock_whisper_model:
                # モックセットアップ
                mock_model = Mock()
                mock_whisper_model.return_value = mock_model
                
                mock_segment = Mock()
                mock_segment.start = 0.0
                mock_segment.end = 1.0
                mock_segment.text = "統合テスト"
                mock_segment.avg_logprob = 0.95
                
                mock_info = Mock()
                mock_info.language = "ja"
                mock_info.language_probability = 0.99
                mock_info.duration = 1.0
                
                mock_model.transcribe.return_value = ([mock_segment], mock_info)
                
                # Act
                result = transcriber.transcribe_file(temp_audio_path)
                
                # Assert
                assert result.text == "統合テスト"
                assert result.language == "ja"
                assert len(result.segments) == 1
                
        finally:
            # クリーンアップ
            import os
            os.unlink(temp_audio_path)
            transcriber.cleanup()
