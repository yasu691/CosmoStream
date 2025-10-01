"""
CosmoStream 音声→テキスト変換モジュール

faster-whisper を使用して音声データを日本語テキストに変換する。
AudioRecorderからのNumPy配列を入力とし、VADフィルタとモデル最適化を適用する。
"""
import numpy as np
import tempfile
import soundfile as sf
import os
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass

from faster_whisper import WhisperModel

from .logger import get_structured_logger, log_performance, text_data

logger = get_structured_logger(__name__)


@dataclass
class TranscriptionSegment:
    """音声変換結果セグメント"""
    start: float  # 開始時間（秒）
    end: float    # 終了時間（秒） 
    text: str     # 変換テキスト
    confidence: Optional[float] = None  # 信頼度スコア


@dataclass
class TranscriptionResult:
    """音声変換結果の詳細情報"""
    text: str  # 結合された全体テキスト
    segments: List[TranscriptionSegment]  # セグメント詳細
    language: str  # 検出言語
    language_probability: float  # 言語信頼度
    duration: float  # 音声時間長
    processing_time: float  # 処理時間
    vad_applied: bool = True  # VAD適用フラグ


@dataclass  
class TranscriberConfig:
    """音声変換設定"""
    model_size: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "ja"  # 日本語固定
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    beam_size: int = 1  # ビーム探索サイズ（速度優先）
    best_of: int = 1    # 候補数（速度優先）
    temperature: float = 0.0  # 決定論的出力
    compression_ratio_threshold: float = 2.4
    log_prob_threshold: float = -1.0
    no_speech_threshold: float = 0.6


class AudioTranscriber:
    """
    音声→テキスト変換クラス
    
    faster-whisper を使用してリアルタイム音声変換を提供。
    レスポンス速度を重視したチューニングを適用。
    """
    
    def __init__(self, config: Optional[TranscriberConfig] = None):
        self.config = config or TranscriberConfig()
        self.model: Optional[WhisperModel] = None
        self._model_loaded = False
        
        logger.log_entry("transcriber_init", "AudioTranscriber初期化", {
            "model_size": self.config.model_size,
            "device": self.config.device,
            "compute_type": self.config.compute_type
        })
    
    def load_model(self) -> None:
        """モデルの遅延ロード（初回変換時に実行）"""
        if self._model_loaded:
            logger.log_warning("model_already_loaded", "モデル既にロード済み")
            return
        
        logger.log_entry("model_load", "whisperモデルロード開始")
        
        try:
            with log_performance(logger, "model_load", "モデルロード処理"):
                # モデル保存先ディレクトリ
                models_dir = Path(__file__).parent.parent / "models"
                
                self.model = WhisperModel(
                    self.config.model_size,
                    device=self.config.device,
                    compute_type=self.config.compute_type,
                    download_root=str(models_dir) if models_dir.exists() else None
                )
            
            self._model_loaded = True
            logger.log_exit("model_load", "whisperモデルロード完了")
            
        except Exception as e:
            logger.log_error("model_load", "モデルロード失敗", e)
            raise
    
    def transcribe_audio(self, audio_data: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        """
        音声データをテキストに変換
        
        Args:
            audio_data: 音声データ（NumPy配列）
            sample_rate: サンプリングレート
            
        Returns:
            音声変換結果
        """
        if not self._model_loaded:
            self.load_model()
        
        from .logger import audio_data as create_audio_data
        logger.log_entry("transcribe", "音声変換開始", create_audio_data(
            duration_sec=len(audio_data) / sample_rate,
            file_size_bytes=audio_data.nbytes
        ))
        
        try:
            # 一時ファイルに音声データを保存
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                sf.write(tmp_file.name, audio_data, sample_rate)
                temp_audio_path = tmp_file.name
            
            try:
                # 音声変換実行
                with log_performance(logger, "whisper_transcribe", "whisper音声変換"):
                    segments, info = self.model.transcribe(
                        temp_audio_path,
                        language=self.config.language,
                        beam_size=self.config.beam_size,
                        best_of=self.config.best_of,
                        temperature=self.config.temperature,
                        compression_ratio_threshold=self.config.compression_ratio_threshold,
                        log_prob_threshold=self.config.log_prob_threshold,
                        no_speech_threshold=self.config.no_speech_threshold,
                        vad_filter=self.config.vad_filter,
                        vad_parameters=dict(
                            min_silence_duration_ms=self.config.vad_min_silence_ms
                        )
                    )
                
                # セグメント結果を収集
                transcribed_segments = []
                full_text_parts = []
                
                for segment in segments:
                    transcribed_segment = TranscriptionSegment(
                        start=segment.start,
                        end=segment.end,
                        text=segment.text.strip(),
                        confidence=getattr(segment, 'avg_logprob', None)
                    )
                    transcribed_segments.append(transcribed_segment)
                    
                    if transcribed_segment.text:
                        full_text_parts.append(transcribed_segment.text)
                
                # 結果を統合
                full_text = " ".join(full_text_parts).strip()
                
                result = TranscriptionResult(
                    text=full_text,
                    segments=transcribed_segments,
                    language=info.language,
                    language_probability=info.language_probability,
                    duration=info.duration,
                    processing_time=0.0,  # log_performanceで別途計測
                    vad_applied=self.config.vad_filter
                )
                
                logger.log_exit("transcribe", "音声変換完了", text_data(
                    text_length=len(full_text),
                    word_count=len(full_text.split()) if full_text else 0
                ))
                
                return result
                
            finally:
                # 一時ファイルを削除
                try:
                    os.unlink(temp_audio_path)
                except OSError:
                    logger.log_warning("temp_file_cleanup", "一時ファイル削除失敗", 
                                     {"temp_path": temp_audio_path})
                
        except Exception as e:
            logger.log_error("transcribe", "音声変換失敗", e)
            raise
    
    def transcribe_file(self, audio_file_path: str) -> TranscriptionResult:
        """
        音声ファイルをテキストに変換（テスト・デバッグ用）
        
        Args:
            audio_file_path: 音声ファイルパス
            
        Returns:
            音声変換結果
        """
        logger.log_entry("transcribe_file", "ファイル音声変換開始", 
                         {"file_path": audio_file_path})
        
        try:
            # 音声ファイルを読み込み
            audio_data, sample_rate = sf.read(audio_file_path)
            
            # ステレオからモノラルに変換（必要に応じて）
            if audio_data.ndim > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # サンプリングレート変換（必要に応じて）
            if sample_rate != 16000:
                logger.log_warning("sample_rate_mismatch", 
                                 f"サンプリングレート不一致: {sample_rate} Hz（16000 Hz推奨）")
            
            # 通常の変換処理に委譲
            result = self.transcribe_audio(audio_data, sample_rate)
            
            logger.log_exit("transcribe_file", "ファイル音声変換完了")
            return result
            
        except Exception as e:
            logger.log_error("transcribe_file", "ファイル音声変換失敗", e, 
                           {"file_path": audio_file_path})
            raise
    
    def is_model_loaded(self) -> bool:
        """モデルロード状態の確認"""
        return self._model_loaded
    
    def get_model_info(self) -> dict:
        """モデル情報の取得"""
        return {
            "model_size": self.config.model_size,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "language": self.config.language,
            "loaded": self._model_loaded,
            "vad_enabled": self.config.vad_filter
        }
    
    def cleanup(self) -> None:
        """リソース解放"""
        logger.log_entry("transcriber_cleanup", "AudioTranscriberクリーンアップ開始")
        
        # WhisperModelには明示的なクリーンアップメソッドはないが
        # 参照を削除してGCに委ねる
        self.model = None
        self._model_loaded = False
        
        logger.log_exit("transcriber_cleanup", "AudioTranscriberクリーンアップ完了")


def create_default_transcriber() -> AudioTranscriber:
    """
    デフォルト設定のTranscriberインスタンスを作成
    
    速度優先の設定でCosmoStream用に最適化済み。
    
    Returns:
        設定済みAudioTranscriberインスタンス
    """
    logger.log_entry("create_default", "デフォルトTranscriber作成")
    
    config = TranscriberConfig(
        model_size="small",      # 速度重視
        device="cpu",            # 互換性重視
        compute_type="int8",     # メモリ効率重視
        language="ja",           # 日本語固定
        vad_filter=True,         # 無音除去有効
        beam_size=1,             # 最速設定
        temperature=0.0          # 決定論的出力
    )
    
    transcriber = AudioTranscriber(config)
    
    logger.log_exit("create_default", "デフォルトTranscriber作成完了")
    return transcriber
