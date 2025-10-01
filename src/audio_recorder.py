"""
CosmoStream 音声録音モジュール

sounddevice を使用したストリーミング録音機能を提供。
Alt+M でのトグル制御、VAD（音声活動検出）、リアルタイム音声レベル表示を実装。
"""
import sounddevice as sd
import numpy as np
import threading
import queue
import time
from typing import Optional, Callable, List
from dataclasses import dataclass

from .logger import get_structured_logger, log_performance, audio_data

logger = get_structured_logger(__name__)


@dataclass
class AudioConfig:
    """音声録音設定"""
    sample_rate: int = 16000  # faster-whisper 推奨
    channels: int = 1  # モノラル
    dtype: np.dtype = np.float32
    chunk_size: int = 1024  # 約64ms @16kHz
    max_duration_sec: int = 30  # 最大録音時間
    vad_threshold: float = 0.01  # VAD閾値（RMS）
    silence_timeout_sec: float = 2.0  # 無音タイムアウト


class AudioRecorder:
    """
    ストリーミング音声録音クラス
    
    主要機能:
    - リアルタイム音声録音
    - 簡易VAD（音声活動検出）
    - 録音開始/停止のトグル制御
    - 音声レベル監視
    """
    
    def __init__(self, config: Optional[AudioConfig] = None):
        self.config = config or AudioConfig()
        self.is_recording = False
        self._audio_queue = queue.Queue()
        self._recording_thread: Optional[threading.Thread] = None
        self._stream: Optional[sd.InputStream] = None
        
        # 録音データ蓄積
        self._recorded_chunks: List[np.ndarray] = []
        self._last_voice_time = 0.0
        
        # コールバック関数（外部から設定可能）
        self._on_start_callback: Optional[Callable] = None
        self._on_stop_callback: Optional[Callable[[np.ndarray], None]] = None
        self._on_level_callback: Optional[Callable[[float], None]] = None
        
        logger.log_entry("init", "AudioRecorder初期化", {
            "sample_rate": self.config.sample_rate,
            "channels": self.config.channels,
            "chunk_size": self.config.chunk_size
        })
    
    def set_callbacks(self,
                     on_start: Optional[Callable] = None,
                     on_stop: Optional[Callable[[np.ndarray], None]] = None,
                     on_level: Optional[Callable[[float], None]] = None) -> None:
        """コールバック関数を設定"""
        self._on_start_callback = on_start
        self._on_stop_callback = on_stop
        self._on_level_callback = on_level
        logger.log_branch("callback_set", "コールバック関数設定")
    
    def toggle_recording(self) -> bool:
        """
        録音のトグル制御（Alt+M で呼び出される）
        
        Returns:
            現在の録音状態（True: 録音中, False: 停止中）
        """
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording()
        return self.is_recording
    
    def start_recording(self) -> None:
        """録音開始"""
        if self.is_recording:
            logger.log_warning("record_already_active", "既に録音中のため開始要求を無視")
            return
        
        logger.log_entry("record_start", "音声録音開始")
        
        try:
            # 録音データを初期化
            self._recorded_chunks.clear()
            self._last_voice_time = time.time()
            
            # ストリーム開始
            self._stream = sd.InputStream(
                callback=self._audio_callback,
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype,
                blocksize=self.config.chunk_size
            )
            self._stream.start()
            
            self.is_recording = True
            
            # 監視スレッド開始
            self._recording_thread = threading.Thread(target=self._monitor_recording)
            self._recording_thread.daemon = True
            self._recording_thread.start()
            
            # コールバック実行
            if self._on_start_callback:
                self._on_start_callback()
                
            logger.log_exit("record_start", "音声録音開始完了")
            
        except Exception as e:
            logger.log_error("record_start", "録音開始失敗", e)
            self.is_recording = False
            raise
    
    def stop_recording(self) -> Optional[np.ndarray]:
        """
        録音停止
        
        Returns:
            録音された音声データ（numpy配列）
        """
        if not self.is_recording:
            logger.log_warning("record_not_active", "録音中でないため停止要求を無視")
            return None
        
        logger.log_entry("record_stop", "音声録音停止")
        
        try:
            self.is_recording = False
            
            # ストリーム停止
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            
            # 録音スレッド終了を待機
            if self._recording_thread:
                self._recording_thread.join(timeout=1.0)
            
            # 録音データを結合
            audio_result = None
            if self._recorded_chunks:
                audio_result = np.concatenate(self._recorded_chunks, axis=0)
                
                audio_info = audio_data(
                    duration_sec=len(audio_result) / self.config.sample_rate,
                    file_size_bytes=audio_result.nbytes
                )
                
                logger.log_exit("record_stop", "音声録音停止完了", audio_info)
                
                # コールバック実行
                if self._on_stop_callback:
                    self._on_stop_callback(audio_result)
            else:
                logger.log_warning("record_empty", "録音データが空")
            
            return audio_result
            
        except Exception as e:
            logger.log_error("record_stop", "録音停止失敗", e)
            raise
    
    def _audio_callback(self, indata: np.ndarray, frames: int, time, status) -> None:
        """音声ストリーミングコールバック"""
        if status:
            logger.log_warning("audio_status", f"音声ストリームステータス: {status}")
        
        if not self.is_recording:
            return
        
        # 音声レベル計算
        rms_level = float(np.sqrt(np.mean(indata**2)))
        
        # VAD判定
        is_voice = rms_level > self.config.vad_threshold
        if is_voice:
            import time as time_module
            self._last_voice_time = time_module.time()
        
        # データを蓄積
        self._recorded_chunks.append(indata.copy())
        
        # レベルコールバック実行
        if self._on_level_callback:
            self._on_level_callback(rms_level)
        
        # 最大録音時間チェック
        total_duration = len(self._recorded_chunks) * self.config.chunk_size / self.config.sample_rate
        if total_duration >= self.config.max_duration_sec:
            logger.log_warning("record_max_duration", "最大録音時間に達したため自動停止", 
                             {"duration_sec": total_duration})
            # メインスレッドで停止処理を行う
            threading.Timer(0.1, self.stop_recording).start()
    
    def _monitor_recording(self) -> None:
        """録音監視スレッド（無音タイムアウト検出）"""
        while self.is_recording:
            time.sleep(0.1)
            
            # 無音タイムアウトチェック
            if (time.time() - self._last_voice_time) > self.config.silence_timeout_sec:
                logger.log_branch("silence_timeout", "無音タイムアウトにより自動停止", 
                                 {"timeout_sec": self.config.silence_timeout_sec})
                # メインスレッドで停止処理を行う
                threading.Timer(0, self.stop_recording).start()
                break
    
    def get_available_devices(self) -> List[dict]:
        """利用可能な音声入力デバイス一覧を取得"""
        logger.log_entry("device_query", "音声デバイス一覧取得")
        
        try:
            devices = sd.query_devices()
            input_devices = []
            
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    input_devices.append({
                        'index': i,
                        'name': device['name'],
                        'channels': device['max_input_channels'],
                        'default_samplerate': device['default_samplerate']
                    })
            
            logger.log_exit("device_query", "音声デバイス一覧取得完了", 
                           {"device_count": len(input_devices)})
            
            return input_devices
            
        except Exception as e:
            logger.log_error("device_query", "デバイス一覧取得失敗", e)
            return []
    
    def set_device(self, device_index: int) -> bool:
        """録音デバイスを設定"""
        if self.is_recording:
            logger.log_warning("device_change_blocked", "録音中のためデバイス変更不可")
            return False
        
        try:
            # デバイステスト
            sd.check_input_settings(device=device_index, 
                                   samplerate=self.config.sample_rate,
                                   channels=self.config.channels)
            
            # デフォルトデバイス設定
            sd.default.device[0] = device_index  # 入力デバイス
            
            logger.log_branch("device_set", "録音デバイス設定", {"device_index": device_index})
            return True
            
        except Exception as e:
            logger.log_error("device_set", "デバイス設定失敗", e, {"device_index": device_index})
            return False
    
    def cleanup(self) -> None:
        """リソース解放"""
        logger.log_entry("cleanup", "AudioRecorder クリーンアップ開始")
        
        if self.is_recording:
            self.stop_recording()
        
        logger.log_exit("cleanup", "AudioRecorder クリーンアップ完了")
