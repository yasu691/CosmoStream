"""
CosmoStream ホットキー制御スタブ

AudioRecorder との連携テスト用の簡易ホットキーハンドラー。
将来的には本格的な GUI アプリに統合される。
"""
import threading
import time
from typing import Optional, Callable

from pynput import keyboard

from .logger import get_structured_logger
from .audio_recorder import AudioRecorder

logger = get_structured_logger(__name__)


class HotkeyStub:
    """
    ホットキー制御のスタブ実装
    
    Alt+M での録音トグル制御をテスト目的で提供する。
    本格版では GUI アプリケーションに統合される。
    """
    
    def __init__(self, audio_recorder: AudioRecorder):
        self.audio_recorder = audio_recorder
        self.is_running = False
        self._listener: Optional[keyboard.GlobalHotKeys] = None
        
        # コールバック設定
        self.on_start_callback: Optional[Callable] = None
        self.on_stop_callback: Optional[Callable[[Optional[bytes]], None]] = None
        
        logger.log_entry("hotkey_init", "ホットキースタブ初期化")
    
    def set_callbacks(self,
                     on_start: Optional[Callable] = None,
                     on_stop: Optional[Callable] = None) -> None:
        """ホットキーイベントのコールバック設定"""
        self.on_start_callback = on_start
        self.on_stop_callback = on_stop
        logger.log_branch("callback_set", "ホットキーコールバック設定")
    
    def start_listening(self) -> None:
        """グローバルホットキー監視開始"""
        if self.is_running:
            logger.log_warning("hotkey_already_running", "既にホットキー監視中")
            return
        
        logger.log_entry("hotkey_start", "ホットキー監視開始")
        
        try:
            # Alt+M のホットキー設定
            hotkeys = {
                '<ctrl>+<alt>+m': self._on_alt_m_pressed,
            }
            
            self._listener = keyboard.GlobalHotKeys(hotkeys)
            self._listener.start()
            
            self.is_running = True
            logger.log_exit("hotkey_start", "ホットキー監視開始完了")
            
        except Exception as e:
            logger.log_error("hotkey_start", "ホットキー監視開始失敗", e)
            raise
    
    def stop_listening(self) -> None:
        """グローバルホットキー監視停止"""
        if not self.is_running:
            logger.log_warning("hotkey_not_running", "ホットキー監視中でない")
            return
        
        logger.log_entry("hotkey_stop", "ホットキー監視停止")
        
        try:
            if self._listener:
                self._listener.stop()
                self._listener = None
            
            self.is_running = False
            logger.log_exit("hotkey_stop", "ホットキー監視停止完了")
            
        except Exception as e:
            logger.log_error("hotkey_stop", "ホットキー監視停止失敗", e)
    
    def _on_alt_m_pressed(self) -> None:
        """Alt+M キー押下時の処理"""
        logger.log_branch("alt_m_pressed", "Alt+M キー押下検出")
        
        try:
            if not self.audio_recorder.is_recording:
                # -------------- 録音開始 --------------
                self.audio_recorder.start_recording()
                logger.log_branch("recording_started", "録音開始（Ctrl+Alt+M経由）")
                if self.on_start_callback:
                    self.on_start_callback()
                print("[ホットキー] 録音開始しました (Ctrl+Alt+M で停止)")
            else:
                # -------------- 録音停止 --------------
                audio_data = self.audio_recorder.stop_recording()
                logger.log_branch("recording_stopped", "録音停止（Ctrl+Alt+M経由）")
                if self.on_stop_callback:
                    self.on_stop_callback(audio_data)
                size = 0 if audio_data is None else len(audio_data)
                print(f"[ホットキー] 録音停止しました  samples={size}")
                
        except Exception as e:
            logger.log_error("alt_m_handler", "Alt+Mハンドラーでエラー", e)
            print(f"[ホットキー] エラー: {e}")
    
    def cleanup(self) -> None:
        """リソース解放"""
        logger.log_entry("hotkey_cleanup", "ホットキースタブクリーンアップ開始")
        
        self.stop_listening()
        
        # AudioRecorderもクリーンアップ
        if self.audio_recorder:
            self.audio_recorder.cleanup()
        
        logger.log_exit("hotkey_cleanup", "ホットキースタブクリーンアップ完了")


def create_test_session() -> HotkeyStub:
    """
    テスト用セッション作成（デモ・検証用）
    
    Returns:
        設定済みのHotkeyStubインスタンス
    """
    logger.log_entry("test_session_create", "テストセッション作成")
    
    # AudioRecorderを作成
    audio_recorder = AudioRecorder()
    
    # 音声レベル表示のコールバック設定
    def on_level_change(level: float):
        # コンソールに簡易レベル表示
        bar_length = min(int(level * 50), 20)
        bar = "█" * bar_length + "░" * (20 - bar_length)
        print(f"\r[音声レベル] {bar} {level:.3f}", end="", flush=True)
    
    from .transcriber import create_default_transcriber
    from .clipboard_writer import quick_paste

    transcriber_instance = create_default_transcriber()

    def on_recording_complete(audio_data):
        size = 0 if audio_data is None else len(audio_data)
        print(f"\n[録音完了] 音声データサイズ: {size} samples")

        if audio_data is None or size == 0:
            print("⚠️  録音データが空のため貼付をスキップ")
            return

        # 音声→テキスト変換
        result = transcriber_instance.transcribe_audio(audio_data, 16000)
        text = result.text.strip()
        if not text:
            print("⚠️  テキストが取得できませんでした")
            return

        # クリップボード貼付
        pasted = quick_paste(text)
        status = "成功" if pasted else "失敗"
        print(f"[貼付]{status}: 『{text}』")
    
    audio_recorder.set_callbacks(on_level=on_level_change)
    
    # ホットキースタブを作成
    hotkey_stub = HotkeyStub(audio_recorder)
    hotkey_stub.set_callbacks(on_stop=on_recording_complete)
    
    logger.log_exit("test_session_create", "テストセッション作成完了")
    return hotkey_stub


if __name__ == "__main__":
    """スタンドアローン実行時のデモ"""
    from .logger_config import configure_logging
    
    # ログ設定
    configure_logging()
    
    print("=== CosmoStream ホットキーテスト ===")
    print("Alt+M: 録音開始/停止")
    print("Ctrl+C: 終了")
    print()
    
    # テストセッション開始
    hotkey_stub = create_test_session()
    
    try:
        hotkey_stub.start_listening()
        print("ホットキー監視開始しました。Alt+M で録音テストできます。")
        
        # メインループ
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n終了します...")
    finally:
        hotkey_stub.cleanup()
        print("クリーンアップ完了")
