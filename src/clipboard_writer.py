"""
CosmoStream クリップボード貼付モジュール

pyperclip と pynput を使用してテキストをクリップボード経由で貼付。
IME未確定文字列の処理（Esc送信）も含む。
"""
import time
import platform
from typing import Optional

import pyperclip
from pynput import keyboard
from pynput.keyboard import Key

from .logger import get_structured_logger, log_performance

logger = get_structured_logger(__name__)


class ClipboardWriter:
    """
    クリップボード経由テキスト貼付クラス
    
    主要機能:
    - IME未確定文字列の確定処理（Esc送信）
    - クリップボード経由テキスト貼付
    - OS別の最適化（Windows/macOS/Linux）
    - 貼付完了の検証
    """
    
    def __init__(self, ime_escape_enabled: bool = True):
        self.ime_escape_enabled = ime_escape_enabled
        self.os_name = platform.system().lower()
        
        logger.log_entry("clipboard_init", "ClipboardWriter初期化", {
            "os": self.os_name,
            "ime_escape_enabled": ime_escape_enabled
        })
    
    def write_text(self, text: str, confirm_ime: bool = True) -> bool:
        """
        テキストをクリップボード経由で貼付
        
        Args:
            text: 貼付するテキスト
            confirm_ime: IME未確定文字列を確定するかどうか
            
        Returns:
            貼付成功フラグ
        """
        if not text or not text.strip():
            logger.log_warning("empty_text", "空のテキストのため貼付をスキップ")
            return False
        
        logger.log_entry("write_text", "テキスト貼付開始", {
            "text_length": len(text),
            "word_count": len(text.split()),
            "ime_confirm": confirm_ime
        })
        
        try:
            with log_performance(logger, "text_paste", "テキスト貼付処理"):
                # 1. IME未確定文字列の確定（必要に応じて）
                if confirm_ime and self.ime_escape_enabled:
                    self._confirm_ime_composition()
                
                # 2. 現在のクリップボード内容を保存（復元用）
                original_clipboard = self._get_clipboard_safe()
                
                # 3. クリップボードにテキストを設定
                self._set_clipboard_safe(text)
                
                # 4. 短時間待機（クリップボード更新の安定化）
                time.sleep(0.05)
                
                # 5. Ctrl+V で貼付実行
                self._execute_paste()
                
                # 6. 短時間待機（貼付完了の安定化）
                time.sleep(0.1)
                
                # 7. 元のクリップボード内容を復元
                if original_clipboard is not None:
                    self._set_clipboard_safe(original_clipboard)
            
            logger.log_exit("write_text", "テキスト貼付完了")
            return True
            
        except Exception as e:
            logger.log_error("write_text", "テキスト貼付失敗", e, {
                "text_length": len(text) if text else 0
            })
            return False
    
    def _confirm_ime_composition(self) -> None:
        """IME未確定文字列を確定（Esc送信）"""
        logger.log_branch("ime_confirm", "IME未確定文字列確定処理")
        
        try:
            # Escキーを2回送信（確実な確定のため）
            keyboard_controller = keyboard.Controller()
            keyboard_controller.press(Key.esc)
            keyboard_controller.release(Key.esc)
            time.sleep(0.02)
            keyboard_controller.press(Key.esc)
            keyboard_controller.release(Key.esc)
            time.sleep(0.05)
            
            logger.log_debug("ime_confirm", "Escキー送信完了")
            
        except Exception as e:
            logger.log_error("ime_confirm", "IME確定処理失敗", e)
    
    def _get_clipboard_safe(self) -> Optional[str]:
        """安全なクリップボード取得"""
        try:
            return pyperclip.paste()
        except Exception as e:
            logger.log_warning("clipboard_get", "クリップボード取得失敗", {"error": str(e)})
            return None
    
    def _set_clipboard_safe(self, text: str) -> bool:
        """安全なクリップボード設定"""
        try:
            pyperclip.copy(text)
            return True
        except Exception as e:
            logger.log_error("clipboard_set", "クリップボード設定失敗", e, {"text_length": len(text)})
            return False
    
    def _execute_paste(self) -> None:
        """OS別の貼付実行"""
        logger.log_branch("execute_paste", f"OS別貼付実行: {self.os_name}")
        
        try:
            keyboard_controller = keyboard.Controller()
            
            if self.os_name == "darwin":  # macOS
                # Cmd+V
                keyboard_controller.press(Key.cmd)
                keyboard_controller.press('v')
                keyboard_controller.release('v')
                keyboard_controller.release(Key.cmd)
                
            elif self.os_name == "windows":  # Windows
                # Ctrl+V
                keyboard_controller.press(Key.ctrl)
                keyboard_controller.press('v')
                keyboard_controller.release('v')
                keyboard_controller.release(Key.ctrl)
                
            else:  # Linux and others
                # Ctrl+V
                keyboard_controller.press(Key.ctrl)
                keyboard_controller.press('v')
                keyboard_controller.release('v')
                keyboard_controller.release(Key.ctrl)
            
            logger.log_debug("execute_paste", "貼付キーイベント送信完了")
            
        except Exception as e:
            logger.log_error("execute_paste", "貼付キーイベント送信失敗", e)
            raise
    
    def test_clipboard_access(self) -> bool:
        """クリップボードアクセステスト"""
        logger.log_entry("clipboard_test", "クリップボードアクセステスト開始")
        
        test_text = "CosmoStream clipboard test"
        original_clipboard = self._get_clipboard_safe()
        
        try:
            # テスト用テキストを設定
            if not self._set_clipboard_safe(test_text):
                return False
            
            time.sleep(0.1)
            
            # 取得して確認
            retrieved_text = self._get_clipboard_safe()
            success = retrieved_text == test_text
            
            # 元の内容を復元
            if original_clipboard is not None:
                self._set_clipboard_safe(original_clipboard)
            
            logger.log_exit("clipboard_test", "クリップボードアクセステスト完了", 
                           {"success": success})
            
            return success
            
        except Exception as e:
            logger.log_error("clipboard_test", "クリップボードアクセステスト失敗", e)
            return False
    
    def get_current_clipboard(self) -> Optional[str]:
        """現在のクリップボード内容を取得"""
        return self._get_clipboard_safe()
    
    def set_ime_escape_enabled(self, enabled: bool) -> None:
        """IME確定処理の有効/無効を切り替え"""
        self.ime_escape_enabled = enabled
        logger.log_branch("ime_escape_toggle", "IME確定処理切り替え", {"enabled": enabled})


def create_default_writer() -> ClipboardWriter:
    """
    デフォルト設定のClipboardWriterインスタンスを作成
    
    Returns:
        設定済みClipboardWriterインスタンス
    """
    logger.log_entry("create_default_writer", "デフォルトClipboardWriter作成")
    
    writer = ClipboardWriter(ime_escape_enabled=True)
    
    logger.log_exit("create_default_writer", "デフォルトClipboardWriter作成完了")
    return writer


def quick_paste(text: str) -> bool:
    """
    クイック貼付関数（便利関数）
    
    Args:
        text: 貼付するテキスト
        
    Returns:
        貼付成功フラグ
    """
    logger.log_entry("quick_paste", "クイック貼付実行", {"text_length": len(text)})
    
    try:
        writer = create_default_writer()
        result = writer.write_text(text)
        
        logger.log_exit("quick_paste", "クイック貼付完了", {"success": result})
        return result
        
    except Exception as e:
        logger.log_error("quick_paste", "クイック貼付失敗", e)
        return False
