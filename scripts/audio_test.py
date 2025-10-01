"""
音声録音ライブラリ調査用スクリプト

sounddevice の基本機能を確認し、録音開始/停止の実装方針を検討する
"""
import sounddevice as sd
import numpy as np
import time
from src.logger_config import configure_logging
from src.logger import get_structured_logger

# ロガー設定
configure_logging()
logger = get_structured_logger(__name__)


def test_audio_devices():
    """利用可能な音声デバイス一覧を表示"""
    logger.log_entry("device_list", "音声デバイス一覧取得開始")
    
    devices = sd.query_devices()
    print("=== 利用可能な音声デバイス ===")
    for i, device in enumerate(devices):
        print(f"{i}: {device['name']} ({device['max_input_channels']} in, {device['max_output_channels']} out)")
    
    default_input = sd.query_devices(kind='input')
    print(f"\nデフォルト入力デバイス: {default_input['name']}")
    
    logger.log_exit("device_list", "音声デバイス一覧取得完了", 
                   {"device_count": len(devices), "default_input": default_input['name']})


def test_basic_recording():
    """基本的な録音テスト（3秒録音）"""
    logger.log_entry("basic_record", "基本録音テスト開始")
    
    # 録音設定
    duration = 3  # 秒
    sample_rate = 44100  # Hz
    channels = 1  # モノラル
    
    print(f"録音開始 - {duration}秒間録音します...")
    
    try:
        # 録音実行
        audio_data = sd.rec(int(duration * sample_rate), 
                           samplerate=sample_rate, 
                           channels=channels,
                           dtype=np.float32)
        sd.wait()  # 録音完了を待機
        
        print("録音完了!")
        
        # 録音データの基本情報を表示
        audio_info = {
            "duration_sec": duration,
            "sample_rate": sample_rate,
            "channels": channels,
            "data_shape": audio_data.shape,
            "max_amplitude": float(np.max(np.abs(audio_data))),
            "rms_amplitude": float(np.sqrt(np.mean(audio_data**2)))
        }
        
        print(f"録音データ情報: {audio_info}")
        
        logger.log_exit("basic_record", "基本録音テスト完了", audio_info)
        
        return audio_data
        
    except Exception as e:
        logger.log_error("basic_record", "録音テスト失敗", e)
        raise


def test_stream_recording():
    """ストリーミング録音テスト（リアルタイム録音）"""
    logger.log_entry("stream_record", "ストリーミング録音テスト開始")
    
    # 録音データを蓄積するリスト
    recorded_data = []
    
    def audio_callback(indata, frames, time, status):
        """録音コールバック関数"""
        if status:
            print(f"録音ステータス: {status}")
        
        # 音声レベル測定
        volume_norm = np.linalg.norm(indata) * 10
        print(f"音声レベル: {'▓' * int(volume_norm)}")
        
        # データを蓄積
        recorded_data.append(indata.copy())
    
    # ストリーム設定
    sample_rate = 44100
    channels = 1
    
    print("ストリーミング録音開始（5秒間）...")
    print("話してください（音声レベルが表示されます）")
    
    try:
        with sd.InputStream(callback=audio_callback,
                           samplerate=sample_rate,
                           channels=channels,
                           dtype=np.float32):
            time.sleep(5)  # 5秒間録音
        
        print("ストリーミング録音完了!")
        
        # 蓄積されたデータを結合
        if recorded_data:
            full_audio = np.concatenate(recorded_data, axis=0)
            stream_info = {
                "duration_sec": 5,
                "sample_rate": sample_rate,
                "total_frames": len(full_audio),
                "max_amplitude": float(np.max(np.abs(full_audio)))
            }
            
            logger.log_exit("stream_record", "ストリーミング録音テスト完了", stream_info)
            return full_audio
        
    except Exception as e:
        logger.log_error("stream_record", "ストリーミング録音テスト失敗", e)
        raise


def main():
    """メイン関数"""
    print("=== CosmoStream 音声録音ライブラリ調査 ===\n")
    
    # デバイス一覧表示
    test_audio_devices()
    print()
    
    # 基本録音テスト
    input("基本録音テストを実行します。Enterキーを押してください...")
    test_basic_recording()
    print()
    
    # ストリーミング録音テスト
    input("ストリーミング録音テストを実行します。Enterキーを押してください...")
    test_stream_recording()
    
    print("\n=== 調査完了 ===")
    print("結論: sounddevice は録音開始/停止、リアルタイム処理の両方に対応可能")


if __name__ == "__main__":
    main()
