"""
faster-whisper モデル取得スクリプト

本番用のオフライン音声認識モデルを取得し、動作確認を行う。
設計指示書に従って small モデル（int8, vad_filter=True）を使用する。
"""
import os
import sys
from pathlib import Path

# プロジェクトルートを sys.path に追加
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from faster_whisper import WhisperModel
import numpy as np
import tempfile
import soundfile as sf

from src.logger_config import configure_logging
from src.logger import get_structured_logger, log_performance

# ログ設定
configure_logging()
logger = get_structured_logger(__name__)


def create_models_directory() -> Path:
    """モデル保存用ディレクトリを作成"""
    logger.log_entry("create_model_dir", "モデルディレクトリ作成開始")
    
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    
    logger.log_exit("create_model_dir", "モデルディレクトリ作成完了", 
                   {"models_dir": str(models_dir)})
    return models_dir


def download_whisper_model(model_size: str = "small", device: str = "cpu", 
                          compute_type: str = "int8") -> WhisperModel:
    """
    faster-whisper モデルをダウンロード・初期化
    
    Args:
        model_size: モデルサイズ（small, medium, large）
        device: 実行デバイス（cpu, cuda）
        compute_type: 計算精度（int8, float16, float32）
        
    Returns:
        初期化済みのWhisperModelインスタンス
    """
    logger.log_entry("model_download", "whisperモデルダウンロード開始", {
        "model_size": model_size,
        "device": device, 
        "compute_type": compute_type
    })
    
    try:
        with log_performance(logger, "model_init", "モデル初期化処理"):
            # モデルの初期化（初回は自動ダウンロード）
            model = WhisperModel(
                model_size, 
                device=device,
                compute_type=compute_type,
                download_root=str(create_models_directory())
            )
        
        logger.log_exit("model_download", "whisperモデルダウンロード完了")
        return model
        
    except Exception as e:
        logger.log_error("model_download", "モデルダウンロード失敗", e)
        raise


def test_model_transcription(model: WhisperModel) -> dict:
    """
    モデルの動作確認テスト（サンプル音声で変換テスト）
    
    Args:
        model: テスト対象のWhisperModel
        
    Returns:
        テスト結果の詳細情報
    """
    logger.log_entry("model_test", "モデル動作確認テスト開始")
    
    try:
        # テスト用の短い音声データを生成（440Hzのサイン波、1秒間）
        sample_rate = 16000
        duration = 1.0
        frequency = 440  # A4音（ラ）
        
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio_data = 0.3 * np.sin(2 * np.pi * frequency * t)
        
        # 一時ファイルに保存
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            sf.write(tmp_file.name, audio_data, sample_rate)
            temp_audio_path = tmp_file.name
        
        try:
            # 音声認識実行
            with log_performance(logger, "transcribe_test", "テスト音声変換"):
                segments, info = model.transcribe(
                    temp_audio_path,
                    language="ja",
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500)
                )
                
                # セグメント結果を収集
                transcribed_segments = []
                for segment in segments:
                    transcribed_segments.append({
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text
                    })
            
            # テスト結果の詳細情報
            test_result = {
                "detected_language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "segments_count": len(transcribed_segments),
                "transcribed_text": " ".join([seg["text"] for seg in transcribed_segments]),
                "vad_enabled": True,
                "test_audio_duration": duration,
                "test_audio_frequency": frequency
            }
            
            logger.log_exit("model_test", "モデル動作確認テスト完了", test_result)
            return test_result
            
        finally:
            # 一時ファイルを削除
            os.unlink(temp_audio_path)
            
    except Exception as e:
        logger.log_error("model_test", "モデルテスト失敗", e)
        raise


def verify_model_performance(model: WhisperModel) -> dict:
    """
    モデルのパフォーマンス検証（メモリ使用量、処理速度など）
    
    Args:
        model: 検証対象のWhisperModel
        
    Returns:
        パフォーマンス検証結果
    """
    logger.log_entry("perf_verify", "パフォーマンス検証開始")
    
    try:
        import psutil
        import time
        
        # メモリ使用量測定開始
        process = psutil.Process()
        memory_before = process.memory_info().rss / 1024 / 1024  # MB
        
        # CPU使用率測定開始
        cpu_before = psutil.cpu_percent(interval=1)
        
        # 複数回のテスト実行で平均処理時間を測定
        processing_times = []
        num_tests = 3
        
        for i in range(num_tests):
            # 短い無音データでテスト
            silence_data = np.zeros(16000)  # 1秒の無音
            
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                sf.write(tmp_file.name, silence_data, 16000)
                temp_path = tmp_file.name
            
            try:
                start_time = time.time()
                segments, info = model.transcribe(temp_path, vad_filter=True)
                list(segments)  # セグメントを実際に処理
                processing_time = time.time() - start_time
                processing_times.append(processing_time)
                
            finally:
                os.unlink(temp_path)
        
        # メモリ使用量測定終了
        memory_after = process.memory_info().rss / 1024 / 1024  # MB
        
        performance_result = {
            "memory_usage_mb": memory_after,
            "memory_increase_mb": memory_after - memory_before,
            "avg_processing_time_sec": sum(processing_times) / len(processing_times),
            "min_processing_time_sec": min(processing_times),
            "max_processing_time_sec": max(processing_times),
            "cpu_usage_percent": cpu_before
        }
        
        logger.log_exit("perf_verify", "パフォーマンス検証完了", performance_result)
        return performance_result
        
    except ImportError:
        logger.log_warning("perf_verify", "psutilがインストールされていないためパフォーマンス検証をスキップ")
        return {"status": "skipped", "reason": "psutil not available"}
    except Exception as e:
        logger.log_error("perf_verify", "パフォーマンス検証失敗", e)
        raise


def main():
    """メイン実行関数"""
    logger.log_entry("main", "モデルダウンロードスクリプト開始")
    
    try:
        print("=== CosmoStream faster-whisper モデルセットアップ ===\n")
        
        # 1. モデルダウンロード・初期化
        print("1. モデルダウンロード・初期化中...")
        model = download_whisper_model(
            model_size="small",
            device="cpu", 
            compute_type="int8"
        )
        print("✅ モデル初期化完了\n")
        
        # 2. 動作確認テスト
        print("2. モデル動作確認テスト実行中...")
        test_result = test_model_transcription(model)
        print(f"✅ テスト完了:")
        print(f"   - 検出言語: {test_result['detected_language']}")
        print(f"   - 信頼度: {test_result['language_probability']:.2f}")
        print(f"   - セグメント数: {test_result['segments_count']}")
        print(f"   - VAD有効: {test_result['vad_enabled']}\n")
        
        # 3. パフォーマンス検証
        print("3. パフォーマンス検証実行中...")
        perf_result = verify_model_performance(model)
        if perf_result.get("status") != "skipped":
            print(f"✅ パフォーマンス検証完了:")
            print(f"   - メモリ使用量: {perf_result['memory_usage_mb']:.1f} MB")
            print(f"   - 平均処理時間: {perf_result['avg_processing_time_sec']:.3f} 秒")
            print(f"   - CPU使用率: {perf_result['cpu_usage_percent']:.1f} %\n")
        else:
            print("ℹ️  パフォーマンス検証はスキップされました\n")
        
        print("=== セットアップ完了 ===")
        print("faster-whisper モデルの準備が整いました！")
        print("次のステップ: src/transcriber.py の実装")
        
        logger.log_exit("main", "モデルダウンロードスクリプト完了")
        
    except Exception as e:
        logger.log_error("main", "モデルセットアップ失敗", e)
        print(f"\n❌ エラーが発生しました: {e}")
        print("詳細はログファイルを確認してください")
        sys.exit(1)


if __name__ == "__main__":
    main()
