"""
CosmoStream 統合テストスクリプト

AudioRecorder + Transcriber の統合動作確認を行う。
実際の音声録音とテキスト変換のエンドツーエンドテスト。
"""
import sys
import time
from pathlib import Path

# プロジェクトルートを sys.path に追加
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.logger_config import configure_logging
from src.logger import get_structured_logger
from src.audio_recorder import AudioRecorder, AudioConfig
from src.transcriber import AudioTranscriber, create_default_transcriber

# ログ設定
configure_logging()
logger = get_structured_logger(__name__)


def test_basic_integration():
    """
    基本統合テスト
    
    AudioRecorder で録音 → Transcriber で変換のフロー確認
    """
    logger.log_entry("integration_test", "基本統合テスト開始")
    
    print("=== CosmoStream 基本統合テスト ===\n")
    
    # AudioRecorder 初期化
    print("1. AudioRecorderを初期化中...")
    audio_config = AudioConfig(
        max_duration_sec=10,  # 最大10秒
        silence_timeout_sec=3.0,  # 3秒無音で自動停止
        vad_threshold=0.01
    )
    recorder = AudioRecorder(audio_config)
    
    # Transcriber 初期化（事前ロード）
    print("2. Transcriberを初期化中...")
    transcriber = create_default_transcriber()
    transcriber.load_model()  # 事前にモデルロード
    print("✅ モデルロード完了\n")
    
    # 音声レベル表示のコールバック設定
    def on_level_change(level: float):
        bar_length = min(int(level * 50), 20)
        bar = "█" * bar_length + "░" * (20 - bar_length)
        print(f"\r[録音中] {bar} {level:.3f}", end="", flush=True)
    
    recorder.set_callbacks(on_level=on_level_change)
    
    try:
        while True:
            print("3. 録音テスト開始")
            print("   話してください（3秒無音で自動停止、Ctrl+Cで終了）")
            print("   開始します...\n")
            
            # 録音開始
            recorder.start_recording()
            
            # 録音完了まで待機
            while recorder.is_recording:
                time.sleep(0.1)
            
            print("\n✅ 録音完了")
            
            # 録音データを取得
            # 注: stop_recording()は自動停止時に既に呼ばれているため、
            # 録音データは _recorded_chunks に残っている
            if recorder._recorded_chunks:
                # データを結合
                import numpy as np
                audio_data = np.concatenate(recorder._recorded_chunks, axis=0)
                
                duration = len(audio_data) / audio_config.sample_rate
                print(f"   録音時間: {duration:.2f}秒")
                print(f"   データサイズ: {audio_data.nbytes} bytes\n")
                
                # 音声変換実行
                print("4. 音声→テキスト変換中...")
                result = transcriber.transcribe_audio(audio_data, audio_config.sample_rate)
                
                print("✅ 変換完了")
                print(f"   言語: {result.language} (信頼度: {result.language_probability:.2f})")
                print(f"   セグメント数: {len(result.segments)}")
                print(f"   変換結果: 「{result.text}」\n")
                
                # セグメント詳細表示
                if result.segments:
                    print("セグメント詳細:")
                    for i, segment in enumerate(result.segments):
                        print(f"  {i+1}. [{segment.start:.2f}s-{segment.end:.2f}s] {segment.text}")
                    print()
                
            else:
                print("⚠️  録音データが取得できませんでした\n")
            
            # 次のテストかループ継続
            user_input = input("もう一度テストしますか？ (y/n): ")
            if user_input.lower() != 'y':
                break
            print()
            
    except KeyboardInterrupt:
        print("\n\n中断されました")
    finally:
        # リソース解放
        print("5. リソース解放中...")
        recorder.cleanup()
        transcriber.cleanup()
        print("✅ クリーンアップ完了")
    
    logger.log_exit("integration_test", "基本統合テスト完了")


def test_file_transcription():
    """
    ファイル音声変換テスト
    
    既存音声ファイルがある場合の変換テスト
    """
    logger.log_entry("file_test", "ファイル音声変換テスト開始")
    
    print("\n=== ファイル音声変換テスト ===")
    
    # サンプル音声ファイルの確認
    sample_files = list(Path(".").glob("*.wav"))
    if not sample_files:
        print("❌ 音声ファイル（*.wav）が見つかりません")
        print("   手動で音声ファイルを配置してからテストしてください")
        return
    
    print(f"✅ {len(sample_files)}個の音声ファイルを発見:")
    for i, file_path in enumerate(sample_files):
        print(f"   {i+1}. {file_path.name}")
    
    try:
        # ファイル選択
        if len(sample_files) == 1:
            selected_file = sample_files[0]
        else:
            while True:
                try:
                    choice = int(input(f"\n変換するファイル番号を選択 (1-{len(sample_files)}): "))
                    if 1 <= choice <= len(sample_files):
                        selected_file = sample_files[choice - 1]
                        break
                    else:
                        print("❌ 無効な番号です")
                except ValueError:
                    print("❌ 数値を入力してください")
        
        print(f"\n選択されたファイル: {selected_file.name}")
        
        # 変換実行
        print("変換中...")
        transcriber = create_default_transcriber()
        result = transcriber.transcribe_file(str(selected_file))
        
        print("✅ 変換完了")
        print(f"言語: {result.language} (信頼度: {result.language_probability:.2f})")
        print(f"音声時間: {result.duration:.2f}秒")
        print(f"変換結果: 「{result.text}」")
        
        if result.segments:
            print(f"\nセグメント詳細 ({len(result.segments)}個):")
            for i, segment in enumerate(result.segments):
                print(f"  {i+1}. [{segment.start:.2f}s-{segment.end:.2f}s] {segment.text}")
        
        transcriber.cleanup()
        
    except Exception as e:
        print(f"❌ エラーが発生しました: {e}")
    
    logger.log_exit("file_test", "ファイル音声変換テスト完了")


def test_performance_benchmark():
    """
    パフォーマンス計測テスト
    
    各コンポーネントの処理時間を測定
    """
    logger.log_entry("perf_test", "パフォーマンス計測開始")
    
    print("\n=== パフォーマンス計測テスト ===")
    
    import numpy as np
    
    # テスト音声データ生成（5秒のサイン波）
    sample_rate = 16000
    duration = 5.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    test_audio = 0.3 * np.sin(2 * np.pi * 440 * t)  # 440Hz, 5秒
    test_audio = test_audio.astype(np.float32)
    
    print(f"テスト音声: {duration}秒, {len(test_audio)}サンプル")
    
    try:
        # Transcriber初期化時間測定
        print("\n1. モデル初期化時間...")
        start_time = time.time()
        transcriber = create_default_transcriber()
        transcriber.load_model()
        init_time = time.time() - start_time
        print(f"   初期化時間: {init_time:.3f}秒")
        
        # 変換処理時間測定（複数回実行して平均）
        print("\n2. 音声変換処理時間（3回測定）...")
        conversion_times = []
        
        for i in range(3):
            start_time = time.time()
            result = transcriber.transcribe_audio(test_audio, sample_rate)
            conv_time = time.time() - start_time
            conversion_times.append(conv_time)
            print(f"   試行{i+1}: {conv_time:.3f}秒 (結果: 「{result.text[:20]}...」)")
        
        avg_time = sum(conversion_times) / len(conversion_times)
        min_time = min(conversion_times)
        max_time = max(conversion_times)
        
        print(f"\n📊 変換時間統計:")
        print(f"   平均: {avg_time:.3f}秒")
        print(f"   最小: {min_time:.3f}秒")
        print(f"   最大: {max_time:.3f}秒")
        print(f"   リアルタイム比: {avg_time/duration:.2f}x")
        
        # メモリ使用量（概算）
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            print(f"   メモリ使用量: {memory_mb:.1f} MB")
        except ImportError:
            print("   メモリ使用量: psutil未インストールのため測定不可")
        
        transcriber.cleanup()
        
    except Exception as e:
        print(f"❌ エラーが発生しました: {e}")
    
    logger.log_exit("perf_test", "パフォーマンス計測完了")


def main():
    """メイン実行関数"""
    logger.log_entry("main", "統合テストスクリプト開始")
    
    print("=== CosmoStream 統合テストスクリプト ===")
    print("1. 基本統合テスト（録音→変換）")
    print("2. ファイル音声変換テスト")
    print("3. パフォーマンス計測テスト")
    print("4. 全てのテストを実行")
    print()
    
    try:
        while True:
            choice = input("実行するテスト番号を選択 (1-4, q=終了): ").strip()
            
            if choice == 'q':
                break
            elif choice == '1':
                test_basic_integration()
            elif choice == '2':
                test_file_transcription()
            elif choice == '3':
                test_performance_benchmark()
            elif choice == '4':
                test_basic_integration()
                test_file_transcription()
                test_performance_benchmark()
            else:
                print("❌ 無効な選択です")
                continue
            
            print("\n" + "="*50 + "\n")
    
    except KeyboardInterrupt:
        print("\n終了します...")
    
    logger.log_exit("main", "統合テストスクリプト完了")


if __name__ == "__main__":
    main()
