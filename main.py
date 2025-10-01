# mic2summary.py
# Alt+Mで録音→faster-whisperで文字起こし→Azure OpenAIに要約プロンプト投入→クリップボード＆貼り付け
# OS: Windows想定（他OSでも概ね動くが、グローバルホットキーと貼付は要検証）
# env: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_VERSION, AZURE_OPENAI_DEPLOYMENT

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import subprocess
import shlex
from pynput import keyboard as pynput_kb
from pynput.keyboard import Controller, Key
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import AzureOpenAI  # Azure OpenAI クライアント

# .env から環境変数を読み込む
load_dotenv()

# ====== 設定 ======
SAMPLE_RATE = 16_000
CHANNELS = 1
FRAME_MS = 20               # 20msフレーム
SILENCE_SEC = 2           # 無音で録音確定
MODEL_NAME = os.getenv("WHISPER_MODEL_PATH", "small")  # small同梱 or smallを初回DL
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")  # CPU向け軽量
HOTKEY = os.getenv("MIC2SUMMARY_HOTKEY", "alt+m")

# Azure OpenAI 設定（環境変数）
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")  # デプロイ名

# 要約プロンプト（状況に応じて編集）
SYSTEM_PROMPT = """あなたは会話/思考メモの要約アシスタントです。日本語で、短く・構造化してまとめます。"""
USER_PROMPT_TEMPLATE = """次の文字起こしを、用途に直結する要約にしてください:
- 箇条書きで3〜7行
- 決定事項 / 未決事項 / アクション(担当/期日)をあれば抽出
- 冗長な口癖や言い直しは削除
- 文体はですます調、固有名詞はそのまま

【文字起こし】
{transcript}
"""

# ====== 低レベルI/O ======
audio_q: "queue.Queue[bytes]" = queue.Queue()
stop_flag = threading.Event()
recording_flag = threading.Event()

@dataclass
class RecorderState:
    last_voice_time: float = 0.0

state = RecorderState()

def audio_callback(indata, frames, time_info, status):
    if recording_flag.is_set():
        # float32(-1..1) -> int16 PCM
        pcm16 = (indata[:, 0] * 32767.0).astype(np.int16).tobytes()
        audio_q.put(pcm16)
        # 無音判定はシンプルにRMSを見る（MVP）
        rms = float(np.sqrt(np.mean((indata[:, 0]) ** 2)))
        if rms > 0.01:
            state.last_voice_time = time.time()

def start_stream():
    return sd.InputStream(
        samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32",
        blocksize=int(SAMPLE_RATE * FRAME_MS / 1000), callback=audio_callback
    )

# ====== 文字起こし ======
model = WhisperModel(MODEL_NAME, compute_type=COMPUTE_TYPE)

def transcribe_buffer(pcm_bytes: bytes) -> str:
    # PCM int16 -> float32
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = model.transcribe(
        audio, language="ja", vad_filter=True, beam_size=1  # 内蔵VADでMVP最小構成
    )
    return "".join(seg.text for seg in segments).strip()

# ====== Azure OpenAI 要約 ======
def summarize_with_azure(content: str) -> str:
    client = AzureOpenAI(
        azure_endpoint=AZURE_ENDPOINT,
        api_key=AZURE_KEY,
        api_version=AZURE_API_VERSION
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(transcript=content)}
    ]
    resp = client.chat.completions.create(
        model=AZURE_DEPLOYMENT,
        messages=messages,
        temperature=0.2,
        max_tokens=800,
    )
    return (resp.choices[0].message.content or "").strip()

# ====== ワークフロー：録音→起こし→要約→貼付 ======
_kb = Controller()

def paste_text(text: str):
    p = subprocess.Popen(shlex.split('pbcopy'), stdin=subprocess.PIPE)
    p.communicate(input=text.encode('utf-8'))
    # IME未確定対策（必要なら）
    _kb.press(Key.esc)
    _kb.release(Key.esc)
    # Cmd+V で貼り付け
    with _kb.pressed(Key.cmd):
        _kb.press('v')
        _kb.release('v')

def record_once_and_process():
    use_azure = bool(AZURE_ENDPOINT and AZURE_KEY)
    if not use_azure:
        print("[info] Azure未設定のため文字起こしのみを実行します。", file=sys.stderr)

    print("▶ 録音開始（話してね / 無音で自動確定）")
    recording_flag.set()
    state.last_voice_time = time.time()
    pcm_buf = bytearray()

    with start_stream():
        while recording_flag.is_set():
            try:
                chunk = audio_q.get(timeout=0.1)
                pcm_buf.extend(chunk)
            except queue.Empty:
                pass
            # 無音しきい値で確定
            if time.time() - state.last_voice_time >= SILENCE_SEC and len(pcm_buf) > 0:
                break

    # 文字起こし
    print("…文字起こし中")
    transcript = transcribe_buffer(bytes(pcm_buf))
    if not transcript:
        print("（発話なし/無効）")
        return

    if not use_azure:
        print("=== 文字起こし結果 ===")
        print(transcript)
        print("✔ 完了 (文字起こしのみ)")
        return

    # 要約
    print("…Azure OpenAIで要約中")
    summary = summarize_with_azure(transcript)

    # 貼付
    print("…貼り付け")
    paste_text(summary)
    print("✔ 完了")

# ====== ホットキー制御 ======
def toggle_record():
    if recording_flag.is_set():
        # 手動停止→処理へ
        recording_flag.clear()
    else:
        # 新規録音→処理
        # 別スレッドで同期処理（UIブロック回避）
        threading.Thread(target=record_once_and_process, daemon=True).start()

# ====== グローバルホットキー（pynput） ======
def on_activate_record():
    # Alt+M押下時の処理
    toggle_record()

hotkeys = pynput_kb.GlobalHotKeys({'<alt>+m': on_activate_record})


def main():
    print(f"[mic2summary] Alt+Mで録音/停止 → 要約を貼付（ホットキー: {HOTKEY}）")
    print("終了は Ctrl+C")
    hotkeys.start()
    try:
        while not stop_flag.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        hotkeys.stop()

if __name__ == "__main__":
    main()
