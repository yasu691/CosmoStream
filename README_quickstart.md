# CosmoStream - 音声入力ブースター

## 🎯 概要
タイピング速度が脳の思考スピードに追いつかない人を支援し、「話す／定型文」を使ってどのアプリでもテキスト入力できるブースターツール

**コア体験:**
1. `Alt+M` → 話す → 即テキスト挿入  
2. `Alt+/` → テンプレ選択 → 即挿入（差し替え可能）

## 🚀 クイックスタート

### 必要環境
- Windows 10/11 または macOS 10.15+
- Python 3.13+ (開発時のみ)

### インストール
1. リリースページから `CosmoStream.exe` をダウンロード
2. 適当なフォルダに配置
3. `CosmoStream.exe` を実行

### 基本操作
1. **音声入力**: `Alt+M` を押して話し、再度 `Alt+M` で録音停止 → 自動でテキスト貼付
2. **テンプレート**: `Alt+/` でテンプレート選択画面 → Enter で貼付

## ⚙️ 設定
トレイアイコンを右クリックして設定画面を開く
- **録音デバイス選択**: マイク切り替え
- **自動確定**: IME未確定文字列の処理方法
- **モデル選択**: 認識精度 vs 速度

## 📁 ファイル構成
```
CosmoStream/
├── CosmoStream.exe        # メインアプリ
├── models/                # 音声認識モデル
│   └── faster-whisper-small/
├── snippets.json          # テンプレート設定
└── config.json            # アプリ設定
```

## 🛠 開発者向け

### 開発環境セットアップ
```bash
# リポジトリクローン
git clone https://github.com/your-username/CosmoStream.git
cd CosmoStream

# 依存関係インストール
uv sync --all-groups

# アプリ実行
uv run python main.py
```

### テスト
```bash
# 単体テスト実行
uv run pytest

# ベンチマーク計測
uv run python tests/benchmark.py
```

### ビルド
```bash
# 単一exe作成
uv run pyinstaller CosmoStream.spec
```

## 🎯 パフォーマンス指標
- **レスポンス**: 録音→変換→貼付まで平均 2-3 秒
- **精度**: 日本語音声認識 95%+
- **時短効果**: 従来入力の 50-70% の時間で完了

## 📝 テンプレート例
```json
{
  "snippets": [
    {
      "name": "メール署名",
      "content": "{{名前}}\n{{部署}}\n{{会社名}}"
    },
    {
      "name": "定型挨拶",
      "content": "お疲れ様です。{{名前}}です。"
    }
  ]
}
```

## 🐛 トラブルシューティング
- **音声認識しない**: 設定→録音デバイスを確認
- **貼付されない**: 対象アプリがアクティブか確認
- **重い**: 設定→モデルを small に変更

## 📄 ライセンス
MIT License
