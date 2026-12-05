# robosuite & LIBERO Eval Viewer

`robosuite` と `LIBERO` の評価結果（動画 `.mp4` / `.gif`・メトリクス `.json` / `.csv` / `.txt`・生成コード・観測画像）を、ローカルの Gradio Web UI で閲覧・比較するためのアプリです。

データアクセス層を `DataSource` として抽象化しているため、ローカルディレクトリをゼロコピーで閲覧できるほか、SSH/SFTP 経由でリモートサーバー上の評価結果もそのまま閲覧できます。

---

## 主な機能

- **サマリー & グラフ比較**
  - Run / モデル別・タスク別の成功率サマリー表と `Task × Run` ピボット表
  - 全体成功率バーチャート、タスク別比較バーチャート、`Task × Run` ヒートマップ（Plotly）
  - Benchmark (`robosuite` / `libero`)・Suite (`libero_spatial` / `libero_object` / `libero_goal` 等)・Run での絞り込み（マルチ Suite を含む Run でも指定 Suite 単体で再集計）
- **エピソード & 動画閲覧**
  - Run / Benchmark / Suite / Task / 成否（Success・Failure） / キーワードでの絞り込み
  - 並び替え（失敗優先・リトライ回数順・ステップ数順）および最大表示件数切替
  - 行クリックによる `.mp4` / `.gif` ロールアウト再生（`video_combined.mp4` とターン別動画 `video_turn_*.mp4` の切り替え対応）
  - 動画の横で **生成コード (`code.py`)**・**実行サマリー (`summary.txt`)**・**観測画像ギャラリー (`visual_feedback_*.png`)**・**メタデータ JSON** を同時確認
- **生ファイル / ログ確認**
  - `.json` / `.csv` / `.txt` / `.log` の内容を UI 上から直接プレビュー
- **未展開アーカイブ検知**
  - ルート直下などに `.tar.zst` / `.zip` 等の未展開アーカイブが残っている場合、ステータス欄に警告を表示
- **Local / SSH (SFTP) 対応**
  - `LocalDataSource`: ローカルファイルをゼロコピーで読み込み
  - `SSHDataSource`: SSH 経由でディレクトリツリーを 1-RTT インデックス化（非対応環境では SFTP 再帰に自動フォールバック）し、動画・画像は再生時のみローカル一時キャッシュへオンデマンド取得

---

## 動作要件

- Python `>= 3.10`
- [uv](https://docs.astral.sh/uv/)（パッケージ・仮想環境管理）

---

## セットアップ

```bash
git clone <repository-url>
cd eval_viewer

# 基本インストール（ローカル閲覧用 + テストツール）
uv sync

# SSH / SFTP 経由のリモート閲覧も使う場合
uv sync --extra ssh
```

---

## クイックスタート

### 1. サンプルデータで試す

```bash
# サンプルの robosuite / LIBERO 評価結果を ./sample_data に生成
uv run python scripts/generate_sample_data.py --output ./sample_data

# ローカル向け (http://127.0.0.1:7860) で Gradio を起動しブラウザを開く
uv run eval-viewer --root ./sample_data --inbrowser
```

### 2. 手元の評価結果フォルダを開く

```bash
uv run eval-viewer --root /path/to/your/eval_results --inbrowser
```

`--root` を省略して `uv run eval-viewer --inbrowser` で起動し、ブラウザ画面上部の **「データソース設定 (Local / SSH)」** からパスを入力して読み込むこともできます。

---

## CLI オプション

| オプション | デフォルト | 説明 |
| :--- | :--- | :--- |
| `--root PATH` | なし | 起動時に自動で読み込むローカル評価結果ディレクトリ |
| `--host HOST` | `127.0.0.1` | バインドするホスト（デフォルトはローカル限定） |
| `--port PORT` | `7860` | Gradio の待ち受けポート番号 |
| `--inbrowser` | `False` | 起動後にデフォルトブラウザを自動で開く |
| `--allow-path PATH` | なし（複数指定可） | Gradio が動画・画像配信を許可する追加ディレクトリ（デフォルトでカレントディレクトリ・ホームディレクトリ・SSH キャッシュは許可済み。`/mnt` や `/data` 等の外部パスを UI から開く際に指定） |

---

## 画面の操作方法

### 1. データソース設定（Local / SSH）

画面上部の **「データソース設定 (Local / SSH)」** アコーディオンから読み込み先を切り替えます。

- **Local モード**:
  1. 「ローカル評価結果ディレクトリ」に対象フォルダの絶対パスまたは相対パスを入力
  2. **「読み込み / 再スキャン」** をクリック
- **SSH (SFTP) モード**（要 `uv sync --extra ssh`）:
  1. 接続モードを `SSH (SFTP)` に切り替え
  2. `Host`・`Port`（既定 `22`）・`Username`・`Remote Directory` と、認証情報（`SSH Private Key` 例: `~/.ssh/id_ed25519`、または `Password`）を入力
  3. **「SSH接続して読み込み」** をクリック

> **ヒント**: 動画や観測画像はクリックしたエピソードのみローカルの一時ディレクトリ（`/tmp/eval_viewer_ssh_cache`）へオンデマンド取得されるため、大量の動画があるリモートサーバーでも一覧の読み込みが高速です。

### 2. サマリー & グラフ タブ

- 上部の `Benchmark` / `Suite` / `比較する Run` ドロップダウンで対象を絞り込めます。
- 全体成功率バーチャート・タスク別比較チャート・`Task × Run` ヒートマップ・ピボット表が連動して更新されます。

### 3. エピソード & 動画閲覧 タブ

- `Run` / `Benchmark` / `Suite` / `Task` / `Status`（`Success` / `Failure`） / 検索ボックスで絞り込みできます。
- 失敗ケースを優先して確認したい場合は **並び替え** を `失敗優先 (Failures First)` または `リトライ回数順 (Regens Desc)` に切り替えます。
- **表の行をクリック**すると、下部に動画プレイヤーと詳細パネル（`code.py`・`summary.txt`・`visual_feedback_*.png`・メタデータ JSON）が表示されます。
- 複数ターンの動画があるエピソードでは、プレイヤー上部の **「再生する動画ファイル (Combined / Turn別)」** から `video_combined.mp4` と各 `video_turn_*.mp4` を切り替えられます。

### 4. 生ファイル / ログ確認 タブ

- `Run` とファイルを選択すると、元になっている `.json` / `.csv` / `.txt` / `.log` の中身をそのまま確認できます。

---

## 対応しているディレクトリ構成・ファイル形式

最大 8 階層までのネスト構造を再帰探索し、以下の 2 パターンを自動認識します。

### パターン A: 一般的な評価出力（JSON / CSV / TXT + 動画）

```text
eval_results/
├── libero/
│   ├── openvla_libero_spatial_50k/
│   │   ├── eval_results.json   # episodes リスト / tasks 辞書 / success_rate 等
│   │   └── videos/
│   │       └── ...mp4 / .gif
│   └── diffusion_policy_libero_spatial_100k/
│       ├── episodes.csv
│       └── videos/
└── robosuite/
    ├── bc_rnn_ckpt200/
    │   ├── metrics.json
    │   ├── eval.log            # Task / Episode / success=... 形式のログ
    │   └── videos/
    └── diffusion_policy_ckpt200/
        └── summary.json        # タスク別サマリーのみの JSON にも対応
```

OpenVLA 等の動画ファイル名（例: `2026_05_01--episode=3--success=True--task=pick_up_the_black_bowl.mp4`）からもタスク名・エピソード ID・成否を自動抽出します。

### パターン B: 分割セグメント・マルチターン出力（CaP-X 等）

```text
eval_run/
└── part1-of-3/
    └── seg_libero_spatial_next_to_ramekin_541/
        └── outputs/
            └── google_gemma-4-31B-it/
                └── libero_spatial_next_to_ramekin/
                    ├── summaries.txt
                    ├── turn_timings/
                    │   └── trial_542.json
                    └── trial_542_sandboxrc_0_reward_1.000_taskcompleted_1/
                        ├── video_combined.mp4
                        ├── video_turn_00.mp4
                        ├── visual_feedback_00.png
                        ├── code.py
                        └── summary.txt
```

- 複数の `part*` / `seg_*` に分割された出力は **モデル単位の 1 Run** に自動統合され、タスク別の総合成功率が集計されます。
- リトライにより同一 seed の `trial_*` フォルダが複数ある場合も、最終試行を自動選択して重複計上を防ぎます。

---

## テストの実行

```bash
uv run pytest
```

## ライセンス

[MIT License](LICENSE)

