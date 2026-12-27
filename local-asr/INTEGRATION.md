# 30秒補正（refinement）へのローカルエンジン統合設計

既存の VoxCraft（`server/` + `plugin/`）を壊さず、VAIO ローカル認識を
「速報＝Nemotron」「最終稿＝30秒補正」に接続するための設計。
実装は段階制にし、各段階で既存挙動へ戻せることを条件にする。

## 1. 不変条件

- env スイッチ未設定時は、現在のメッセージ列・後処理・補正結果が
  バイト単位で現行と同一であること（回帰確認の基準）。
- 口述（dictation）には一切関与しない。対象は文字起こしモードのみ。
- プラグイン側の補正適用（手編集範囲の保護、極端に短い結果の拒否、
  段落保持）は既存実装のまま流用する。
- 辞書置換（ユーザー辞書）はサーバー側で一元適用する現行仕様を変えない。

## 2. 現行フロー（流用する土台）

```
音声 ─► VAD/ChunkJoiner ─► 速報chunk ─► プラグイン（ノートへ追記）
                            │
                            └► RefinementPlanner（非重複・境界はchunk終端）
                                  └► 約30秒ごとに高精度モデルで再認識
                                        └► {"type":"refinement", start,end,revision}
                                              └► プラグインが範囲を差し替え
                                                 （手編集済み範囲・危険な短縮は拒否）
```

既存の要点（`server/refinement.py`, `server/main.py` の `emit_refinement`）:

- 補正範囲は重複せず、境界は速報チャンクの終端に一致する
- 補正ジョブは低優先度キューで速報より後回し（実行中は中断しない）
- 日英混在が疑われる30秒窓は補正をスキップするガードがある
- 補正結果にも辞書置換・自動句読点・幻覚ブロックが掛かる

## 3. 新方式の全体像

```
マイク/PC音声(PCM16 16kHz)
  │
  ├─► 【速報】Nemotron(DeNA版/sherpa-onnx, CPU) ストリーミング
  │     partial（伸びていく仮説）→ endpoint で確定セグメント
  │
  └─► 【最終稿】約30秒ごとに補正エンジンで再認識 → refinement メッセージ
                 （既存プロトコルをそのまま使う）
```

ポイント: **補正メッセージ（`refinement`）は現行のものをそのまま使う。**
新しいのは速報側（partial 表示）だけで、最終稿の受け渡しは不変。

### 速報 partial の扱い（段階分け）

- Phase 1（先にやる）: partial は導入しない。速報は現行どおり
  VAD チャンク＋Whisper のままにし、**補正エンジンだけを差し替える**。
  プロトコル変更ゼロで、補正の効果だけを切り分けて検証できる。
- Phase 2: ストリーミング仮説を新メッセージ `{"type":"stream", ...}`
  で送る。プラグインは確定範囲（ノート本文）とは別枠の「速報表示領域」に出し、
  endpoint 確定時に既存 `chunk` として本文へ入れる。
  注意: 既存の `{"type":"partial"}` は「認識開始の合図」で別用途のため、
  新メッセージ名は衝突しないものにする。

## 4. 補正エンジンの候補と決定ゲート

| 候補 | 内容 | 長所 | 短所 |
|---|---|---|---|
| R1 Nemotron 再デコード | 30秒音声を 1120ms chunk モデルで通し直す | 追加依存なし（sherpa のみ）。VAIO で RTF 0.133 実証済み | 速報との差は小さい（FLEURS CER 12.2→11.5% 程度） |
| R2 faster-whisper（CPU） | 既存 `Transcriber` を VAIO 上で動かす（small/base 等） | コード変更ほぼゼロ。辞書・後処理が現行と完全同型 | Kotoba の大エンコーダは CPU では重い。モデル選定が必要 |
| R3 Kotoba + OpenVINO | `WhisperPipeline`（CPU/GPU/NPU） | 速ければ精度互換が最大 | 現時点は版の組み合わせ未解消（beam_idx 問題）。後回し |

決定ゲート: 同一の実録音144秒を VAIO で処理し、以下を測ってから選ぶ。

- 補正スループット（30秒窓の処理時間。連結性として RTF < 1 が必須）
- リモートGPU結果との一致率（比較用プロキシ）と、既知の誤り語
  （PQCタスクフォース、基幹情報システム、数字）の改善有無
- 60分連続＋バッテリー時の持続RTF

速報エンジンと補正エンジンは別々に選べる。**「速報 Nemotron ＋ 補正 Whisper」**
の混成も第一候補として残す（専門語は Whisper＋辞書の方が強い場面があるため）。

## 5. サーバー側の接続点（最小変更の設計）

既存の `Transcriber.transcribe(audio, hotwords, opts, hallucinations)
-> TranscribeResult` インターフェースに寄せる。

```python
# server/asr.py に追加（既存クラスは変更しない）
class Refiner(Protocol):
    name: str
    def ensure_loaded(self) -> None: ...
    def refine(self, audio: np.ndarray, *, language: str,
               hotwords: str | None) -> TranscribeResult: ...
```

- 実装クラスは新規ファイルに置く: `server/refiners/whisper_refiner.py`
  （既存 Transcriber の薄いラッパ）/ `nemotron_refiner.py`
  （sherpa-onnx、遅延 import で未導入環境でもサーバーが起動できること）/
  将来 `openvino_refiner.py`
- 選択は env のみ: `VOXCRAFT_REFINER=whisper|nemotron|openvino`
  （未設定なら現行どおり `hq_transcriber` ＝ 挙動不変）
- 接続点は `main.py` の `emit_refinement` の内部だけ。
  `schedule_refinement`（範囲決定・低優先度投入）には触れない
- `/health` に `refiner` 名・ready・直近の処理時間を足す（VAIOでの監視用）

### 後処理の差分（ここだけエンジン依存）

- Whisper 系: 現行どおり（辞書＋句読点＋スペース除去＋記号語なし）
- Nemotron 系: 既に句読点内蔵のため sudachipy の自動句読点は**二重付与になるので外す**。
  代わりに数字変換（`kanji_num` 相当を server 側モジュールとして取り込む）と
  辞書置換だけを適用する。記号化（まる→。）は従来どおり補正では行わない

### 安全ガード（追加分）

- 補正結果が空、または速報テキストの3割未満なら採用せず速報を残す（ログ出力）
- 既存の「日英混在窓では補正しない」ガードは維持する。
  ローカル ja 固定モードでは、混在判定自体を無効化できる形にせず、
  モード側で ja 固定を明示したときだけ通過させる
- revision は単調増加を維持し、古い revision の結果はプラグイン側で無視する

## 6. オフライン保証

- ローカルモードはプラグイン側で接続先を `ws://localhost:8760/ws`（VAIO）に固定し、
  自宅サーバーへの接続を発生させない
- Google CGI 再変換はオフライン時にプラグインから呼ばない（クライアント側で抑止）。
  併せてサーバー側 `VOXCRAFT_OFFLINE=1` のとき `/reconvert` は外部通信せず
  `online: false` の候補だけを返す（fail-closed に二重化）
- モデル・辞書はすべてローカルファイル。起動時の自動ダウンロードが起きないよう、
  ローカルモードではモデル取得を事前配置済み前提にする

## 7. 実装フェーズと受け入れ条件

| Phase | 内容 | 受け入れ条件 |
|---|---|---|
| P0 | VAIO で補正候補（R1/R2）の計測 | 144秒実録音で RTF と誤り語の改善表が出ている |
| P1 | `emit_refinement` への差し替え（env切替） | 未設定時に現行と同一メッセージ列。既存テスト（refinement 系）合格 |
| P2 | ストリーミング速報 `stream` メッセージ＋表示領域 | 速報の初出 < 1秒。確定が chunk として正しく入る |
| P3 | 数字変換の本組み込み／ホットワード再検証 | 数字の表示がアラビア数字。ホットワードは bpe_vocab 入手後に判断 |

## 8. Phase 0 計測（実施済み：デスクトップでの予備計測）

`bench_refine.py` を実装（30秒窓×候補比較、参照テキストとの一致率・
キーワード出現も可）。デスクトップ（Ryzen 5 3600、2スレッド、実録音165秒）:

| 候補 | RTF | 備考 |
|---|---|---|
| Nemotron DeNA 560ms 再デコード | 0.357 | モデル1回ロード＋窓ごと reset 前提の計測 |
| faster-whisper `small`（CPU int8） | **0.297** | 速度・文脈の良さとも優位（「施行に向けた」「サイバー空間」「ご承知のとおり」等） |

予備結果の示唆: 補正は Whisper系が本命で、Nemotron は速報専用が妥当。
ただし VAIO（350U）での faster-whisper RTF は未測定のため、**最終決定は
VAIOでの同一コマンド計測後に行う**こと（`small` だけでなく
`kotoba-tech/kotoba-whisper-v2.0-faster` も候補に入れる）。

VAIO での実行例:

faster-whisper の依存 PyAV（`av`）は Python 3.15 用ホイールが無く、
3.15 の venv ではソースビルドに失敗する（Cython エラー）。
そのため速報ベンチ用の `.venv` とは別に、3.12 の venv を作ること。

```powershell
py -0p   # 3.12 が一覧にあることを確認
py -3.12 -m venv .venv312
.\.venv312\Scripts\pip install -U pip
.\.venv312\Scripts\pip install faster-whisper sherpa-onnx numpy
.\.venv312\Scripts\python.exe bench_refine.py --wav <144秒の音声> --threads 2 `
  --nemotron-dir models\dena-ja-dialogue-560ms-int8 `
  --whisper-model small `
  --keywords "PQCタスクフォース,マイナンバーカード,デジタル庁,2週間" `
  --out refine-vaio.json
```

### VAIO 実機結果（144.3秒・m4a・2スレッド・30秒窓）

| 候補 | 窓RTF | 総合RTF | 備考 |
|---|---|---|---|
| Nemotron DeNA 560ms 再デコード | 0.139–0.150 | 0.143 | 窓ごとの処理は安定。ただし品質は速報と同等が上限 |
| faster-whisper `small`（CPU int8） | 0.099–0.266 | **0.205** | ロード16.13秒（初回のみ）。発話窓でも最大0.266で余裕あり |

品質面の比較（同一音声）:

- Whisper small が明確に優位な箇所: 「2031年に向けまして」（Nemotron は「2031点」）、
  「AIの発展等により」（Nemotron は「前の発展等」）、
  「安心して利用できるデジタル基盤の構築につなげていただきますよう」
  （Nemotron は「電池盤の構築につなげていた気がしよう」）
- 両者とも失敗する箇所: 「デジタル庁」（キーワード不一致）、
  「PQCタスクフォース」（Whisper は「PQC以降、タクスポース」と近似まで改善）、
  「生育情報システム」。ここは辞書置換で直す領域
- 固定30秒窓の切れ目で文が分断される影響は両候補とも軽微だったが、
  実運用の RefinementPlanner はチャンク終端に境界を揃えるため条件はさらに良くなる

**決定**: Phase 1 の補正エンジンは faster-whisper `small`（VAIOローカル）とする。
モデル名は env で差し替え可能にし、kotoba-whisper-v2.0-faster の CPU RTF は
ゲートを満たさない見込みのため初期候補から外す（必要なら後で計測）。
注意: 上記RTFは補正単独の計測。速報ストリーミング（2スレッド）と
同時稼働した際の競合は Phase 1 の統合テストで確認する。

### Phase 1 実装済み（サーバー側の補正エンジン差し替え口）

- `server/refiner.py`（新規）: `WhisperRefiner`（既存 `hq_transcriber` のラッパ）と
  `NemotronRefiner`（sherpa-onnx、遅延import・未導入でもサーバーは起動する）。
  `VOXCRAFT_REFINER=whisper|nemotron` で選択し、**未設定時は従来パスと同一**。
- `server/main.py`: 差し替えは `emit_refinement` 内の分岐のみ。
  Nemotron のときだけ自動句読点（sudachipy）を外す（モデル内蔵のため二重付与回避）。
  `/health` に `refiner` / `refinerLastMs` / `offline` を追加。
- `server/kanji_num.py`（新規）: `local-asr/kanji_num.py` と同一の数字変換。
  NemotronRefiner が戻り前に適用する。
- `server/config.py`: `VOXCRAFT_REFINER` / `VOXCRAFT_NEMOTRON_MODEL_DIR` /
  `VOXCRAFT_NEMOTRON_THREADS` / `VOXCRAFT_OFFLINE` を追加。
- `server/reconvert.py`: `VOXCRAFT_OFFLINE=1` のとき Google CGI を呼ばない
  （読みだけ返す既存のオフライン経路に合流）。

検証（デスクトップ）:
- 既存テスト test_refinement / test_asr_options / test_postproc /
  test_reconvert_spans / test_reconvert_variants / test_dictionary_session が全て合格
- 既定設定で `get_refiner()` が WhisperRefiner を返し、`/health` に新フィールドが出ること
- NemotronRefiner を実音声で検証: 日本語サンプル・実録音40秒地点の30秒窓とも
  従来の単体エンジンと同一のテキストを返した

VAIO での有効化（補正を Nemotron にする場合。Whisper `small` のまま使う場合は不要）:

```powershell
# サーバー用venv（Python 3.12）へ sherpa-onnx を入れる
.\.venv\Scripts\pip install sherpa-onnx
$env:VOXCRAFT_REFINER = "nemotron"
$env:VOXCRAFT_NEMOTRON_MODEL_DIR = "C:\...\local-asr\models\dena-ja-dialogue-560ms-int8"
$env:VOXCRAFT_OFFLINE = "1"   # 完全オフライン時
```

### Phase 2 実装済み（ストリーミング速報＋プラグインのオフライン設定）

サーバー側:
- `VOXCRAFT_STREAM_PREVIEW=1` のとき、文字起こし開始から音声を
  `NemotronStreamer`（`server/refiner.py`）へ並行供給し、
  仮説を `{"type":"stream","text":...,"final":bool}` で送る。
  - 受信ループはブロックしない（専用キュー＋コンシューマタスク。満杯時は
    プレビュー側だけ落とす）。失敗時は warning を1回送って本体は続ける
  - 漢字数字はストリーマ内で変換済み。endpoint確定で `final:true`
- `/health` に `streamPreview` を追加

プラグイン側:
- 設定に「完全オフラインで文字起こし」トグル（`offlineMode`、既定OFF）を追加
- ON のとき再変換の入口（対象指定・選択範囲・タップ・範囲指定・録音中の
  音声コマンド）をすべて止める。言い直しの「読みから探す」候補取得だけを
  飛ばし、表層検索は続ける（自動の変換提案は通知なしで止める）
- `stream` メッセージを受信し、ステータスバー右の速報アイテムに
  最新の仮説（末尾60字）を表示する。**本文への挿入は従来どおり chunk が行う**
  ため、速報は確定テキストを汚染しない。停止時に表示を消す

検証（デスクトップ）:
- プラグイン: `tsc --noEmit` は自前コードに新規エラーなし
  （obsidian.d.ts の HistoryHandler 不一致は既存のライブラリ側問題）、
  `esbuild` によるバンドル成功（一時出力先で確認）
- サーバー: 既存テスト（refinement / live_transcription / reconvert_spans）が合格
- WebSocket 実接続スモークテスト（stream preview ON）:
  `started` 後に `stream` メッセージ13件を受信し、仮説が伸びていくことを確認

ユーザーの利用イメージ（会見時）:

1. VAIOでサーバーを起動: `VOXCRAFT_OFFLINE=1 VOXCRAFT_STREAM_PREVIEW=1`
   `VOXCRAFT_TRANSCRIBE_MODEL=small`（補正用Whisper）＋モデル配置
2. プラグイン設定で「完全オフラインで文字起こし」をON、接続先を
   `ws://localhost:8760/ws` に固定
3. 会見で文字起こしを開始 → 速報がステータスバーに即時表示され、
   本文ノートには従来どおり約30秒補正で最終稿が入る。
   Google CGI・自宅サーバーへの通信は発生しない

### 速報ペイン（Phase 2.5・実装済み）＋翻訳の設計メモ

ステータスバー表示だけでは「選択・コピー・前後文脈の確認」ができないため、
専用ペイン（右サイドバー `voxcraft-stream`、コマンド「速報ペインを開く/閉じる」）
に切り替えた:

- 確定セグメントを時刻付きで蓄積（最大200件）。仮説（partial）は末尾の
  作業行にイタリックで表示し、確定でセグメントに昇格する
- 各セグメントにコピーボタン、全コピーボタンあり。手でスクロールしたら
  自動追従を止める（読み返し中に引き戻さない）
- 初回の速報受信時に自動で開く。停止してもペインは残り、コピー用に読める
- ステータスバー表示は目安として併存させる

同時通訳的な英日翻訳（未実装・次段階の設計）:

- 翻訳対象は partial ではなく **確定セグメントのみ**（揺れる仮説を通訳すると
  二重表示とコスト増になるため）
- 変換先は localhost のローカルLLM（llama.cpp / OpenVINO 等）を想定し、
  完全オフラインを維持する。段落ごとにキューで直列処理し、結果は
  セグメントの下に併記する（`StreamSegment.translation` の受け皿は実装済み）
- 後追い補正（30秒）で本文が差し替わった場合の再翻訳は、必要になってから
  ペイン側セグメントと本文範囲の対応付けを含めて設計する

### VAIO 実機での運用知見

- Whisper `small`（CPU）は遠方音声で `no_speech_prob` が 0.63–0.74 程度まで上がり、
  既定閾値 0.6 では本物の発話が「破棄」されるケースを確認。
  `VOXCRAFT_NO_SPEECH_THRESHOLD=0.85` で破棄が減ることを実機で確認した
  （定型句の幻覚はブロックリスト側で抑制する前提）。
- 速報プレビューのコンシューマが失敗した際に再起動を繰り返すとCPUを奪うため、
  セッションで1回だけ起動するよう修正した（ combined load 対策）。
- 環境変数はサーバーを起動した PowerShell ウィンドウ内でのみ有効。
  別ウィンドウやバッチ起動では届かないため、起動手順は単一ウィンドウ前提とする。

## 9. リスクと未決事項

- OpenVINO WhisperPipeline の版問題（beam_idx ポート欠落）が未解消 → R3 は保留
- ホットワードは現行パッケージでは無効（score を上げると破壊的）。
  bpe_vocab を伴う自前変換が前提 → P3 まで判断保留
- endpoint が文途中で切れるケース（「デジタ」で確定等）は補正側で吸収する設計
- バッテリー動作時の持続RTFと熱は VAIO 実測が前提（設計値では決めない）
