# local-asr — VAIO ローカル認識エンジン単体検証

VoxCraft 本体（`server/` / `plugin/`）を一切変更せず、新しい音声認識エンジンを
単体で検証するための置き場。本体への統合は、VAIO 実機での速度・精度が十分に
なってから「エンジンスロット」として後付けする想定。

## 対象エンジン

| エンジン | 役割 | 実行環境 |
|---|---|---|
| NVIDIA Nemotron 3.5 ASR Streaming 0.6B | 取材中の速報表示（ストリーミング） | sherpa-onnx（CPU INT8） |
| DeNA 日本語対話版（`dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue`） | 同上（日本語・相づち・ノイズに強い変換学習版） | 同上（要 `.nemo`→ONNX 変換） |
| Kotoba-Whisper + OpenVINO `WhisperPipeline` | 約30秒ごとの後追い補正（最終稿） | CPU/GPU/NPU（要検証） |

想定ハードウェア：Core 7 350U / 32GB / 内蔵GPU（2 Xeコア）/ NPU 17 TOPS のノートPC。

## セットアップ（検証用venvは本フォルダ内に隔離）

```powershell
cd local-asr
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install sherpa-onnx numpy
```

既存の `server/.venv` には触れない。モデルも `local-asr/models/` に置く
（`.gitignore` 済み）。

注意: faster-whisper（`bench_refine.py` 用）は Python 3.12 の venv を使うこと。
3.15 では依存の PyAV（`av`）にホイールが無くソースビルドに失敗する。
3.12 用に別 venv（`.venv312`）を作るのが確実（詳細は `INTEGRATION.md` Phase 0）。

## モデル入手

公式ベース版 INT8（変換不要、80/160/560/1120ms が配布されている）:

```
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11.tar.bz2
```

DeNA 日本語対話版は公式配布が `.nemo`（NeMo用）のみのため、変換が必要：

```bash
# Linux / WSL2（自宅デスクトップ推奨）。VAIO 上で変換する必要はない。
bash export_dena.sh   # 数分〜十数分。生成物は models-src/
```

変換後は、生成フォルダ（`encoder.int8.onnx` ほか4ファイル）を VAIO へコピーするだけ。
VAIO 側に NeMo は不要。

## ベンチマーク

```powershell
.\.venv\Scripts\python.exe bench.py `
  --model-dir models\sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11 `
  --wav ..\server\recordings\<録音>.wav --language ja --threads 2 `
  --out bench-result.json
```

入力形式は WAV 以外（mp3/m4a/webm/mp4 等）も可。ffmpeg が PATH にあれば
自動で 16kHz mono PCM へ変換する（エンジン本体は元々 PCM ストリーム専用で、
ファイル形式には依存しない。リアルタイム経路も同じ PCM を直接渡す）。

測るもの：

- RTF（処理時間 / 音声時間）。1.0 未満でリアルタイム追従可能
- `first_token_at_sec`：最初のテキストが出た音声位置
- endpoint ごとの確定テキスト（`final_text`）

CER だけでなく、**人名・数字の再現率**を実録音で直接比較すること。
数字は漢字数字（「二十四時間」）で出力される点に注意。

## 検証結果（2026-12-27、デスクトップ側で実施）

- 実行環境：Ryzen 5 3600 / sherpa-onnx（Python 3.12、2スレッド）/ 公式ベース版 INT8・560ms
- 付属の日本語サンプル（8.16秒）：RTF **0.42**、初出は音声位置 1.68秒
  「国があなたのために何ができるかを通のではなく、あなたが国のために何ができるかを通ってください」
- 実録音（VoxCraft の保存音声、先頭60秒）：RTF **0.35** で認識完了
  （冒頭41秒は無音/前置きのため初出はその位置。遠方音声のため誤りは多め）

VAIO（350U）での数値は未測定。2基の P コアのみが実質の処理能力になるため、
スレッド数と持続 RTF（60分連続・発熱時）は実機で再計測すること。

### VAIO 実機（Core 7 350U / 32GB）での結果

DeNA版・560ms・2スレッド・付属日本語サンプル（8.16秒）:

- `load_sec` **1.51秒** / `process_sec` **1.13秒** / **RTF 0.138**
  （音声の約7.2倍速で処理。デスクトップ側 Ryzen 5 3600 の RTF 0.39 より速い）
- `first_token_at_sec` は 1.12秒でデスクトップと同一（音声位置ベースの指標）
- 確定テキストもデスクトップと完全一致（モデル・設定が正しく移植できた証拠）

8秒サンプルはターボ領域のため、60分連続・バッテリー動作では再計測すること。
ただし RTF 0.14 には約7倍の余裕があり、熱で半分になってもリアルタイムは維持できる。

実録音144.3秒でも RTF **0.133**（処理19.23秒、ロード1.59秒、2スレッド）で
劣化なし。206イベント・確定8セグメント・663字。所見:

- 句読点はモデル内蔵で自然に入り、長文でも文の切れ目は概ね正しい
- 専門語・略語の誤りが目立つ（例: 「PQCタスクフォース」→「BQC語タクスポーツ」、
  「基幹情報システム」→「生育情報システム」、「申し上げます」→「申し訳ます」）
- endpoint が文の途中で切れるケースあり（「デジタ」で確定し次セグメントへ）
- 数字は漢字数字（「二千三十一点に向けまして」等）。後処理での数字変換が必須
  → `kanji_num.py` を実装済み。速報イベントにも確定イベントにも適用でき
  （`bench.py --convert-numbers` で検証済み、RTF不変（0.325→0.331））、
  リアルタイム表示のまま数字が読める。助数詞の後続（年/月/日/時間/円/人…）か
  4文字以上の連なりでのみ変換し、「一番」「一度」「一覧」等は残す。
  ただし「二千三十一点」の点（年）のようなASR側の誤りは直せない。
- 「ありがとうございました」は正しく捕捉（Whisper の定型句ブロックと違い、
  実際に言われた挨拶はそのまま残る）

速報としての実用性は確認できたが、最終稿には既存の約30秒補正
（Kotoba-Whisper 等での再認識・差し替え）がやはり必要。

### ホットワード（contextual biasing）の検証結果（効かない）

sherpa-onnx のホットワードは `modified_beam_search` 必須で、
`--hotwords-file` / `--hotwords-score` / `--modeling-unit` を
`bench.py` から渡せるようにした（`hotwords_ja.txt` がサンプル）。
実録音60秒・DeNA版で比較した結果:

| 条件 | RTF | 結果 |
|---|---|---|
| greedy（基準） | 0.325 | （従来結果） |
| modified_beam_search（ホットワードなし） | 0.403 | 基準と完全一致 |
| + hotwords cjkchar score=3.0 | 0.358 | **無変化**（「医術」→「本日」も起きない） |
| + hotwords cjkchar score=10.0 | 0.524 | **破壊**（ホットワードの反復出力になる） |
| + hotwords bpe score=3.0 | 0.395 | 無変化 |

原因の見立て: Nemotron は BPE（SentencePiece）モデルだが、sherpa 配布パッケージに
`bpe_vocab`（SentencePiece モデル）が含まれず、cjkchar ではトークン列が
モデルの実際の出力（BPEサブワード）と一致しない。
使うなら自前変換時に tokenizer を取り出して `bpe_vocab` を渡す必要がある。
当面はホットワードに頼らず、誤変換は後処理の辞書置換で直す方針とする
（score を上げて壊れる方向の実害があるため、実運用では無効のままにする）。

### DeNA 日本語対話版との比較（同一・実録音60秒、2スレッド）

DeNA 版 INT8（560ms）は公式 export スクリプトによる変換物の配布
（`youshinh/nemotron-3.5-asr-streaming-0.6b-ja-dialogue-onnx`、
zip の SHA256 は `8A6E477F...40C7F` で固定）。出所を厳密にする場合は
`export_dena.sh` による自前変換に置き換えること（結果は同一手順）。

| モデル | RTF | 冒頭部の確定テキスト |
|---|---|---|
| ベース版 | 0.35 | 遺作実の二十二日になりますがnしまして日本団体連合会の共済で… |
| **DeNA ja-dialogue** | **0.33** | はい、おはようございます。医術、七月の二十二日になりますが、NCOが主催をしまして、日本経済団体連合会の共済で… |

遠方音声では DeNA 版が明確に改善（挨拶・主語・「日本経済団体連合会」が復元）。
一方、朗読サンプルではベース版のみ正しかった語もあり、優劣は音声条件次第。
数字は両者とも漢字数字（「二十二日」）で出力されるため、数字変換の後処理が要る。

比較は `compare.py bench-a.json bench-b.json` で一致率を出せる
（上記60秒では一致率 0.79。DeNA版は71字→94字と取りこぼしが減っている）。

## Kotoba-Whisper + OpenVINO の検証結果（未達）

`ov_bench.py`（`WhisperPipeline`）で検証したが、**この時点では推論まで到達できていない**。

- 最新スタック（openvino-genai 2026.5.1 / optimum-intel 2.4.1 / transformers 5.15.1）：
  `optimum-cli export openvino --weight-format int8` は成功する
  （encoder 640MB / decoder 120MB）。ただし `WhisperPipeline.generate()` が
  `Port for tensor name 'beam_idx' was not found` で失敗する
  （変換済み decoder に GenAI が期待する `beam_idx` ポートが無い）。
- Intel リリースノート推奨のピン留めスタック
  （transformers 4.52.4 / optimum-intel 1.25.2 / torch 2.7.1 / nncf 2.16.0）：
  依存関係の解決には成功したが、NNCF 量子化段階で
  `UnsupportedBackendError` となり失敗。バージョン行列の解消が必要。

VAIO で試す場合は、(a) OpenVINO 公式コレクションの stateful 変換済み
Whisper モデルで GPU/NPU の速度感を先に測る、(b) スタックが揃うのを待つ、
のいずれかが現実的。当面の本命は Nemotron + sherpa-onnx（CPU）で確定。

## 本体への統合イメージ（未実施）

既存の約30秒補正（`refinement`）の仕組みはそのまま流用し、差し込むのは
認識エンジンだけの想定：

- 速報：Nemotron の streaming 結果を新規メッセージ（`partial`）で送る
- 最終稿：既存の `refinement` で約30秒区間を Kotoba-Whisper/OpenVINO 等で再認識し差し替え
- 完全オフライン時：Google CGI 再変換を無効化し、自宅サーバーへの接続も発生させない

本体側の変更は、検証結果が十分な場合にのみ行う。
