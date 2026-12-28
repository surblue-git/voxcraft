"""VoxCraft 認識サーバーの設定。

環境変数で上書きできる。既定値は自分用（CPU・日本語特化モデル）を想定。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    # --- ネットワーク ---
    host: str = _env("VOXCRAFT_HOST", "0.0.0.0")
    port: int = int(_env("VOXCRAFT_PORT", "8760"))

    # --- ASR モデル ---
    # kotoba-whisper-v2.0 の faster-whisper(CTranslate2) 版。
    # 精度優先なら "large-v3"、速度優先なら "small" 等に差し替え可能。
    model: str = _env("VOXCRAFT_MODEL", "kotoba-tech/kotoba-whisper-v2.0-faster")
    # 文字起こし・復旧で使うモデル（口述とは別に持つ）。空にすると model と同じ。
    # 50分の取材音声での実測（analyze_session.py）:
    #   kotoba  : 12,808字 / 直後反復 42件 / 平均logprob -0.327 / 257秒*
    #   turbo   : 17,190字 / 直後反復  7件 / 平均logprob -0.228 / 257秒
    #   large-v3: 17,681字 / 直後反復  7件 / 平均logprob -0.222 / 632秒
    # turbo と large-v3 は品質がほぼ同じで large-v3 が2.5倍遅いため turbo を既定にする。
    # kotoba は12秒チャンクを丸ごと空で返すことがあり、実測で録音の7.1%
    # （216秒＝12秒×18）が ⟨未認識⟩ として欠落していた。
    # 口述は短い発話が中心で挙動を変えない方針のため、こちらは model のまま。
    transcribe_model: str = _env("VOXCRAFT_TRANSCRIBE_MODEL", "turbo")
    # 文字起こしの言語判定（language=auto）に使うモデル。本文には一切使わない。
    # 判定はエンコーダ1回で済むので、本文用の大きいモデルを使う必要がない。
    # 実測 2026-08-08（英語30・日本語30チャンク / GTX 1660 SUPER）:
    #   turbo 1114ms / small 272ms / base 99ms / tiny 57ms
    #   判定結果は4つとも完全一致（英語30/30・日本語30/30）。
    # turbo で判定すると認識と同じ時間がもう一度かかり、auto が実質2倍遅くなる。
    language_detect_model: str = _env("VOXCRAFT_LANGUAGE_DETECT_MODEL", "base")
    # これより短いチャンクは言語を判定しない（直前のチャンクの言語を引き継ぐ）。
    # 実測 2026-08-08: 純日本語の録音2本（64分/34分・計487チャンク）で誤って en と
    # 判定したのは3件（0.4%と0.8%）だけで、**3件とも1.6秒未満**、うち1件は日本語認識も
    # 空の無音だった。短いチャンクを判定から外せば、誤判定は実質ゼロになる。
    language_detect_min_sec: float = float(
        _env("VOXCRAFT_LANGUAGE_DETECT_MIN_SEC", "2.0")
    )
    # en と判定するのに要する確信度（絶対値）。ja との大小比較だけでは足りない。
    # 音楽・拍手・無音のように**どの言語でもない**入力では、全言語の確率が低いまま
    # 横並びになり、en がわずかに ja を上回るだけで en に倒れてしまう。
    # 実測 2026-08-19（20260818-110141 の会見86分・純日本語 / 20260807-151651 の
    # 逐次通訳50分・日英混在）:
    #   大小比較のみ : 会見の 50チャンク(5.7分)が誤って en / 通訳の英語 19.9分を保持
    #   0.75 以上    : 会見の誤りは 0件      / 通訳の英語 18.9分（95%）を保持
    # 会見で誤った区間はプロモ映像とBGMで、p_en 中央 0.44・最上位が nn(ノルウェー語)や
    # cy(ウェールズ語) ＝ 判定が何も掴めていない。本物の英語は p_en 中央 0.97 に出る。
    # 下げると逐次通訳の取りこぼしが減る代わりに、無音・音楽が英語化する。
    language_detect_min_confidence: float = float(
        _env("VOXCRAFT_LANGUAGE_DETECT_MIN_CONFIDENCE", "0.75")
    )
    # 両方の言語がこの確率を超えたら「1つの範囲に日英が同居している」とみなす。
    # 逐次通訳の実測（2026-08-07・50.4分）で、7秒チャンクの 9.5% がこれに該当した。
    # PC音声の補正は30秒を丸ごと1言語で解き直すので、該当する範囲は差し替えない。
    language_mix_threshold: float = float(
        _env("VOXCRAFT_LANGUAGE_MIX_THRESHOLD", "0.15")
    )
    # --- 会場ノイズの減算（文字起こしのみ。口述には一切効かない） ---
    # 会場で録るとSNRが落ちる。実測 2026-08-19 の発表会はノイズ床が良い録音より
    # 12dB高く、SNR 24.4dB（良い録音は38-39dB）。帯域ごとにノイズを引くと、
    # turbo と large-v3 の一致率が 59.6% → 66.0% に上がった（denoise.py に全実測）。
    denoise: bool = _env("VOXCRAFT_DENOISE", "1") == "1"
    # 減算の強さの上限。2.5まで上げると実発話が無音判定で捨てられ始める。
    denoise_max_alpha: float = float(_env("VOXCRAFT_DENOISE_MAX_ALPHA", "1.5"))
    # このSNR以下で上限の強さ。SNR 24.4dB の発表会で alpha 1.5 が最良だった。
    denoise_snr_full: float = float(_env("VOXCRAFT_DENOISE_SNR_FULL", "24.0"))
    # このSNR以上では何もしない。良い録音3本（38-39dB）は全チャンクで alpha 0。
    denoise_snr_none: float = float(_env("VOXCRAFT_DENOISE_SNR_NONE", "32.0"))
    # ノイズ推定に使う直近の秒数。長くすると音楽（プロモ映像）を覚えてしまう。
    denoise_window_sec: float = float(_env("VOXCRAFT_DENOISE_WINDOW_SEC", "60.0"))
    # "auto"（GPUがあれば cuda、無ければ cpu）/ "cpu" / "cuda"
    device: str = _env("VOXCRAFT_DEVICE", "auto")
    # "auto"（cuda→int8_float16 / cpu→int8）/ "int8" / "float16" / "int8_float16" ...
    compute_type: str = _env("VOXCRAFT_COMPUTE_TYPE", "auto")
    language: str = _env("VOXCRAFT_LANG", "ja")
    # デコードのビーム幅。1(貪欲)が最速、5が精度寄り。
    # GPUでは並列化されるため 5 でも速度はほぼ変わらず（実測 8秒音声で 1.15s→1.17s）、
    # 誤変換が目に見えて減る（意見交換会/脅威/陥らない 等）ので既定は 5。
    # CPU運用で遅い場合は VOXCRAFT_BEAM_SIZE=1 に下げる。
    beam_size: int = int(_env("VOXCRAFT_BEAM_SIZE", "5"))

    # --- 幻覚（吐息・無音を「はい」等と誤認識）対策 ---
    # faster-whisper 内蔵VADで、チャンク内の非発話部分を除去する。
    vad_filter: bool = _env("VOXCRAFT_VAD_FILTER", "1") == "1"
    # セグメントの no_speech_prob がこれを超えたら捨てる（吐息の幻覚除去）。
    no_speech_threshold: float = float(_env("VOXCRAFT_NO_SPEECH_THRESHOLD", "0.6"))
    # avg_logprob がこれ未満の低確信セグメントは捨てる。
    logprob_threshold: float = float(_env("VOXCRAFT_LOGPROB_THRESHOLD", "-1.0"))

    # --- 音声フォーマット（クライアントと合わせる） ---
    sample_rate: int = int(_env("VOXCRAFT_SAMPLE_RATE", "16000"))

    # --- VAD（区切り検出。停止判断はしない） ---
    # 無音がこの秒数続いたら「息継ぎ」とみなしチャンクを確定する。
    # どれだけ長く黙ってもセッション自体は切らない。
    # 小さいほど、記号語（まる/てん/かいぎょう）を短い間で独立させやすい。
    silence_sec: float = float(_env("VOXCRAFT_SILENCE_SEC", "0.5"))
    # チャンクが長くなりすぎた場合の強制確定（秒）。
    max_chunk_sec: float = float(_env("VOXCRAFT_MAX_CHUNK_SEC", "12.0"))
    # 発話とみなす最小長（秒）。これ未満の音はノイズとして捨てる。
    min_speech_sec: float = float(_env("VOXCRAFT_MIN_SPEECH_SEC", "0.3"))
    # silero-vad のしきい値（0-1、大きいほど厳しい）。
    vad_threshold: float = float(_env("VOXCRAFT_VAD_THRESHOLD", "0.5"))
    # エネルギーVAD（silero 未導入時のフォールバック）の床を、暗騒音に追従させる。
    # 絶対しきい値 0.016（-35.9 dBFS）は録音レベルが変われば簡単に外れ、音声が
    # その下に来ると12秒まるごと落ちる（vad._EnergyDetector の注記を参照）。
    # 実測 2026-08-06、同じ録音・同じ分割条件:
    #   会見・遠いマイク  カバー率 96.2% → 100.0% / 12秒級の穴 6件 → 0件
    #   発表会・遠いマイク カバー率 97.0% →  98.0%
    #   取材・近接マイク  連結後51チャンクで完全に不変（＝従来の録音は影響なし）
    # 固定床より厳しくはならないので、今まで拾えていた音は必ず拾う。
    # 文字起こしだけで使い、口述は絶対床のまま（吐息を拾う方向に動かさないため）。
    adaptive_energy_vad: bool = _env("VOXCRAFT_ADAPTIVE_VAD", "1") == "1"
    # 発話チャンク後方のパディング（秒）。語尾切れ（「です」「ます」が途切れる現象）を防ぐ。
    speech_pad_sec: float = float(_env("VOXCRAFT_SPEECH_PAD_SEC", "0.2"))

    # --- チャンク連結（文字起こしモード専用。口述には一切かからない） ---
    # この長さに満たないチャンクは、次のチャンクと連結してから認識する。
    # 短いチャンクを単体で Whisper に渡すと定型句の幻覚が出るため（vad.ChunkJoiner 参照）。
    # 実測（VAIO発表会47.5分）: 1秒未満のチャンクは29.5%が「ご視聴ありがとうございました」。
    #
    # 2026-08-06 まで 4.0 / 2.0 / 2.0 だった。この値では記者会見で連結がほぼ成立しない。
    # 会見は「間」だらけで、break 2.0秒（これ以上空いたら繋がない）と hold 2.0秒
    # （待つのは実時間で2秒まで）の両方に毎回引っかかるため。
    #
    # 実測（NTT決算会見 36.8分・会場の音をPCのマイクで収録）:
    #     4.0/2.0/2.0 : 連結後 634件 中央3.2秒 4秒未満 64.4%
    #     10/6/4      : 連結後 263件 中央8.2秒 4秒未満  9.9%
    #   捨てられた53チャンクのうち47件が4秒未満 ＝ 連結が救うはずだった長さ。
    #   同じ10分・同じ turbo で 定型句幻覚 15件 → 0件、認識 511秒 → 116秒。
    #
    # **長い連結が不利になる録音は見つからなかった。** 近接マイクの取材（6.8分）でも
    # 本文 2,869 → 2,864字（-0.2%）、段落 9 → 8、破棄 0件のまま、認識は 195 → 79秒。
    # チャンクが減ると速くなるのは、Whisper が入力長によらず30秒窓を計算するため。
    # そこで 2026-08-06 に既定を入れ替えた。短い連結は下の nearby_* に残してある。
    #
    # **モデル差し替えでは直らない。** 同条件の large-v3 は 15件→20件と悪化した。
    # 3秒の音声を30秒窓に入れれば残りは無音パディングで、そこに書くべきものは
    # 音の中に無い。大きいモデルほど学習データの事前分布を堂々と出す。
    transcribe_join_sec: float = float(_env("VOXCRAFT_JOIN_SEC", "10.0"))
    # ただし実時間でこれ以上は次を待たない（孤立した短い発話を画面に出さないため）。
    # 表示の遅れはこの秒数が上限になる。
    transcribe_join_hold_sec: float = float(_env("VOXCRAFT_JOIN_HOLD_SEC", "6.0"))
    # これ以上の息継ぎをまたぐ連結はしない。繋いでしまうと「話の切れ目」が
    # チャンクの内側に埋もれ、段落分けの材料が消えるため。
    # 実測: 新たにまたぐことになる「2〜4秒の息継ぎ」は会見36.8分で41件（全体の3.3%）、
    # 近接マイクの取材で1件（1.1%）。段落分けは悪化しなかった（会見の5分で 7→8段落）。
    transcribe_join_break_sec: float = float(_env("VOXCRAFT_JOIN_BREAK_SEC", "4.0"))

    # --- 対面インタビュー（低遅延）プロファイル ---
    # 目の前の相手と話していて、テキストが早く出てほしいときだけ使う。
    # 上の既定（10/6/4）はテキストが8秒ほどのまとまりで出るのに対し、こちらは
    # 3〜4秒おきに出る。代わりに短いチャンクが単体で Whisper に渡る機会が増える
    # ＝ 定型句の幻覚が出やすくなるので、会議・会見・動画には使わないこと。
    nearby_join_sec: float = float(_env("VOXCRAFT_NEARBY_JOIN_SEC", "4.0"))
    nearby_join_hold_sec: float = float(_env("VOXCRAFT_NEARBY_JOIN_HOLD_SEC", "2.0"))
    nearby_join_break_sec: float = float(_env("VOXCRAFT_NEARBY_JOIN_BREAK_SEC", "2.0"))

    # --- PC音声専用: 長めチャンク + 二段階補正 ---
    # ループバック音声は入力終了コマンドの応答性を気にする必要がないため、
    # マイク文字起こしより長い文脈をWhisperへ渡して精度を優先する。
    system_silence_sec: float = float(_env("VOXCRAFT_SYSTEM_SILENCE_SEC", "0.8"))
    system_max_chunk_sec: float = float(_env("VOXCRAFT_SYSTEM_MAX_CHUNK_SEC", "12.0"))
    system_join_sec: float = float(_env("VOXCRAFT_SYSTEM_JOIN_SEC", "10.0"))
    system_join_hold_sec: float = float(_env("VOXCRAFT_SYSTEM_JOIN_HOLD_SEC", "6.0"))
    system_join_break_sec: float = float(_env("VOXCRAFT_SYSTEM_JOIN_BREAK_SEC", "4.0"))
    # 速報テキストをこの秒数ごとにまとめて再認識し、同じ音声範囲を差し替える。
    system_refine_enabled: bool = _env("VOXCRAFT_SYSTEM_REFINE", "1") == "1"
    system_refine_window_sec: float = float(_env("VOXCRAFT_SYSTEM_REFINE_WINDOW_SEC", "30.0"))
    # 停止時の端数は短すぎると幻覚が増えるため、この長さ以上だけ補正する。
    system_refine_min_sec: float = float(_env("VOXCRAFT_SYSTEM_REFINE_MIN_SEC", "8.0"))

    # --- ローカル補正エンジン（文字起こしの30秒補正専用） ---
    # "whisper"（既定）= 従来どおり hq_transcriber による補正で挙動不変。
    # "nemotron" = sherpa-onnx の Nemotron Streaming で補正する（VAIO等のローカル運用用）。
    # どちらも emit_refinement の中だけで切り替わり、口述・速報には影響しない。
    refiner: str = _env("VOXCRAFT_REFINER", "whisper")
    # Nemotron モデルフォルダ（encoder.int8.onnx 等がある sherpa-onnx パッケージ）。
    nemotron_model_dir: str = _env("VOXCRAFT_NEMOTRON_MODEL_DIR", "")
    nemotron_threads: int = int(_env("VOXCRAFT_NEMOTRON_THREADS", "2"))
    # 完全オフライン運転。1 のとき再変換は Google CGI を呼ばず読みだけ返す。
    offline: bool = _env("VOXCRAFT_OFFLINE", "0") == "1"
    # ストリーミング速報プレビュー（Nemotron の partial を stream メッセージで送る）。
    # 文字起こしモード専用で、本文への挿入は従来どおり chunk が行う（表示専用）。
    stream_preview: bool = _env("VOXCRAFT_STREAM_PREVIEW", "0") == "1"
    # 補正（30秒再認識）にも会場ノイズ減算を掛けるか。既定OFF = 従来どおり生音声。
    # VAIO等のCPU補正では効果が大きい反面、SNR推定のない短い窓では効きが限定的なため、
    # 実測してから立てる想定（VOXCRAFT_REFINE_DENOISE=1）。
    refine_denoise: bool = _env("VOXCRAFT_REFINE_DENOISE", "0") == "1"
    # 補正 beam 幅の下限。従来は8固定相当（max(config.beam_size, 8)）だった。
    # CPU運用で beam1/5 を試したい場合に下げるための逃がし（既定8=従来どおり）。
    refine_beam_min: int = int(_env("VOXCRAFT_REFINE_BEAM_MIN", "8"))

    # --- 欠落区間の選択的自動再認識（文字起こし専用） ---
    # VADが捨てた区間がこれ以上続き、かつ下の音声根拠を満たす場合だけ再認識する。
    # ほぼ無音の相談・マイク離席は無理に文字化せず、従来どおり欠落として残す。
    retry_gap_min_sec: float = float(_env("VOXCRAFT_RETRY_GAP_MIN", "2.0"))
    retry_gap_max_sec: float = float(_env("VOXCRAFT_RETRY_GAP_MAX", "45.0"))
    retry_min_rms: float = float(_env("VOXCRAFT_RETRY_MIN_RMS", "0.0015"))
    retry_active_rms: float = float(_env("VOXCRAFT_RETRY_ACTIVE_RMS", "0.003"))
    retry_active_ratio: float = float(_env("VOXCRAFT_RETRY_ACTIVE_RATIO", "0.03"))
    # 再認識結果も最低限の確信度を満たした場合だけ本文へ採用する。
    retry_min_logprob: float = float(_env("VOXCRAFT_RETRY_MIN_LOGPROB", "-1.0"))
    # 直近の欠落音声を取り出すリングバッファ。最大再認識区間より長く保つ。
    retry_buffer_sec: float = float(_env("VOXCRAFT_RETRY_BUFFER_SEC", "60.0"))

    # --- PC音声の無音自動停止（文字起こし専用） ---
    # 既定5分。0で無効。PCループバックは無音時のノイズ床がほぼ0なので、
    # -80dBFS相当を超える実音が来たときだけタイマーをリセットする。
    transcribe_auto_stop_sec: float = float(_env("VOXCRAFT_AUTO_STOP_SEC", "300"))
    transcribe_audible_rms: float = float(_env("VOXCRAFT_AUDIBLE_RMS", "0.0001"))
    # 開始からこの秒数、一度も音が来なければ警告する（取得先の選び間違いの早期発見）。
    # 自動停止の300秒まで黙っていると、気づいたときには何も残っていない。0で無効。
    transcribe_silent_warn_sec: float = float(_env("VOXCRAFT_SILENT_WARN_SEC", "20"))

    # --- 段落分け（文字起こしモード専用。ベタ打ち防止） ---
    # 「一定の字数を超えていて、かつ息継ぎがある所」で空行を入れる。
    # 秒数だけで決めないのは、マイクが遠いとVADが発話の途中で落ちて見かけの無音が
    # 増えるため（実測: 同じ2.0秒が、近接マイクの取材では6.8分で2回、遠いマイクの
    # 発表会では47.5分で269回。前者は改行がほぼ入らず、後者は48字ごとにブツ切れる）。
    # 字数を主、息継ぎを従にすると、どちらの録音でも100〜300字程度の段落に収まる。
    # 0 にすると段落分けをしない（従来どおりのベタ打ち）。
    paragraph_chars: int = int(_env("VOXCRAFT_PARA_CHARS", "120"))
    # 段落の切れ目として認める息継ぎの下限（秒）。
    paragraph_pause_sec: float = float(_env("VOXCRAFT_PARA_PAUSE", "0.7"))
    # 息継ぎが来ないまま伸びた場合に、息継ぎを問わず（文末で）改行する字数。
    paragraph_max_chars: int = int(_env("VOXCRAFT_PARA_MAX", "400"))
    # 文末すら来ないまま伸びた場合に、文の途中でも改行する字数。0 で上の2倍。
    paragraph_hard_chars: int = int(_env("VOXCRAFT_PARA_HARD", "0"))

    # --- 音声コマンドの先読み（口述専用） ---
    # 認識時間は音声の長さにも beam 幅にもほぼ比例しない（Whisper は常に30秒ぶんの
    # メル窓をエンコードするため）。実測（GTX 1660 SUPER / int8_float16、1.5秒の音声）:
    #   kotoba(large encoder) beam=5 1155ms / beam=1 1120ms / vad_filter off 1148ms
    #   small 330ms / base 125ms
    # つまり本文の精度を落とさずコマンドだけ速くするには、小さいモデルで先に
    # 「コマンドかどうか」だけ判定するのが唯一効く手になる。
    # 短いチャンクだけ base で先読みし、結果を probe として即送る。本文の認識経路は
    # 従来のまま動くので、先読みが外れても 125ms 遅れるだけで挙動は変わらない。
    command_probe: bool = _env("VOXCRAFT_COMMAND_PROBE", "1") == "1"
    command_probe_model: str = _env("VOXCRAFT_COMMAND_PROBE_MODEL", "base")
    # これより長いチャンクは先読みしない（コマンドはすべて短い発話のため）。
    # VADは前後の無音を含めて切り出すので、実際の発話より1〜1.5秒長くなる
    # （実測: 1.9秒の「地域を言い直し」がチャンクとしては3.5秒）。
    # 命令を言い落とすくらいなら、長めの本文チャンクに125ms払う方がまし。
    command_probe_max_sec: float = float(_env("VOXCRAFT_COMMAND_PROBE_MAX_SEC", "4.0"))

    # --- 診断ログ ---
    # 認識結果をサーバーログに残す。既定OFF（口述した内容がそのままログに残るため、
    # 必要なときだけ立てる）。
    # 記号語やコマンドが効かないとき、原因は必ず「Whisperが実際に何と書いたか」に
    # あり、それが見えないと辞書のキーも正規表現も当て推量になる。実測 2026-08-05:
    #   「かぎかっこ」    → 『鍵かっこ』      （組み込みのひらがなキーと不一致）
    #   「かぎかっことじ」→ 『カギカッコトジ』
    #   「…を再変換」     → 『…オ再変換』     （助詞がカタカナ化してコマンド不成立）
    # どれもログがあれば一目で分かる類で、無いと画面を突き合わせるしかない。
    log_chunk_text: bool = _env("VOXCRAFT_LOG_CHUNKS", "0") == "1"

    # --- 高速化・GPU最適化 ---
    # CTranslate2 の FlashAttention 有効化（RTX 30xx/40xx 等で速度向上）。
    flash_attention: bool = _env("VOXCRAFT_FLASH_ATTENTION", "0") == "1"

    # --- 後処理 ---
    # 日本語と英数字の間に入る半角スペースを除去する。
    strip_ja_alnum_space: bool = _env("VOXCRAFT_STRIP_SPACE", "1") == "1"
    # 記号読み上げ（「まる」→「。」など）を有効化する。
    enable_symbol_dictation: bool = _env("VOXCRAFT_SYMBOLS", "1") == "1"
    # 括弧だけは文の途中からも記号にする（口述のみ・sudachipy 必須）。
    # 「まる」「てん」は文末で言うので単独チャンクになるが、括弧は文中で言って
    # そのまま中身を続けるため息継ぎが無く、全体一致では永久に拾えない。
    # 文字起こしには一切かけない（会議の発言中の「かぎかっこ」は本物の語なので、
    # 録音の書き起こしを黙って書き換えることになる）。
    enable_inline_symbols: bool = _env("VOXCRAFT_INLINE_SYMBOLS", "1") == "1"
    # 句読点の自動付与（sudachipy 形態素ルール）。既定ON。
    # kotoba-whisper は自然発話にほぼ句読点を打たないため、認識後テキストへ
    # 「。」「、」を自動挿入する（句読点を発話せずに済む）。sudachipy 未導入なら自動で無効。
    enable_auto_punctuation: bool = _env("VOXCRAFT_AUTO_PUNCT", "1") == "1"
    # 認識ヒント語(hotwords)を Whisper に渡すか。既定OFF。
    # 辞書が育って hotwords が長くなると kotoba-whisper が認識結果を丸ごと空にする
    # 不具合があるため（実測: hotwords 約120字超で全チャンクが脱落）。
    # 用語の表記ゆれは replacements（後処理の文字列置換）で安全に矯正できる。
    use_hotwords: bool = _env("VOXCRAFT_HOTWORDS", "0") == "1"

    # --- 再変換の読み揺らし ---
    # 誤認識の多くは「読みそのものが違う」ので、そのままでは正しい候補が出てこない。
    # 再変換は読みから変換候補を引く仕組みなので、読みが外れていたら何度やっても
    # 正解に到達しない（実測 2026-08-05: 「では」→『ては』。テハ からは デハ の
    # 変換候補が絶対に出ない）。そこで濁点・撥音・促音を1箇所だけ揺らした読みも
    # 変換して候補に混ぜる。揺らしは決定論的な列挙なのでローカルで完結する。
    reconvert_variants: bool = _env("VOXCRAFT_RECONVERT_VARIANTS", "1") == "1"
    # 揺らしをかける対象の長さ上限（文字）。長い文は誤認識箇所を特定できないし、
    # 候補が増えすぎて本来の候補が選びにくくなる。
    reconvert_variant_max_len: int = int(_env("VOXCRAFT_RECONVERT_VARIANT_MAX_LEN", "8"))
    # 変換までかける揺らし読みの上限（＝Google CGI へのリクエスト数）。並列で投げる。
    reconvert_variant_limit: int = int(_env("VOXCRAFT_RECONVERT_VARIANT_LIMIT", "6"))
    # 揺らしから本文候補へ足す上限件数。
    reconvert_variant_candidates: int = int(_env("VOXCRAFT_RECONVERT_VARIANT_CANDS", "8"))

    # --- 再変換（変換戻し） ---
    # Google CGI API for Japanese Input を使う（無料・非公式・要オンライン）。
    use_google_cgi: bool = _env("VOXCRAFT_GOOGLE_CGI", "1") == "1"
    google_cgi_url: str = _env(
        "VOXCRAFT_GOOGLE_CGI_URL", "https://www.google.com/transliterate"
    )
    http_timeout_sec: float = float(_env("VOXCRAFT_HTTP_TIMEOUT", "5.0"))
    # Google CGI に一度に投げられる読みの長さ。実測 2026-08-09（3回とも同じ）:
    #   読み52字→9文節 / 53字→9文節 / **54字→0文節** / 55字以上→0文節
    # 超えると「切れない」のではなく**何も返らない**。例外にもならないので、
    # 分割せずに投げると候補ゼロのまま黙って終わる（長い一文の再変換が無反応だった原因）。
    google_cgi_max_reading: int = int(_env("VOXCRAFT_GOOGLE_CGI_MAX_READING", "53"))

    # 認識時の初期プロンプト（口語・句読点を促す）。
    initial_prompt: str = _env(
        "VOXCRAFT_INITIAL_PROMPT",
        "以下は日本語の口述です。句読点を適切に付けてください。",
    )

    aliases: dict = field(default_factory=dict)


config = Config()
