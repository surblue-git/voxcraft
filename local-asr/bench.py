"""Nemotron(sherpa-onnx) 単体ベンチマーク。

録音 WAV (16kHz mono 16bit PCM) を、マイクロホンから届く順序で少しずつ
投入する形を模擬し、以下を測る:
  - RTF（処理時間 / 音声時間）: as-fast-as-possible で投入した場合
  - 最初のテキストが出た時点の音声位置（first_token_at_sec）
  - endpoint ごとの確定テキスト

使い方:
    .venv\\Scripts\\python.exe bench.py --model-dir models\\<pkg> --wav ..\\server\\recordings\\x.wav --language ja

VoxCraft 本体には一切手を入れない単体ツール。結果は JSON で出力する。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from kanji_num import convert_kanji_numerals
from nemotron_sherpa import NemotronStreamingEngine

SAMPLE_RATE = 16000


def _load_via_ffmpeg(path: Path) -> bytes:
    """任意の音声/動画ファイル(mp3/m4a/webm/mp4等)を PCM16LE 16kHz mono へ変換する。

    エンジン本体は PCM ストリームしか受けないため、ファイル形式の差は
    ここだけに閉じ込める。リアルタイム経路（マイク/ブラウザPCM）は不要。
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "WAV以外の形式には ffmpeg が必要です。"
            "PATH に ffmpeg を入れるか、先に WAV へ変換してください。")
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path),
         "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 変換に失敗: {proc.stderr.decode('utf-8', 'replace')[:200]}")
    return proc.stdout


def load_wav_pcm16(path: Path, limit_sec: float | None,
                   gain_db: float = 0.0) -> bytes:
    """音声ファイル(WAV/その他)を PCM16LE bytes へ。

    WAV は標準ライブラリで読み16kHz mono でない場合は簡易リサンプルし、
    その他の形式は ffmpeg 変換に委ねる。
    ゲインと長さ制限はこの関数の末尾で共通に適用する。
    """
    if path.suffix.lower() != ".wav":
        pcm = _load_via_ffmpeg(path)
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        if limit_sec:
            x = x[: int(limit_sec * SAMPLE_RATE)]
        if gain_db:
            x = np.clip(x * (10.0 ** (gain_db / 20.0)), -32768, 32767)
        return x.astype("<i2").tobytes()
    with wave.open(str(path), "rb") as w:
        n_ch, width, rate, n_frames = (w.getnchannels(), w.getsampwidth(),
                                        w.getframerate(), w.getnframes())
        raw = w.readframes(n_frames)
    if width != 2:
        raise ValueError(f"16bit PCM WAV のみ対応です (sampwidth={width})")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    if rate != SAMPLE_RATE:
        # 線形補間リサンプル（ベンチ用。実運用では soxr 等を使う）。
        n_out = int(round(x.size * SAMPLE_RATE / rate))
        x = np.interp(np.linspace(0, x.size - 1, n_out),
                      np.arange(x.size), x).astype(np.float32)
    if limit_sec:
        x = x[: int(limit_sec * SAMPLE_RATE)]
    if gain_db:
        x = np.clip(x * (10.0 ** (gain_db / 20.0)), -32768, 32767)
    return x.astype("<i2").tobytes()


def run(model_dir: str, wav: Path, language: str, threads: int,
        chunk_ms: int, limit_sec: float | None, gain_db: float = 0.0,
        hotwords_file: str = "", hotwords_score: float = 1.5,
        modeling_unit: str = "cjkchar", decoding_override: str = "",
        convert_numbers: bool = False) -> dict:
    pcm = load_wav_pcm16(wav, limit_sec, gain_db)
    total_sec = len(pcm) / 2 / SAMPLE_RATE

    # ホットワードは greedy_search では効かないため、指定時は beam search へ切替。
    decoding = (decoding_override
                or ("modified_beam_search" if hotwords_file else "greedy_search"))
    t0 = time.perf_counter()
    engine = NemotronStreamingEngine(
        model_dir, language=language, num_threads=threads,
        hotwords_file=hotwords_file, hotwords_score=hotwords_score,
        modeling_unit=modeling_unit, decoding_method=decoding)
    load_sec = time.perf_counter() - t0

    chunk_bytes = int(SAMPLE_RATE * chunk_ms / 1000) * 2
    events: list[dict] = []
    first_token_at: float | None = None

    t_start = time.perf_counter()
    def _fmt(ev) -> dict:
        # 数字変換は各イベント（速報・確定）に適用する。確定だけでなく
        # 表示中の速報にも被せることで、リアルタイム表示でも数字が読める。
        text = convert_kanji_numerals(ev.text) if convert_numbers else ev.text
        return {"text": text, "final": ev.is_final,
                "audio_sec": round(ev.audio_sec, 3)}

    for off in range(0, len(pcm), chunk_bytes):
        for ev in engine.feed(pcm[off:off + chunk_bytes]):
            if first_token_at is None and ev.text:
                first_token_at = ev.audio_sec
            events.append(_fmt(ev))
    for ev in engine.flush():
        e = _fmt(ev)
        e["final"] = True
        events.append(e)
    elapsed = time.perf_counter() - t_start

    finals = [e["text"] for e in events if e["final"]]
    return {
        "model_dir": str(model_dir),
        "wav": str(wav),
        "wav_sec": round(total_sec, 2),
        "language": language,
        "threads": threads,
        "chunk_ms": chunk_ms,
        "load_sec": round(load_sec, 2),
        "process_sec": round(elapsed, 2),
        "rtf": round(elapsed / total_sec, 3) if total_sec else None,
        "first_token_at_sec": (round(first_token_at, 2)
                                if first_token_at is not None else None),
        "events": events,
        "final_text": "".join(finals),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wav", required=True, type=Path)
    ap.add_argument("--language", default="ja")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--chunk-ms", type=int, default=560)
    ap.add_argument("--limit-sec", type=float, default=None)
    ap.add_argument("--gain-db", type=float, default=0.0,
                    help="録音全体へのゲイン（静かな録音用、クリッピングあり）")
    ap.add_argument("--hotwords-file", default="",
                    help="ホットワードファイル（1行1語）。指定時は modified_beam_search になる")
    ap.add_argument("--hotwords-score", type=float, default=1.5)
    ap.add_argument("--modeling-unit", default="cjkchar")
    ap.add_argument("--decoding-method", default="",
                    help="デコーディング法の明示指定（比較実験用）")
    ap.add_argument("--convert-numbers", action="store_true",
                    help="漢字数字をアラビア数字へ変換して表示する")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    result = run(args.model_dir, args.wav, args.language, args.threads,
                 args.chunk_ms, args.limit_sec, args.gain_db,
                 args.hotwords_file, args.hotwords_score, args.modeling_unit,
                 args.decoding_method, args.convert_numbers)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                            encoding="utf-8")


if __name__ == "__main__":
    main()
