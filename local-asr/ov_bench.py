"""Kotoba-Whisper (OpenVINO WhisperPipeline) 単体ベンチマーク。

optimum-cli で変換した IR モデルを openvino_genai.WhisperPipeline で推論し、
RTF と認識テキストを測る。device は CPU/GPU/NPU/AUTO を指定可能
（このPCでは CPU のみ。VAIO では GPU/NPU も要検証）。

使い方:
    .venv-ov\\Scripts\\python.exe ov_bench.py --model-dir models-ov\\kotoba-whisper-v2.0-int8 --wav <wav> --device CPU
"""
from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import openvino_genai as ov_genai

SAMPLE_RATE = 16000


def load_wav(path: Path, limit_sec: float | None) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        n_ch, rate, n_frames = w.getnchannels(), w.getframerate(), w.getnframes()
        raw = w.readframes(n_frames)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    if rate != SAMPLE_RATE:
        n_out = int(round(x.size * SAMPLE_RATE / rate))
        x = np.interp(np.linspace(0, x.size - 1, n_out),
                      np.arange(x.size), x).astype(np.float32)
    if limit_sec:
        x = x[: int(limit_sec * SAMPLE_RATE)]
    return np.ascontiguousarray(x, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wav", required=True, type=Path)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--limit-sec", type=float, default=None)
    ap.add_argument("--language", default="<|ja|>")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    audio = load_wav(args.wav, args.limit_sec)
    audio_sec = audio.size / SAMPLE_RATE

    t0 = time.perf_counter()
    pipe = ov_genai.WhisperPipeline(str(args.model_dir), device=args.device)
    load_sec = time.perf_counter() - t0

    config = pipe.get_generation_config()
    config.language = args.language
    config.task = "transcribe"
    # 変換モデルの decoder は beam_search 用ポートを持たない場合があるため greedy 固定。
    config.num_beams = 1
    config.do_sample = False

    t1 = time.perf_counter()
    result = pipe.generate(audio, config)
    elapsed = time.perf_counter() - t1
    # バージョンによって戻り値が str / オブジェクト。
    text = result if isinstance(result, str) else result.texts[0]

    out = {
        "model_dir": str(args.model_dir),
        "wav": str(args.wav),
        "device": args.device,
        "wav_sec": round(audio_sec, 2),
        "load_sec": round(load_sec, 2),
        "process_sec": round(elapsed, 2),
        "rtf": round(elapsed / audio_sec, 3) if audio_sec else None,
        "text": text,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")


if __name__ == "__main__":
    main()
