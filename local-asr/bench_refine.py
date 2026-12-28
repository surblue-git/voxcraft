"""30秒補正（refinement）候補の比較ベンチマーク（Phase 0）。

同一音声を30秒窓に切り、候補ごとに再認識して以下を測る:
  - 窓ごとの処理時間と RTF（連結性の判定。RTF < 1 が必須）
  - 窓ごとの認識テキスト
  - --reference-text を渡した場合のリモートGPU結果との一致率
  - --keywords で指定した語（人名・専門語・数字表記）の出現有無

候補:
  - Nemotron(sherpa-onnx): --nemotron-dir を繰り返し指定（560ms/1120ms 等）
  - faster-whisper(CPU): --whisper-model <モデル名>（例: small / kotoba-tech/kotoba-whisper-v2.0-faster）
    faster-whisper はこの venv に入れる（本体 server/.venv とは分離）。

使い方（VAIO実測も同じコマンド）:
    .venv\\Scripts\\python.exe bench_refine.py --wav <音声> --threads 2 \\
      --nemotron-dir models\\dena-ja-dialogue-560ms-int8 \\
      --whisper-model small \\
      --reference-text <リモート結果.txt> \\
      --keywords "デジタル庁,マイナンバーカード,2031,2週間" --out refine-result.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
import time
from pathlib import Path

import numpy as np

from bench import load_wav_pcm16
from kanji_num import convert_kanji_numerals
from nemotron_sherpa import NemotronStreamingEngine

SAMPLE_RATE = 16000


def windows(pcm: bytes, window_sec: float, offset_sec: float) -> list[dict]:
    """音声を offset から window_sec ごとに切る（最後の端数はそのまま）。"""
    all_x = np.frombuffer(pcm, dtype="<i2")
    start = int(offset_sec * SAMPLE_RATE)
    size = int(window_sec * SAMPLE_RATE)
    out = []
    for i, s in enumerate(range(start, all_x.size, size)):
        chunk = all_x[s:s + size]
        if chunk.size < SAMPLE_RATE * 0.5:
            break
        out.append({"index": i, "start_sec": round(s / SAMPLE_RATE, 2),
                    "sec": round(chunk.size / SAMPLE_RATE, 2),
                    "pcm16": chunk.astype("<i2").tobytes(),
                    "float32": chunk.astype(np.float32) / 32768.0})
    return out


def run_nemotron(model_dir: str, wins: list[dict], threads: int) -> list[dict]:
    # モデルは1回だけロードし、窓ごとに reset する（サーバー常駐時の形に合わせる）。
    eng = NemotronStreamingEngine(model_dir, language="ja",
                                  num_threads=threads)
    results = []
    for w in wins:
        eng.begin()
        t0 = time.perf_counter()
        text = ""
        step = int(SAMPLE_RATE * 0.56) * 2  # 560ms 刻みで投入
        pcm = w["pcm16"]
        for off in range(0, len(pcm), step):
            for ev in eng.feed(pcm[off:off + step]):
                if ev.is_final:
                    text += ev.text
        for ev in eng.flush():
            text += ev.text
        elapsed = time.perf_counter() - t0
        text = convert_kanji_numerals(text.strip())
        results.append({**{k: w[k] for k in ("index", "start_sec", "sec")},
                        "process_sec": round(elapsed, 3),
                        "rtf": round(elapsed / w["sec"], 3),
                        "text": text})
    return results


def denoise_full(pcm: bytes) -> np.ndarray:
    """server/denoise.py の NoiseSuppressor をファイル全体に順次適用する。

    サーバー本体の使い方に寄せる: 全音声を feed し（ノイズ推定の材料）、
    認識に渡す区間だけ process する。ここでは100ms刻みで両方を通す。
    """
    server_dir = str(Path(__file__).resolve().parent.parent / "server")
    if server_dir not in sys.path:
        sys.path.insert(0, server_dir)
    from denoise import NoiseSuppressor

    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    sup = NoiseSuppressor(SAMPLE_RATE)
    out: list[np.ndarray] = []
    step = SAMPLE_RATE // 10
    for off in range(0, x.size, step):
        chunk = x[off:off + step]
        sup.feed(chunk)
        processed, _alpha = sup.process(chunk)
        out.append(processed)
    return np.concatenate(out) if out else x


def run_whisper(model, wins: list[dict], beam_size: int, hotwords: str,
                denoised: np.ndarray | None, load_sec: float | None) -> list[dict]:
    results = []
    for w in wins:
        if denoised is not None:
            s = int(w["start_sec"] * SAMPLE_RATE)
            audio = denoised[s:s + int(w["sec"] * SAMPLE_RATE)]
        else:
            audio = w["float32"]
        t = time.perf_counter()
        segments, _ = model.transcribe(
            audio, language="ja", beam_size=beam_size, vad_filter=True,
            hotwords=hotwords or None)
        text = "".join(seg.text for seg in segments).strip()
        text = convert_kanji_numerals(text)
        elapsed = time.perf_counter() - t
        results.append({**{k: w[k] for k in ("index", "start_sec", "sec")},
                        "process_sec": round(elapsed, 3),
                        "rtf": round(elapsed / w["sec"], 3),
                        "text": text})
    if results and load_sec is not None:
        results[0]["load_sec"] = round(load_sec, 2)
    return results


def summarize(label: str, results: list[dict], reference: str | None,
              keywords: list[str]) -> dict:
    total_sec = sum(r["sec"] for r in results)
    total_proc = sum(r["process_sec"] for r in results)
    text = "".join(r["text"] for r in results)
    out: dict = {
        "candidate": label,
        "windows": [{k: v for k, v in r.items()} for r in results],
        "total_audio_sec": round(total_sec, 2),
        "total_process_sec": round(total_proc, 2),
        "rtf": round(total_proc / total_sec, 3) if total_sec else None,
        "text": text,
        "keywords_present": {kw: (kw in text) for kw in keywords},
    }
    if reference:
        out["agreement_with_reference"] = round(
            difflib.SequenceMatcher(None, text, reference).ratio(), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav", required=True, type=Path)
    ap.add_argument("--window-sec", type=float, default=30.0)
    ap.add_argument("--offset-sec", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--nemotron-dir", action="append", default=[],
                    help="繰り返し指定可（560ms/1120ms 等のモデルフォルダ）")
    ap.add_argument("--whisper-model", default="",
                    help="faster-whisper モデル名（CPU int8）。例: small")
    ap.add_argument("--whisper-models", default="",
                    help="カンマ区切りの複数モデル（--whisper-model より優先）")
    ap.add_argument("--beam-sizes", default="5",
                    help="カンマ区切りの beam 幅リスト。例: 1,5,8")
    ap.add_argument("--denoise", action="store_true",
                    help="Whisper入力にサーバーと同じノイズ減算を掛ける")
    ap.add_argument("--hotwords", default="",
                    help="Whisperへ渡す hotwords 文字列（短い用語のみ推奨）")
    ap.add_argument("--reference-text", type=Path, default=None,
                    help="リモートGPU結果などの参照テキスト（UTF-8）")
    ap.add_argument("--keywords", default="",
                    help="カンマ区切りの語リスト。出現有無を数える")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pcm = load_wav_pcm16(args.wav, None)
    wins = windows(pcm, args.window_sec, args.offset_sec)
    reference = (args.reference_text.read_text(encoding="utf-8").strip()
                 if args.reference_text else None)
    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]

    candidates = []
    for d in args.nemotron_dir:
        label = f"nemotron:{Path(d).name}"
        candidates.append(summarize(label, run_nemotron(d, wins, args.threads),
                                    reference, keywords))
    model_names = ([m.strip() for m in args.whisper_models.split(",") if m.strip()]
                   or ([args.whisper_model] if args.whisper_model else []))
    if model_names:
        from faster_whisper import WhisperModel

        beam_sizes = [int(b) for b in args.beam_sizes.split(",") if b.strip()]
        denoised = denoise_full(pcm) if args.denoise else None
        for model_name in model_names:
            t0 = time.perf_counter()
            model = WhisperModel(model_name, device="cpu", compute_type="int8",
                                 cpu_threads=args.threads)
            load_sec = time.perf_counter() - t0
            for beam in beam_sizes:
                label = f"whisper-cpu:{model_name} beam={beam}"
                if args.denoise:
                    label += "+denoise"
                if args.hotwords:
                    label += "+hotwords"
                candidates.append(summarize(
                    label,
                    run_whisper(model, wins, beam, args.hotwords,
                                denoised, load_sec),
                    reference, keywords))
                load_sec = None  # ロード時間はそのモデルの初回だけ記録する

    result = {
        "wav": str(args.wav),
        "window_sec": args.window_sec,
        "offset_sec": args.offset_sec,
        "threads": args.threads,
        "num_windows": len(wins),
        "candidates": candidates,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                            encoding="utf-8")


if __name__ == "__main__":
    main()
