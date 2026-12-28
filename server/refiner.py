"""30秒補正（refinement）専用のエンジン差し替え口。

既存の補正は main.py の emit_refinement が hq_transcriber（faster-whisper）で
再認識する形だった。ここに Refiner インターフェースを1枚かませることで、
VAIO 等のローカル機では Nemotron(sherpa-onnx) に差し替えられるようにする。

既定（VOXCRAFT_REFINER 未設定 / "whisper"）は従来パスと完全同一で、
このモジュールは使われない。口述・速報チャンクには一切関与しない。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from asr import AsrOptions, TranscribeResult, hq_transcriber
from config import config

_last_refine_ms: float | None = None


def set_last_refine_ms(ms: float) -> None:
    global _last_refine_ms
    _last_refine_ms = ms


def last_refine_ms() -> float | None:
    return _last_refine_ms


def _make_nemotron_recognizer(model_dir: Path, threads: int):
    """sherpa-onnx の Nemotron Streaming 用 Recognizer を作る（遅延 import）。"""
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError(
            "Nemotron には sherpa-onnx が必要です（pip install sherpa-onnx）"
        ) from exc
    d = Path(model_dir)
    missing = [
        n for n in ("encoder.int8.onnx", "decoder.int8.onnx",
                    "joiner.int8.onnx", "tokens.txt")
        if not (d / n).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Nemotron モデルファイルがありません: {d} の {missing}。"
            "VOXCRAFT_NEMOTRON_MODEL_DIR を確認してください")
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.int8.onnx"),
        joiner=str(d / "joiner.int8.onnx"),
        tokens=str(d / "tokens.txt"),
        num_threads=threads,
        sample_rate=config.sample_rate,
        feature_dim=80,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=20.0,
        decoding_method="greedy_search",
    )


class NemotronStreamer:
    """ストリーミング速報プレビュー専用。1セッション = 1ストリーム。

    feed() に float32 の小片を渡すと (テキスト, 確定か) のイベントを返す。
    漢字数字はここでアラビア数字へ変換する（速報表示でも数字が読めるように）。
    """

    def __init__(self, model_dir: str, threads: int = 2) -> None:
        self._model_dir = Path(model_dir)
        self._threads = threads
        self._rec = None
        self._stream = None
        self._last_partial = ""

    def begin(self, language: str) -> None:
        if self._rec is None:
            self._rec = _make_nemotron_recognizer(self._model_dir, self._threads)
        self._stream = self._rec.create_stream()
        if language:
            try:
                self._stream.set_option("language", language)
            except Exception:
                pass
        self._last_partial = ""

    def feed(self, samples: np.ndarray) -> list[tuple[str, bool]]:
        from kanji_num import convert_kanji_numerals

        if self._stream is None:
            raise RuntimeError("NemotronStreamer.begin() を先に呼んでください")
        self._stream.accept_waveform(config.sample_rate, samples.tolist())
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = self._result_text()
        if self._rec.is_endpoint(self._stream):
            self._rec.reset(self._stream)
            self._last_partial = ""
            return [(convert_kanji_numerals(text), True)] if text else []
        if text and text != self._last_partial:
            self._last_partial = text
            return [(convert_kanji_numerals(text), False)]
        return []

    def finish(self) -> list[tuple[str, bool]]:
        from kanji_num import convert_kanji_numerals

        if self._stream is None:
            return []
        tail = np.zeros(config.sample_rate, dtype=np.float32)
        self._stream.accept_waveform(config.sample_rate, tail.tolist())
        self._stream.input_finished()
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = self._result_text()
        self._stream = None
        return [(convert_kanji_numerals(text), True)] if text else []

    def _result_text(self) -> str:
        result = self._rec.get_result(self._stream)
        text = result if isinstance(result, str) else result.text
        return text.strip()


class WhisperRefiner:
    """既存の hq_transcriber を補正専用に包むだけのラッパ（既定・挙動不変）。"""

    name = "whisper"

    def refine(
        self,
        audio: np.ndarray,
        *,
        language: str,
        hotwords: str | None,
        hallucinations,
    ) -> TranscribeResult:
        target = hq_transcriber()
        target.ensure_loaded()
        opts = AsrOptions.refinement()
        from dataclasses import replace

        opts = replace(opts, language=language)
        return target.transcribe(audio, hotwords, opts, hallucinations)


class NemotronRefiner:
    """sherpa-onnx の Nemotron Streaming で補正する（ローカル運用用）。

    sherpa_onnx は遅延 import する。未導入環境でもサーバー自体は起動し、
    VOXCRAFT_REFINER=nemotron を選んだときだけ分かりやすいエラーを出す。
    句読点はモデル内蔵のため、呼び出し側は自動句読点（sudachipy）を外すこと。
    漢字数字はここでアラビア数字へ変換してから返す。
    """

    name = "nemotron"
    _CHUNK_SAMPLES = 8960  # 560ms @16kHz

    def __init__(self, model_dir: str, threads: int = 2) -> None:
        self._model_dir = Path(model_dir)
        self._threads = threads
        self._rec = None
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        if self._rec is not None:
            return
        with self._lock:
            if self._rec is not None:
                return
            self._rec = _make_nemotron_recognizer(self._model_dir, self._threads)

    @property
    def ready(self) -> bool:
        return self._rec is not None

    def refine(
        self,
        audio: np.ndarray,
        *,
        language: str,
        hotwords: str | None,
        hallucinations,
    ) -> TranscribeResult:
        self.ensure_loaded()
        from kanji_num import convert_kanji_numerals

        with self._lock:
            return TranscribeResult(
                text=convert_kanji_numerals(self._decode(audio, language)),
                dropped=[],
                blocked=[],
            )

    def _decode(self, audio: np.ndarray, language: str) -> str:
        stream = self._rec.create_stream()
        if language:
            try:
                stream.set_option("language", language)
            except Exception:
                pass
        finals: list[str] = []
        for off in range(0, audio.size, self._CHUNK_SAMPLES):
            chunk = audio[off:off + self._CHUNK_SAMPLES]
            stream.accept_waveform(config.sample_rate, chunk.tolist())
            while self._rec.is_ready(stream):
                self._rec.decode_stream(stream)
            if self._rec.is_endpoint(stream):
                text = self._result_text(stream)
                if text:
                    finals.append(text)
                self._rec.reset(stream)
        # 末尾の空白で endpoint を誘発し、残りを確定させる。
        tail = np.zeros(config.sample_rate, dtype=np.float32)
        stream.accept_waveform(config.sample_rate, tail.tolist())
        stream.input_finished()
        while self._rec.is_ready(stream):
            self._rec.decode_stream(stream)
        text = self._result_text(stream)
        if text:
            finals.append(text)
        return "".join(finals)

    def _result_text(self, stream) -> str:
        result = self._rec.get_result(stream)
        # sherpa-onnx の版によって str か結果オブジェクトを返す。
        text = result if isinstance(result, str) else result.text
        return text.strip()


def denoise_audio(audio: np.ndarray) -> np.ndarray:
    """補正用の切り出し音声に会場ノイズ減算を掛ける（server/denoise.py 流用）。

    窓を丸ごと渡す前提のため、推定器はこの窓の中で feed→process を100ms刻みに
    行う。SNRが良ければ強さ0で元の音声がそのまま返る（本体の速報側と同じ規則）。
    """
    from denoise import NoiseSuppressor

    sup = NoiseSuppressor(config.sample_rate)
    step = config.sample_rate // 10
    out: list[np.ndarray] = []
    for off in range(0, audio.size, step):
        chunk = audio[off:off + step]
        sup.feed(chunk)
        processed, _alpha = sup.process(chunk)
        out.append(processed)
    return np.concatenate(out) if out else audio


_refiner = None
_refiner_lock = threading.Lock()


def get_refiner():
    """設定に応じた Refiner を返す（プロセスで1個だけ生成する）。"""
    global _refiner
    if _refiner is not None:
        return _refiner
    with _refiner_lock:
        if _refiner is None:
            kind = (config.refiner or "whisper").lower()
            if kind == "nemotron":
                _refiner = NemotronRefiner(config.nemotron_model_dir,
                                           config.nemotron_threads)
            elif kind == "whisper":
                _refiner = WhisperRefiner()
            else:
                raise RuntimeError(
                    f"未知の VOXCRAFT_REFINER={config.refiner!r} です"
                    "（whisper / nemotron のいずれか）")
    return _refiner
