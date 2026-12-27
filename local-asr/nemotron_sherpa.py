"""Nemotron 3.5 ASR Streaming (sherpa-onnx, CPU) の独立ラッパー。

VoxCraft 本体 (server/) には一切依存しない。将来 server へエンジンとして
組み込む場合もこのクラスをそのまま差し込めるよう、入出力は最小限に保つ。

モデル形式: sherpa-onnx が配布する INT8 パッケージ
  encoder.int8.onnx / decoder.int8.onnx / joiner.int8.onnx / tokens.txt
公式ベース版でも、DeNA 日本語対話版を自前変換したものでも同じ。

使い方:
    engine = NemotronStreamingEngine("models/...560ms-int8...", language="ja")
    for pcm16_chunk in mic_chunks:          # 16kHz/16bit/mono の PCM(bytes)
        for ev in engine.feed(pcm16_chunk):
            print(ev.text, ev.is_final)
    for ev in engine.flush():
        ...
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000


@dataclass
class StreamEvent:
    """ストリーミング認識の1イベント。"""
    text: str
    is_final: bool          # endpoint 検出済みの確定結果か（False は速報）
    audio_sec: float        # このイベント時点までの音声位置（秒）


class NemotronStreamingEngine:
    """sherpa-onnx OnlineRecognizer の薄いラッパー（1ストリーム専用）。"""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        language: str = "ja",
        num_threads: int = 2,
        enable_endpoint: bool = True,
        hotwords_file: str = "",
        hotwords_score: float = 1.5,
        modeling_unit: str = "cjkchar",
        decoding_method: str = "greedy_search",
    ) -> None:
        d = Path(model_dir)
        for name in ("encoder.int8.onnx", "decoder.int8.onnx",
                     "joiner.int8.onnx", "tokens.txt"):
            if not (d / name).is_file():
                raise FileNotFoundError(f"モデルファイルがありません: {d / name}")
        self.language = language
        self._fed_samples = 0
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=enable_endpoint,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20.0,
            decoding_method=decoding_method,
            hotwords_file=hotwords_file,
            hotwords_score=hotwords_score,
            modeling_unit=modeling_unit,
        )
        self._stream = self._rec.create_stream()
        if language:
            # Nemotron 3.5 はストリームごとの言語指定に対応する。
            # sherpa-onnx が set_option を持たない版では例外になるので握りつぶす
            # （公式 INT8 パッケージ向けの現行版では利用可能）。
            try:
                self._stream.set_option("language", language)
            except Exception:
                pass

    # -- 公開 API ---------------------------------------------------------

    def feed(self, pcm16: bytes) -> list[StreamEvent]:
        """PCM16LE の1チャンクを投入し、発生したイベントを返す。"""
        if not pcm16:
            return []
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        self._stream.accept_waveform(SAMPLE_RATE, samples.tolist())
        self._fed_samples += int(samples.size)
        return self._drain()

    def flush(self) -> list[StreamEvent]:
        """残りを確定させる（入力終了時）。末尾の空白は endpoint 検出用に投入する。"""
        tail = np.zeros(int(SAMPLE_RATE * 1.0), dtype=np.float32)
        self._stream.accept_waveform(SAMPLE_RATE, tail.tolist())
        self._stream.input_finished()
        return self._drain(final=True)

    def begin(self) -> None:
        """新しいストリームを開始する（flush 後の再利用用）。

        flush() で input_finished() を呼んだストリームは reset() しても
        再投入できないため、窓ごとにこちらで作り直す。
        """
        self._stream = self._rec.create_stream()
        if self.language:
            try:
                self._stream.set_option("language", self.language)
            except Exception:
                pass
        self._fed_samples = 0

    def reset(self) -> None:
        """次の発話セグメントへ。投入済みサンプル数の帳尻も戻す。"""
        self._rec.reset(self._stream)
        self._fed_samples = 0

    # -- 内部 -------------------------------------------------------------

    def _audio_sec(self) -> float:
        return self._fed_samples / SAMPLE_RATE

    def _drain(self, final: bool = False) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        result = self._rec.get_result(self._stream)
        # sherpa-onnx の版によって get_result は str か結果オブジェクトを返す。
        text = (result if isinstance(result, str) else result.text).strip()
        is_endpoint = bool(self._rec.is_endpoint(self._stream))
        if text:
            events.append(StreamEvent(text, final or is_endpoint, self._audio_sec()))
        if is_endpoint:
            self._rec.reset(self._stream)
        return events
