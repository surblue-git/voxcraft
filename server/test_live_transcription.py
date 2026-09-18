"""速報→補正→停止の結合テスト。モデル・実録音は使わない。"""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import main
from asr import TranscribeResult
from vad import Chunk


def test_fast_microphone_and_pc_deliver_refinement_before_stopped():
    for source in ("microphone", "system-client"):
        sr = main.config.sample_rate
        calls = []

        class Chunker:
            def push(self, audio):
                return [Chunk(audio[i * sr:(i + 3) * sr], "max_len", i * sr, (i + 3) * sr)
                        for i in range(0, 42, 3)]

            def flush(self):
                return None

        class Session:
            session_id = "test-live"
            path = "test-live.wav"

            def __init__(self, *args):
                pass

            def append(self, audio):
                pass

            def close(self):
                pass

        class Socket:
            def __init__(self):
                self.sent = []
                self.commands = [
                    {"text": json.dumps({"type": "start", "mode": "transcribe", "source": source,
                                         "language": "ja", "lowLatency": True})},
                    {"bytes": (np.ones(42 * sr) * 3000).astype(np.int16).tobytes()},
                    {"text": json.dumps({"type": "stop"})},
                    {"type": "websocket.disconnect"},
                ]

            async def accept(self):
                pass

            async def receive(self):
                return {"type": "websocket.receive", **self.commands.pop(0)}

            async def send_text(self, text):
                self.sent.append(json.loads(text))

        async def recognize(audio, opts, dictionary, **kwargs):
            calls.append(opts.beam_size)
            return TranscribeResult(text="今日は取材の予定を確認します。", dropped=[], blocked=[])

        ws = Socket()
        with patch.object(main, "_build_chunker", return_value=Chunker()), \
             patch.object(main, "hq_transcriber", return_value=SimpleNamespace(ready=True)), \
             patch.object(main, "SessionAudio", Session), \
             patch.object(main, "_transcribe_chunk", recognize), \
             patch.object(main.config, "denoise", False), \
             patch.object(main.config, "system_refine_enabled", True), \
             patch.object(main.config, "system_refine_window_sec", 30), \
             patch.object(main.config, "system_refine_min_sec", 8):
            asyncio.run(main.ws_endpoint(ws))
        assert next(m for m in ws.sent if m["type"] == "started")["lowLatency"]
        chunks = [m for m in ws.sent if m["type"] == "chunk"]
        refinements = [m for m in ws.sent if m["type"] == "refinement"]
        assert len(chunks) == 14
        assert [(m["start"], m["end"]) for m in refinements] == [(0, 30), (30, 42)]
        assert calls[:14] == [1] * 14  # 待機中の補正より速報が先。
        assert all(beam >= 8 for beam in calls[14:])
        assert ws.sent[-1]["type"] == "stopped"


if __name__ == "__main__":
    test_fast_microphone_and_pc_deliver_refinement_before_stopped()
    print("live transcription tests passed")
