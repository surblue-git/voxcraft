"""2つの bench 結果 JSON を比較する。

同一音声に対する複数モデル（例: ベース版 vs DeNA版）の確定テキストの
一致率を出す。正解が無い実録音では「2モデル一致率」が音の解きやすさの
代理指標になる（VoxCraft の denoise 評価で使っている考え方と同じ）。
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    args = ap.parse_args()

    da = json.loads(args.a.read_text(encoding="utf-8"))
    db = json.loads(args.b.read_text(encoding="utf-8"))
    ta, tb = da["final_text"], db["final_text"]
    ratio = difflib.SequenceMatcher(None, ta, tb).ratio() if (ta or tb) else 1.0
    print(f"A: {args.a}  (rtf={da.get('rtf')}, chars={len(ta)})")
    print(f"B: {args.b}  (rtf={db.get('rtf')}, chars={len(tb)})")
    print(f"一致率(SequenceMatcher ratio): {ratio:.3f}")
    print(f"A: {ta[:200]}")
    print(f"B: {tb[:200]}")


if __name__ == "__main__":
    main()
