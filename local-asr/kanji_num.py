"""漢字数字 → アラビア数字 の変換（Nemotron 出力用）。

Nemotron は数字を漢字で出す（「二十二日」「二十四時間」）。
この変換は ASR の後段で、ストリーミングの速報イベントにも確定イベントにも
そのまま適用できる（各イベントのテキストに被せるだけ）。

誤変換を避ける条件:
  - 数字の後に助数詞（年月日時間分秒円人回個…）が続く場合に変換する
  - または漢数字の連なりが4文字以上（年号・大きな数など）の場合に変換する
  - それ以外（「一番」「一度」「一覧」「万一」等）は漢字のまま残す
"""
from __future__ import annotations

import re

_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9}
_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_BIG_UNITS = {"万": 10 ** 4, "億": 10 ** 8, "兆": 10 ** 12, "京": 10 ** 16}
_NUM_CHARS = "".join(_DIGITS) + "".join(_SMALL_UNITS) + "".join(_BIG_UNITS)

# 変換対象とみなす助数詞の接頭辞（前方一致で判定）
_SUFFIXES = (
    "年", "月", "日", "時間", "分", "秒", "円", "人", "回", "個", "本",
    "台", "件", "名", "様", "社", "階", "位", "%", "％", "パーセント",
    "週間", "ヶ月", "カ月", "年間", "毎週", "ドル", "ユーロ", "キロ",
    "グラム", "メートル", "リットル", "歳", "杯", "席", "点",  # 点は「3.5点」等
)

# 漢数字の連なり（小数点「点＋数字」も取り込む）
_RUN_RE = re.compile(rf"[{_NUM_CHARS}]+(?:点[{''.join(_DIGITS)}]+)?")


def _parse_int(run: str) -> int:
    """漢数字の連なり（小数部なし）を整数値へ。"""
    total = 0
    section = 0
    digit: int | None = None
    for ch in run:
        if ch in _DIGITS:
            digit = _DIGITS[ch]
        elif ch in _SMALL_UNITS:
            section += (digit if digit is not None else 1) * _SMALL_UNITS[ch]
            digit = None
        elif ch in _BIG_UNITS:
            section += digit if digit is not None else 0
            total += (section if section else 1) * _BIG_UNITS[ch]
            section = 0
            digit = None
    return total + section + (digit or 0)


def _convert_run(run: str) -> str:
    if "点" in run:
        int_part, frac_part = run.split("点", 1)
        frac = "".join(str(_DIGITS[c]) for c in frac_part)
        return f"{_parse_int(int_part)}.{frac}"
    return str(_parse_int(run))


def convert_kanji_numerals(text: str) -> str:
    """テキスト中の漢字数字を条件付きでアラビア数字へ変換する。"""
    out: list[str] = []
    pos = 0
    for m in _RUN_RE.finditer(text):
        run = m.group()
        after = text[m.end(): m.end() + 8]
        has_unit = any(c in _SMALL_UNITS or c in _BIG_UNITS for c in run)
        has_suffix = any(after.startswith(s) for s in _SUFFIXES)
        # 「点で終わる連なり」は小数のつもりでない限り変換対象にしない
        # （例: 「二千三十一点に」→ 点は変換に含めず文字として残す）
        if "点" not in run and (has_suffix or len(run) >= 4
                                or (has_unit and len(run) >= 3)):
            out.append(text[pos:m.start()])
            out.append(_convert_run(run))
            pos = m.end()
        elif "点" in run and has_suffix:
            out.append(text[pos:m.start()])
            out.append(_convert_run(run))
            pos = m.end()
    out.append(text[pos:])
    return "".join(out)
