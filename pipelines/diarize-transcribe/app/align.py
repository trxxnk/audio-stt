from __future__ import annotations

from typing import Any


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speaker(
    start: float,
    end: float,
    turns: list[dict[str, Any]],
) -> str | None:
    best_spk: str | None = None
    best = 0.0
    for t in turns:
        ov = _overlap(start, end, float(t["start"]), float(t["end"]))
        if ov > best:
            best = ov
            best_spk = str(t["speaker"])
    return best_spk


def attach_speakers(
    segments: list[dict[str, Any]],
    words: list[dict[str, Any]],
    turns: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out_seg = []
    for s in segments:
        item = dict(s)
        spk = assign_speaker(float(s["start"]), float(s["end"]), turns)
        if spk:
            item["speaker"] = spk
        out_seg.append(item)
    out_words = []
    for w in words:
        item = dict(w)
        spk = assign_speaker(float(w["start"]), float(w["end"]), turns)
        if spk:
            item["speaker"] = spk
        out_words.append(item)
    return out_seg, out_words


def merge_adjacent_same_speaker(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not segments:
        return []
    merged: list[dict[str, Any]] = []
    cur = dict(segments[0])
    for s in segments[1:]:
        if s.get("speaker") == cur.get("speaker") and s.get("speaker") is not None:
            cur["end"] = s["end"]
            cur["text"] = (str(cur.get("text") or "") + " " + str(s.get("text") or "")).strip()
        else:
            merged.append(cur)
            cur = dict(s)
    merged.append(cur)
    for i, s in enumerate(merged):
        s["id"] = i
    return merged
