"""Synthesise one SYNTHETIC speech recording with word timings (run with the edge-tts environment's Python).

usage: python tts_synth.py <voice> <text_file> <out.mp3> <out_words.json>
"""
import asyncio
import json
import sys

import edge_tts


async def main(voice: str, text: str, mp3: str, words: str) -> None:
    com = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    out = []
    with open(mp3, "wb") as f:
        async for ch in com.stream():
            if ch["type"] == "audio":
                f.write(ch["data"])
            elif ch["type"] == "WordBoundary":
                out.append({"word": ch["text"], "start": ch["offset"] / 1e7, "end": (ch["offset"] + ch["duration"]) / 1e7})
    with open(words, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    v, tf, m, w = sys.argv[1:5]
    asyncio.run(main(v, open(tf, encoding="utf-8").read(), m, w))
