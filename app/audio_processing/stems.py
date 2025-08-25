import re
from typing import List

# Simple keyword-based detector (PT/EN keywords)
STEM_KEYWORDS = [
    ("kick", "kick"),
    ("sub", "bass_sub"),
    ("808", "bass_sub"),
    ("bass", "bass"),
    ("lead", "lead"),
    ("vocal", "vocal"),
    ("vox", "vocal"),
    ("snare", "snare"),
    ("clap", "snare"),
    ("rim", "snare"),
    ("hat", "hihat"),
    ("hihat", "hihat"),
    ("ride", "hihat"),
    ("perc", "perc"),
    ("drum", "drums"),
    ("pad", "pad"),
    ("piano", "piano"),
    ("keys", "piano"),
    ("guitar", "guitar"),
    ("synth", "synth"),
    ("fx", "fx"),
    ("amb", "ambience"),
    ("ambience", "ambience"),
]

DETAIL_KEYWORDS = {
    "high": ["high", "hi", "bright", "top", "treble", "lead_high", "air"],
    "low": ["low", "lo", "sub", "deep", "bottom"],
    "dist": ["dist", "distor", "grit", "over", "drive"],
    "stereo": ["stereo", "wide", "side", "m/s"],
}


def _find_any(name: str, keys: List[str]) -> bool:
    return any(k in name for k in keys)


def detect_stem_type(filename: str) -> str:
    name = re.sub(r"\.[^.]+$", "", filename).lower()

    base = "other"
    for kw, typ in STEM_KEYWORDS:
        if kw in name:
            base = typ
            break

    # refine for high/low leads & bass
    if base == "lead" and _find_any(name, DETAIL_KEYWORDS["high"]):
        return "lead_high"
    if base in ("lead", "vocal") and _find_any(name, DETAIL_KEYWORDS["dist"]):
        return base + "_dist"
    if base == "bass" and _find_any(name, DETAIL_KEYWORDS["low"]):
        return "bass_sub"

    return base