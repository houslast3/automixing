import numpy as np
from pydub import AudioSegment
import math


def _to_numpy_stereo(seg: AudioSegment):
    arr = np.array(seg.get_array_of_samples()).astype(np.float32)
    ch = seg.channels
    if ch > 1:
        arr = arr.reshape((-1, ch))
    else:
        arr = arr.reshape((-1, 1))
    arr /= (1 << (8*seg.sample_width - 1))
    return arr, seg.frame_rate


def _to_segment_stereo(x: np.ndarray, fs: int) -> AudioSegment:
    if x.ndim == 1:
        x = x.reshape((-1, 1))
    x = np.clip(x, -1.0, 1.0)
    ch = x.shape[1]
    pcm = (x * 32767.0).astype(np.int16)
    interleaved = pcm.reshape(-1, ch).flatten()
    return AudioSegment(interleaved.tobytes(), frame_rate=fs, sample_width=2, channels=ch)


def _lookahead_peak_limiter(x: np.ndarray, fs: int, ceiling_db: float = -1.0, lookahead_ms: float = 3.0, release_ms: float = 80.0, link_stereo: bool = True) -> np.ndarray:
    N, C = x.shape[0], x.shape[1]
    la = max(1, int(fs * lookahead_ms * 0.001))
    rel = math.exp(-1.0 / (release_ms * 0.001 * fs))
    ceiling = 10 ** (ceiling_db / 20.0)

    # Detector (linked stereo)
    if link_stereo:
        det = np.max(np.abs(x), axis=1)
    else:
        det = np.abs(x)

    g = np.ones(N, dtype=np.float32)
    g_prev = 1.0

    for n in range(N):
        idx = min(N - 1, n + la)
        d = det[idx] if link_stereo else np.max(det[idx])
        if d > 1e-9:
            g_req = min(1.0, ceiling / d)
        else:
            g_req = 1.0
        # Instant attack, smoothed release
        if g_req < g_prev:
            g_n = g_req
        else:
            g_n = rel * g_prev + (1.0 - rel) * 1.0
        g[n] = g_n
        g_prev = g_n

    # Apply gain to delayed signal
    y = np.zeros_like(x)
    for n in range(N):
        src_idx = n - la
        if src_idx < 0:
            continue
        y[n, :] = x[src_idx, :] * g[n]

    return y


def simple_limit(input_path: str, stem_type: str, output_path: str, ceiling_db: float = None):
    seg = AudioSegment.from_file(input_path)
    x, fs = _to_numpy_stereo(seg)

    # Ceiling per stem to reduce inter-sum clipping during mixdown
    stem_ceil = {
        'hihat': -1.5,
        'perc': -1.5,
        'fx': -1.5,
        'bass_sub': -2.0,
        'snare': -1.5,  # clap também mapeia para snare
    }
    if ceiling_db is None:
        ceiling_db = stem_ceil.get(stem_type, -1.0)

    y = _lookahead_peak_limiter(x, fs, ceiling_db=ceiling_db, lookahead_ms=3.0, release_ms=100.0, link_stereo=True)

    out = _to_segment_stereo(y, fs)
    print(f"[LIMITER] {stem_type}: in_ch={seg.channels} out_ch={out.channels} ceiling={ceiling_db} dB lookahead=3ms release=100ms")
    out.export(output_path, format='wav')