import numpy as np
from pydub import AudioSegment
import pyloudnorm as pyln
from scipy.signal import resample_poly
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


def _linear(g_db):
    return 10 ** (g_db / 20.0)


def _true_peak_dbfs(x: np.ndarray, fs: int, os_factor: int = 4) -> float:
    # Oversample and measure max absolute sample
    x_mono = x.mean(axis=1)
    x_os = resample_poly(x_mono, up=os_factor, down=1)
    tp = float(np.max(np.abs(x_os)) if x_os.size else 0.0)
    if tp <= 1e-12:
        return -120.0
    return 20.0 * math.log10(tp)


def _lookahead_peak_limiter(x: np.ndarray, fs: int, ceiling_db: float = -0.1, lookahead_ms: float = 3.0, release_ms: float = 80.0) -> np.ndarray:
    N, C = x.shape[0], x.shape[1]
    la = max(1, int(fs * lookahead_ms * 0.001))
    rel = math.exp(-1.0 / (release_ms * 0.001 * fs))
    ceiling = 10 ** (ceiling_db / 20.0)

    det = np.max(np.abs(x), axis=1)
    g = np.ones(N, dtype=np.float32)
    g_prev = 1.0

    for n in range(N):
        idx = min(N - 1, n + la)
        d = det[idx]
        g_req = min(1.0, ceiling / d) if d > 1e-9 else 1.0
        if g_req < g_prev:
            g_n = g_req
        else:
            g_n = rel * g_prev + (1.0 - rel) * 1.0
        g[n] = g_n
        g_prev = g_n

    y = np.zeros_like(x)
    for n in range(N):
        src_idx = n - la
        if src_idx < 0:
            continue
        y[n, :] = x[src_idx, :] * g[n]
    return y


TARGETS = {
    'generic': -14.0,
    'spotify': -14.0,
    'youtube': -13.0,
    'apple': -16.0,
}


def simple_master(input_mix_path: str, platform: str, output_path: str):
    seg = AudioSegment.from_file(input_mix_path)
    x, fs = _to_numpy_stereo(seg)

    meter = pyln.Meter(fs)
    x_mono = x.mean(axis=1)
    loudness = meter.integrated_loudness(x_mono)

    target = TARGETS.get(platform, TARGETS['generic'])
    gain_db = target - loudness
    gain_db = max(min(gain_db, 12.0), -24.0)

    y = x * _linear(gain_db)

    # Master limiter with -0.1 dBTP ceiling
    ceiling_db = -0.1
    y = _lookahead_peak_limiter(y, fs, ceiling_db=ceiling_db, lookahead_ms=3.0, release_ms=80.0)

    # Safety: check true peak and adjust
    tp_dbfs = _true_peak_dbfs(y, fs, os_factor=4)
    extra_gain_db = 0.0
    if tp_dbfs > ceiling_db:
        extra_gain_db = ceiling_db - tp_dbfs - 0.01  # small margin
        y *= _linear(extra_gain_db)
        tp_dbfs = _true_peak_dbfs(y, fs, os_factor=4)

    out = _to_segment_stereo(y, fs)
    print(f"[MASTER] platform={platform} LUFS_in={loudness:.2f} target={target:.1f} gain={gain_db:.2f}dB extra={extra_gain_db:.2f}dB TP={tp_dbfs:.2f} dBFS ch_in={seg.channels} ch_out={out.channels}")
    out.export(output_path, format='wav')