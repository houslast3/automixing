from typing import Tuple, List
import numpy as np
from pydub import AudioSegment
from scipy.signal import butter, sosfiltfilt

# Helper filters

def _butter_band(low, high, fs, order=4):
    return butter(order, [low/(fs/2), high/(fs/2)], btype='band', output='sos')


def _apply_sos(x: np.ndarray, fs: int, sos) -> np.ndarray:
    return sosfiltfilt(sos, x).astype(np.float32)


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
    seg = AudioSegment(
        interleaved.tobytes(),
        frame_rate=fs,
        sample_width=2,
        channels=ch,
    )
    return seg


def _avg_spectrum(x: np.ndarray, fs: int, nfft: int = 4096):
    # x is mono here
    hop = nfft // 2
    win = np.hanning(nfft)
    spec_acc = None
    count = 0
    for start in range(0, len(x) - nfft, hop):
        frame = x[start:start+nfft] * win
        spec = np.fft.rfft(frame)
        mag = np.abs(spec)
        if spec_acc is None:
            spec_acc = mag
        else:
            spec_acc += mag
        count += 1
    if count == 0 and len(x) > 0:
        frame = x[:min(len(x), nfft)]
        frame = np.pad(frame, (0, max(0, nfft - len(frame)))) * np.hanning(nfft)
        spec_acc = np.abs(np.fft.rfft(frame))
        count = 1
    avg = spec_acc / max(1, count)
    freqs = np.fft.rfftfreq(nfft, d=1.0/fs)
    return freqs, avg


def _find_resonances(freqs: np.ndarray, avg_mag: np.ndarray, max_peaks: int = 3) -> List[float]:
    mag_db = 20*np.log10(np.maximum(avg_mag, 1e-10))
    med = np.median(mag_db)
    mask = mag_db > (med + 6.0)
    peaks = []
    for i in range(1, len(mag_db)-1):
        if mask[i] and mag_db[i] > mag_db[i-1] and mag_db[i] > mag_db[i+1]:
            peaks.append((mag_db[i], freqs[i]))
    peaks.sort(reverse=True)
    return [f for _, f in peaks[:max_peaks] if 40.0 <= f <= 16000.0]


def _stem_target_bands(stem_type: str, fs: int):
    # Define 4 bands and initial gentle gains (dB) per stem type
    bands = [
        (20, 80),    # sub
        (80, 250),   # bass/low-mid
        (250, 2500), # mid
        (2500, 16000), # high
    ]
    gains = {
        'bass_sub': [+2.0, +1.0, -1.0, -2.0],
        'kick':     [+2.0, +1.0, -1.5, -2.0],
        'snare':    [-2.0, -1.0, +1.5, +1.0],
        'hihat':    [-6.0, -4.0, 0.0, +2.0],
        'lead_high':[ -2.0, -1.0, +1.0, +2.0],
        'lead':     [-1.0, 0.0, +1.0, +1.0],
        'vocal':    [-1.0, -0.5, +1.0, +1.5],
        'pad':      [-1.0, 0.0, +0.5, 0.0],
        'piano':    [-1.0, 0.0, +0.5, 0.0],
        'guitar':   [-1.0, 0.0, +1.0, +0.5],
        'drums':    [0.0, +0.5, +0.5, 0.0],
    }
    g = gains.get(stem_type, [0.0, 0.0, 0.0, 0.0])
    # convert to linear
    g_lin = [10**(db/20.0) for db in g]
    # precompute filters
    sos_list = []
    for (lo, hi), gl in zip(bands, g_lin):
        sos = _butter_band(lo, hi, fs, order=4)
        sos_list.append((sos, gl))
    return sos_list


def process_eq_for_stem(input_path: str, stem_type: str, output_path: str):
    seg = AudioSegment.from_file(input_path)
    x, fs = _to_numpy_stereo(seg)
    # Mono mixdown for analysis only
    x_mono = x.mean(axis=1)

    # Average spectrum and resonances
    freqs, avg = _avg_spectrum(x_mono, fs)
    resos = _find_resonances(freqs, avg, max_peaks=3)

    y = np.zeros_like(x)

    # Multiband gentle shaping per channel
    bands = _stem_target_bands(stem_type, fs)
    for sos, gain in bands:
        for c in range(y.shape[1]):
            band_sig = _apply_sos(x[:, c], fs, sos)
            y[:, c] += band_sig * gain

    # Blend with dry to avoid harsh changes
    y = 0.7 * y + 0.3 * x

    # Apply mild notch-like reduction at resonances (approx via subtracting narrow band)
    for f0 in resos:
        notch_bw = max(20.0, f0*0.05)
        lo = max(20.0, f0 - notch_bw/2)
        hi = min(16000.0, f0 + notch_bw/2)
        sos_narrow = _butter_band(lo, hi, fs, order=2)
        for c in range(y.shape[1]):
            band = _apply_sos(y[:, c], fs, sos_narrow)
            y[:, c] = y[:, c] - 0.2 * band  # gentle reduction

    out = _to_segment_stereo(y, fs)
    out.export(output_path, format="wav")