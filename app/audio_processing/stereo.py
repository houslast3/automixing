from pydub import AudioSegment
import numpy as np
from scipy.signal import butter, sosfiltfilt


def _to_numpy_stereo(seg: AudioSegment):
    import numpy as _np
    arr = _np.array(seg.get_array_of_samples()).astype(_np.float32)
    if seg.channels == 1:
        arr = _np.stack([arr, arr], axis=1)
    else:
        arr = arr.reshape((-1, 2))
    arr /= (1 << (8*seg.sample_width - 1))
    return arr, seg.frame_rate


def _to_segment_stereo(x: np.ndarray, fs: int) -> AudioSegment:
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    interleaved = pcm.reshape(-1, 2).flatten()
    return AudioSegment(interleaved.tobytes(), frame_rate=fs, sample_width=2, channels=2)


def _butter_lowpass(fc, fs, order=4):
    return butter(order, fc/(fs*0.5), btype='low', output='sos')


def _butter_highpass(fc, fs, order=4):
    return butter(order, fc/(fs*0.5), btype='high', output='sos')


# Enhanced stereo and pan control with MS width and low-frequency mono

def simple_stereo_pan(input_path: str, stem_type: str, output_path: str):
    seg = AudioSegment.from_file(input_path)
    x, fs = _to_numpy_stereo(seg)

    # Width factors and LF mono cutoff per stem
    width_map = {
        'bass': 0.7,
        'bass_sub': 0.5,
        'kick': 0.6,
        'snare': 0.9,
        'hihat': 1.3,
        'guitar': 1.2,
        'pad': 1.25,
        'piano': 1.15,
        'lead': 1.0,
        'lead_high': 1.1,
        'vocal': 1.0,
        'perc': 1.1,
        'fx': 1.3,
        'ambience': 1.35,
    }
    width = width_map.get(stem_type, 1.0)

    lf_cut_map = {
        'bass': 140.0,
        'bass_sub': 160.0,
        'kick': 130.0,
        'drums': 120.0,
        'snare': 120.0,
    }
    lf_fc = lf_cut_map.get(stem_type, 120.0)

    # MS encoding
    L = x[:, 0]
    R = x[:, 1]
    M = 0.5 * (L + R)
    S = 0.5 * (L - R)

    # Mono low frequencies: remove S below cutoff
    sos_lp = _butter_lowpass(lf_fc, fs, order=4)
    sos_hp = _butter_highpass(lf_fc, fs, order=4)
    S_low = sosfiltfilt(sos_lp, S).astype(np.float32)
    S_high = sosfiltfilt(sos_hp, S).astype(np.float32)
    S_proc = (S_low * 0.0) + (S_high * width)

    # Reconstruct L/R
    L_out = M + S_proc
    R_out = M - S_proc
    y = np.stack([L_out, R_out], axis=1)

    # Gentle pan per stem type (post MS processing)
    pan_map = {
        'hihat': 0.25,
        'guitar': -0.2,
        'pad': 0.15,
        'piano': -0.15,
        'lead': 0.0,
        'vocal': 0.0,
        'kick': 0.0,
        'bass': 0.0,
        'bass_sub': 0.0,
        'snare': 0.0,
    }
    pan = pan_map.get(stem_type, 0.0)
    if pan != 0.0:
        left_gain = 10 ** ((-pan * 2.0) / 20.0)
        right_gain = 10 ** ((pan * 2.0) / 20.0)
        y[:, 0] *= left_gain
        y[:, 1] *= right_gain

    # Normalize if needed to avoid clipping
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > 0.99:
        y *= 0.99 / peak

    out = _to_segment_stereo(y, fs)
    print(f"[STEREO] {stem_type}: in_ch={seg.channels} -> out_ch={out.channels} width={width:.2f} lf_mono<={lf_fc}Hz pan={pan}")
    out.export(output_path, format='wav')