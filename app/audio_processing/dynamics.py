import numpy as np
from pydub import AudioSegment
from scipy.signal import butter, sosfilt
import math

def _to_numpy_stereo(seg: AudioSegment):
    arr = np.array(seg.get_array_of_samples()).astype(np.float32)
    ch = seg.channels
    if ch > 1:
        arr = arr.reshape((-1, ch))
    else:
        arr = arr.reshape((-1, 1))
    arr /= (1 << (8*seg.sample_width - 1))
    return arr, seg.frame_rate, ch

def _to_segment_stereo(x: np.ndarray, fs: int, channels: int) -> AudioSegment:
    if x.ndim == 1:
        x = x.reshape((-1, 1))
    x = np.clip(x, -1.0, 1.0)
    ch = x.shape[1]
    pcm = (x * 32767.0).astype(np.int16)
    interleaved = pcm.reshape(-1, ch).flatten()
    return AudioSegment(interleaved.tobytes(), frame_rate=fs, sample_width=2, channels=ch)

def _db_to_linear(db):
    return 10.0 ** (db / 20.0)

def _linear_to_db(linear):
    return 20.0 * np.log10(np.maximum(linear, 1e-10))

def _dynamic_compressor(x, threshold_db, ratio, attack_ms, release_ms, fs):
    """
    Compressor dinâmico profissional com envelope follower
    """
    threshold = _db_to_linear(threshold_db)
    attack_coeff = math.exp(-1.0 / (attack_ms * 0.001 * fs))
    release_coeff = math.exp(-1.0 / (release_ms * 0.001 * fs))
    
    # Envelope follower
    envelope = np.zeros_like(x)
    for i in range(1, len(x)):
        env_input = abs(x[i])
        if env_input > envelope[i-1]:
            envelope[i] = attack_coeff * envelope[i-1] + (1.0 - attack_coeff) * env_input
        else:
            envelope[i] = release_coeff * envelope[i-1] + (1.0 - release_coeff) * env_input
    
    # Compute gain reduction
    gain_reduction = np.ones_like(envelope)
    over_threshold = envelope > threshold
    gain_reduction[over_threshold] = threshold + (envelope[over_threshold] - threshold) / ratio
    gain_reduction[over_threshold] /= envelope[over_threshold]
    
    return x * gain_reduction

def simple_compress(input_path: str, stem_type: str, output_path: str):
    """
    Compressor dinâmico específico por stem usando técnicas industriais modernas
    """
    seg = AudioSegment.from_file(input_path)
    x, fs, orig_channels = _to_numpy_stereo(seg)
    
    # Parâmetros específicos por stem baseados na indústria
    comp_params = {
        'vocal': {'threshold': -18.0, 'ratio': 3.0, 'attack': 2.0, 'release': 100.0, 'makeup': 2.0},
        'lead': {'threshold': -12.0, 'ratio': 4.0, 'attack': 1.0, 'release': 50.0, 'makeup': 1.5},
        'lead_high': {'threshold': -15.0, 'ratio': 3.5, 'attack': 0.5, 'release': 40.0, 'makeup': 2.0},
        'bass': {'threshold': -10.0, 'ratio': 6.0, 'attack': 10.0, 'release': 80.0, 'makeup': 1.0},
        'bass_sub': {'threshold': -8.0, 'ratio': 8.0, 'attack': 15.0, 'release': 120.0, 'makeup': 0.5},
        'kick': {'threshold': -6.0, 'ratio': 4.0, 'attack': 0.1, 'release': 30.0, 'makeup': 1.0},
        # snare/clap: reduzir makeup para evitar sobressair e suavizar ataque levemente
        'snare': {'threshold': -8.0, 'ratio': 5.0, 'attack': 0.6, 'release': 25.0, 'makeup': 0.5},
        'hihat': {'threshold': -15.0, 'ratio': 2.5, 'attack': 0.1, 'release': 15.0, 'makeup': 0.5},
        'drums': {'threshold': -10.0, 'ratio': 3.0, 'attack': 1.0, 'release': 40.0, 'makeup': 1.0},
        'pad': {'threshold': -20.0, 'ratio': 2.0, 'attack': 20.0, 'release': 200.0, 'makeup': 1.0},
        'piano': {'threshold': -16.0, 'ratio': 3.0, 'attack': 5.0, 'release': 100.0, 'makeup': 1.0},
        'guitar': {'threshold': -14.0, 'ratio': 4.0, 'attack': 2.0, 'release': 60.0, 'makeup': 1.5},
        'perc': {'threshold': -12.0, 'ratio': 3.0, 'attack': 0.5, 'release': 30.0, 'makeup': 1.0},
        'fx': {'threshold': -18.0, 'ratio': 2.5, 'attack': 10.0, 'release': 150.0, 'makeup': 0.5},
        'ambience': {'threshold': -25.0, 'ratio': 1.5, 'attack': 50.0, 'release': 300.0, 'makeup': 0.0},
    }
    
    params = comp_params.get(stem_type, comp_params['pad'])  # default to pad settings
    
    # Aplica compressão por canal
    y = np.zeros_like(x)
    for ch in range(x.shape[1]):
        y[:, ch] = _dynamic_compressor(
            x[:, ch], 
            params['threshold'], 
            params['ratio'], 
            params['attack'], 
            params['release'], 
            fs
        )
    
    # Makeup gain
    if params['makeup'] != 0.0:
        y *= _db_to_linear(params['makeup'])
    
    # Soft knee para transição suave
    peak_reduction = np.max(np.abs(y)) / np.max(np.abs(x)) if np.max(np.abs(x)) > 0 else 1.0
    
    out = _to_segment_stereo(y, fs, orig_channels)
    print(f"[DYNAMICS] {stem_type}: in_ch={seg.channels} out_ch={out.channels} T={params['threshold']:.1f}dB R={params['ratio']:.1f}:1 reduction={_linear_to_db(peak_reduction):.1f}dB")
    out.export(output_path, format='wav')