from pydub import AudioSegment

# Volume management with per-stem RMS and peak targets (gain staging)

def _active_rms_dbfs(seg: AudioSegment, frame_ms: int = 100, gate_dbfs: float = -45.0) -> float:
    """Estimate active RMS dBFS using short windows and gating to ignore silence.
    Falls back to segment dBFS if no active frames are found.
    """
    total_ms = len(seg)
    vals = []
    # iterate in short frames
    for start in range(0, total_ms, frame_ms):
        fr = seg[start:start+frame_ms]
        db = fr.dBFS
        if db != float('-inf') and db > gate_dbfs:
            vals.append(db)
    if vals:
        vals.sort()
        # median is more robust for sparse transients
        return vals[len(vals)//2]
    return seg.dBFS if seg.dBFS != float('-inf') else -90.0


def simple_volume_manage(input_path: str, stem_type: str, output_path: str):
    seg = AudioSegment.from_file(input_path)

    # Targets inspired by mix engineering practices
    targets = {
        'vocal': {'rms': -20.0, 'peak': -9.0},
        'lead': {'rms': -20.0, 'peak': -9.0},
        'lead_high': {'rms': -22.0, 'peak': -10.0},
        'kick': {'rms': -22.0, 'peak': -9.0},
        # snare/clap tendem a soar altos; reduzimos alvo para manter headroom
        'snare': {'rms': -24.0, 'peak': -10.0},
        'hihat': {'rms': -28.0, 'peak': -12.0},
        'drums': {'rms': -20.0, 'peak': -9.0},
        'bass': {'rms': -18.0, 'peak': -8.0},
        'bass_sub': {'rms': -18.0, 'peak': -9.0},
        'pad': {'rms': -24.0, 'peak': -12.0},
        'piano': {'rms': -22.0, 'peak': -10.0},
        'guitar': {'rms': -22.0, 'peak': -10.0},
        'perc': {'rms': -26.0, 'peak': -12.0},
        'fx': {'rms': -28.0, 'peak': -12.0},
        'ambience': {'rms': -30.0, 'peak': -14.0},
    }

    t = targets.get(stem_type, {'rms': -22.0, 'peak': -10.0})

    # Stage 1: aim RMS to target (dBFS) using ACTIVE RMS (gated)
    rms_dbfs = _active_rms_dbfs(seg)
    shift_rms = t['rms'] - rms_dbfs

    # Constrain extreme changes; percussive content recebe limites mais conservadores para ganho ascendente
    percussive = {'kick', 'snare', 'hihat', 'perc', 'drums'}
    if stem_type in percussive:
        # evite inflar silencios e espaçamentos: máximo de +4dB de ganho; cortes até -24dB
        shift_rms = max(min(shift_rms, 4.0), -24.0)
    else:
        shift_rms = max(min(shift_rms, 12.0), -24.0)

    seg = seg.apply_gain(shift_rms)

    # Stage 2: ensure peak headroom does not exceed target peak
    peak_dbfs = getattr(seg, 'max_dBFS', None)
    if peak_dbfs is None:
        peak_dbfs = -1.0
    shift_peak = 0.0
    if peak_dbfs > t['peak']:
        shift_peak = t['peak'] - peak_dbfs
        seg = seg.apply_gain(shift_peak)

    print(f"[VOLUME] {stem_type}: ch={seg.channels} RMS_target={t['rms']}dBFS peak_target={t['peak']}dBFS applied_rms={shift_rms:.2f}dB applied_peak={shift_peak:.2f}dB (active_rms={rms_dbfs:.2f} dBFS)")
    seg.export(output_path, format='wav')