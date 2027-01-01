"""Deterministic, local mid/side clearance. No source separation, no cloud calls."""
from dataclasses import dataclass
import numpy as np
from scipy import signal, ndimage

@dataclass(frozen=True)
class Settings:
    lower_hz: float = 260.0
    upper_hz: float = 5200.0
    static_cut_db: float = 0.0
    dynamic_cut_db: float = 4.0
    side_db: float = 0.0
    vocal_threshold_db: float = -42.0
    fft_size: int = 2048
    hop: int = 512
    smoothing_ms: float = 75.0

    def validate(self, sr):
        vals = (self.lower_hz, self.upper_hz, self.static_cut_db,
                self.dynamic_cut_db, self.side_db, self.vocal_threshold_db,
                self.smoothing_ms)
        if not all(np.isfinite(vals)):
            raise ValueError("parameters must be finite")
        if not 40 <= self.lower_hz < self.upper_hz < sr / 2:
            raise ValueError("frequency range must be ordered and below Nyquist")
        if not (0 <= self.static_cut_db <= 15 and 0 <= self.dynamic_cut_db <= 15
                and self.static_cut_db + self.dynamic_cut_db <= 20):
            raise ValueError("combined cuts must be within 0–20 dB")
        if not -6 <= self.side_db <= 6 or not -80 <= self.vocal_threshold_db <= -10:
            raise ValueError("side gain or vocal threshold out of range")
        if self.fft_size not in (1024, 2048, 4096) or not 1 <= self.hop <= self.fft_size//2:
            raise ValueError("unsupported FFT or hop")
        if not 10 <= self.smoothing_ms <= 500:
            raise ValueError("smoothing must be 10–500 ms")

def stereo(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1: x = x[:, None]
    if x.ndim != 2 or x.shape[1] not in (1, 2) or not len(x):
        raise ValueError("expected nonempty mono or stereo audio")
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains NaN or infinity")
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x

def db_gain(db):
    return 10 ** (db / 20)

def _db(x):
    return float(20*np.log10(max(float(x), 1e-12)))

def _rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64)))

def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)

def _band(freq, lo, hi):
    # Full attenuation never extends below lo/1.5 or above hi*1.35.
    return (_smoothstep((freq-lo/1.5)/(lo-lo/1.5))
            * _smoothstep((hi*1.35-freq)/(hi*.35))).astype(np.float32)

def _process_chunk(beat, voice, sr, cfg):
    n = len(beat)
    mid = (beat[:, 0]+beat[:, 1])*.5
    side = (beat[:, 0]-beat[:, 1])*.5
    v = voice.mean(axis=1)
    # Pad very short inputs for STFT; retain original sample count.
    if n < cfg.fft_size:
        p = cfg.fft_size-n
        mid, side, v = (np.pad(q, (0,p)) for q in (mid,side,v))
    kw = dict(fs=sr, window="hann", nperseg=cfg.fft_size,
              noverlap=cfg.fft_size-cfg.hop, boundary="zeros", padded=True)
    freq, _, M = signal.stft(mid, **kw)
    _, _, S = signal.stft(side, **kw)
    _, _, V = signal.stft(v, **kw)
    band = _band(freq, cfg.lower_hz, cfg.upper_hz)[:,None]

    # HPSS-style soft mask: sustained spectral components get more clearance
    # than short percussive events. This is not a stems extractor.
    mag = abs(M)
    harmonic = ndimage.median_filter(mag, size=(1,9), mode="nearest")
    transient = ndimage.median_filter(mag, size=(11,1), mode="nearest")
    mask = harmonic**2/(harmonic**2+transient**2+1e-15)
    preference = .25+.75*mask

    # Window-corrected band RMS, then a soft threshold with release smoothing.
    # Per-bin voice activity weights avoid cutting the whole band at once.
    vmag = abs(V)
    power = np.sum(2*(vmag*band)**2, axis=0)/1.5
    level = 10*np.log10(np.maximum(power, 1e-12))
    gate = _smoothstep((level-cfg.vocal_threshold_db)/15)
    sigma_t = max(.5, cfg.smoothing_ms/1000*sr/cfg.hop)
    gate = ndimage.gaussian_filter1d(gate, sigma_t, mode="nearest")
    vocal_shape = ndimage.gaussian_filter(vmag, sigma=(2., max(.5,sigma_t/3)), mode="nearest")
    vocal_shape = np.clip(vocal_shape/(np.max(vocal_shape,axis=0,keepdims=True)+1e-9)*2,0,1)
    dB = band*preference*(cfg.static_cut_db+cfg.dynamic_cut_db*gate[None,:]*vocal_shape)
    # Preserve the sides unless an explicit in-band gain is requested.
    M *= db_gain(-dB)
    S *= db_gain(band*cfg.side_db)
    inv = dict(fs=sr, window="hann", nperseg=cfg.fft_size,
               noverlap=cfg.fft_size-cfg.hop, boundary=True)
    _, m = signal.istft(M, **inv)
    _, s = signal.istft(S, **inv)
    return np.column_stack((m[:n]+s[:n],m[:n]-s[:n])).astype(np.float32)

def clear_beat(beat, voice, sr, settings=Settings()):
    """Process a stereo beat. Inputs must be aligned; padding/cropping is explicit."""
    settings.validate(sr)
    beat, voice = stereo(beat), stereo(voice)
    if len(voice) != len(beat):
        raise ValueError("beat and vocal must have the same number of samples")
    if not any((settings.static_cut_db, settings.dynamic_cut_db, settings.side_db)):
        return beat.copy()
    # Bounded-memory chunks; context exceeds processing smoothing; overlap
    # transitions are avoided by retaining only the central region.
    length = max(settings.hop, int(12*sr)//settings.hop*settings.hop)
    margin = max(settings.fft_size, int(2*sr)//settings.hop*settings.hop)
    out = np.empty_like(beat)
    for start in range(0,len(beat),length):
        stop = min(start+length,len(beat))
        l, r = max(0,start-margin), min(len(beat),stop+margin)
        out[start:stop] = _process_chunk(beat[l:r],voice[l:r],sr,settings)[start-l:stop-l]
    return out

def make_mix(beat, voice, vocal_gain_db=0., headroom_db=-1.):
    """Sum two aligned stems and apply one global gain only if clipping is possible."""
    b, v = stereo(beat), stereo(voice)
    if b.shape != v.shape:
        raise ValueError("beat and vocal must have identical duration")
    if not np.isfinite(vocal_gain_db) or not -30<=vocal_gain_db<=18:
        raise ValueError("vocal gain must be -30 to +18 dB")
    if not np.isfinite(headroom_db) or not -18<=headroom_db<=0:
        raise ValueError("sample-peak ceiling must be -18 to 0 dBFS")
    mix = b+v*db_gain(vocal_gain_db)
    scale = min(1.,db_gain(headroom_db)/max(float(np.max(abs(mix))),1e-12))
    return (mix*scale).astype(np.float32), _db(scale)

def metrics(x, sr):
    x = stereo(x)
    mid, side = x.mean(axis=1), (x[:,0]-x[:,1])*.5
    l, r = x[:,0].astype(np.float64), x[:,1].astype(np.float64)
    l-=l.mean(); r-=r.mean()
    d = np.linalg.norm(l)*np.linalg.norm(r)
    corr = None if d<=1e-12 else float(np.clip(np.dot(l,r)/d,-1,1))
    mr, srr = _rms(mid), _rms(side)
    return {"duration_seconds": len(x)/sr, "sample_peak_dbfs": _db(np.max(abs(x))),
            "rms_dbfs": _db(_rms(x)), "mid_rms_dbfs": _db(mr),
            "side_rms_dbfs": _db(srr), "side_to_mid_db": None if mr<1e-12 else _db(srr/mr),
            "stereo_correlation": corr}

def tempo_grid(bpm):
    if not np.isfinite(bpm) or not 20<=bpm<=400: raise ValueError("BPM must be 20–400")
    q=60000/bpm
    return {"quarter_ms":q, "eighth_ms":q/2, "sixteenth_ms":q/4,
            "dotted_eighth_ms":q*.75,"eighth_triplet_ms":q/3,
            "bar_4_4_ms":q*4}
