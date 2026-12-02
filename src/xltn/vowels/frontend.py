"""H1 production frontend and shared BT1/BT2 mathematics, promoted with parity verification."""
from copy import deepcopy
import numpy as np
import librosa
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from xltn.dsp import frames
from xltn.segmentation import Segment, region_selection, runs
from xltn.features import fft_features
from xltn.bt1 import advanced as fft_transform, strong as fft_model
from xltn.bt2 import advanced as mfcc_model


ADAPTED = dict(frame_ms=30, hop_ms=10, window='hamming', remove_dc=True,
               bins=48, smoothing_sigma=3., prominence_fraction=.08,
               minimum_peak_count=.5, peak_distance_bins=4, weight=1.,
               minimum_speech_ms=60, padding_ms=20, energy_scale='log10_db',
               fallback='otsu_then_full_span_flagged', centroid='rfft_magnitude_Hz')

REFERENCE = dict(ADAPTED, frame_ms=50, hop_ms=50, window='rectangular',
                 remove_dc=False, minimum_speech_ms=0, padding_ms=250, energy_scale='linear',smoothing_sigma=1.)

MFCC = dict(n_fft=512, n_mels=26, n_mfcc=13, preemphasis=.97,
            spectrum='power', log='natural', floor=1e-12, mel='HTK',
            bank_norm=None, dct_type=2, dct_norm='ortho', include_c0=True)

def histogram_threshold(values, spec=ADAPTED):
    """First two retained local maxima in ascending feature coordinate, never height."""
    v = np.asarray(values, dtype=float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError('Empty/nonfinite histogram features')
    counts, edges = np.histogram(v, bins=spec['bins'])
    centers = (edges[:-1] + edges[1:]) / 2
    smooth = gaussian_filter1d(counts.astype(float), spec['smoothing_sigma'])
    peaks, _ = find_peaks(np.r_[0., smooth, 0.],
                         prominence=max(smooth.max()*spec['prominence_fraction'],
                                        spec['minimum_peak_count']),
                         distance=spec['peak_distance_bins'])
    peaks = peaks - 1
    peaks = np.sort(peaks[(peaks >= 0) & (peaks < len(centers))])
    fallback = ''
    if np.ptp(v) <= np.finfo(float).eps * max(1., abs(v).max()):
        threshold = float(v[0]); fallback = 'constant_feature'
    elif len(peaks) >= 2:
        m1, m2 = centers[peaks[:2]]
        threshold = float((spec['weight']*m1 + m2)/(spec['weight']+1))
    else:
        weight = counts / counts.sum(); w = np.cumsum(weight)
        mu = np.cumsum(weight*centers)
        between = (mu[-1]*w-mu)**2 / np.maximum(w*(1-w), 1e-12)
        threshold = float(edges[int(np.argmax(between[:-1]))+1])
        fallback = 'otsu:fewer_than_two_reliable_peaks'
    return threshold, dict(counts=counts, centers=centers, smooth=smooth,
                           peaks=peaks, fallback=fallback)

def measures(x, spec=ADAPTED, sr=16000):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid audio')
    y = x-x.mean() if spec['remove_dc'] else x
    a, starts = frames(y, sr, spec['frame_ms'], spec['hop_ms'], pad_short=True)
    win = np.hamming(a.shape[1]) if spec['window']=='hamming' else np.ones(a.shape[1])
    windowed = a*win
    energy = np.mean(windowed**2, axis=1)
    magnitude = abs(np.fft.rfft(windowed, axis=1))
    freq = np.fft.rfftfreq(a.shape[1], 1/sr)
    centroid = (magnitude@freq)/np.maximum(magnitude.sum(axis=1), 1e-12)
    return dict(starts=starts, energy=energy, centroid=centroid,
                energy_db=10*np.log10(np.maximum(energy, 1e-12)),
                times=(starts+a.shape[1]/2)/sr, frame_length=a.shape[1])

def _detect(x, dsp, method='H1', spec=None):
    if method not in ('H1','reference'):
        raise ValueError('Only H1 and the literature reference are implemented')
    spec = deepcopy(spec or (REFERENCE if method=='reference' else ADAPTED))
    m = measures(x, spec)
    energy_values = m['energy_db'] if spec['energy_scale']=='log10_db' else m['energy']
    te, he = histogram_threshold(energy_values, spec)
    tc, hc = histogram_threshold(m['centroid'], spec)
    active = energy_values > te
    fallback = ['energy:'+he['fallback']] if he['fallback'] else []
    if method in ('H2', 'reference'):
        active &= m['centroid'] > tc
        if hc['fallback']: fallback.append('centroid:'+hc['fallback'])
    islands = [(a,b) for a,b in runs(active)
               if (b-a-1)*spec['hop_ms']+spec['frame_ms'] >= spec['minimum_speech_ms']]
    pad = round(16*spec['padding_ms']); intervals = []
    for a,b in islands:
        lo = max(0, int(m['starts'][a])-pad)
        hi = min(len(x), int(m['starts'][b-1])+m['frame_length']+pad)
        if intervals and lo <= intervals[-1][1]:
            intervals[-1][1] = max(hi, intervals[-1][1])
        else: intervals.append([lo, hi])
    if intervals:
        lo, hi = intervals[0][0], intervals[-1][1]
    else:
        lo, hi = 0, len(x); fallback.append('FULL:no_qualified_histogram_island')
    m.update(energy_threshold=te, centroid_threshold=tc,
             energy_histogram=he, centroid_histogram=hc, intervals=intervals,
             raw_active=active.copy(), spec=spec)
    db = float(te if spec['energy_scale']=='log10_db' else 10*np.log10(max(te, 1e-12)))
    return Segment(method, lo, hi, db, db, ';'.join(fallback)), m, active


def detect(x,dsp,method='H1',spec=None):
    if method!='H1':raise ValueError('Production pipeline requires H1')
    return _detect(x,dsp,'H1',spec)


def reference(x,dsp):
    """Literature reproduction only, never selected by production inference."""
    return _detect(x,dsp,'reference',REFERENCE)

def mfcc_trace(x, dsp):
    """Mel/log/DCT method; preserve historical power/ln as declared conventions."""
    p = MFCC; sr = dsp['audio']['sample_rate']; f = dsp['framing']
    y = np.asarray(x, dtype=float)-np.mean(x)
    y = np.r_[y[0], y[1:]-p['preemphasis']*y[:-1]]
    a, starts = frames(y, sr, f['frame_ms'], f['hop_ms'], pad_short=True)
    windowed = a*np.hamming(a.shape[1])
    magnitude = abs(np.fft.rfft(windowed, n=p['n_fft'], axis=1))
    bank = librosa.filters.mel(sr=sr, n_fft=p['n_fft'], n_mels=p['n_mels'],
                               fmin=0, fmax=sr/2, htk=True, norm=None, dtype=np.float64)
    mel = bank@(magnitude.T**2)
    logmel = np.log(np.maximum(mel, p['floor']))
    static = librosa.feature.mfcc(S=logmel, n_mfcc=13, dct_type=2,
                                 norm='ortho', lifter=0).T
    if not np.isfinite(static).all(): raise ValueError('Nonfinite MFCC')
    return dict(mfcc=static, magnitude=magnitude, bank=bank, mel=mel,
                logmel=logmel, starts=starts, windowed=windowed)

def features(x, config, dsp):
    s, m, active = detect(x, dsp, config['frontend'], config.get('frontend_spec', ADAPTED))
    region = region_selection(x, s, dsp, config.get('region', 'middle'))
    # Segmentation is always computed before representation-specific waveform normalization.
    y = np.asarray(x, dtype=float)
    if config.get('waveform_norm')=='peak': y = y/max(float(abs(y).max()),1e-12)
    if config.get('waveform_norm')=='rms': y = y/max(float(np.sqrt(np.mean(y*y))),1e-12)
    crop = y[s.start:s.end]
    if config['family']=='fft':
        a, starts = fft_features(crop, dsp, config.get('nfft',512))
        a = fft_transform.transform(a, config)
    else:
        trace = mfcc_trace(crop, dsp); a = trace['mfcc']; starts=trace['starts']
    assert np.array_equal(starts+s.start, region['frame_starts'])
    a = a[region['indices']]
    if config.get('utterance_l2'): a = fft_model.unit(a.mean(0,keepdims=True))
    return a, dict(start=s.start, end=s.end, duration=(s.end-s.start)/16000,
                   ratio=(s.end-s.start)/len(x), frames=len(a), selected_frames=len(region['indices']),
                   region_start=region['start'], region_end=region['end'],
                   detector_fallback=s.fallback, region_fallback=region['fallback'],
                   active_fraction=region['active_fraction'], median_flux=region['median_flux'],
                   detected_frames=int(active.sum()))

def fit(rows, arrays, config):
    if config['family']=='fft': return fft_model.fit_model(rows, arrays, config)
    return mfcc_model.fit_model(rows, arrays, config)

def scores(model, array):
    return (fft_model.scores if model['config']['family']=='fft' else mfcc_model.scores)(model,array)
