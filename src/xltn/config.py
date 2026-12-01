"""Reject unsupported convention changes rather than silently ignore config fields."""
import math

def validate_config(config):
 expected={'audio':{'sample_rate':16000,'dtype':'float64'},'framing':{'frame_ms':30,'hop_ms':10,'window':'hamming_symmetric','center':False,'short_fallback':'zero_pad_one_frame_flagged'},'fft':{'representation':'full_magnitude','normalize':False},'mfcc':{'mel':'HTK','mel_norm':None,'power_normalization':None,'log_base':'e','dct_type':2,'dct_norm':'ortho','include_c0':True,'n_mfcc':13,'delta_mode':'nearest','delta_context':'full_speech_then_slice','utterance_cmvn':False},'stable_region':{'flux_n_fft':512,'tie':'earliest','frame_selection':'full_frame_contained'}}
 for section,fields in expected.items():
  for field,value in fields.items():
   if config[section][field]!=value:raise ValueError(f'Unsupported {section}.{field}; version convention before changing it')
 if not math.isclose(config['stable_region']['ratio'],1/3):raise ValueError('Only equal-length middle-third D2 contrast supported')
 if config['mfcc']['n_fft']<480 or config['mfcc']['n_mels']<13:raise ValueError('Invalid MFCC dimensions')
 if config['mfcc']['delta_width']<3 or config['mfcc']['delta_width']%2!=1:raise ValueError('Delta width must be odd >=3')
 if not 0<config['stable_region']['minimum_active_fraction']<=1:raise ValueError('Invalid active fraction')
 if config['segmentation']['min_high_frames']<1 or config['segmentation']['minimum_activity_ms']<30:raise ValueError('Invalid run duration')
 return config
