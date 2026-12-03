"""Focused final delivery checks, no retraining or grid evaluation."""
import unittest,tempfile,pickle
from pathlib import Path
from unittest.mock import patch
import numpy as np,soundfile as sf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from xltn.presentation import runtime as rt
from xltn.artifacts import sha256,read_json
from xltn.bt1.model import fit_model as means

class DeliveryChecks(unittest.TestCase):
    def test_explicit_inference_no_training_and_source_scopes(self):
        with patch.object(KMeans,'fit',side_effect=AssertionError('No training')),patch.object(StandardScaler,'fit',side_effect=AssertionError('No scaler fitting')):
            for task in ['bt1','bt2']:
                c=rt.load_config(task, dict(audio_path='Data/Dataset_vowels/NguyenAmKiemThu-16k/34MQP/u.wav'));inp,result=rt.infer(c)
                self.assertIsNone(inp['fold']);self.assertTrue(all(r['meta']['scope']=='all development train' for r in result))
                for r in result:self.assertEqual(r['prediction']['status'],'PASS')
    def test_summary_mode_has_no_audio_io_and_exports_all_methods(self):
        import csv
        import io
        from contextlib import redirect_stdout
        from xltn.presentation.terminal import run
        from xltn.presentation.overview import task_methods

        with tempfile.TemporaryDirectory(dir='/private/tmp') as folder:
            for task in ['bt1', 'bt2']:
                with patch('sys.argv', [f'run_{task}.py']), patch.object(rt, 'load_audio', side_effect=AssertionError('No WAV requested')), patch.object(KMeans, 'fit', side_effect=AssertionError('No training')), redirect_stdout(io.StringIO()) as output:
                    inp, results = run(task, output_dir=folder, show_figures=False, save_figures=False)
                self.assertIsNone(inp)
                self.assertEqual(results, [])
                self.assertNotIn('NHẬN DẠNG WAV', output.getvalue())
                self.assertNotIn('CV', output.getvalue())
                for split, count in [('train', 140), ('test', 70)]:
                    with (Path(folder) / task / (split + '_predictions.csv')).open(encoding='utf-8-sig') as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), count)
                    for method in task_methods(task):
                        actual = sum(r[method + '_result'] == 'Đúng' for r in rows)
                        from xltn.presentation.overview import training_summary
                        expected = training_summary(method) if split == 'train' else rt.summary(method)
                        self.assertEqual(actual, round(expected['accuracy'] * count))

    def test_override_false_one_and_baseline_parameter(self):
        c=rt.load_config('bt1',dict(gain=1.,add_noise=False,baseline_fft_nfft=2048));self.assertEqual(c['gain'],1.);self.assertFalse(c['add_noise']);self.assertEqual(rt.method_ids(c),['baseline_fft_2048','fft_utterance_l2'])
        c=rt.load_config('bt2',dict(baseline_mfcc_k=2));self.assertEqual(rt.method_ids(c),['baseline_mfcc_2','mfcc_suppress_c0'])
    def test_unknown_label_not_inferred_from_filename(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as folder:
            p=Path(folder)/'a.wav';sf.write(p,np.random.default_rng(42).normal(0,.01,16000),16000)
            inp,result=rt.infer(rt.load_config('bt1',dict(audio_path=str(p))));self.assertEqual(inp['truth'],'');self.assertTrue(all(r['prediction']['correct']=='' for r in result))
    def test_guard_can_still_block_without_permission(self):
        with self.assertRaisesRegex(ValueError,'trước audio I/O'):rt.guard_audio(rt.OFFICIAL/'not-a-real-file.wav',official_authorized=False,split_confirmed=False)
    def test_no_training_test_overlap_or_learned_preprocessing(self):
        reg=rt.registry();train=rt.dataset();test=rt.read_csv(rt.ROOT/reg['test_manifest']);trainids={r['file_id'] for r in train};testids={r['file_id'] for r in test}
        self.assertFalse(trainids&testids);self.assertFalse({Path(r['relative_path']).parent.name for r in train}&{Path(r['relative_path']).parent.name for r in test})
        for entry in reg['methods'].values():
            m=pickle.loads((rt.ROOT/entry['all_train']['path']).read_bytes());self.assertEqual(set(m['train_ids']),trainids)
            if m['scaler_fit_ids']:self.assertEqual(set(m['scaler_fit_ids']),trainids)
            for f,slot in entry['folds'].items():
                m=pickle.loads((rt.ROOT/slot['path']).read_bytes());self.assertTrue(set(m['boundary_fit_ids'])<=set(m['train_ids']))
    def test_baseline_has_no_improvement_flags_and_full_dimensions(self):
        reg=rt.registry()
        for name,e in reg['methods'].items():
            if not name.startswith('baseline'):continue
            c=e['config'];self.assertEqual(c['region'],'middle');self.assertFalse(any(c.get(k) for k in ['standardize','framewise','suppress_c0','class_unit','utterance_l2','transform']))
            model,meta=rt.load_model(rt.load_config(e['task']),name,all_train=True);self.assertIsNone(model['scaler']);self.assertEqual(model['centers'].shape[-1],c.get('nfft',13))
            if c['family']=='mfcc' and c['k']>1:self.assertGreater(sum(d['frames'] for d in model['diagnostics']),len(model['train_ids']))
    def test_equal_speaker_means_not_frame_weighted(self):
        rows=[dict(file_id=str(i)+l,speaker_id=s,label_id=l) for l in rt.LABELS for i,s in enumerate(['s1','s1','s2'])]
        arrays=[np.full((n,2),v) for l in rt.LABELS for n,v in [(1,0),(5,2),(30,5)]]
        model=means(rows,arrays,{});np.testing.assert_allclose(model['centers'],3.)
    def test_mfcc_intermediate_and_hard_formula(self):
        c=rt.load_config('bt2', dict(audio_path='Data/Dataset_vowels/NguyenAmKiemThu-16k/34MQP/u.wav'));inp,result=rt.infer(c);r=result[-1];trace=rt.mfcc_trace(inp,r,c);self.assertEqual(trace['mfcc'].shape[1],13)
        costs=rt.matching_costs(r['model'],r['features']);np.testing.assert_allclose(-costs['hard_squared'],r['scores'],atol=1e-12);self.assertTrue(np.all(costs['query'][:,0]==0))
        raw=r['model']['scaler'].transform(r['features']);self.assertTrue(np.any(raw[:,0]!=0))
    def test_aggregation_alignment_best_and_no_hardcoded_denominator(self):
        for task in ['bt1','bt2']:
            c=rt.load_config(task);best=rt.best_baseline(task,c);data=rt.grid(task,c);eligible=[v for v in data if task=='bt1' or v[0]>=2]
            self.assertEqual(best,sorted(eligible,key=lambda x:(-x[2]['accuracy'],x[0]))[0][1]);a,b=rt.aligned(best,rt.registry(c)['final'][task],c);self.assertEqual(len(a),len(rt.read_csv(rt.ROOT/rt.registry(c)['test_manifest'])))
            for fid in a:self.assertEqual(a[fid]['true_label_id'],b[fid]['true_label_id'])
    def test_transformed_query_is_recomputed(self):
        a,ra=rt.infer(rt.load_config('bt1',dict(audio_path='Data/Dataset_vowels/NguyenAmKiemThu-16k/34MQP/u.wav',gain=1.,add_noise=False)));b,rb=rt.infer(rt.load_config('bt1',dict(audio_path='Data/Dataset_vowels/NguyenAmKiemThu-16k/34MQP/u.wav',gain=.5,add_noise=True,noise_seed=123,snr_db=10)))
        self.assertFalse(np.array_equal(a['audio'],b['audio']));self.assertFalse(np.array_equal(ra[0]['features'],rb[0]['features']))

if __name__=='__main__':unittest.main()
