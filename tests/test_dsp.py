import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scipy.io import wavfile
from mixspace import Settings, clear_beat, make_mix, tempo_grid, metrics

SR=24000

def tone(freq,secs=4,amp=.1):
    return amp*np.sin(2*np.pi*freq*np.arange(int(SR*secs))/SR).astype(np.float32)
def rms(x): return np.sqrt(np.mean(x.astype(np.float64)**2))
def projection(x,f):
    q=np.exp(-2j*np.pi*f*np.arange(len(x))/SR)
    return abs(np.mean(x*q))

class DSPTests(unittest.TestCase):
    def setUp(self):
        m=tone(100)+tone(1000)
        s=tone(1400)
        self.beat=np.column_stack((m+s,m-s))
        self.v=tone(1000,amp=.25)
    def test_bypass(self):
        y=clear_beat(self.beat,self.v,SR,Settings(dynamic_cut_db=0))
        np.testing.assert_array_equal(y,self.beat)
    def test_silence_preserves(self):
        y=clear_beat(self.beat,np.zeros_like(self.v),SR)
        np.testing.assert_allclose(y,self.beat,atol=5e-7)
    def test_dynamic_center_cut_preserves_sub_side(self):
        y=clear_beat(self.beat,self.v,SR,Settings(dynamic_cut_db=6))
        before=self.beat[SR:-SR].mean(axis=1)
        after=y[SR:-SR].mean(axis=1)
        # 1000 Hz center is reduced, 100 Hz center and existing sides stay intact.
        self.assertLess(projection(after,1000), .85*projection(before,1000))
        self.assertAlmostEqual(projection(after,100)/projection(before,100),1,places=3)
        s0=(self.beat[:,0]-self.beat[:,1])/2
        s1=(y[:,0]-y[:,1])/2
        self.assertLess(rms(s1-s0),1e-6)
    def test_vocal_trigger(self):
        v=self.v.copy(); v[:SR*2]=0
        y=clear_beat(self.beat,v,SR,Settings(dynamic_cut_db=6))
        before=self.beat.mean(axis=1); after=y.mean(axis=1)
        self.assertLess(rms(after[SR//2:SR]-before[SR//2:SR]),1e-6)
        self.assertLess(rms(after[SR*3:SR*7//2]), .9*rms(before[SR*3:SR*7//2]))
    def test_side_gain(self):
        y=clear_beat(self.beat,np.zeros_like(self.v),SR,Settings(dynamic_cut_db=0,side_db=3))
        s0=(self.beat[:,0]-self.beat[:,1])/2
        s1=(y[:,0]-y[:,1])/2
        self.assertAlmostEqual(rms(s1)/rms(s0),10**(3/20),places=2)
        np.testing.assert_allclose(y.mean(1),self.beat.mean(1),atol=5e-7)
    def test_peak_trim(self):
        x=np.ones((100,2),np.float32)*.8
        y,trim=make_mix(x,x,headroom_db=-1)
        self.assertLess(trim,0)
        self.assertLessEqual(np.max(abs(y)),10**(-1/20)+1e-7)
    def test_short(self):
        y=clear_beat(self.beat[:17],self.v[:17],SR)
        self.assertEqual(y.shape,(17,2))
        self.assertTrue(np.all(np.isfinite(y)))
    def test_input_validation(self):
        with self.assertRaises(ValueError): clear_beat(self.beat,self.v[:-1],SR)
        with self.assertRaises(ValueError): clear_beat(self.beat,self.v,SR,Settings(upper_hz=SR))
        with self.assertRaises(ValueError): tempo_grid(0)
    def test_tempo_and_metrics(self):
        self.assertEqual(tempo_grid(120)["eighth_ms"],250)
        self.assertAlmostEqual(metrics(self.beat,SR)["duration_seconds"],4)
    def test_chunk_boundary(self):
        x=np.tile(self.beat,(4,1)); v=np.tile(self.v,4)
        y=clear_beat(x,v,SR,Settings(dynamic_cut_db=6))
        # Compare with a separately processed slice around the 12s boundary.
        expected=clear_beat(x[10*SR:14*SR],v[10*SR:14*SR],SR,Settings(dynamic_cut_db=6))
        np.testing.assert_allclose(y[11*SR:13*SR],expected[SR:3*SR],atol=2e-4)
    def test_cli_wav_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            wavfile.write(p/"beat.wav",SR,self.beat)
            wavfile.write(p/"vocal.wav",SR,self.v)
            out=p/"out"
            cmd=[sys.executable,"-m","mixspace","mix","--beat",str(p/"beat.wav"),
                 "--vocal",str(p/"vocal.wav"),"--out",str(out),"--bpm","120"]
            r=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            rate,y=wavfile.read(out/"premix.wav")
            self.assertEqual(rate,SR)
            self.assertEqual(y.shape,self.beat.shape)
            report=json.loads((out/"report.json").read_text())
            self.assertEqual(report["tempo_grid"]["quarter_ms"],500)
            r=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)

if __name__=="__main__": unittest.main()
