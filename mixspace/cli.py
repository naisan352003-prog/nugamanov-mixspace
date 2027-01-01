import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from .dsp import Settings, clear_beat, make_mix, tempo_grid, metrics, stereo

def read_wav(path):
    sr,x=wavfile.read(path)
    if x.dtype.kind=="u":
        half=2**(x.dtype.itemsize*8-1)
        x=(x.astype(np.float32)-half)/half
    elif x.dtype.kind=="i":
        x=x.astype(np.float32)/2**(x.dtype.itemsize*8-1)
    elif x.dtype.kind=="f":
        x=x.astype(np.float32)
    else:
        raise ValueError("unsupported WAV encoding")
    return sr,stereo(x)

def main(argv=None):
    parser=argparse.ArgumentParser(description="MixSpace: local vocal/beat spectral clearance")
    sub=parser.add_subparsers(dest="command",required=True)
    a=sub.add_parser("analyze",help="measure a WAV")
    a.add_argument("wav",type=Path)
    t=sub.add_parser("tempo",help="calculate tempo-synced delays")
    t.add_argument("bpm",type=float)
    m=sub.add_parser("mix",help="create a processed beat, premix and JSON report")
    m.add_argument("--beat",required=True,type=Path)
    m.add_argument("--vocal",required=True,type=Path)
    m.add_argument("--out",required=True,type=Path,help="new output directory (must not exist)")
    m.add_argument("--lower-hz",type=float,default=260)
    m.add_argument("--upper-hz",type=float,default=5200)
    m.add_argument("--static-cut-db",type=float,default=0)
    m.add_argument("--dynamic-cut-db",type=float,default=4)
    m.add_argument("--side-db",type=float,default=0)
    m.add_argument("--vocal-threshold-db",type=float,default=-42)
    m.add_argument("--vocal-gain-db",type=float,default=0)
    m.add_argument("--headroom-db",type=float,default=-1)
    m.add_argument("--bpm",type=float)
    args=parser.parse_args(argv)
    try:
        if args.command=="analyze":
            sr,x=read_wav(args.wav)
            result={"sample_rate_hz":sr,**metrics(x,sr)}
        elif args.command=="tempo":
            result=tempo_grid(args.bpm)
        else:
            if args.out.exists(): raise ValueError("output directory already exists; choose a fresh one")
            sr,b=read_wav(args.beat)
            vsr,v=read_wav(args.vocal)
            if sr!=vsr: raise ValueError("sample rates differ; resample the stems in your DAW first")
            cfg=Settings(args.lower_hz,args.upper_hz,args.static_cut_db,args.dynamic_cut_db,
                         args.side_db,args.vocal_threshold_db)
            tempo=tempo_grid(args.bpm) if args.bpm is not None else None
            processed=clear_beat(b,v,sr,cfg)
            mix,trim=make_mix(processed,v,args.vocal_gain_db,args.headroom_db)
            result={"sample_rate_hz":sr,"settings":asdict(cfg),"vocal_gain_db":args.vocal_gain_db,
                    "final_global_trim_db":trim,"tempo_grid":tempo,
                    "beat_before":metrics(b,sr),"beat_after":metrics(processed,sr),
                    "vocal":metrics(v,sr),"premix":metrics(mix,sr),
                    "note":"Sample peak only; not a true-peak or LUFS meter."}
            args.out.mkdir(parents=True,exist_ok=False)
            wavfile.write(args.out/"beat_processed.wav",sr,processed)
            wavfile.write(args.out/"premix.wav",sr,mix)
            (args.out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,OSError) as exc: parser.error(str(exc))
    return 0
