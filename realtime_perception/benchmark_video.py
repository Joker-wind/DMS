"""Comparable video benchmark. Does not open a camera or upload results."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--mode',choices=['both','serial','parallel'],default='parallel')
    parser.add_argument('--skip-first',type=int,default=5)
    parser.add_argument('--max-frames',type=int,default=0)
    args=parser.parse_args()
    video=args.video.resolve()
    if not video.is_file():parser.error('Video file not found')
    if args.skip_first<0:parser.error('--skip-first must be nonnegative')
    folder=ROOT/'outputs'/('benchmark-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    folder.mkdir(parents=True)
    digest=hashlib.sha256()
    with video.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):digest.update(chunk)
    results=[]
    for mode in (['serial','parallel'] if args.mode=='both' else [args.mode]):
        run=folder/mode
        cmd=[sys.executable,str(ROOT/'app.py'),'--source',str(video),'--device',args.device,
             '--threads',str(args.threads),'--headless','--output',str(run)]
        if mode=='serial':cmd.append('--serial')
        if args.max_frames:cmd+=['--max-frames',str(args.max_frames)]
        subprocess.run(cmd,check=True)
        rows=[json.loads(x) for x in (run/'features.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        kept=rows[args.skip_first:]
        base=json.loads((run/'summary.json').read_text(encoding='utf-8'))
        result={'mode':mode,'processed_frames':len(rows),'excluded_first_frames':min(len(rows),args.skip_first),
                'measured_frames':len(kept),'pipeline_mean_ms':None,'pipeline_p95_ms':None,
                'pipeline_throughput_fps':None,'no_face_frames':sum(r['keypoints_xy'] is None for r in rows),
                'body_output_frames':sum(r['body_pose'] is not None for r in rows),
                'run_wall_seconds':base['wall_seconds']}
        if kept:
            values=np.array([r['processing_ms'] for r in kept])
            result.update(pipeline_mean_ms=float(values.mean()),pipeline_p50_ms=float(np.percentile(values,50)),
                          pipeline_p95_ms=float(np.percentile(values,95)),pipeline_throughput_fps=float(1000/values.mean()),
                          stage_mean_ms={k:float(np.mean([r['stage_ms'].get(k,0) for r in kept]))
                                         for k in ['yolo_objects_ms','yolo_face_ms','yolo_cigarette_ms','hrnet_face_ms','hrnet_body_ms']})
        results.append(result)
    report={'video_name':video.name,'video_sha256':digest.hexdigest(),'video_bytes':video.stat().st_size,
            'system':platform.platform(),'processor':platform.processor(),'python':platform.python_version(),
            'torch':torch.__version__,'torch_cuda':torch.version.cuda,'device':args.device,'threads':args.threads,
            'gpu':torch.cuda.get_device_name(int(args.device)) if args.device.isdecimal() and torch.cuda.is_available() else None,
            'results':results,'method':'Five models; all video frames processed; no preview or video recording. Stage times overlap in parallel mode. FPS is model-pipeline throughput, not camera FPS or screen latency.'}
    (folder/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n'+json.dumps(results,ensure_ascii=False,indent=2))
    print('\nSend back this report:',folder/'comparison.json')
    if not any(r['measured_frames'] for r in results):print('Video too short: use a longer video or lower --skip-first.')


if __name__=='__main__':main()
