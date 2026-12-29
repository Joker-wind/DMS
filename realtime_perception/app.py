"""Driver perception with YOLO detectors and two HRNet models."""
import argparse
import json
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def crop_face(frame, box):
    x1, y1, x2, y2 = map(float, box)
    side = max(2, round(max(x2-x1, y2-y1)*1.25))
    left = round((x1+x2-side)/2)
    top = round((y1+y2-side)/2)
    # PIL pads outside-image crop with black, matching the supplied demo.
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = image.crop((left, top, left+side, top+side)).resize((256,256), Image.Resampling.BILINEAR)
    return np.asarray(image), {'left':left, 'top':top, 'side':side}


def decode_heatmaps(heat, transform):
    if heat.shape != (98,64,64) or not np.isfinite(heat).all():
        raise ValueError('Invalid HRNet heatmaps')
    points=[]
    for channel in heat:
        y,x=np.unravel_index(channel.argmax(),channel.shape)
        dx=.25*np.sign(channel[y,x+1]-channel[y,x-1]) if 0<x<63 else 0
        dy=.25*np.sign(channel[y+1,x]-channel[y-1,x]) if 0<y<63 else 0
        points.append([x+dx,y+dy])
    points=np.asarray(points)*4*transform['side']/256
    points+= [transform['left'],transform['top']]
    return points


def approximate_pose(points, width, height):
    # WFLW: nose tip, chin, outer eye corners, mouth corners.
    image=points[[54,16,60,72,76,82]].astype(np.float64)
    model=np.array([[0,0,0],[0,330,-65],[-225,-170,-135],
                    [225,-170,-135],[-150,150,-125],[150,150,-125]],np.float64)
    # Approximate intrinsics; no camera calibration or metric 3D reconstruction.
    camera=np.array([[width,0,width/2],[0,width,height/2],[0,0,1]],np.float64)
    ok,rvec,tvec=cv2.solvePnP(model,image,camera,np.zeros(4),flags=cv2.SOLVEPNP_EPNP)
    if not ok or float(tvec[2,0]) <= 0:
        return None
    refined_r,refined_t=cv2.solvePnPRefineLM(model,image,camera,np.zeros(4),rvec.copy(),tvec.copy())
    if float(refined_t[2,0])>0:
        rvec,tvec=refined_r,refined_t
    rot,_=cv2.Rodrigues(rvec)
    angles=cv2.RQDecomp3x3(rot)[0]
    projected,_=cv2.projectPoints(model,rvec,tvec,camera,np.zeros(4))
    error=float(np.linalg.norm(projected[:,0,:]-image,axis=1).mean())
    return {'pitch_deg':float(angles[0]),'yaw_deg':float(angles[1]),
            'roll_deg':float(angles[2]),'reprojection_error_px':error,
            'calibrated':False}


def geometric_features(points):
    def eye(start):
        q=points[start:start+8]
        width=np.linalg.norm(q[0]-q[4])
        return float(sum(np.linalg.norm(q[a]-q[b]) for a,b in [(1,7),(2,6),(3,5)])/(3*width)) if width>1e-6 else None
    mouth_width=np.linalg.norm(points[88]-points[92])
    return {'eye_60_67_aperture_ratio':eye(60),'eye_68_75_aperture_ratio':eye(68),
            'inner_mouth_height_width_ratio':float(np.linalg.norm(points[90]-points[94])/mouth_width) if mouth_width>1e-6 else None}


UNIFIED = ROOT / 'weights/seven-m.pt'
# Per-class floors for the unified detector. --conf remains a global minimum.
CLASS_MIN_CONF = {'cell phone': 0.50, 'cigarette': 0.45, 'cup': 0.35,
                  'bottle': 0.35, 'seat_belt': 0.40, 'no_seat_belt': 0.45}
PUBLIC_IDS = {'cell phone': 67, 'cup': 41, 'bottle': 39, 'cigarette': 80,
              'seat_belt': 81, 'no_seat_belt': 82}


def public_detection(box, names):
    label = names[int(box.cls.item())]
    return {'class_id': PUBLIC_IDS[label], 'label': label,
            'confidence': float(box.conf.item()), 'xyxy': box.xyxy[0].tolist()}


class Models:
    def __init__(self, device, threads, body_pose=True, parallel=True, phone_verifier='v1', video=True, phone_temporal=True, object_model='coco-m', phone_min_conf=.55):
        import torch
        import yaml
        from yacs.config import CfgNode
        from ultralytics import YOLO
        self.torch=torch
        torch.set_num_threads(threads)
        self.device='cuda:'+device if device.isdecimal() else device
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use --device cpu or install CUDA-enabled PyTorch')
        if object_model == 'coco-m' and not UNIFIED.is_file():
            raise FileNotFoundError(f'Missing cigarette and seat belt detector: {UNIFIED}')
        self.five_model = object_model == 'seven-640'
        self.unified = self.five_model or (object_model == 'auto' and UNIFIED.is_file())
        self.class_floors = CLASS_MIN_CONF.copy()
        if self.five_model:
            self.class_floors.update({'cell phone': .30, 'cup': .25, 'bottle': .25})
        self.aux_unified = not self.unified and UNIFIED.is_file()
        self.coco_name = 'yolov8m' if object_model == 'coco-m' else 'yolov8s'
        self.verifier_name = None
        self.phone_min_conf = phone_min_conf
        self.phone_verifier = None
        if phone_verifier != 'off':
            if __package__:
                from .verifier import PhoneVerifier, WEIGHTS, LEGACY_WEIGHTS, TUNED_WEIGHTS
            else:
                from verifier import PhoneVerifier, WEIGHTS, LEGACY_WEIGHTS, TUNED_WEIGHTS
            weights = {'v1':LEGACY_WEIGHTS,'v2':TUNED_WEIGHTS}.get(phone_verifier,WEIGHTS)
            if phone_verifier != 'auto' or ((self.unified or self.aux_unified) and weights.is_file()):
                self.verifier_name = weights.stem
                self.phone_verifier = PhoneVerifier(self.device, weights=weights, frames=2 if video else 1, temporal=phone_temporal)
            elif self.unified:
                print(f'Phone verification disabled, missing {WEIGHTS}', file=sys.stderr)
        object_path = UNIFIED if self.unified else ROOT.parent/'yolo_objects/weights'/(self.coco_name+'.pt')
        if not object_path.is_file():
            raise FileNotFoundError(object_path)
        self.objects = YOLO(str(object_path))
        self.faces = YOLO(str(ROOT/'weights/yolov8n-face.pt'))
        self.cigarettes = None if self.unified else YOLO(str(UNIFIED if self.aux_unified else ROOT/'weights/cigarette-v8s.pt'))
        names = self.objects.names
        if self.aux_unified and not {'cigarette','seat_belt','no_seat_belt'} <= set(self.cigarettes.names.values()):
            raise ValueError('Invalid auxiliary detector classes')
        if self.unified and (names.get(0) != 'person' or set(names.values()) != set(PUBLIC_IDS) | {'person'}):
            raise ValueError(f'Unexpected unified classes: {names}')
        self.object_ids = [i for i, name in names.items() if name in PUBLIC_IDS]
        vendor=ROOT/'vendor/HRNet-demo'
        sys.path.insert(0,str(vendor/'lib/models'))
        from hrnet import HighResolutionNet
        cfg=CfgNode(yaml.safe_load((vendor/'experiments/wflw/face_alignment_wflw_hrnet_w18.yaml').read_text()))
        self.hrnet=HighResolutionNet(cfg)
        state=torch.load(vendor/'smoke/model.pth',map_location='cpu',weights_only=True)['state_dict']
        state={k.removeprefix('backbone.').replace('keypoint_head.final_layer.','head.'):v for k,v in state.items()}
        self.hrnet.load_state_dict(state,strict=True)
        self.hrnet.to(self.device).eval()
        self.body_model=None
        if body_pose:
            import copy
            import hashlib
            sys.path.insert(0,str(vendor/'smoke'))
            from pose_hrnet import PoseHighResolutionNet
            body_cfg=copy.deepcopy(dict(cfg))
            body_cfg['MODEL']=copy.deepcopy(dict(cfg.MODEL))
            body_cfg['MODEL']['NUM_JOINTS']=17
            body_cfg['MODEL']['EXTRA']=copy.deepcopy(dict(cfg.MODEL.EXTRA))
            extra=body_cfg['MODEL']['EXTRA'];extra['PRETRAINED_LAYERS']=['*']
            for stage in range(2,5):
                extra[f'STAGE{stage}']=dict(extra[f'STAGE{stage}'])
                extra[f'STAGE{stage}']['NUM_CHANNELS']=[32*2**i for i in range(stage)]
            checkpoint=vendor/'smoke/coco-w32.pth'
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!='81c58e403a1ba13a741eb02ba790b5b78bff2a45a9390feebf875f43b8502c8f':
                raise ValueError('Body checkpoint hash mismatch')
            from mmengine.logging.history_buffer import HistoryBuffer
            from numpy.core.multiarray import _reconstruct,scalar
            allowed=[HistoryBuffer,np.ndarray,np.dtype,(_reconstruct,"numpy.core.multiarray._reconstruct"),(scalar,"numpy.core.multiarray.scalar"),
                     np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType,np.dtypes.UInt8DType]
            with torch.serialization.safe_globals(allowed):
                checkpoint_data=torch.load(checkpoint,map_location='cpu',weights_only=True)
            body_state={k.removeprefix('backbone.').removeprefix('head.'):v for k,v in checkpoint_data['state_dict'].items() if not k.startswith('data_preprocessor.')}
            self.body_model=PoseHighResolutionNet(body_cfg)
            self.body_model.load_state_dict(body_state,strict=True)
            self.body_model.to(self.device).eval()
        self.executor=ThreadPoolExecutor(max_workers=3) if parallel else None

    @staticmethod
    def timed(function,*args,**kwargs):
        start=time.perf_counter()
        result=function(*args,**kwargs)
        return result,(time.perf_counter()-start)*1000

    def close(self):
        if self.executor:self.executor.shutdown(wait=True)

    def body(self,frame,box,threshold=.3):
        x1,y1,x2,y2=box
        height=max(y2-y1,(x2-x1)/.75)*1.25;width=height*.75
        left=round((x1+x2-width)/2);top=round((y1+y2-height)/2)
        width=round(width);height=round(height)
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        crop=image.crop((left,top,left+width,top+height)).resize((192,256),Image.Resampling.BILINEAR)
        pixels=(np.asarray(crop,dtype=np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        tensor=self.torch.from_numpy(pixels.transpose(2,0,1).copy()).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():maps=self.body_model(tensor)[0].cpu().numpy()
        if maps.shape!=(17,64,48) or not np.isfinite(maps).all():raise ValueError('Invalid body heatmaps')
        points=[];peaks=[]
        for channel in maps:
            y,x=np.unravel_index(channel.argmax(),channel.shape)
            dx=.25*np.sign(channel[y,x+1]-channel[y,x-1]) if 0<x<47 else 0
            dy=.25*np.sign(channel[y+1,x]-channel[y-1,x]) if 0<y<63 else 0
            points.append([left+(x+dx)*width/48,top+(y+dy)*height/64]);peaks.append(float(channel.max()))
        h,w=frame.shape[:2]
        visible=[bool(v>=threshold and 0<=p[0]<w and 0<=p[1]<h) for p,v in zip(points,peaks)]
        return {'person_box':list(box),'keypoints_xy':points,'heatmap_peaks':peaks,
                'visible_mask':visible,'display_peak_threshold':threshold,
                'crop_transform':{'left':left,'top':top,'width':width,'height':height}}

    def process(self, frame, conf, timestamp_ms=None):
        start=time.perf_counter()
        timings={}
        object_options=dict(device=self.device,classes=self.object_ids+([0] if self.body_model else []),conf=conf,imgsz=640,verbose=False)
        face_options=dict(device=self.device,conf=conf,imgsz=640,verbose=False)
        cigarette_options = dict(face_options, imgsz=960)
        if self.aux_unified:
            cigarette_options['classes'] = [i for i,name in self.cigarettes.names.items()
                                            if name in ('cigarette','seat_belt','no_seat_belt')]
        cigarette_results = None
        if self.unified:
            object_options["imgsz"] = 640 if self.five_model else 960
            timings["yolo_cigarette_ms"] = 0.0
        if self.executor:
            if not self.unified:
                cigarette_job = self.executor.submit(self.timed, self.cigarettes.predict, frame, **cigarette_options)
            object_job=self.executor.submit(self.timed,self.objects.predict,frame,**object_options)
            face_job=self.executor.submit(self.timed,self.faces.predict,frame,**face_options)
            object_results,timings['yolo_objects_ms']=object_job.result()
            face_results,timings['yolo_face_ms']=face_job.result()
            if not self.unified:
                cigarette_results, timings['yolo_cigarette_ms'] = cigarette_job.result()
        else:
            object_results,timings['yolo_objects_ms']=self.timed(self.objects.predict,frame,**object_options)
            face_results,timings['yolo_face_ms']=self.timed(self.faces.predict,frame,**face_options)
            if not self.unified:
                cigarette_results, timings['yolo_cigarette_ms'] = self.timed(
                    self.cigarettes.predict, frame, **cigarette_options)
        objects=object_results[0];face_result=face_results[0]
        detections = [public_detection(box, self.objects.names) for box in objects.boxes
                      if int(box.cls.item()) != 0]
        if self.unified:
            detections = [d for d in detections if d['confidence'] >= self.class_floors[d['label']]]
        if self.phone_min_conf:
            detections = [d for d in detections if d['label'] != 'cell phone' or d['confidence'] >= self.phone_min_conf]
        if cigarette_results is not None:
            names = self.cigarettes.names if self.aux_unified else {0:'cigarette'}
            for box in cigarette_results[0].boxes:
                d = public_detection(box, names)
                if not self.aux_unified or d['confidence'] >= CLASS_MIN_CONF[d['label']]:
                    detections.append(d)
        if self.phone_verifier is not None:
            detections,timings['phone_verifier_ms'] = self.timed(self.phone_verifier.filter,frame,detections,timestamp_ms)
        persons=[b.xyxy[0].tolist() for b in objects.boxes if int(b.cls.item())==0]
        face_boxes=[{'xyxy':b.xyxy[0].tolist(),'confidence':float(b.conf.item())} for b in face_result.boxes]
        # Single-driver prototype: pick largest face. Not identity tracking.
        selected=max(face_boxes,key=lambda b:(b['xyxy'][2]-b['xyxy'][0])*(b['xyxy'][3]-b['xyxy'][1])) if face_boxes else None
        body_box=None;body_job=None
        if self.body_model and persons:
            candidates=persons
            if selected:
                face=selected['xyxy'];cx=(face[0]+face[2])/2;cy=(face[1]+face[3])/2
                candidates=[b for b in persons if b[0]<=cx<=b[2] and b[1]<=cy<=b[3]]
            if candidates:
                body_box=max(candidates,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
                if self.executor:body_job=self.executor.submit(self.timed,self.body,frame,body_box)
        record={'objects':detections,'faces':face_boxes,'face_selection':'largest',
                'status':'no_face','face':None,'keypoints_xy':None,'pose_approx':None,'geometric_features':None,
                'body_pose':None,'persons':persons}
        annotated=frame.copy()
        for d in detections:
            x1,y1,x2,y2=map(round,d['xyxy'])
            cv2.rectangle(annotated,(x1,y1),(x2,y2),(20,220,80),2)
            cv2.putText(annotated,f"{d['label']} {d['confidence']:.2f}",(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,220,80),2)
        if selected:
            stage=time.perf_counter()
            crop,transform=crop_face(frame,selected['xyxy'])
            pixels=crop.astype(np.float32)/255
            pixels=(pixels-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            tensor=self.torch.from_numpy(pixels.transpose(2,0,1).copy()).unsqueeze(0).to(self.device)
            with self.torch.inference_mode():
                heat=self.hrnet(tensor)[0].cpu().numpy()
            points=decode_heatmaps(heat,transform)
            h,w=frame.shape[:2]
            inside=(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
            record.update(status='ok' if inside.all() else 'landmarks_out_of_frame',
                          face={**selected,'crop_transform':transform},keypoints_xy=points.tolist(),
                          keypoints_inside_image=inside.tolist(),
                          heatmap_peaks=heat.max(axis=(1,2)).tolist(),
                          pose_approx=approximate_pose(points,w,h))
            record['geometric_features']=geometric_features(points)
            timings['hrnet_face_ms']=(time.perf_counter()-stage)*1000
            x1,y1,x2,y2=map(round,selected['xyxy'])
            cv2.rectangle(annotated,(x1,y1),(x2,y2),(255,190,0),2)
            for x,y in points:
                if 0<=x<w and 0<=y<h: cv2.circle(annotated,(round(x),round(y)),2,(0,255,220),-1)
        if body_box is not None:
                body,cost=body_job.result() if body_job else self.timed(self.body,frame,body_box)
                record['body_pose']=body
                links=[(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
                       (5,11),(6,12),(11,12),(11,13),(12,14),(13,15),(14,16)]
                for a,b in links:
                    if body['visible_mask'][a] and body['visible_mask'][b]:
                        cv2.line(annotated,tuple(map(round,body['keypoints_xy'][a])),tuple(map(round,body['keypoints_xy'][b])),(40,180,255),3)
                for point,visible in zip(body['keypoints_xy'],body['visible_mask']):
                    if visible:cv2.circle(annotated,tuple(map(round,point)),4,(255,80,220),-1)
                timings['hrnet_body_ms']=cost
        record['scheduling']='parallel' if self.executor else 'serial'
        record['stage_ms']=timings
        elapsed=(time.perf_counter()-start)*1000
        record['processing_ms']=elapsed
        label=f"{record['status']}  pipeline {elapsed:.0f}ms"
        cv2.putText(annotated,label,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
        pose=record['pose_approx']
        if pose:
            cv2.putText(annotated,f"Pose approx: P {pose['pitch_deg']:.0f} Y {pose['yaw_deg']:.0f} R {pose['roll_deg']:.0f}",
                        (12,55),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
        return annotated,record


class LatestCamera:
    """One-slot capture buffer: old frames are dropped instead of accumulating delay."""
    def __init__(self, cap):
        self.cap=cap; self.lock=threading.Lock();self.sample=None;self.stop=threading.Event();self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def run(self):
        index=0;failures=0
        while not self.stop.is_set():
            ok,frame=self.cap.read()
            if not ok:
                failures+=1
                if failures>=30:self.error='Camera capture failed';break
                time.sleep(.01);continue
            failures=0
            with self.lock:self.sample=(index,time.monotonic(),frame)
            index+=1
    def read(self,last):
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            with self.lock:
                if self.sample is not None and self.sample[0]!=last:return self.sample
            if self.error:raise RuntimeError(self.error)
            time.sleep(.002)
        raise RuntimeError('Camera frame timeout')
    def close(self):
        self.stop.set();self.cap.release();self.thread.join(timeout=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='0',help='Camera index, image path, or video path')
    parser.add_argument('--device',default='cpu',help='cpu or CUDA index, e.g. 0')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--conf',type=float,default=.25)
    parser.add_argument('--max-frames',type=int,default=0)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--no-phone-temporal',action='store_true',help='Use original two-frame phone verification only')
    parser.add_argument('--phone-min-conf',type=float,default=.55,help='Extra phone-only confidence floor')
    parser.add_argument('--object-model',choices=('auto','coco-s','coco-m','seven-640'),default='coco-m',
                        help='Use COCO or the unified seven-class detector at 640')
    parser.add_argument('--phone-verifier',choices=('auto','on','off','v1','v2'),default='v1',
                        help='Verify phone crops, auto enables with unified YOLO and local weights')
    parser.add_argument('--serial',action='store_true',help='Disable parallel branches for comparison')
    parser.add_argument('--no-body-pose',action='store_true',help='Use original three-model pipeline for comparison')
    parser.add_argument('--save-video',action='store_true',help='Opt in to recording annotated camera/video frames')
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    output=args.output or ROOT/'outputs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True,exist_ok=False)
    source=Path(args.source);image=not args.source.isdecimal() and source.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}
    models=Models(args.device,args.threads,body_pose=not args.no_body_pose,parallel=not args.serial,
                  phone_verifier=args.phone_verifier,video=not image,phone_temporal=not args.no_phone_temporal,object_model=args.object_model,phone_min_conf=args.phone_min_conf)
    cap=reader=writer=None;count=0;times=[];no_face=0;last=-1
    t0=time.monotonic()
    try:
        if not image:
            camera=args.source.isdecimal()
            cap=cv2.VideoCapture(int(args.source),cv2.CAP_DSHOW) if camera else cv2.VideoCapture(args.source)
            if not cap.isOpened():raise RuntimeError('Cannot open camera/video source')
            if camera:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
                reader=LatestCamera(cap)
            fps=cap.get(cv2.CAP_PROP_FPS)
            fps=fps if 0<fps<240 else 25
        with (output/'features.jsonl').open('w',encoding='utf-8') as log:
            while True:
                if image:
                    frame=cv2.imdecode(np.fromfile(source,dtype=np.uint8),cv2.IMREAD_COLOR)
                    if frame is None:raise RuntimeError('Cannot decode image')
                    index=0;capture_time=time.monotonic();source_ms=0
                elif reader:
                    index,capture_time,frame=reader.read(last);last=index
                    source_ms=(capture_time-t0)*1000
                else:
                    ok,frame=cap.read()
                    if not ok:break
                    index=count;capture_time=time.monotonic();source_ms=cap.get(cv2.CAP_PROP_POS_MSEC)
                annotated,record=models.process(frame,args.conf,source_ms)
                record.update(frame_index=index,timestamp_ms=source_ms,shape_hw=list(frame.shape[:2]),
                              frame_age_ms=(time.monotonic()-capture_time)*1000)
                log.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');log.flush()
                count+=1;times.append(record['processing_ms']);no_face+=record['status']=='no_face'
                if image or count==1:
                    cv2.imencode('.jpg',annotated)[1].tofile(output/'preview.jpg')
                if args.save_video and not image:
                    if writer is None:
                        writer=cv2.VideoWriter(str(output/'annotated.avi'),cv2.VideoWriter_fourcc(*'MJPG'),fps,(frame.shape[1],frame.shape[0]))
                        if not writer.isOpened():raise RuntimeError('Cannot open output video writer')
                    writer.write(annotated)
                if not args.headless:
                    h,w=annotated.shape[:2];scale=min(1,1200/w,800/h)
                    view=cv2.resize(annotated,None,fx=scale,fy=scale) if scale<1 else annotated
                    cv2.imshow('YOLOv8 + HRNet98 | Q/Esc exits',view)
                    key=cv2.waitKey(1)&255
                    if key in (27,ord('q')):break
                    if cv2.getWindowProperty('YOLOv8 + HRNet98 | Q/Esc exits',cv2.WND_PROP_VISIBLE)<1:break
                if image or (args.max_frames and count>=args.max_frames):break
    finally:
        models.close()
        if reader:reader.close()
        elif cap:cap.release()
        if writer:writer.release()
        cv2.destroyAllWindows()
        summary={'processed_frames':count,'no_face_frames':no_face,'mean_processing_ms':float(np.mean(times)) if times else None,
                 'scheduling':'serial' if args.serial else 'parallel',
                 'wall_seconds':time.monotonic()-t0,'output':str(output.resolve()),'device':args.device,
                 'object_model':args.object_model,
                 'phone_verifier':models.verifier_name,'phone_min_conf':args.phone_min_conf,
                 'models':(['seven-m','YOLOv8n-face','HRNet-W18-WFLW98'] if models.unified else [models.coco_name+'-COCO','YOLOv8n-face','seven-m-belt-cigarette' if models.aux_unified else 'YOLOv8s-cigarette','HRNet-W18-WFLW98'])+(['MobileNetV3-phone'] if models.phone_verifier else [])+(['HRNet-W32-COCO17'] if not args.no_body_pose else []),
                 'pose':'approximate_uncalibrated','video_recorded':bool(args.save_video),
                 'limitations':['No identity recognition or behavior decisions','Cigarette detections alone do not establish smoking',
                                 'Heatmap peaks are not calibrated confidence','Largest face selection only',
                                 'Saved video uses nominal FPS; JSON timestamps define actual capture timing']}
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
