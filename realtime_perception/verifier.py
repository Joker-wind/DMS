"""Second-stage phone verification, with expanded context around each detection."""
from pathlib import Path
import cv2
import numpy as np
import torch

LABELS = ('phone', 'container', 'hand', 'other')
LEGACY_WEIGHTS = Path(__file__).resolve().parent / 'weights' / 'handheld-verifier.pt'
TUNED_WEIGHTS = LEGACY_WEIGHTS.with_name('handheld-verifier-v2.pt')
WEIGHTS = LEGACY_WEIGHTS


def crop_candidate(frame, xyxy):
    x,y,u,v = xyxy
    side = max(8., max(u-x, v-y)*1.65)
    scale = 160/side
    transform = np.float32([[scale,0,80-(x+u)*scale/2],[0,scale,80-(y+v)*scale/2]])
    crop = cv2.warpAffine(frame,transform,(160,160),borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def normalize(x):
    mean=x.new_tensor([.485,.456,.406]).view(1,3,1,1)
    std=x.new_tensor([.229,.224,.225]).view(1,3,1,1)
    return (x-mean)/std

class PhoneVerifier:
    def __init__(self, device, weights=WEIGHTS, frames=2, threshold=.45, temporal=True):
        from torchvision.models import mobilenet_v3_small
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        if tuple(checkpoint['labels']) != LABELS:
            raise ValueError('Unexpected verifier labels')
        model = mobilenet_v3_small(num_classes=len(LABELS))
        model.load_state_dict(checkpoint['state_dict'])
        self.model = model.eval().to(device)
        self.device = device
        self.temporal = temporal
        self.frames = frames
        self.threshold = threshold
        self.square_threshold = checkpoint.get('square_threshold', threshold)
        # Initialize CUDA kernels before capture so the first phone does not stall a live stream.
        if torch.device(device).type == 'cuda':
            self.predict([np.zeros((160,160,3), dtype=np.uint8)])
        self.reset()

    def reset(self):
        self.previous = []
        self.containers = []
        self.stable = []
        self.gap = []
        self.last_ms = None

    @torch.inference_mode()
    def predict(self, crops):
        if not crops:
            return []
        x = torch.from_numpy(np.stack(crops)).to(self.device).permute(0,3,1,2).float()/255
        return self.model(normalize(x)).softmax(1)[:,0].tolist()

    def filter(self, frame, detections, timestamp_ms=None):
        if timestamp_ms is not None:
            if self.last_ms is not None and not 0 <= timestamp_ms - self.last_ms <= 400:
                self.reset()
            self.last_ms = timestamp_ms
        crops = [crop_candidate(frame,d['xyxy']) for d in detections if d['label']=='cell phone']
        return self.confirm(detections, self.predict(crops))

    def confirm(self, detections, scores):
        result, current = [], []
        scores = iter(scores)
        available = self.previous.copy()
        temporal = self.frames == 2 and self.temporal
        containers = [d['xyxy'] for d in detections if d['label'] in ('cup','bottle')]
        history = (self.containers + [containers])[-4:]
        stable = []
        gap = self.gap.copy()
        for d in detections:
            if d['label'] != 'cell phone':
                result.append(d)
                continue
            box = d['xyxy']
            width, height = box[2]-box[0], box[3]-box[1]
            # Bottle caps often generate compact detections. Apply only with tuned weights.
            threshold = self.threshold
            if max(width,height) < 1.3 * min(width,height):
                threshold = max(threshold, self.square_threshold)
            score = next(scores)
            if not score >= threshold:
                continue
            # Count distinct frames, never duplicate cup/bottle boxes in a single frame.
            conflicts = sum(any(iou(box,b) >= .55 for b in boxes) for boxes in history) if temporal else 0
            if conflicts >= 2 and score < .70 and d['confidence'] < .75:
                continue
            overlap, idx = max(((iou(box,b),i) for i,(b,_) in enumerate(available)), default=(0,None))
            count = 1 + (available.pop(idx)[1] if overlap >= .3 else 0)
            # Reacquire a previously stable phone after one missed frame. Never
            # generate a box or waive either classifier's minimum score.
            if temporal and count == 1 and not conflicts and score >= .75 and d['confidence'] >= .65:
                match, j = max(((iou(box,b),j) for j,b in enumerate(gap)),default=(0,None))
                if match >= .60:
                    gap.pop(j)
                    count = 2
            current.append((box,count))
            if count >= self.frames:
                result.append(d)
                if temporal and count >= 3 and score >= .70 and not conflicts:
                    stable.append(box)
        # A competing object or a still-visible phone ends eligibility for gap recovery.
        occupied = containers + [d['xyxy'] for d in detections if d['label']=='cell phone']
        self.gap = [b for b in self.stable if not any(iou(b,c) >= .3 for c in occupied)]
        self.stable = stable
        self.containers = history
        self.previous = current
        return result


def iou(a,b):
    x,y,u,v = a
    l,t,r,d = b
    intersection = max(0,min(u,r)-max(x,l))*max(0,min(v,d)-max(y,t))
    return intersection/max(1,(u-x)*(v-y)+(r-l)*(d-t)-intersection)
