import unittest
import numpy as np
from verifier import PhoneVerifier, crop_candidate


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.v = PhoneVerifier.__new__(PhoneVerifier)
        self.v.frames = 2
        self.v.temporal = True
        self.v.threshold = .45
        self.v.square_threshold = .45
        self.v.reset()
        self.phone = dict(label='cell phone', class_id=67, confidence=.82, xyxy=[0,0,20,25])
        self.bottle = dict(label='bottle', class_id=39, confidence=.6, xyxy=[0,0,24,35])

    def test_preserves_objects_and_original_score(self):
        ds = [self.phone,self.bottle]
        self.assertEqual(self.v.confirm(ds,[.9]),[self.bottle])
        out = self.v.confirm(ds,[.7])
        self.assertEqual(out,ds)
        self.assertIs(out[0],self.phone)
        self.assertEqual(out[0]['confidence'],.82)
        self.assertEqual(self.v.confirm(ds,[.08]),[self.bottle])
        self.assertEqual(self.v.confirm(ds,[.99]),[self.bottle])

    def test_gap_and_motion(self):
        self.v.confirm([self.phone],[.9])
        self.assertEqual(self.v.filter(None,[]),[])
        self.assertFalse(self.v.confirm([self.phone],[.9]))
        far = dict(self.phone,xyxy=[50,50,70,75])
        self.assertFalse(self.v.confirm([far],[.9]))
        self.assertEqual(self.v.confirm([far,far],[.9,.8]),[far])

    def test_single_image(self):
        self.v.frames = 1
        self.assertEqual(self.v.confirm([self.phone],[.45]),[self.phone])
        self.assertFalse(self.v.confirm([self.phone],[.44]))

    def test_border_rgb(self):
        frame = np.zeros((32,32,3),np.uint8)
        frame[:,:,0] = 255
        crop = crop_candidate(frame,[-5,-5,12,12])
        self.assertEqual(crop.shape,(160,160,3))
        self.assertTrue((crop[:,:,2]==255).all())

    def test_tuned_square_gate(self):
        self.v.frames = 1
        self.v.square_threshold = .75
        tall = dict(self.phone,xyxy=[0,0,20,42])
        self.assertEqual(self.v.confirm([self.phone,tall],[.74,.45]),[tall])
        self.assertEqual(self.v.confirm([self.phone],[.75]),[self.phone])

    def test_conflicting_container_requires_distinct_frames(self):
        weak = dict(self.phone,confidence=.62,xyxy=[0,0,24,35])
        self.v.confirm([weak],[.58])
        self.assertEqual(self.v.confirm([weak,self.bottle,self.bottle],[.55]),
                         [weak,self.bottle,self.bottle])
        self.assertEqual(self.v.confirm([weak,self.bottle],[.58]),[self.bottle])
        self.assertFalse(self.v.confirm([self.phone],[.92]))
        self.assertEqual(self.v.confirm([self.phone],[.92]),[self.phone])

    def test_other_location_and_disabled_mode(self):
        weak = dict(self.phone,confidence=.62,xyxy=[0,0,24,35])
        far = dict(self.bottle,xyxy=[90,90,114,125])
        for enabled, bottle in [(True,far),(False,self.bottle)]:
            self.v.reset()
            self.v.temporal = enabled
            self.v.confirm([weak,bottle],[.56])
            self.assertEqual(self.v.confirm([weak,bottle],[.56]),[weak,bottle])

    def test_gap_recovery_has_no_synthetic_boxes(self):
        for _ in range(3):
            self.v.confirm([self.phone],[.9])
        self.assertEqual(self.v.confirm([],[]),[])
        self.assertEqual(self.v.confirm([self.phone],[.86]),[self.phone])
        self.v.confirm([self.phone],[.9])
        self.v.confirm([self.bottle],[])
        self.assertFalse(self.v.confirm([self.phone],[.86]))

    def test_timeout_and_seek_clear_history(self):
        self.v.predict = lambda crops: [.9] * len(crops)
        frame = np.zeros((40,40,3),np.uint8)
        for ms in (20,550,10):
            self.assertFalse(self.v.filter(frame,[self.phone],ms))
            self.assertEqual(self.v.filter(frame,[self.phone],ms+10),[self.phone])
