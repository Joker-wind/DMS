import unittest
import cv2
import numpy as np
from app import crop_face,decode_heatmaps,approximate_pose


class GeometryTests(unittest.TestCase):
    def test_crop_padding_and_coordinate_restore(self):
        image=np.zeros((100,100,3),np.uint8)
        crop,t=crop_face(image,[-10,-10,70,70])
        self.assertEqual(crop.shape,(256,256,3))
        heat=np.zeros((98,64,64),np.float32);heat[:,32,32]=1
        p=decode_heatmaps(heat,t)
        np.testing.assert_allclose(p,np.tile([30,30],(98,1)),atol=.01)

    def test_invalid_heatmaps_rejected(self):
        with self.assertRaises(ValueError):
            decode_heatmaps(np.full((98,64,64),np.nan),{'side':100,'left':0,'top':0})

    def test_pose_recovers_synthetic_projection(self):
        model=np.array([[0,0,0],[0,330,-65],[-225,-170,-135],[225,-170,-135],[-150,150,-125],[150,150,-125]],float)
        k=np.array([[640,0,320],[0,640,240],[0,0,1]],float)
        uv,_=cv2.projectPoints(model,np.array([.1,-.15,.05]),np.array([0.,0.,1600.]),k,np.zeros(4))
        p=np.zeros((98,2));p[[54,16,60,72,76,82]]=uv[:,0,:]
        result=approximate_pose(p,640,480)
        self.assertIsNotNone(result)
        self.assertLess(result['reprojection_error_px'],.001)
        self.assertFalse(result['calibrated'])


if __name__=='__main__':unittest.main()
