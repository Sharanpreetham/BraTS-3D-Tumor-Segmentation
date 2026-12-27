import unittest
import numpy as np
import torch
from model import UNet3D
from evaluate import calculate_dice

class SegmentationTests(unittest.TestCase):
    def test_four_channel_output_shape(self):
        torch.set_num_threads(2)
        model=UNet3D(in_channels=4,out_channels=4).eval()
        with torch.no_grad(): output=model(torch.zeros(1,4,16,16,16))
        self.assertEqual(tuple(output.shape),(1,4,16,16,16))
        self.assertTrue(torch.isfinite(output).all())
    def test_whole_tumor_overlap(self):
        self.assertAlmostEqual(calculate_dice(np.array([0,1,3]),np.array([0,2,4])),1.)
        self.assertLess(calculate_dice(np.array([1,0]),np.array([0,4])),1e-5)

if __name__=='__main__': unittest.main()
