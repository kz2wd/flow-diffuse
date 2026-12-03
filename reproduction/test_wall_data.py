# Test reflected wall pairing, source isolation, and model-ready shapes without DNS.
import unittest
import numpy as np
from reproduction.wall_data import load_wall_split, PAPER_DEPTHS


class RecordingArray:
    def __init__(self, values):
        self.values, self.shape, self.reads = values, values.shape, []

    def __getitem__(self, index):
        self.reads.append(index)
        return self.values[index]


class WallDataTest(unittest.TestCase):
    def setUp(self):
        self.y = [0, .07, .3, 1., 1.7, 1.93, 2.]
        self.a = np.arange(4*5*3*7*4,dtype=np.float32).reshape(4,5,3,7,4)

    def test_both_views_share_one_read_and_keep_pressure_scalar(self):
        src = RecordingArray(self.a)
        ds = load_wall_split(src,self.y,range(1,4,2),(1,3),split='train',workers=1)
        self.assertEqual(len(src.reads), 2)
        self.assertEqual([r[0] for r in src.reads], [1,3])
        self.assertEqual(len(ds),4)
        for i,(snap,wall) in enumerate([(1,'lower'),(1,'upper'),(3,'lower'),(3,'upper')]):
            sample=ds[i]; upper=wall=='upper'
            self.assertEqual((sample['snapshot'],sample['wall']),(snap,wall))
            iy = 6 if upper else 0
            np.testing.assert_array_equal(sample['pressure'],self.a[snap,3:4,:,iy:iy+1,:])
            expected=self.a[snap,:3][:,:, [5,3] if upper else [1,3],:].copy()
            if upper: expected[1] *= -1
            np.testing.assert_array_equal(sample['velocity'],expected)
        np.testing.assert_array_equal(ds.distance,[.07,1.])

    def test_validation_stays_fixed_and_plane_models_get_2d_output(self):
        src=RecordingArray(self.a+500)
        ds=load_wall_split(src,self.y,range(2,3),(1,),split='validation',workers=2)
        self.assertEqual(len(ds),1)
        self.assertEqual(ds[0]['wall'],'lower')
        np.testing.assert_array_equal(ds[0]['velocity'],(self.a+500)[2,:3,:,1,:])
        self.assertEqual(PAPER_DEPTHS['parikh_far'],(30,))
        self.assertEqual(len(PAPER_DEPTHS['half_channel']),65)

    def test_local_zarr_and_pytorch_collation(self):
        import zarr
        from torch.utils.data import DataLoader
        src=zarr.array(self.a, chunks=(1,5,3,7,4))
        ds=load_wall_split(src,self.y,range(1,3),(1,),split='train',workers=2)
        batch=next(iter(DataLoader(ds,batch_size=4)))
        self.assertEqual(tuple(batch['pressure'].shape),(4,1,3,4))
        self.assertEqual(tuple(batch['velocity'].shape),(4,3,3,4))
        self.assertEqual(batch['snapshot'].tolist(),[1,1,2,2])
        self.assertEqual(batch['wall'],['lower','upper','lower','upper'])
        np.testing.assert_array_equal(batch['velocity'][1,1],-self.a[1,1,:,5,:])

    def test_rejects_bad_geometry_or_split_before_reading(self):
        src=RecordingArray(self.a)
        for y,idx,depth,split in [([0,.07,.3,1,1.7,1.92,2],range(1,2),(1,),'train'),
                                  (self.y,range(3,5),(1,),'train'),(self.y,range(1,2),(4,),'train'),
                                  (self.y,range(1,2),(1,),'test')]:
            with self.assertRaises(ValueError):
                load_wall_split(src,y,idx,depth,split=split)
        self.assertEqual(src.reads, [])
