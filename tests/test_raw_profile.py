"""Calibration must follow the source file even after Adobe repackaging."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile as tf

from bokeh import adobe_input as adc, files, jtl, large35, raw_profile as rp


CM = np.array([[.85,-.19,-.13],[-.4,1.36,.02],[-.06,.33,.40]])
OTHER = np.array([[1.07,-.47,-.12],[-.41,1.24,.19],[-.03,.18,.55]])
CAL = np.diag([1.08,1.,.95])


def rat(matrix):
    return tuple(q for v in matrix.flat for q in (int(round(v*10000)),10000))


def matrix(code, data):
    return (code,'2i',9,rat(data),False)


def neutral(n=(1,2,1,1,2,5)):
    return (50728,'2I',3,n,False)


def lamp(slot, value):
    return (50777+slot,'H',1,value,False)


def write(path, tags, linear=False, sub=False):
    image = np.full((64,96,3) if linear else (64,96), 12345, np.uint16)
    opts = dict(photometric=34892 if linear else 32803, metadata=None)
    if sub:
        with tf.TiffWriter(path) as d:
            d.write(np.zeros((4,8,3),'u1'),photometric='rgb',subifds=1,subfiletype=1,
                    metadata=None,extratags=[neutral()])
            d.write(image,extratags=tags,**opts)
    else:
        tf.imwrite(path,image,extratags=tags,software='Adobe DNG Converter 18' if linear else 'Phone',**opts)


def alternate(path, name='Embedded', endian='<' ):
    # Additional DNG camera profiles have their own byte order and offset base.
    with tf.TiffFile(path,mode='r+') as t:
        offset=path.stat().st_size
        t.pages[0].tags[50933].overwrite(offset)
    name=name.encode()+b'\0'
    base=8+2+12*3+4
    with path.open('ab') as f:
        def pack(fmt,*args):return struct.pack(endian+fmt,*args)
        f.write((b'II' if endian=='<' else b'MM')+pack('HIH',0x4352,8,3))
        f.write(pack('HHII',50721,10,9,base))
        f.write(pack('HHIHH',50778,3,1,21,0))
        f.write(pack('HHII',50936,2,len(name),base+72))
        f.write(pack('I',0)+pack('18i',*rat(CM))+name)


class OriginalColor(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.src=Path(td.name)/'capture.dng'
        self.adobe=Path(td.name)/'linear.dng'
        self.adc_tags=[matrix(50721,OTHER),lamp(1,21),matrix(50964,np.eye(3)),
                       (50932,'s',0,'com.adobe',False),neutral((1,3,1,1,1,3)),
                       (50730,'2i',1,(1,2),False)]
        write(self.adobe,self.adc_tags,linear=True)

    def resolve(self,src=None):
        with tf.TiffFile(self.adobe) as t:
            return rp.resolve(src or self.src,self.adobe,*adc.main_image(t))

    def test_subifd_calibration_lamp_order_no_adobe_forward_or_signature(self):
        write(self.src,[matrix(50721,CM),matrix(50723,CAL),lamp(1,21),
                        matrix(50722,OTHER),lamp(2,17)],sub=True)
        p=self.resolve()
        self.assertEqual(p.source,'raw')
        self.assertNotIn(50964,p.tags)
        self.assertNotIn(50932,p.tags)
        np.testing.assert_array_equal(p.fixed,rp.linear_basis(CAL@CM)*np.float32(2**.5))
        np.testing.assert_allclose(rp.values(p.tags,50728),[.5,1,.4])
        np.testing.assert_array_equal(p.display,rp.working_matrix(p.tags)[0])
        self.assertFalse(np.array_equal(p.display,self.resolve(self.adobe).display))

    def test_spectral_no_capture_balance_and_bad_optional_forward(self):
        for n in ((1,5,1,1,3,4),(2,3,1,1,1,4)):
            write(self.src,[matrix(50721,CM),lamp(1,21),neutral(n),matrix(50964,np.zeros((3,3)))])
            p=self.resolve()
            self.assertNotIn(50964,p.tags)
            self.assertEqual(p.source,'raw')
            np.testing.assert_array_equal(p.fixed,rp.linear_basis(CM)*np.float32(2**.5))
            self.assertIsNotNone(p.display)
            if n[0]==2:  # Valid positive ratios, but an impossible scene white with this CM.
                np.testing.assert_allclose(rp.values(p.tags,50728),[1/3,1,1/3])

    def test_partial_bad_slot_keeps_native_second_and_roundtrips(self):
        write(self.src,[matrix(50721,np.zeros((3,3))),lamp(1,21),
                        matrix(50722,CM),matrix(50724,CAL),lamp(2,17),neutral()])
        p=self.resolve()
        self.assertEqual(p.source,'raw')
        self.assertNotIn(50721,p.tags)
        with tf.TiffFile(self.adobe) as t: before=t.pages[0].asarray()
        files.install_profile(self.adobe,p)
        new=self.resolve(self.adobe)
        self.assertEqual(new.source,'embedded')
        np.testing.assert_array_equal(new.fixed,p.fixed)
        np.testing.assert_array_equal(new.display,p.display)
        with tf.TiffFile(self.adobe) as t:
            np.testing.assert_array_equal(t.pages[0].asarray(),before)
            self.assertEqual(t.pages[0].tags[50778].value,17)
            self.assertNotIn(50964,t.pages[0].tags)

    def test_adc_if_invalid_missing_or_non_tiff(self):
        for codes in ([],[matrix(50721,np.zeros((3,3)))],[(50721,'2i',9,(1,0)*9,False)]):
            write(self.src,codes)
            self.assertEqual(self.resolve().source,'adc')
            np.testing.assert_array_equal(self.resolve().fixed,self.resolve(self.adobe).fixed)
        self.src.write_bytes(b'not TIFF')
        self.assertEqual(self.resolve().source,'adc')

    def test_embedded_dcp_both_endians_not_an_arbitrary_adobe_look(self):
        for name,endian,expected in (('Embedded','<','embedded'),('Embedded','>','embedded'),
                                     ('Adobe Standard','<','adc')):
            write(self.adobe,self.adc_tags+[(50933,'I',1,0,False),matrix(50723,CAL)],linear=True)
            alternate(self.adobe,name,endian)
            p=self.resolve(self.adobe)
            self.assertEqual(p.source,expected)
            if expected=='embedded':
                np.testing.assert_array_equal(p.fixed,rp.linear_basis(CAL@CM)*np.float32(2**.5))
                self.assertNotIn(50964,p.tags)
            write(self.src,[matrix(50721,OTHER),neutral()])
            self.assertEqual(self.resolve().source,'raw')

    def test_spectral_mode_works_without_any_capture_white(self):
        write(self.adobe,[matrix(50721,OTHER)],linear=True)
        write(self.src,[matrix(50721,CM)])
        p=self.resolve()
        self.assertEqual(p.source,'raw')
        np.testing.assert_array_equal(p.matrix(True),rp.linear_basis(CM))
        with self.assertRaisesRegex(ValueError,'白平衡'):p.matrix(False)

    def test_signature_and_analog_balance_follow_the_source(self):
        for name in ('factory','mismatch'):
            write(self.src,[matrix(50721,CM),matrix(50723,CAL),neutral(),
                            (50727,'2I',3,(1,1,1,1,9,10),False),
                            (50931,'s',0,'factory',False),(50932,'s',0,name,False)])
            basis=np.diag([1.,1.,.9])@(CAL if name=='factory' else np.eye(3))@CM
            np.testing.assert_array_equal(self.resolve().fixed,rp.linear_basis(basis)*np.float32(2**.5))

    def test_invalid_extra_profile_offset(self):
        write(self.adobe,self.adc_tags+[(50933,'I',1,0x7fffffff,False)],linear=True)
        self.assertEqual(self.resolve(self.adobe).source,'adc')

    def test_no_profile_fails_rather_than_guess(self):
        write(self.adobe,[neutral()],linear=True)
        with self.assertRaisesRegex(ValueError,'ADC'):
            self.resolve()

    def test_photo_uses_one_detached_profile_including_35mm(self):
        write(self.src,[matrix(50721,CM),neutral()])
        with patch.object(files,'adobe',return_value=self.adobe):
            photo=files.load(self.src)
        self.addCleanup(photo.workspace.cleanup)
        self.src.unlink()
        self.adobe.unlink()
        cropped=large35.crop35(photo,23)
        self.assertIs(cropped.profile,photo.profile)
        self.assertIs(jtl._basis(cropped,True),photo.profile.fixed)
        self.assertIs(jtl._basis(cropped,False),photo.matrix)
        np.testing.assert_array_equal(jtl._basis(cropped,True,m9=True),
                                      rp.fixed_matrix(photo.profile.tags,baseline=False))
        self.assertIs(jtl._basis(cropped,True),photo.profile.fixed)
        self.assertEqual(photo.info['matrix_source'],'raw')

    @unittest.skipUnless(jtl.available(),'local JTL sources not configured')
    def test_standalone_and_both_fronts_agree(self):
        engine,_=jtl.native()
        self.assertEqual(Path(rp.__file__).read_text(encoding='utf8'),
                         Path(engine.raw_profile.__file__).read_text(encoding='utf8'))
        write(self.src,[matrix(50721,CM),neutral()])
        profile=self.resolve()
        with patch.object(engine.adobe_input,'linear',return_value=self.adobe), \
                patch.object(engine.adobe_input,'converter',return_value=self.adobe):
            for spectral in (True,False):
                info={}
                engine.adobe_pixels(self.src,True,lambda:False,None,info,1600,True,spectral)
                self.assertEqual(info['matrix_source'],'raw')
                np.testing.assert_array_equal(profile.matrix(spectral),info['camera'][1])
