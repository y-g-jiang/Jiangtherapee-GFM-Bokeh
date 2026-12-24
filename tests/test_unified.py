"""Regression cases for the shared SHARP, FullE and JTL front end."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import tifffile as tf
from bokeh import adobe_input as adc, jtl, large35
from bokeh.files import Photo


class UnifiedInput(unittest.TestCase):
    def test_only_radial_opcode_removed_on_private_mosaic(self):
        def op(code,payload):
            return struct.pack('>4I',code,0x1030000,0,len(payload))+payload
        warp=op(1,b'geometry')
        radial=op(3,bytes(56))
        other=op(9,b'gain')
        data=struct.pack('>I',3)+warp+radial+other
        expected=struct.pack('>I',2)+warp+other
        self.assertEqual(adc.without_vignette(data),expected)
        self.assertIsNone(adc.without_vignette(expected))
        self.assertEqual(adc.without_vignette(struct.pack('>I',1)+radial),bytes(4))
        with self.assertRaises(ValueError):adc.without_vignette(data[:-1])
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            source=folder/'raw.dng'
            pixels=np.arange(96*128,dtype='u2').reshape(96,128)
            tf.imwrite(source,pixels,photometric=32803,metadata=None,
                       extratags=[(51022,7,len(data),data,False)])
            original=source.read_bytes()
            scratch=folder/'scratch'
            scratch.mkdir()
            private=adc.wb_mosaic(source,scratch)
            self.assertEqual(source.read_bytes(),original)
            with tf.TiffFile(private) as doc:
                self.assertEqual(doc.pages[0].tags[51022].value,expected)
                np.testing.assert_array_equal(doc.pages[0].asarray(),pixels)
            self.assertIsNone(adc.wb_mosaic(private,folder))

    def test_nikon_mosaic_private_copy(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)
            a=np.arange(96*128,dtype='u2').reshape(96,128)
            for i,(make,level,expected) in enumerate([
                    ('NIKON CORPORATION',16383,15892),('Nikon',15311,15892),
                    ('NIKON',4095,3973),('NIKON',8191,7946),('Canon',16383,16383),
                    ('NIKON',65535,65535),('NIKON',15892,15892)]):
                path=base/(str(i)+'.dng')
                tags=[(271,'s',0,make,False),(50717,'I',1,level,False),(50714,'H',1,400,False)]
                tf.imwrite(path,a,photometric=32803,metadata=None,extratags=tags)
                before=path.read_bytes()
                result=adc.calibrate_mosaic(path,base/('tmp'+str(i)))
                self.assertEqual(before,path.read_bytes())
                self.assertEqual(path==result,level==expected)
                with tf.TiffFile(result) as doc:
                    _,raw=adc.main_page(doc)
                    self.assertEqual(raw.tags[50717].value,expected)
                    self.assertEqual(raw.tags[50714].value,400)
                    np.testing.assert_array_equal(raw.asarray(),a)

    def test_native_adobe_linear_never_reconverts_or_reinterprets_white(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'linear.dng'
            a=np.full((24,32,3),16383,'u2')
            tf.imwrite(path,a,photometric=34892,metadata=None,software='Adobe DNG Converter 18',
                       extratags=[(271,'s',0,'NIKON',False),(50717,'H',3,(65535,)*3,False)])
            self.assertEqual(adc.inspect(path),'direct')
            self.assertEqual(adc.linear(path,path.parent,exe=Path('absent'),layout=True),path)
            self.assertEqual(adc.calibrate_mosaic(path,path.parent/'private'),path)
            with tf.TiffFile(path) as doc:
                image,_,_,white=adc.samples(*adc.main_image(doc))
                np.testing.assert_array_equal(white,[65535]*3)
                np.testing.assert_allclose(image,16383/65535)

    def test_large_cache_is_keyed_on_input_and_not_relight(self):
        session=large35.Session(None)
        with patch.object(large35,'run_model',return_value=(None,None,{})) as worker, \
             patch.object(large35,'relight'):
            look=jtl.Look()
            for opts in ({},{'strength':0},{'auto_gain':False},{'auto_gain':False,'compensation':12},
                         {'target':'m10r'}):
                session.render(replace(look,**opts),lambda _:None)
            self.assertEqual(worker.call_count,4)

    @unittest.skipUnless(jtl.available(),'local JTL sources not configured')
    def test_raw_proxy_resizes_before_transform(self):
        engine,_=jtl.native()
        a=np.random.default_rng(782).random((229,1949,3),dtype='f')
        m=np.array([[1.31,-.22,-.09],[-.3,1.5,-.2],[.11,-.62,1.51]],'f')
        p=Photo(Path('probe.dng'),a,{},Path('probe.dng'))
        proxy,full=jtl._photo(engine,p,a,m,spectral=True,missing=None)
        reference=engine.sensor.to_working(engine.fit_edge(a,1600),m,None,lambda:False)
        np.testing.assert_array_equal(proxy.preview_master,reference)
        np.testing.assert_array_equal(full,engine.sensor.to_working(a,m,None,lambda:False))
