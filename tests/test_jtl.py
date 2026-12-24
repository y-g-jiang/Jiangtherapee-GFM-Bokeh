"""Precision, optical independence and native JTL equivalence checks."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import imagecodecs
import numpy as np
from PIL import Image
import tifffile

from bokeh import jtl
from bokeh.clipping import Clipping, measured
from bokeh.lights import inverse, rear_sheet
from bokeh.matching import phone
from bokeh.render import _weight, _sheet
from bokeh.files import Photo
from bokeh.finish import Pipeline, rgb8, save_codes
from bokeh.optics import Settings
from bokeh.transport import Stats


def synthetic(path):
    # Full sensor area. Hard-limit all channels below recovery, so the two
    # decoders must agree independently of their highlight algorithms.
    y,x=np.mgrid[:96,:128]
    image=np.stack([1000+125*x,3500+225*y,1500+80*(x+y)],axis=2).astype('uint16')
    cm=(11000,-4200,-1200,-3900,12800,1900,-500,1950,5200)
    tags=[(50706,'B',4,(1,4,0,0),False),
          (50714,'H',3,(0,0,0),False),(50717,'H',3,(65535,)*3,False),
          (50721,'2i',9,tuple(n for a in cm for n in (a,10000)),False),
          (50728,'2I',3,(1,2,1,1,2,5),False)]
    tifffile.imwrite(path,image,photometric=34892,metadata=None,extratags=tags)
    return Photo(path,image.astype('f')*np.float32(1/65535),{},path)


class EvidenceTests(unittest.TestCase):
    def test_observed_sites_are_attributed_without_changing_the_inverse(self):
        y=np.zeros((80,94,3),'f')
        y[32:49,40:57]=[.6,1.,.78]
        pupil=phone(3.,.12,.25)[None,...]
        raw=inverse(y,pupil,8)
        for value in (0.,.25,1.):
            x,tag=inverse(y,pupil,8,np.full(y.shape[:2],value,'f'))
            np.testing.assert_array_equal(raw,x)
            np.testing.assert_allclose(tag,value*x,atol=1e-6)
        self.assertIsNone(measured(y*.9))
        self.assertEqual(measured(y)[35,45],255)

    def test_lamp_spreads_and_foreground_occludes_evidence(self):
        class Bank:
            preview=True
            limit=12
            src=None
            def coords(self,x,y):return 0.,0.
            def pair(self,q):return 0.,6.
            def target(self,*args):return np.stack([phone(6.,0.,0.)]*3),None
            def fitted(self,*args):return self.target()[0]
        rgb=np.full((96,100,3),.02,'f')
        rgb[48,50]=1.
        depth=np.ones(rgb.shape[:2],'f')
        cells=Clipping(measured(rgb))
        cells.split(np.zeros_like(depth))
        args=(rgb,depth,Bank(),lambda _:None,[(1.,None)],_weight)
        rear=rear_sheet(*args,cells)
        np.testing.assert_array_equal(rear,rear_sheet(*args))
        self.assertTrue(0.<cells.rear[48,54]<1.)
        self.assertLess(cells.rear[48,71],1.e-5)
        self.assertLess(rear.max(),.1)
        # All input channels in front are valid. Supersede the lamp.
        cells.near[:]=0.
        front=np.ones_like(depth)
        front[:,:50]=0.
        cells.combine(front,1.-front)
        self.assertEqual(cells.cells[48,54],0)
        self.assertGreater(cells.cells[48,46],0)
        cells=Clipping(measured(rgb))
        cells.split(depth)
        args=(rgb,depth,depth,Bank(),[(1.,None)],lambda _:None,'近层')
        flagged=_sheet(*args,cells)
        np.testing.assert_array_equal(flagged,_sheet(*args))
        self.assertTrue(0.<cells.near[48,54]<1.)
        self.assertLess(cells.near[48,71],1.e-5)


class ExportTests(unittest.TestCase):
    def test_jpeg_quality_for_optics_and_developed_pixels(self):
        import io
        from PIL import JpegImagePlugin
        with tempfile.TemporaryDirectory() as td:
            p=synthetic(Path(td)/'source.dng')
            codes=tifffile.imread(p.path)
            for kind,save in [('optical',lambda path,**kw:p.save(path,p.linear,**kw)),
                              ('developed',lambda path,**kw:save_codes(p,path,codes,**kw))]:
                path=Path(td)/(kind+'.jpeg')
                for q in (90,1,73,100):
                    if q==90:save(path)
                    else:save(path,jpeg_quality=q)
                    with Image.open(path) as im,io.BytesIO() as buf:
                        Image.new('RGB',(8,8)).save(buf,'JPEG',quality=q,subsampling=0);buf.seek(0)
                        with Image.open(buf) as ref:self.assertEqual(im.quantization,ref.quantization)
                        self.assertEqual(JpegImagePlugin.get_sampling(im),0)
                        self.assertIn('icc_profile',im.info)
                last=path.read_bytes()
                for q in (0,101,-1,3.5):
                    with self.assertRaises(ValueError):save(path,jpeg_quality=q)
                self.assertEqual(path.read_bytes(),last)

    def test_jtl_codes_are_not_gamma_corrected_twice(self):
        with tempfile.TemporaryDirectory() as td:
            p=synthetic(Path(td)/'source.dng')
            codes=np.random.default_rng(9).integers(0,65536,p.linear.shape,dtype=np.uint16)
            tif=save_codes(p,Path(td)/'export.tif',codes)
            png=save_codes(p,Path(td)/'export.png',codes)
            np.testing.assert_array_equal(tifffile.imread(tif),codes)
            np.testing.assert_array_equal(imagecodecs.png_decode(png.read_bytes()),codes)
            for file in (png,tif,save_codes(p,Path(td)/'export.jpg',codes)):
                with Image.open(file) as im:
                    self.assertIn('icc_profile',im.info)
                    self.assertEqual(im.size,(128,96))
            with self.assertRaises(ValueError):save_codes(p,p.path,codes)
            with self.assertRaises(ValueError):save_codes(p,Path(td)/'new.dng',codes)
            with self.assertRaises(ValueError):save_codes(p,tif,codes.astype('u1'))

    def test_optical_identity_dng_bypass_and_headroom(self):
        with tempfile.TemporaryDirectory() as td:
            p=synthetic(Path(td)/'input.dng')
            scene=object()
            s=Settings(strength=0)
            f=Pipeline(p)
            value=f.optics(scene,s,0,lambda _:None)
            np.testing.assert_array_equal(f.bounded(value,0),p.linear)
            highlight=np.ones_like(p.linear)*[2.,1.,.5]
            with patch('bokeh.finish.render',return_value=(highlight,Stats(measured_n=2.))) as r:
                with patch.object(p,'save') as save,patch.object(f.studio,'develop') as dev:
                    f.save(Path(td)/'out.dng',scene,Settings(),jtl.Look(),lambda _:None)
                    dev.assert_not_called()
                    np.testing.assert_array_equal(save.call_args.args[1][0,0],[1.,.5,.25])
                second=f.optics(scene,Settings(),0,lambda _:None)
                self.assertEqual(second.light.max(),2.)
                self.assertEqual(r.call_count,1)
                f.optics(scene,Settings(focus=.9),0,lambda _:None)
                self.assertEqual(r.call_count,2)

    def test_only_reuse_export_while_optics_and_look_match(self):
        with tempfile.TemporaryDirectory() as td:
            p=synthetic(Path(td)/'input.dng')
            flow=Pipeline(p)
            scene=object()
            with patch('bokeh.finish.render',return_value=(p.linear,Stats())) as render, \
                    patch.object(flow.studio,'develop',return_value=(rgb8(p.linear).astype('u2'),)) as dev:
                def export(s,look):
                    flow.save(Path(td)/'out.tif',scene,s,look,lambda _:None)
                export(Settings(),jtl.Look())
                export(Settings(),jtl.Look())
                self.assertEqual(dev.call_count,1)
                export(Settings(),jtl.Look(strength=27))
                self.assertEqual(render.call_count,1)
                self.assertEqual(dev.call_count,2)
                export(Settings(focus=.9),jtl.Look(strength=27))
                self.assertEqual(render.call_count,2)
                self.assertEqual(dev.call_count,3)

    def test_look_ranges(self):
        for invalid in [dict(target='unknown'),dict(compensation=301),dict(shoulder=102),dict(strength=-1)]:
            with self.assertRaises(ValueError):jtl.Look(**invalid)


@unittest.skipUnless(jtl.available(),'local JTL sources not configured')
class NativeTests(unittest.TestCase):
    def test_native_sensor_evidence(self):
        engine,_=jtl.native()
        a=np.linspace(.92,1.04,768,dtype='f').reshape(16,16,3)
        np.testing.assert_array_equal(measured(a),engine.linear_dng.capture.loss(a).max(2))

    def test_m9_factory_response_before_relighting(self):
        engine,_=jtl.native()
        with tempfile.TemporaryDirectory() as td,patch.object(engine.m9.sp,'ROOT',Path(td)):
            p=Photo(Path('gray.png'),np.full((96,128,3),.18,'f'),{})
            studio=jtl.Studio(p)
            codes,ev,*_=studio.develop(p.linear,p.linear,
                jtl.Look(strength=0,auto_gain=False,chroma=0,shoulder=0))
            self.assertEqual(ev,0)
            cam=studio.meters['m9'].camera
            self.assertEqual(cam.profiles['target'],engine.m9.sp.FACTORY_SHA256)
            self.assertEqual(tuple(cam.auto),(35734,16384,17296))
            self.assertTrue(np.all(rgb8(codes)==[146,152,144]))

    def test_m10r_reference_body_before_relighting(self):
        engine,_=jtl.native()
        with tempfile.TemporaryDirectory() as td,patch.object(engine.m9.sp,'ROOT',Path(td)):
            p=Photo(Path('gray.png'),np.full((96,128,3),.18,'f'),{})
            studio=jtl.Studio(p)
            codes,ev,*_=studio.develop(p.linear,p.linear,
                jtl.Look(target='m10r',strength=0,auto_gain=False,chroma=0,shoulder=0))
            self.assertEqual(ev,0)
            cam=studio.meters['m10r'].camera
            self.assertEqual(tuple(cam.auto),(949,256,374))
            self.assertTrue(np.all(rgb8(codes)==[165,166,170]))
            self.assertEqual(cam.profiles['target'],
                '3f6f5f5db53d1476e95d6c15de513ecf3af35a1b774e573ae61f104c58fad89f')

    def test_m9_wb_only_uses_second_pass_and_ae_stays_on_corrected_photo(self):
        engine,_=jtl.native()
        with tempfile.TemporaryDirectory() as td,patch.object(engine.m9.sp,'ROOT',Path(td)):
            p=synthetic(Path(td)/'input.dng')
            base=jtl.Studio(p).meter('m9',p.linear,lambda _:None)
            uncorrected=np.full((96,128,3),.18,'f')
            studio=jtl.Studio(p)
            with patch('bokeh.jtl._wb_master',return_value=uncorrected) as wb:
                manual=studio.meter('m9',p.linear,lambda _:None,False)
                meter=studio.meter('m9',p.linear,lambda _:None)
                self.assertIs(meter.camera,manual.camera)
                wb.assert_called_once()
            self.assertEqual(meter.ev,base.ev)
            self.assertEqual(meter.camera.auto,(35734,16384,17296))
            self.assertNotEqual(meter.camera.samples,base.camera.samples)
            self.assertIsNone(manual.ev)

    def test_reference_m9_and_reference_after_source_wb_change(self):
        engine,_=jtl.native()
        with tempfile.TemporaryDirectory() as td:
            dst=Path(td)
            p=synthetic(dst/'input.dng')
            studio=jtl.Studio(p)
            a,ev,*_=studio.develop(p.linear,p.linear,jtl.Look())
            # Reference takes the real JTL file reader, AWB and export path.
            reference=engine.Engine()
            source=engine.load(p.path,spectral=True)
            grade=engine.darkroom.Grade(target='m9',grain=0,shoulder=50)
            # The independent engine defaults to D65 scaling. Compare at
            # identical spectral response with no change to JTL on disk.
            with patch.object(engine.m9.sp,'m9_response',engine.m9.sp.factory_ssf):
                ae=reference.auto_exposure(source,grade=grade)
            self.assertEqual(a.shape,p.linear.shape)
            self.assertEqual(ev,ae.ev)
            self.assertEqual(studio.meters['m9'].camera.auto,source.record['m9'].auto)
            self.assertEqual(studio.meters['m9'].camera.samples,source.record['m9'].samples)
            engine.render_full(reference,source,replace(grade,ev=ae.ev),None,dst/'ref.tif',
                               lambda *_:None,lambda:False)
            np.testing.assert_array_equal(a,tifffile.imread(dst/'ref.tif'))
            with tifffile.TiffFile(p.path,mode='r+') as doc:
                doc.pages[0].tags[50728].overwrite((1,8,1,1,10,1))
            other=jtl.Studio(p)
            b,ev2,*_=other.develop(p.linear,p.linear,jtl.Look())
            np.testing.assert_array_equal(a,b)
            self.assertEqual(ev,ev2)
            self.assertEqual(studio.meters['m9'].camera.samples,other.meters['m9'].camera.samples)

    def test_source_meter_is_locked_and_strength_zero_retains_m9(self):
        engine,_=jtl.native()
        with tempfile.TemporaryDirectory() as td:
            p=synthetic(Path(td)/'input.dng')
            f=Pipeline(p)
            scene=object()
            look=jtl.Look(chroma=0,strength=0,shoulder=0)
            src=p.linear
            view,_,_,_,before=f.preview(scene,Settings(strength=0),look,lambda _:None)
            np.testing.assert_array_equal(before,view)
            meter=f.studio.meters['m9']
            working=engine.sensor.to_working(src,meter.matrix,None,lambda:False)
            signal=meter.camera.response(np.maximum(working,0)*np.float32(2**(meter.ev/100)))
            reference=engine.codes16(engine.m9.develop(signal,meter.camera.auto))
            np.testing.assert_array_equal(view,rgb8(reference))
            changed,ev,*_=f.studio.develop(src*.3,src,replace(look,compensation=-10))
            self.assertIs(f.studio.meters['m9'],meter)
            self.assertEqual(ev,max(-300,meter.ev-10))
            self.assertFalse(np.array_equal(reference,changed))

    def test_rgb_never_uses_raw_or_capture_wb(self):
        image=np.full((85,61,3),.15,'f')
        p=Photo(Path('memory.jpg'),image,{})
        f=jtl.Studio(p)
        with patch.object(p,'display',side_effect=AssertionError('must not re-encode')):
            a,*_=f.develop(image,image,jtl.Look('vivid',strength=0,chroma=0))
        self.assertIsNone(f.meters['vivid'].matrix)
        self.assertIsNone(f.meters['vivid'].camera)
        self.assertEqual(a.dtype,np.uint16)
        self.assertEqual(a.shape,image.shape)
