import unittest
import numpy as np
from bokeh.support import project,SensorSet
from bokeh.emitter import intervals,Lamp,grid


class SupportTests(unittest.TestCase):
    def test_identified(self):
        y=np.array([.4,.2])
        T=np.array([[.3,.7],[.9,.1]])
        res=project(np.zeros(2),[SensorSet(np.eye(2),T,y,y)])
        np.testing.assert_allclose(res.image,T@y,atol=1.e-8)
        self.assertAlmostEqual(res.gain,(T@y)@(T@y))

    def test_contradiction(self):
        A=np.array([[1.],[1.]])
        res=project([0.],[SensorSet(A,np.eye(1),[0.,1.],[.1,1.])])
        self.assertEqual(res.status,'no consistent model')

    def test_incompatible_pupils(self):
        # y=0.5 can mean a source of unit or half strength.
        fam=[SensorSet([[v]],[[1.]],[.5],[.5]) for v in (.5,1.)]
        self.assertAlmostEqual(project([.75],fam).gain,0.)
        self.assertAlmostEqual(project([0.],fam).gain,.25)
        self.assertAlmostEqual(project([2.],fam).gain,1.)

    def test_clipping_unbounded(self):
        lo,hi=intervals([1.],.01)
        f=SensorSet([[1.]],[[1.]],lo,hi)
        # No finite upper bound. No reduction is defensible.
        self.assertEqual(project([3.],[f]).gain,0.)
        self.assertGreater(project([0.],[f]).gain,.95)

    def test_ambiguity(self):
        # Same observed sum, very different target images.
        f=SensorSet([[1.,1.]],np.eye(2),1.,1.)
        r=project([0.,0.],[f])
        np.testing.assert_allclose(r.image,[.5,.5],atol=1.e-7)
        self.assertAlmostEqual(r.ambiguity,.5**.5,places=6)
        self.assertAlmostEqual(r.gain,.5)

    def test_many_candidates(self):
        rng=np.random.default_rng(42)
        for i in range(25):
            y=rng.uniform(.2,.85,18)
            w=rng.uniform(0.,1.,18)
            w[0]=0
            b=rng.uniform(0.,.35,18)
            f=[];zs=[]
            for j in range(4):
                A=rng.uniform(.8,1.,18)
                T=rng.uniform(0.,.1,(18,18))
                f.append(SensorSet(np.diag(A),T,y-.12,y+.12))
                zs.append((rng.uniform(y-.12,y+.12,(100,18))/A)@T.T)
            res=project(b,f,w,steps=5)
            z=np.vstack(zs)
            gains=((z-b)**2-(z-res.image)**2)@w
            self.assertGreaterEqual(gains.min()+1.e-8,res.gain)
            self.assertLessEqual(res.gain,res.upper+1.e-7)
            self.assertEqual(res.image[0],b[0])

    def test_full_size_operator(self):
        L=Lamp(5,9,grid(1))
        k=np.zeros((5,5))
        k[1,1]=1.
        out=L.operator(k,9)
        self.assertEqual(np.unravel_index(out[:,1].argmax(),(9,9)),(3,2))


if __name__=='__main__':unittest.main()
