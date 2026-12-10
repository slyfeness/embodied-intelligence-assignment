import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from paper_course.curriculum import Curriculum

CFG=json.loads(Path("paper_course/configs/provisional.json").read_text())
REF=Path("vendor/rapid/mini_gym/envs/base/curriculum.py")
s=importlib.util.spec_from_file_location("rapid_curriculum",REF)
rapid=importlib.util.module_from_spec(s)
s.loader.exec_module(rapid)


class CourseTests(unittest.TestCase):
    def test_support_sampling_and_edges(self):
        for method,expected in (("A",144),("B",16),("G",16),("G-R",16)):
            cur=Curriculum(CFG,method)
            state=cur.initial()
            p=np.asarray(cur.distribution(state.weights))
            self.assertEqual(np.count_nonzero(p),expected)
            np.testing.assert_allclose(p.sum(),1.)
            cdf=cur.cdf(state.weights)
            rng=jax.random.split(jax.random.PRNGKey(4),4096)
            ids,v=jax.jit(jax.vmap(cur.sample,in_axes=(0,None)))(rng,cdf)
            n=np.asarray(ids)
            v=np.asarray(v)
            lo=-3+np.stack([n//12,n%12],-1)*.5
            self.assertTrue((v>=lo).all() and (v<lo+.5).all())
            self.assertTrue((p[n]>0).all())
            # Off-center values must exist in every sampled dimension.
            self.assertTrue(np.any(np.abs(v-lo-.25)>0.1))

    def test_reference_duplicate_overlap_strict_and_saturation(self):
        g=Curriculum(CFG,"G")
        state=g.initial()
        ref=rapid.RewardThresholdCurriculum(9001,x=(-2.75,2.75,12),yaw=(-2.75,2.75,12))
        ref.weights=np.asarray(state.weights,dtype=np.float64).copy()
        rng=np.random.default_rng(9001)
        seen=np.zeros(144,dtype=np.int64)
        for j in range(35):
            if j==0:
                idx=np.array([0,0,1,1,13,48,48,49])
                v=np.array([.91,.95,.82,.8,.81,1.,1.,1.],dtype=np.float32)
                y=np.array([.62,.9,.82,.7,.5,.93,.92,.9],dtype=np.float32)
            else:
                idx=rng.integers(0,144,100)
                v=rng.random(100,dtype=np.float32)
                y=rng.random(100,dtype=np.float32)
            score=np.stack([v,y],1)
            ref.update(idx,v,y,np.float32(.8),np.float32(.5),local_range=.5)
            state=g.update(state,g.counts(idx,score,np.ones(len(idx),bool),idx,np.zeros(len(idx),bool)))
            np.testing.assert_allclose(state.weights,ref.weights,rtol=0,atol=3e-7)
            seen+=np.bincount(idx,minlength=144)
        np.testing.assert_array_equal(state.exposure,seen)

    def test_box_single_dimension_and_ignored_pieces(self):
        b=Curriculum(CFG,"B")
        s=b.initial()
        bins=jnp.array([0,35,143])
        event=jnp.array([True,True,False])
        y=b.update(s,b.counts(bins,jnp.array([[.95,.3],[.8,.9],[1.,1.]]),event,bins,jnp.array([False,False,True])))
        self.assertGreater(float(y.weights[0]),0)
        self.assertEqual(float(y.weights[11]),0)
        self.assertEqual(float(y.weights[12]),0)
        self.assertGreater(float(y.weights[12+11]),0)
        self.assertGreater(float(y.weights[12+10]),0)
        bad=b.update(y,b.counts(bins,jnp.zeros((3,2)),jnp.zeros(3,dtype=bool),bins,jnp.zeros(3,dtype=bool)))
        np.testing.assert_array_equal(y.weights,bad.weights)

    def test_four_way_jit_aggregation_and_restore(self):
        self.assertEqual(jax.local_device_count(),4)
        cur=Curriculum(CFG,"G")
        s=cur.initial()
        ids=jnp.array([[0,13,0],[1,13,12],[144-1,31,22],[22,10,12]])
        scores=jnp.ones((*ids.shape,2))
        mask=jnp.ones(ids.shape,dtype=bool)
        stop=jnp.zeros_like(mask)
        def fn(i,v,m,b):
            x=cur.counts(i,v,m,i,b)
            return cur.update(s,jax.lax.psum(x,"cards"))
        many=jax.pmap(fn,axis_name="cards")(ids,scores,mask,stop)
        one=cur.update(s,cur.counts(ids.ravel(),scores.reshape(-1,2),mask.ravel(),ids.ravel(),stop.ravel()))
        for x,y in zip(many,one,strict=True):
            np.testing.assert_array_equal(x,np.broadcast_to(y,x.shape))
        with tempfile.TemporaryDirectory(dir="paper_course/data") as td:
            path=Path(td)/"course.npz"
            cur.save(path,one)
            recovered=cur.load(path)
            for x,y in zip(one,recovered,strict=True):
                np.testing.assert_array_equal(x,y)


if __name__=="__main__":
    unittest.main()
