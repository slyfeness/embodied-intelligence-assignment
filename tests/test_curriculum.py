"""Behavior expected by the course specification."""
import unittest

import jax.numpy as jnp
import numpy as np
from jax import random
from curriculum.method import fixed, initial, sample, update, load_state, save_state
from pathlib import Path
import tempfile


class CourseTest(unittest.TestCase):
    def assert_cells(self, result, expected):
        got={tuple(i) for i in np.argwhere(np.asarray(result))}
        self.assertEqual(got,set(expected))

    def test_initial_and_fixed(self):
        self.assert_cells(initial(),[(2,2),(2,3),(3,2),(3,3)])
        self.assertEqual(int(fixed(249,1000).sum()),4)
        self.assertEqual(int(fixed(250,1000).sum()),16)
        self.assertEqual(int(fixed(500,1000).sum()),36)

    def test_grid_opens_orthogonal_only(self):
        result=update(initial(),"G",jnp.array([[2,2]]),jnp.array([[.8,.8]]),jnp.array([True]),.8)
        self.assert_cells(result,[(2,2),(2,3),(3,2),(3,3),(1,2),(2,1)])
        edge=jnp.zeros((6,6),bool).at[0,0].set(True)
        result=update(edge,"G",jnp.array([[0,0]]),jnp.array([[1.,1.]]),jnp.array([True]),.8)
        self.assert_cells(result,[(0,0),(0,1),(1,0)])

    def test_box_individual_threshold(self):
        result=update(initial(),"B",jnp.array([[2,2]]),jnp.array([[.9,.7]]),jnp.array([True]),.8)
        self.assert_cells(result,[(i,j) for i in (1,2,3) for j in (2,3)])

    def test_failures_and_padding_cannot_open(self):
        for kind in ("B","G"):
            result=update(initial(),kind,jnp.array([[2,2],[2,3]]),jnp.array([[1.,1.],[.7,.1]]),
                          jnp.array([False,True]),.8)
            np.testing.assert_array_equal(result,initial())

    def test_sample_open_cells_and_bounds(self):
        command,cells=sample(initial(),random.split(random.PRNGKey(502),4000),1.5,1.2)
        self.assertTrue(np.all(np.asarray(command[:,1])==0))
        self.assertTrue(np.all(np.abs(command[:,0])<=.5))
        self.assertTrue(np.all(np.abs(command[:,2])<=.4))
        self.assertEqual({tuple(q) for q in np.asarray(cells)},{(2,2),(2,3),(3,2),(3,3)})

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"state.json"
            frozen=update(initial(),"G",jnp.array([[2,2]]),jnp.array([[.9,.9]]),jnp.array([True]),.8)
            save_state(path,frozen,27,"G",(1.5,1.2),.8)
            state=load_state(path)
            self.assertEqual((state["iterations"],state["method"],state["bounds"],state["threshold"]),(27,"G",[1.5,1.2],.8))
            np.testing.assert_array_equal(state["mask"],frozen)


if __name__=="__main__":
    unittest.main(verbosity=2)
