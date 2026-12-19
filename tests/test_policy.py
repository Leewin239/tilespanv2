from pathlib import Path
import sys, unittest
sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
from tilescale_threeops.execution import Execution,schedule
from tilescale_threeops.select_policy import fit,lookup
from tilescale_threeops.adapter import Geometry

class PolicyTest(unittest.TestCase):
    def record(self, values):
        order=schedule(["span","proj"],2*len(values),5)
        return dict(order=order,ms=[100 if m=="span" else values[i//2] for i,m in enumerate(order)])

    def test_choice(self):
        self.assertEqual(fit(self.record([97]*10))["choice"],"proj")
        self.assertEqual(fit(self.record([99.5]*10))["choice"],"span")
        self.assertEqual(fit(self.record([96]*5+[101]*5))["choice"],"span")
        self.assertEqual(fit(self.record([96]*9+[200]))["choice"],"span")
    def test_blocks(self):
        with self.assertRaises(ValueError): schedule(["span","dx"],3,10)
        with self.assertRaises(ValueError): fit(self.record([96]*9))
        bad=self.record([96]*10)
        bad["order"][:2]=["span","span"]
        with self.assertRaises(ValueError): fit(bad)
    def test_match(self):
        profiles=[dict(geometry=dict(seq=4096),choice="proj")]
        self.assertEqual(lookup(profiles,dict(seq=4096)),"proj")
        self.assertEqual(lookup(profiles,dict(seq=2048)),"span")
        self.assertEqual(lookup(profiles*2,dict(seq=4096)),"span")
        self.assertEqual(Geometry(2048,3072,8192,20,2).weights(),((8192,3072),(3072,4096),(3072,1536)))
    def test_projection(self):
        g=Geometry(4096,2560,9728,36,2,4096)
        self.assertEqual(g.weights()[2],(2560,2048))
        self.assertEqual(g.kernels()["ar"],(4096,2560,2048))
        self.assertTrue(Execution("joinproj").policy.joined)
        self.assertFalse(Execution("qproj").policy.joined)
    def test_flags(self):
        c=Execution("all")
        self.assertTrue(c.enable_qkv and c.policy.overlap_dx and c.policy.native_projection)
        c.select("span")
        self.assertFalse(c.policy.fused_qkv or c.policy.overlap_dx or c.policy.native_projection)

if __name__=="__main__": unittest.main()
