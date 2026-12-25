import unittest
from planning import *
class Test(unittest.TestCase):
    def test_allocs(self):
        self.assertEqual(len(moves(INITIAL,6)),28)
        self.assertTrue(all(sum(x)==9 and min(x)>=1 for x in moves(INITIAL,6)))
        self.assertEqual(len(moves((3,2,1),3)),10)
    def test_planner(self):
        start=dict(counts=dict.fromkeys(NAMES,1),dev={t:{'balanced':.4} for t in NAMES})
        arch=[]
        for c in moves(INITIAL,6)+moves(INITIAL,3)+[INITIAL]:
            arch.append(dict(counts=c,context=[.4]*3,gain=.03*(c[0]-1)+.005*(c[1]-1)))
        for k in ARMS[4:]:
            t,plan=planned_action(k,[start],arch)
            self.assertIn(t,NAMES)
            self.assertGreater(plan['target'][NAMES.index(t)],1)
            self.assertEqual(sum(plan['target']),4 if k=='greedy_surface' else 9)
        self.assertEqual(planned_action('plan_adaptive',[start],arch)[0],NAMES[0])
if __name__=='__main__':unittest.main()
