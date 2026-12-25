import unittest
from run import *
class ControllerTest(unittest.TestCase):
    def test_learning(self):
        state=dict(counts=dict.fromkeys(NAMES,1),dev={t:{'balanced':.5} for t in NAMES},uncertainty=dict.fromkeys(NAMES,.5))
        v=view(state,[],0)
        archive=[dict(action=t,features=features(v,t),reward=.04 if t=='role' else 0.) for t in NAMES for _ in range(8)]
        for pol in POLICIES:
            self.assertIn(choose(pol,v,random.Random(1),archive,[]),NAMES)
        self.assertEqual(choose('frozen_context',v,random.Random(1),archive,[]),'role')
        self.assertEqual(choose('historical_mean',v,random.Random(1),archive,[]),'role')
        online=[dict(action='role',features=features(v,'role'),reward=-.1) for _ in range(8)]
        self.assertNotEqual(choose('adaptive_context',v,random.Random(1),archive,online),'role')
if __name__=='__main__':unittest.main()
