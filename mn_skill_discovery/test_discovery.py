import unittest
from discover import *
class DiscoveryTest(unittest.TestCase):
    def test_proposal(self):
        y=list(ROLES)*2
        pred=list(ROLES)+list(ROLES[1:])+[ROLES[0]]
        z=np.zeros((12,6));z[:6,0]=1;z[6:,1]=1
        ranks=ranking(y,pred,z,CANDIDATES)
        group=POS_CLASSES[0]+'+'+POS_CLASSES[1]
        self.assertAlmostEqual(ranks[group],0)
        self.assertAlmostEqual(max(ranks.values()),1)
        choices,_=propose('error_guided',y,pred,z,CANDIDATES,random.Random(1))
        self.assertEqual(len(set(choices)),3)
        self.assertTrue(all(ranks[x]==1 for x in choices))
    def test_random(self):
        a,_=propose('random_guided',[],[],[],CANDIDATES,random.Random(3))
        b,_=propose('random_guided',[],[],[],CANDIDATES,random.Random(3))
        self.assertEqual(a,b)
if __name__=='__main__':unittest.main()
