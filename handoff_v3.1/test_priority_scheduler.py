import unittest
from priority_scheduler import validate_policy,dispatch
from test_scheduler import passed_ancestors
class PriorityTests(unittest.TestCase):
 def test_counts_and_roots(self):
  for t in ('CDQ','AKV','REQ'):
   g,p=validate_policy(t);self.assertEqual(sum(dispatch(t,g,p,{},i)[0] in {'READY','READY_REVIEW'} for i in g),2)
 def test_secondary_holds_then_releases(self):
  for t,i,proof in [('CDQ','E03_L',['E06','E07','CN']),('AKV','K03_L',['K06_Q','K08']),('REQ','R02_Q',['R06_O','R03N'])]:
   g,p=validate_policy(t);s=passed_ancestors(g,i);self.assertEqual(dispatch(t,g,p,s,i)[0],'HOLD_PRIORITY_GATE');s.update({x:{'status':'PASS'} for x in proof});self.assertEqual(dispatch(t,g,p,s,i)[0],'READY');s[proof[0]]={'status':'FAIL'};self.assertEqual(dispatch(t,g,p,s,i)[0],'HOLD_UPSTREAM_FAIL')
 def test_no_cross_family_barrier_on_scale(self):
  for t,i in [('CDQ','E10'),('AKV','K10'),('REQ','R11')]:
   g,p=validate_policy(t);s=passed_ancestors(g,i);self.assertEqual(dispatch(t,g,p,s,i)[0],'READY')
 def test_novelty_failure(self):
  for t,i,n in [('CDQ','E05','CN'),('AKV','K05_Q','K08'),('REQ','R05_O','R03N')]:
   g,p=validate_policy(t);s=passed_ancestors(g,i);s[n]={'status':'FAIL'};self.assertEqual(dispatch(t,g,p,s,i)[0],'HOLD_NOVELTY_FAIL')
 def test_baseline_full_gpu_deferred(self):
  for t,i in [('CDQ','E13B_Q'),('AKV','K12B_Q'),('REQ','R12B_O')]:
   g,p=validate_policy(t);s=passed_ancestors(g,i);self.assertEqual(dispatch(t,g,p,s,i)[0],'HOLD_PRIORITY_GATE')
if __name__=='__main__':unittest.main()
