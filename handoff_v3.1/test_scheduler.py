import unittest
from scheduler_reference import load_graph,validate_graph,check_node,deps

def passed_ancestors(g,node):
    state={}
    def mark(i):
        for d in deps(g[i]):mark(d)
        state[i]={'status':'PASS'}
    for d in deps(g[node]):mark(d)
    return state

class SchedulerTest(unittest.TestCase):
    def test_graphs(self):
        for t in ['CDQ','AKV','REQ']:validate_graph(load_graph(t))
    def test_initial(self):
        for t,first,novel in [('CDQ','E01','CN'),('AKV','K01','K08'),('REQ','R01','R03N')]:
            g=load_graph(t);self.assertEqual(check_node(g,{},first)[0],'READY');self.assertEqual(check_node(g,{},novel)[0],'READY_REVIEW')
    def test_early_scale_cdq(self):
        g=load_graph('CDQ');s=passed_ancestors(g,'E10');self.assertEqual(check_node(g,s,'E10')[0],'READY');self.assertNotEqual(check_node(g,s,'E11')[0],'READY');self.assertNotEqual(check_node(g,s,'E21')[0],'READY')
    def test_early_scale_akv(self):
        g=load_graph('AKV');s=passed_ancestors(g,'K10');self.assertEqual(check_node(g,s,'K10')[0],'READY');self.assertNotEqual(check_node(g,s,'K11')[0],'READY');self.assertNotEqual(check_node(g,s,'K21')[0],'READY')
    def test_early_diagnostics(self):
        for t,n,final in [('CDQ','E14_Q','E10'),('AKV','K17_Q','K10')]:
            g=load_graph(t);s=passed_ancestors(g,n);self.assertEqual(check_node(g,s,n)[0],'READY');self.assertNotEqual(check_node(g,s,final)[0],'READY')
    def test_novelty_failure_blocks(self):
        for t,n,audit in [('CDQ','CG_Q','CN'),('AKV','KG_Q','K08')]:
            g=load_graph(t);s=passed_ancestors(g,n);s[audit]={'status':'FAIL'};self.assertEqual(check_node(g,s,n)[0],'BLOCKED')
    def test_optional_tail_rescue(self):
        g=load_graph('AKV');s=passed_ancestors(g,'K18_Q');s['K06_Q']={'status':'FAIL'};self.assertEqual(check_node(g,s,'K18_Q')[0],'WAIT_TRIGGER');s['K18_Q']={'status':'PENDING','trigger':{'status':'CONFIRMED','evidence_ref':'test-only'}};self.assertEqual(check_node(g,s,'K18_Q')[0],'READY')
    def test_report_failure_evidence(self):
        g=load_graph('CDQ');s=passed_ancestors(g,'E23');s['E20_Q']={'status':'BLOCKED'};self.assertEqual(check_node(g,s,'E23')[0],'READY')
    def test_req_early_q(self):
        g=load_graph('REQ');s=passed_ancestors(g,'R10');self.assertEqual(check_node(g,s,'R10')[0],'READY');self.assertNotEqual(check_node(g,s,'R11')[0],'READY');self.assertNotEqual(check_node(g,s,'R21')[0],'READY')
    def test_req_early_diagnostic(self):
        g=load_graph('REQ');s=passed_ancestors(g,'R14_O');self.assertEqual(check_node(g,s,'R14_O')[0],'READY');self.assertNotEqual(check_node(g,s,'R10')[0],'READY')
    def test_req_failed_student_blocks_scale(self):
        g=load_graph('REQ');s=passed_ancestors(g,'RG_Q');s['R05_Q']={'status':'FAIL'};self.assertEqual(check_node(g,s,'RG_Q')[0],'BLOCKED');self.assertEqual(check_node(g,s,'R18_Q')[0],'WAIT_TRIGGER');s['R18_Q']={'status':'PENDING','trigger':{'status':'CONFIRMED','evidence_ref':'test'}};self.assertEqual(check_node(g,s,'R18_Q')[0],'READY')
    def test_req_novelty(self):
        g=load_graph('REQ');s=passed_ancestors(g,'RG_O');s['R03N']={'status':'FAIL'};self.assertEqual(check_node(g,s,'RG_O')[0],'BLOCKED')
    def test_req_optional_freeze(self):
        g=load_graph('REQ');s=passed_ancestors(g,'RFREEZE');s['R11M0']={'status':'NOT_APPLICABLE'};s['R11M']={'status':'BLOCKED'};s['R18_O']={'status':'NOT_APPLICABLE'};self.assertEqual(check_node(g,s,'RFREEZE')[0],'READY_REVIEW');self.assertNotEqual(check_node(g,s,'R21')[0],'READY')
if __name__=='__main__':unittest.main()
