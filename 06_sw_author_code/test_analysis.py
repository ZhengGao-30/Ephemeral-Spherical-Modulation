"""Summary rejects partial grids, repeated signatures, jobs and foreign smoke."""
import copy,unittest
from unittest.mock import patch
import analyze,common

class Tests(unittest.TestCase):
    def fixtures(self):
        sm={'signature_index':9001,'source_digest':'s','runtime':{},'model':{},'protocol':{}}
        sr={'safe_inversions':3,'identity_sha256':'sm','artifact_sha256':{'complete.json':'cmp'},'original_pbs_job_id':'9.host'}
        values={'smoke':(sm,[{}]*3,sr)}
        for sig in (0,1):
            identity={**sm,'signature_index':sig,'signature_sha256':'frame'+str(sig),'smoke_binding':{'identity_sha256':'sm','complete_sha256':'cmp'}}
            rows=[{'signature_index':sig,'caption_index':c,'channel':h,'delivered_bit_accuracy':1.,'delivered_exact':True,'safety_erasure':False} for c in range(16) for h in ('clean','jpeg70','jpeg50')]
            report={'identity_sha256':'id'+str(sig),'original_pbs_job_id':str(sig)+'.host'}
            values[str(sig)]=(identity,rows,report)
        return values
    def run_summary(self,values,runs=None):
        with patch.object(analyze,'bound',side_effect=lambda path,*a:values[path]):
            return analyze.analyze('smoke','receipt','log',runs or ['0','1'],['r0','r1'],['l0','l1'])
    def test_all_32_96_and_fixed_denominators(self):
        result=self.run_summary(self.fixtures());self.assertEqual(result['formal_images'],32);self.assertEqual(result['formal_cells'],96)
        self.assertEqual([v['n'] for v in result['summaries']],[16]*6+[32]*3)
    def test_missing_cell_refused(self):
        values=self.fixtures();values['1'][1].pop()
        with self.assertRaises(ValueError):self.run_summary(values)
    def test_duplicate_cell_refused(self):
        values=self.fixtures();values['1'][1][-1]=copy.deepcopy(values['1'][1][0])
        with self.assertRaisesRegex(ValueError,'grid'):self.run_summary(values)
    def test_duplicate_group_refused(self):
        values=self.fixtures();values['1']=values['0']
        with self.assertRaisesRegex(ValueError,'repeated'):self.run_summary(values)
    def test_wrong_smoke_binding_refused(self):
        values=self.fixtures();values['1'][0]['smoke_binding']['complete_sha256']='other'
        with self.assertRaisesRegex(ValueError,'smoke'):self.run_summary(values)
    def test_same_original_job_refused(self):
        values=self.fixtures();values['1'][2]['original_pbs_job_id']='0.host'
        with self.assertRaisesRegex(ValueError,'Repeated'):self.run_summary(values)
    def test_smoke_erasure_refused(self):
        values=self.fixtures();values['smoke'][2]['safe_inversions']=2
        with self.assertRaisesRegex(ValueError,'smoke'):self.run_summary(values)

if __name__=='__main__':unittest.main()
