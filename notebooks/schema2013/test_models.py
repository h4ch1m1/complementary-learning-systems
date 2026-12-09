"""Independent numerical/invariance checks, not assertions of desired paper results."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from model import Rumelhart,Competitive,grid_patterns,layer_changes
from materials import base_patterns,new_patterns,make_pattern,fig3_errors,AI,ITEMS
from experiments import plasticity_run,freezing,sustained_correct_through_end_epoch
from run_all import hash_source_file,normalize_manifest_hashes,git_metadata
from audit_results import verify_manifest_sources


class BackPropagationTests(unittest.TestCase):
    def setUp(self):
        self.model=Rumelhart(11,np.random.default_rng(31))

    def test_finite_difference_gradient_with_mask(self):
        p=new_patterns('trout')[0];before=self.model.state()
        lr=1.e-3
        self.model.step(p,lr=lr)
        after=self.model.state()
        # Probe every parameter family, including active/inactive item/relation rows.
        probes={'item_rep':[(8,0),(8,7),(0,3)],'rep_bias':[(2,)],
                'rep_hidden':[(1,4),(7,14)],'rel_hidden':[(0,3),(2,5)],
                'hidden_bias':[(6,)],'hidden_output':[(0,AI['fish']),(4,AI['pine'])]}
        eps=1.e-5
        for k,indices in probes.items():
            for ix in indices:
                plus=Rumelhart.from_state(before);minus=Rumelhart.from_state(before)
                getattr(plus,k)[ix]+=eps;getattr(minus,k)[ix]-=eps
                numeric=(plus.loss(p)-minus.loss(p))/(2*eps)
                update=(after[k][ix]-before[k][ix])/lr
                self.assertAlmostEqual(update,-numeric,places=8,msg=f'{k}{ix}')

    def test_masked_name_targets_have_no_effect(self):
        from dataclasses import replace
        p=new_patterns('penguin')[0]
        alternative=p.target.copy();alternative[[AI[n] for n in ITEMS]]=42
        a=self.model.clone();b=self.model.clone()
        a.step(p);b.step(replace(p,target=alternative))
        for k in a.keys:np.testing.assert_array_equal(getattr(a,k),getattr(b,k))

    def test_unused_inputs_and_fixed_bias_do_not_change(self):
        old=self.model.state()
        self.model.epoch(base_patterns(),np.random.default_rng(5))
        np.testing.assert_array_equal(self.model.item_rep[8:],old['item_rep'][8:])
        np.testing.assert_array_equal(self.model.output_bias,np.full(36,-2.))

    def test_freezing_changes_only_new_input_row(self):
        old=self.model.state()
        self.model.epoch(new_patterns('trout'),np.random.default_rng(7),freeze_except_item=8)
        for k in self.model.keys:
            after=getattr(self.model,k)
            if k=='item_rep':
                np.testing.assert_array_equal(after[:8],old[k][:8]);np.testing.assert_array_equal(after[9:],old[k][9:])
                self.assertGreater(np.abs(after[8]-old[k][8]).sum(),0)
            else:np.testing.assert_array_equal(after,old[k])

    def test_prediction_is_read_only_and_matches_single_forward(self):
        old=self.model.state();p=base_patterns()
        predictions=self.model.predict(p)
        np.testing.assert_allclose(predictions,np.array([self.model.forward(x.item,x.relation)[2] for x in p]),atol=1.e-15)
        for k in self.model.keys:np.testing.assert_array_equal(old[k],getattr(self.model,k))

    def test_new_units_preserve_internal_knowledge(self):
        new=self.model.new_units(np.random.default_rng(4))
        for k in ('rep_hidden','rep_bias','hidden_bias','output_bias'):
            np.testing.assert_array_equal(getattr(new,k),getattr(self.model,k))
        for k in ('item_rep','rel_hidden','hidden_output'):
            self.assertFalse(np.array_equal(getattr(new,k),getattr(self.model,k)))

    def test_change_denominators_and_ei(self):
        old=self.model.state()
        path=self.model.epoch(new_patterns('trout'),np.random.default_rng(8),track=True)
        change=layer_changes(old,self.model.state())
        self.assertEqual(change['representation']['n_parameters'],96)
        self.assertEqual(change['hidden']['n_parameters'],195)
        self.assertEqual(change['output']['n_parameters'],576)
        self.assertIn('mean_square_excluding_fixed_bias',change['output'])
        net=change['representation']['l1']
        self.assertLessEqual(net,path['rep_incoming_l1']+1.e-14)
        self.assertGreater(net,0)

    def test_patterns_and_metric_definition(self):
        base=base_patterns();self.assertEqual(len(base),32)
        self.assertEqual(len({(p.item,p.relation) for p in base}),32)
        self.assertTrue(all(p.mask.sum()==36 for p in base))
        self.assertTrue(all(p.mask.sum()==28 for p in new_patterns('trout')))
        class ZeroModel:
            def predict(self,p):return np.zeros((len(p),36))
        metrics=fig3_errors(ZeroModel(),new_patterns('trout'))
        self.assertEqual(metrics['critical_sum'],1.)
        self.assertEqual(metrics['critical_unit_mean'],.25)
        self.assertEqual(metrics['relation_relevant_mean'],.5)

    def test_explicit_critical_attribute_order_independence_and_validation(self):
        p1=make_pattern('trout_isa_a',8,'isa',('living_thing','animal','fish'),novel=True,critical_attr='fish')
        p2=make_pattern('trout_isa_b',8,'isa',('fish','animal','living_thing'),novel=True,critical_attr='fish')
        self.assertEqual(p1.critical,AI['fish'])
        self.assertEqual(p2.critical,AI['fish'])
        np.testing.assert_array_equal(p1.target,p2.target)
        np.testing.assert_array_equal(p1.mask,p2.mask)
        with self.assertRaises(ValueError):
            make_pattern('missing_crit',8,'isa',('living_thing','animal','fish'),novel=True)
        with self.assertRaises(ValueError):
            make_pattern('wrong_rel_crit',8,'isa',('living_thing','animal','swim'),novel=True,critical_attr='swim')
        with self.assertRaises(ValueError):
            make_pattern('unlisted_crit',8,'isa',('living_thing','animal'),novel=True,critical_attr='fish')

    def test_sustained_correct_and_small_pipeline(self):
        self.assertEqual(sustained_correct_through_end_epoch([False,True,False,True,True]),3)
        self.assertIsNone(sustained_correct_through_end_epoch([False,True,True,False]))
        self.assertEqual(sustained_correct_through_end_epoch([True,True]),0)
        run=plasticity_run(self.model.clone(),new_patterns('trout'),np.random.default_rng(9))
        self.assertIn('ei_incoming_representation',run)
        self.assertIn('ei_item_connections_only',run)
        frozen=freezing(self.model,seed=2)
        for item_info in frozen.values():
            self.assertIn('first_correct_epoch',item_info)
            self.assertIn('sustained_correct_through_100_epoch',item_info)
            self.assertEqual(len(item_info['trace']),101)


class CompetitiveTests(unittest.TestCase):
    def test_literal_formula_one_step(self):
        m=Competitive(np.random.default_rng(11));x=grid_patterns()[0][0]
        before=m.w.copy();net=before@x
        exp=np.exp(1.7*net);a=exp/(exp.sum()+np.exp(4.));winner=a.argmax()
        expected=before.copy();expected[winner]+=.1*a[winner]*(x/5-before[winner])
        m.step(x);np.testing.assert_allclose(m.w,expected,atol=1.e-15)

    def test_normalization_bias_and_epoch_l1_bound(self):
        rng=np.random.default_rng(4);m=Competitive(rng);rows,cols=grid_patterns()
        for epoch in range(200):
            change=m.epoch(rows if epoch<100 else cols,rng)
            np.testing.assert_allclose(m.w.sum(axis=1),1.,atol=2.e-14)
            self.assertTrue((m.w>=0).all());self.assertAlmostEqual(m.bias.sum(),0.,places=12)
            # 5 patterns x lr .1 x activity <=1 x distance between distributions <=2.
            self.assertLessEqual(change,1.+1.e-12)

    def test_probe_does_not_adapt(self):
        m=Competitive(np.random.default_rng(0));w=m.w.copy();b=m.bias.copy()
        for p in grid_patterns()[0]:
            a=m.activations(p);self.assertLess(a.sum(),1.)
        np.testing.assert_array_equal(w,m.w);np.testing.assert_array_equal(b,m.bias)

    def test_large_c_underflow_winner_uses_net_input(self):
        m=Competitive(np.random.default_rng(12))
        m.C=1000.  # exp(logits - C) underflows to 0.0 for all units in float64
        x=grid_patterns()[0][0]
        m.w[:]=0.01
        m.w[3,x>0]=0.20  # unit 3 strictly maximizes net input
        np.testing.assert_array_equal(m.activations(x),np.zeros(5))
        winner,act=m.step(x)
        self.assertEqual(winner,3)
        self.assertEqual(act,0.)
        self.assertAlmostEqual(m.bias[3],-.1,places=15)

    def test_pdptool_target_and_end_bias_timing(self):
        rng=np.random.default_rng(6)
        m=Competitive(rng,target_mode='pdptool',bias_timing='end')
        rows,_=grid_patterns()
        # Before the first pattern of epoch 1, all biases remain 0.
        np.testing.assert_array_equal(m.bias,np.zeros(5))
        for _ in range(30):
            m.epoch(rows,rng)
            self.assertAlmostEqual(m.bias.sum(),0.,places=12)
            self.assertTrue(((m.w>=0)&(m.w<=1)).all())
        self.assertGreater(m.w.sum(axis=1).max(),1.05)


class ManifestAndAuditTests(unittest.TestCase):
    def test_manifest_path_lf_hash_and_unknown_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sub=root/'notebooks'/'schema2013';sub.mkdir(parents=True)
            f_lf=sub/'sample_lf.py';f_crlf=sub/'sample_crlf.py'
            f_lf.write_bytes(b'a = 1\nb = 2\n')
            f_crlf.write_bytes(b'a = 1\r\nb = 2\r\n')
            self.assertEqual(hash_source_file(f_lf,'lf_normalized_sha256_v1'),
                             hash_source_file(f_crlf,'lf_normalized_sha256_v1'))
            self.assertNotEqual(hash_source_file(f_lf,'raw_bytes_sha256'),
                                hash_source_file(f_crlf,'raw_bytes_sha256'))
            # Legacy backslash manifest keys remain auditable with raw-byte hashing.
            legacy={'source_sha256':{'notebooks\\schema2013\\sample_crlf.py':hash_source_file(f_crlf,'raw_bytes_sha256')}}
            self.assertEqual(verify_manifest_sources(legacy,root),'raw_bytes_sha256')
            self.assertEqual(normalize_manifest_hashes(legacy['source_sha256']),
                             {'notebooks/schema2013/sample_crlf.py':hash_source_file(f_crlf,'raw_bytes_sha256')})
            # Non-git directory records unknown state rather than claiming git_dirty=False.
            git_info=git_metadata(root)
            self.assertEqual(git_info['git_head'],'unknown')
            self.assertEqual(git_info['git_dirty'],'unknown')


if __name__=='__main__':unittest.main(verbosity=2)
