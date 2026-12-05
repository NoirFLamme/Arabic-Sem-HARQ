"""Meaningful V5 gate, information-boundary, channel and retry regressions."""
import inspect,math,unittest
from types import SimpleNamespace
import torch
from entropy_gate import GateConfig,predictive_entropy,stop_decision
from entropy_channel import EntropyChannel
from entropy_harq import EntropyHarqSession
from selective_channel import SelectiveChannel,stable_top_mask
from selective_fde import SelectiveFDE
from receiver import Receiver


class EntropyTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(32);torch.set_num_threads(2)

    def test_uniform_and_peaked_entropy_excludes_padding_and_post_eos(self):
        seq=torch.tensor([[0,2,1,0],[0,2,2,1]])
        logits=[torch.zeros(2,4),torch.zeros(2,4),torch.tensor([[100.,-100.,-100.,-100.],[100.,-100.,-100.,-100.]])]
        h,count,v=predictive_entropy(seq,logits,0,1)
        self.assertEqual(v,4);self.assertEqual(count.tolist(),[2,3])
        self.assertAlmostEqual(float(h[0]),math.log(4),places=10)
        self.assertAlmostEqual(float(h[1]),2*math.log(4)/3,places=10)

    def test_invalid_logits_and_entropy_do_not_produce_ack(self):
        with self.assertRaises(ValueError):predictive_entropy(torch.tensor([[0,2]]),[torch.full((1,4),float('nan'))],0,1)
        with self.assertRaises(ValueError):stop_decision(torch.ones(1),torch.tensor([10.]),4,torch.ones(1,dtype=torch.bool))
        with self.assertRaises(ValueError):GateConfig(snr_mode='unlabelled')

    def test_equation19_uses_strict_linear_threshold_and_validity_guard(self):
        u=torch.tensor([.5,.5,.5],dtype=torch.float64);theta=10**.1*(1+.5)
        ack,t,ineq=stop_decision(torch.tensor([theta,theta+1e-8,theta+1e-8],dtype=torch.float64),u,4,torch.tensor([1,1,0]))
        self.assertEqual(ack.tolist(),[False,True,False]);self.assertEqual(ineq.tolist(),[False,True,True])
        torch.testing.assert_close(t,torch.full_like(t,theta),atol=1e-12,rtol=0)

    def test_original_channel_draws_and_sufficient_statistics_unchanged(self):
        z=torch.randn(1,5,128);a=torch.ones(1,5,dtype=torch.long)
        for loss in [0.,.3,1.]:
            old=SelectiveChannel(z,a,6.,[44],loss);new=EntropyChannel(z,a,6.,[44],loss)
            selected=stable_top_mask(torch.arange(64.).view(1,1,64).expand_as(old.precision),old.valid,torch.tensor([240]))
            x=old.send(selected,7)[0];y=new.send(selected,7)[0]
            for left,right in zip(old.statistics(),new.statistics()):torch.testing.assert_close(left,right,atol=0,rtol=0)
            for key in ['physical_transmissions','received_transmissions','erased_transmissions','data_complex_channel_uses']:self.assertEqual(x[key],y[key])
            self.assertAlmostEqual(y['combined_snr_sum'],y['combined_snr_mean']*240,places=8)
            expected=2/new.n0*sum(f['received_h_energy_sum'] or 0. for f in y['frames'])
            self.assertAlmostEqual(y['combined_snr_sum'],expected,places=8)

    def fake_session(self,generator,config=GateConfig()):
        language=SimpleNamespace(generate=generator,config=SimpleNamespace(vocab_size=4))
        model=SimpleNamespace(device=torch.device('cpu'),max_tokens=96,language=language,
            codec=SimpleNamespace(decode=lambda r,mask,a:r),
            tokenizer=SimpleNamespace(pad_token_id=0,eos_token_id=1,
                decode=lambda ids,**kw:'CHANGED' if int(ids[1])==2 else ''))
        mean=torch.zeros(128);var=torch.ones(128);receiver=Receiver(mean,var)
        return EntropyHarqSession(model,{'mean':mean,'variance':var,'receiver':receiver.state_dict()},
            {'fde':SelectiveFDE().state_dict(),'importance':torch.arange(1,65,dtype=torch.float)},gate_config=config)

    def generation(self,size,empty_second=False):
        seq=torch.tensor([[0,2,1]]*size)
        if empty_second:seq[1]=torch.tensor([0,1,0])
        return SimpleNamespace(sequences=seq,logits=(torch.zeros(size,4),torch.zeros(size,4)))

    def test_neural_gate_has_no_reference_or_checksum_argument(self):
        names=list(inspect.signature(EntropyHarqSession.receive).parameters)
        self.assertNotIn('expected_crcs',names);self.assertNotIn('reference',names)
        session=self.fake_session(lambda **kw:self.generation(len(kw['attention_mask'])))
        row=session.receive(torch.randn(1,5,128),torch.ones(1,5,dtype=torch.long),6.,[44],0.)[0]
        self.assertTrue(row['criterion_met']);self.assertEqual(row['reconstruction'],'CHANGED')
        self.assertIsNone(row['delivery_verified']);self.assertIsNone(row['crc_accepted'])
        self.assertEqual(row['physical_transmissions'],1);self.assertEqual(row['crc_manifest_bits'],0)
        self.assertEqual(row['forward_control_bits'],32)

    def test_all_comparison_paths_keep_their_declared_selection_and_no_crc(self):
        session=self.fake_session(lambda **kw:self.generation(len(kw['attention_mask'])))
        z=torch.randn(1,5,128);a=torch.ones(1,5,dtype=torch.long)
        for method in ['fde_fir','analytic_fir','fde_uniform','whole']:
            row=session.receive(z,a,6.,[44],0.,method=method)[0]
            self.assertTrue(row['criterion_met']);self.assertIsNone(row['crc_accepted'])
            self.assertEqual(row['data_complex_channel_uses'],320 if method=='whole' else 240)
            self.assertFalse(row['calibration_trace_only'])
        self.assertFalse(inspect.signature(EntropyHarqSession.receive).parameters['collect_all_rounds'].default)

    def test_all_erased_never_decodes_or_acks_and_all_costs_are_charged(self):
        def forbidden(**kw):raise AssertionError('No receiver information')
        session=self.fake_session(forbidden);z=torch.randn(1,5,128);a=torch.ones(1,5,dtype=torch.long)
        row=session.receive(z,a,6.,[44],1.)[0]
        self.assertFalse(row['criterion_met']);self.assertEqual(row['decoder_rounds'],0)
        self.assertEqual(row['physical_transmissions'],7);self.assertEqual(row['erased_transmissions'],7)
        self.assertEqual(row['data_complex_channel_uses'],240*7);self.assertEqual(row['feedback_bits'],320*2+3)
        self.assertEqual(row['forward_control_bits'],96);self.assertEqual(row['combined_snr_linear'],0.)

    def test_entropy_snr_nack_then_ack_retries_without_checksum(self):
        session=self.fake_session(lambda **kw:self.generation(len(kw['attention_mask'])),GateConfig(theta0_db=9.,snr_mode='per_symbol'))
        row=session.receive(torch.randn(1,5,128),torch.ones(1,5,dtype=torch.long),6.,[44],0.)[0]
        self.assertEqual([t['feedback'] for t in row['trace']],['NACK','ACK'])
        self.assertEqual(row['physical_transmissions'],3);self.assertEqual(row['feedback_bits'],322)
        self.assertEqual(row['forward_control_bits'],64)

    def test_stopped_batch_member_does_not_send_more_and_empty_candidate_cannot_ack(self):
        calls=[]
        def generate(**kw):
            size=len(kw['attention_mask']);calls.append(size)
            return self.generation(size,empty_second=len(calls)==1)
        session=self.fake_session(generate)
        rows=session.receive(torch.randn(2,5,128),torch.ones(2,5,dtype=torch.long),6.,[44,45],0.)
        self.assertEqual(calls,[2,1]);self.assertEqual([r['physical_transmissions'] for r in rows],[1,3])
        self.assertEqual(rows[1]['trace'][0]['feedback'],'NACK');self.assertTrue(rows[1]['trace'][0]['inequality_met'])
        self.assertFalse(rows[1]['trace'][0]['candidate_valid'])


if __name__=='__main__':unittest.main()
