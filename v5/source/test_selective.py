"""Physical, feedback-boundary and FDE gradient invariants."""
import unittest
from types import SimpleNamespace
import torch
from erasure_receiver import observe_with_packet_loss
from selective_channel import SelectiveChannel,stable_top_mask,select_features,sender_selection,mask_to_hex,mask_from_hex
from selective_fde import SelectiveFDE
from selective_harq import SelectiveHarqSession
from receiver import Receiver
from harq_protocol import text_crc


class SelectiveTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(32);torch.set_num_threads(2)

    def test_full_mask_matches_original_channel(self):
        z=torch.randn(1,4,128);a=torch.ones(1,4,dtype=torch.long)
        for loss in [0.,.3,1.]:
            c=SelectiveChannel(z,a,6.,[44],loss);cost=c.send(c.valid,7)[0];n,p=c.statistics()
            oldn,oldp,oldc=observe_with_packet_loss(z,a,6.,torch.Generator().manual_seed(44),rounds=7,packet_loss=loss)
            torch.testing.assert_close(n,oldn,rtol=2e-6,atol=2e-6);torch.testing.assert_close(p,oldp,rtol=2e-6,atol=2e-6)
            self.assertEqual(cost['data_complex_channel_uses'],4*64*7)
            self.assertEqual(cost['erased_transmissions'],int(oldc['erased_transmissions'][0]))

    def test_padding_other_messages_do_not_change_native_draws(self):
        z=torch.randn(1,3,128);a=torch.ones(1,3,dtype=torch.long)
        solo=SelectiveChannel(z,a,0.,[123],.3);solo.send(solo.valid,3)
        batch=torch.zeros(2,8,128);batch[0,:3]=z[0];batch[1]=torch.randn(8,128)
        aa=torch.tensor([[1,1,1,0,0,0,0,0],[1,1,1,1,1,1,1,1]])
        pair=SelectiveChannel(batch,aa,0.,[123,919],.3);pair.send(pair.valid,3)
        n,p=solo.statistics();nn,pp=pair.statistics()
        torch.testing.assert_close(n[0],nn[0,:3],rtol=2e-6,atol=2e-6);torch.testing.assert_close(p[0],pp[0,:3],rtol=2e-6,atol=2e-6)
        self.assertEqual(float(pp[0,3:].sum()),0.)

    def test_receiver_plan_reconstructs_from_binary_feedback(self):
        valid=torch.ones(1,1,8,dtype=torch.bool);sent=torch.tensor([[[1,1,1,1,0,0,0,0]]],dtype=torch.bool)
        risk=torch.tensor([[[.9,.8,.1,.2,1.,1.,1.,1.]]]);importance=torch.tensor([[[8.,7.,6.,5.,4.,3.,2.,1.]]]);cap=torch.tensor([4])
        chosen,repair,new,fallback=select_features(sent,valid,risk,importance,cap,.5)
        self.assertEqual(repair.flatten().nonzero().flatten().tolist(),[0,1]);self.assertEqual(new.flatten().nonzero().flatten().tolist(),[4,5])
        self.assertFalse(fallback.any());self.assertTrue(torch.equal(chosen,sender_selection(chosen&sent,sent,valid,importance,cap)))
        with self.assertRaises(ValueError):sender_selection(valid,sent,valid,importance,cap)

    def test_fallback_rechecks_risk_without_duplicates_or_padding(self):
        valid=torch.tensor([[[1,1,1,1,0,0]]],dtype=torch.bool);risk=torch.tensor([[[.1,.3,.2,.4,1.,1.]]])
        chosen,repair,new,fallback=select_features(valid,valid,risk,torch.ones_like(risk),torch.tensor([2]),.5)
        self.assertEqual(chosen.flatten().nonzero().flatten().tolist(),[1,3]);self.assertFalse(repair.any());self.assertFalse(new.any())
        self.assertEqual(int(fallback.sum()),2);self.assertFalse((chosen&~valid).any())

    def test_all_lost_charges_without_information(self):
        z=torch.randn(1,4,128);a=torch.ones(1,4,dtype=torch.long);c=SelectiveChannel(z,a,6.,[8],1.)
        selected=stable_top_mask(torch.ones_like(c.precision),c.valid,torch.tensor([50]));cost=c.send(selected,4)[0]
        self.assertEqual(cost['data_complex_channel_uses'],200);self.assertEqual(cost['erased_transmissions'],4)
        self.assertEqual(float(c.precision.sum()),0.);self.assertEqual(float(c.numerator.abs().sum()),0.)

    def test_serialized_request_contains_only_charged_bits(self):
        valid=torch.ones(4,64,dtype=torch.bool);mask=torch.rand(4,64)>.6
        payload=mask_to_hex(mask,valid);self.assertEqual(len(bytes.fromhex(payload))*8,256)
        self.assertTrue(torch.equal(mask,mask_from_hex(payload,valid)))

    def test_fde_finite_gradients_and_receiver_only_forward(self):
        net=SelectiveFDE();mean=torch.zeros(128);var=torch.ones(128);clean=torch.randn(3,5,128)
        q=clean+.3*torch.randn_like(clean);p=torch.ones_like(clean);a=torch.ones(3,5,dtype=torch.long)
        loss,_=net.objective(clean,q,q,p,a,mean,var);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(x.grad is None or torch.isfinite(x.grad).all() for x in net.parameters()))
        risk=net(q,q,p,mean,var);self.assertEqual(risk.shape,(3,5,64));self.assertTrue(((risk>=0)&(risk<=1)).all())

    def fake_session(self,generator):
        model=SimpleNamespace(device=torch.device('cpu'),max_tokens=96,
            codec=SimpleNamespace(decode=lambda r,mask,a:r),language=SimpleNamespace(generate=generator),
            tokenizer=SimpleNamespace(decode=lambda ids,**kw:'OK' if int(ids[0])==1 else 'BAD'))
        mean=torch.zeros(128);var=torch.ones(128);receiver=Receiver(mean,var)
        state={'mean':mean,'variance':var,'receiver':receiver.state_dict()}
        learned={'fde':SelectiveFDE().state_dict(),'importance':torch.arange(1,65,dtype=torch.float)}
        return SelectiveHarqSession(model,state,learned)

    def test_all_erased_session_never_generates_and_counts_feedback(self):
        def forbidden(**kwargs):raise AssertionError('Generator called with no received observations')
        session=self.fake_session(forbidden);z=torch.randn(1,5,128);a=torch.ones(1,5,dtype=torch.long)
        r=session.receive(z,a,[text_crc('OK')],6.,[44],1.)[0]
        self.assertEqual(r['reconstruction'],'');self.assertFalse(r['delivery_verified']);self.assertEqual(r['decoder_rounds'],0)
        self.assertEqual(r['physical_transmissions'],7);self.assertEqual(r['erased_transmissions'],7)
        self.assertEqual(r['data_complex_channel_uses'],240*7);self.assertEqual(r['feedback_bits'],320*2+3)

    def test_nack_then_ack_stops_before_last_burst(self):
        calls=[]
        def generate(**kwargs):
            calls.append(1);return torch.tensor([[2 if len(calls)==1 else 1]])
        session=self.fake_session(generate);z=torch.randn(1,5,128);a=torch.ones(1,5,dtype=torch.long)
        r=session.receive(z,a,[text_crc('OK')],6.,[44],0.)[0]
        self.assertEqual([t['feedback'] for t in r['trace']],['NACK','ACK'])
        self.assertEqual(r['physical_transmissions'],3);self.assertEqual(r['feedback_bits'],322)
        self.assertEqual(r['forward_control_bits'],96);self.assertEqual(r['accepted_reconstruction'],'OK')

    def test_batch_member_ack_does_not_send_later_frames(self):
        calls=[]
        def generate(**kwargs):
            size=kwargs['attention_mask'].shape[0];calls.append(size)
            return torch.tensor([[1],[2]]) if len(calls)==1 else torch.full((size,1),2)
        session=self.fake_session(generate);z=torch.randn(2,5,128);a=torch.ones(2,5,dtype=torch.long)
        r=session.receive(z,a,[text_crc('OK')]*2,6.,[44,45],0.)
        self.assertEqual(r[0]['physical_transmissions'],1);self.assertEqual(r[0]['decoder_rounds'],1)
        self.assertEqual(r[1]['physical_transmissions'],7);self.assertEqual(r[1]['decoder_rounds'],3)
        self.assertEqual(calls,[2,1,1])


if __name__=='__main__':unittest.main()
