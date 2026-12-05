"""Independent finite-trellis checks, framing failures and physical accounting."""
import itertools,json
from pathlib import Path
import numpy as np
from digital_channel import encode,decode,frame,parse_frame,channel_llr,transmit

def main():
    rng=np.random.default_rng(905)
    # Full path enumeration is independent of the dynamic-programming decoder.
    for n in range(1,8):
        llr=rng.normal(size=(n+6)*2)
        possibilities=[np.array(x,dtype=np.uint8) for x in itertools.product([0,1],repeat=n)]
        likelihood=[np.dot(1-2*encode(x).astype(float),llr) for x in possibilities]
        expected=possibilities[int(np.argmax(likelihood))]
        np.testing.assert_array_equal(decode(llr),expected)
    for n in [1,7,8,96,203]:
        bits=rng.integers(0,2,n,dtype=np.uint8)
        np.testing.assert_array_equal(decode((1-2*encode(bits).astype(float))*9),bits)
    payload='شمسان لا ياكل الحرام'.encode('utf-8')
    data=frame(payload);assert parse_frame(data)['payload']==payload
    assert parse_frame(data[:-1]+bytes([data[-1]^1])) is None
    assert parse_frame(data[:-1]) is None
    for snr in [-6,0,6]:
        result=transmit(payload,snr,seed=44,noiseless=True)
        assert result['payload']==payload
        assert result['data_complex_channel_uses']==sum(x['data_complex_channel_uses'] for x in result['trace'])
        assert result['feedback_bits']==result['rounds']
    lost=transmit(payload,6,packet_loss=1.)
    assert not lost['delivered'] and lost['payload'] is None and lost['rounds']==3
    probes=[]
    for snr in [-6,0,6]:
        r=transmit(payload,snr,seed=44)
        probes.append({'snr_db':snr,'exact':r['payload']==payload,'uses':r['data_complex_channel_uses'],'rounds':r['rounds']})
    report={'brute_force_ml_equivalence':True,'random_noiseless_roundtrips':True,'crc_rejects_corruption':True,
        'all_erased_delivery_rejected':True,'cost_reconciled':True,'noisy_probes':probes}
    Path(__file__).with_name('digital_checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
