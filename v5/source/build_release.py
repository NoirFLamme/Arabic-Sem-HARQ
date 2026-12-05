"""Package checked code, real trained state, exact results and reproducible steps."""
import hashlib,json,math,shutil,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RELEASE=HERE/'release'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def copy(source,target):
    dest=RELEASE/target;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)

def main():
    final=json.loads((HERE/'final_test/COMPLETE.json').read_text());audit=json.loads((HERE/'final_test/VERIFIED.json').read_text())
    assert final['completed'] and audit['passed'] and final['actual_rows']==960
    RELEASE.mkdir(exist_ok=True)
    parent=ROOT/'semharq_v2_parent'
    for name in ['REPAIR_COMPLETE.json','run_config.json','environment.json','dataset_source.zip','codec_best.pt','receiver_risk.pt']:
        copy(parent/name,'parent/'+name)
    for dirname in ['adapter_best','tokenizer']:
        for p in (parent/dirname).iterdir():
            if p.is_file():copy(p,'parent/'+dirname+'/'+p.name)
    for p in HERE.glob('*.py'):copy(p,'source/'+p.name)
    for name in ['arabic_system.py','stable_codec.py','core.py','previously_examined_test_protocol.json']:
        copy(ROOT/'semharq_arabic_v2'/name,'source/'+name)
    # Retain the complete earlier three-stage implementation, separately labelled.
    for p in (ROOT/'semharq_arabic_v2').iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.txt']:copy(p,'legacy_v2_source/'+p.name)
    copy(HERE/'run_ce400/receiver_best.pt','receiver/receiver_best.pt')
    assert sha(HERE/'run_ce/refine_receiver_source.py')==json.loads((HERE/'run_ce/configuration.json').read_text())['source_sha256']
    copy(HERE/'run_ce/refine_receiver_source.py','results/run_ce/refine_receiver_source.py')
    copy(ROOT/'Arabic_Network_Project_Progress.txt','Arabic_Network_Project_Progress.txt')
    for path,target in [('run_mse/receiver_last.pt','mse_last.pt'),('run_ce/last.pt','ce100_last.pt'),
                        ('run_ce/receiver_best.pt','ce100_best.pt'),('run_ce400/last.pt','ce400_last.pt')]:
        copy(HERE/path,'training_state/'+target)
    dirs=['run_mse','run_ce','run_ce400','reliable_development','reliable_final_development',
          'digital_development','digital_final_development','packet_loss_development','final_test','neural_packet_loss_development']
    for dirname in dirs:
        for p in (HERE/dirname).iterdir():
            if p.is_file() and p.suffix in ['.json','.jsonl','.csv']:
                copy(p,'results/'+dirname+'/'+p.name)
    for name in ['digital_checks.json','DEMO_EXAMPLES.json','PLAN.json','erasure_checks.json','Packet_Loss_Example.json']:
        if (HERE/name).is_file():copy(HERE/name,'results/'+name)
    for p in HERE.glob('*.log'):copy(p,'results/logs/'+p.name)
    summary=json.loads((HERE/'final_test/summary.json').read_text())
    neural=[r for r in summary if r['method']=='neural_protected']
    assert len(neural)==3 and min(r['chrf'] for r in neural)>=80
    packet_summary=json.loads((HERE/'neural_packet_loss_development/summary.json').read_text())
    assert json.loads((HERE/'neural_packet_loss_development/COMPLETE.json').read_text())['completed']
    info={'version':'arabic_final_v3_1_packet_loss_2026_11_07','trained_receiver':'512 train sentences; 1200 feature updates and 400 decoder-guided receiver updates; checkpoint selected at best development CE',
        'test_read_for_training':False,'evaluation_scope':'32 fresh test sentences, excluding the previous 64; 2 noise trials, 3 SNRs, 5 methods, 960 rows.',
        'quality_gate_passed':True,'final_test_summary':summary,'audit':audit,'main_frozen_test_frame_loss':0.,
        'neural_packet_loss_summary':packet_summary,'packet_loss_extension_trained':False,
        'plain_language_conclusion':'The protected neural receiver reconstructs Arabic well on the fixed test subset, at high communication cost. The lossless subword coded-text method recovered every tested message using fewer data symbols than the two conventional text references, excluding shared vocabulary setup. These are separately labelled methods; the project is an Arabic adaptation with explicit limitations.'}
    (RELEASE/'RELEASE_STATUS.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    lines=['MEASURED FINAL RESULTS — 7 NOVEMBER 2026','',info['evaluation_scope'],'',
        'Method | SNR dB | Mean chrF | Mean complex data symbols | Mean feedback bits | Mean gain bits']
    for r in summary:lines.append(f"{r['method']} | {r['snr_db']:g} | {r['chrf']:.4f} | {r['data_complex_channel_uses']:.2f} | {r['feedback_bits']:.4f} | {r['gain_manifest_bits']:.2f}")
    lines+=['','INTERPRETATION',info['plain_language_conclusion'],
        'The subword codec uses a shared 2,353,338-byte vocabulary. Its distribution/setup cost is excluded from per-message totals.',
        'Every feature repetition, convolutional-code bit, frame field, tail bit and decoder ACK is included in its declared counters.',
        'Perfect receiver CSI and synchronization are assumptions; their acquisition costs are omitted.',
        'The neural path also assumes reliable token-length/attention metadata and a reliable 32-bit scale manifest.',
        'High neural quality uses 100/26/7 full feature repetitions at -6/0/6 dB; these are high-cost controls, not the original paper budget.',
        'No universal reliability, model superiority, novelty or exact paper reproduction is certified.',
        '', 'PAIRED NEURAL COMPARISON (32-sentence clustered bootstrap)']
    for r in audit['paired_receiver_comparison']:lines.append(json.dumps(r))
    lines+=['','CODED-TEXT PER-MESSAGE SYMBOL SAVINGS (shared vocabulary excluded)']
    for r in audit['per_message_savings']:lines.append(json.dumps(r))
    lines+=['','V3.1 FRAME LOSS EXTENSION — SAME FROZEN WEIGHTS, DEVELOPMENT ONLY',
        'Whole-frame loss now applies to neural and coded methods. Each physical copy can independently disappear.',
        'All lost frames are charged. A fully erased neural burst returns no text, scored zero.',
        'Neural frames contain a complete feature copy; digital frames have different lengths. This is not a fixed-size-packet comparison.',
        'The original frozen 960-row test above still has 0% frame erasure and is preserved unchanged.']
    for r in packet_summary:
        if r['method']=='neural_protected':lines.append(json.dumps(r))
    lines+=['','The earlier 30% packet-loss check was on coded methods only. The newer all-method check is in results/neural_packet_loss_development.',
        'The earlier poor three-copy and V2 results remain archived; they are not replaced by these high-cost figures.',
        'The 100-update run shown by the user is not included: only its screenshot was available.']
    (RELEASE/'FINAL_RESULTS.txt').write_text('\n'.join(lines)+'\n')
    readme='''ARABIC NETWORK PROJECT — FINAL RUNNABLE PACKAGE
7 November 2026

START HERE
1. Open Arabic_Final_Code.ipynb in Google Colab.
2. Choose Runtime > Run all. Upload Arabic_Final_Project.zip when asked.
3. In Step 4, enter one Arabic sentence and press Run demo.
4. Press Save my results ZIP before closing Colab.
No new training is required. CPU works. No Google Drive login is required.
V3.1: the packet-loss selection now affects the neural model AND coded methods.
Each physical frame/repetition is independently lost with the selected probability.
The UI prints sent, received and lost frame counts. The exact realized fraction
can differ from the selected probability. Every erased transmission is charged.
The neural demo downloads the pinned public AraT5 backbone, about 1.47 GB.
Use the Coded text only checkbox for a fast demo without that download.
The trained small receiver, Arabic adapter, codec, tokenizer and data are included.

WHAT THE METHODS DO
neural_protected: frozen original Arabic model and codec, a newly trained
receiver, diagonal LMMSE preprocessing, Rician noise and repeated features.
It uses 100/26/7 physical repetitions at -6/0/6 dB, all fully counted.
lmmse_protected: same frozen model, same repetition budget and same channel
draws, without the learned residual receiver. It is an independent control.
utf8_coded_harq: original UTF-8 bytes, CRC32, rate-1/2 K=7 convolutional code,
soft Viterbi decoding and cumulative-LLR retransmission.
compressed_utf8_coded_harq: zlib level 9, then the same coded link.
adaptive_subword_coded_harq: chooses the shortest raw/zlib/subword/subword-zlib
payload at the sender. Subwords use the shared Arabic vocabulary; every
normalization/unknown-character correction is transmitted, so text is lossless.
The coding-kind field is itself protected and counted in each frame.
These coded methods are labelled source/channel-coding references, not
neural semantic feature reconstruction or a silent fallback.

RESULTS AND LIMITS
Read FINAL_RESULTS.txt and RELEASE_STATUS.json first.
All 960 final rows, references, reconstructed outputs, transmission counters,
selection IDs and source/weight hashes are under results/final_test/.
VERIFIED.json records an independent recomputation of scores and costs.
The fresh subset contains 32 test sentences, excluding the previously used 64.
The models and protocol were frozen before reading the fresh selection.
No reserved sentence was used for optimization. The sample is still small.
There are 2 noise trials per sentence at -6, 0 and 6 dB.
That original frozen test has 0% whole-frame erasure. The V3.1 frame-loss
extension is checked separately on 16 validation sentences, 2 noise trials,
10%/30% frame loss, 3 SNRs and 4 methods: 768 additional audited rows.
These development checks do not replace the independent no-erasure test.
Historical DEMO_EXAMPLES.json predates neural frame loss. Use
Packet_Loss_Example.json for the updated neural loss and all-erased controls.
Every symbol repetition, coded frame field, termination bit and declared
ACK/manifest bit is included. CSI acquisition, pilots, synchronization and
neural attention/length signalling are not simulated or priced. Perfect CSI,
ideal frame boundaries and reliable feedback/scale metadata are assumptions.
The 2,353,338-byte shared vocabulary is excluded from per-message subword
costs; its distribution must be amortized before total-system savings claims.
The final high-cost neural control is not the original three-stage paper
budget. The three-copy receiver still performs poorly at -6 dB.
The original vehicle-image experiment and full paper training were not run.
This is an Arabic adaptation, with a separate reliable coded-text alternative.
No universal delivery guarantee or academic acceptance is promised by software.

CODE AND REPRODUCTION
source/: current inference, receiver training, coded channel, source codec,
validation/final evaluation scripts and independent checks.
legacy_v2_source/: previous three-stage/FDE/FIR implementation, kept separately.
parent/: original Arabic LoRA, codec, tokenizer, dataset and provenance.
receiver/: frozen selected receiver checkpoint used for final testing.
training_state/: receiver/optimizer checkpoints for continuation.
results/: development, final, packet-loss, user-demo and diagnostic evidence.
Old partial evaluations are clearly labelled and excluded from final means.

In a Python environment with torch >=2.6 and the pinned requirements:
python source/test_digital.py
python source/test_receiver.py
python source/test_subword.py --vocabulary parent/tokenizer/spiece.model
python source/audit_final.py --run results/final_test --parent parent --checkpoint receiver/receiver_best.pt
python source/infer.py --root . --text "شمسان لا ياكل الحرام" --snr 6 --output user_examples/my_sentence.json
Add --digital-only to skip the AraT5 backbone download.
Add --packet-loss 0.3 to test additional whole-frame loss on ALL methods.
The receiver weights are unchanged. Neural repetitions are fixed by SNR,
not adapted from the reference sentence. A fully erased burst returns no text.
Neural frames carry complete feature copies and digital frames carry their
coded payloads. Frame lengths differ; this is not a fixed-packet-size comparison.

Receiver optimization can be reproduced on training/development data:
python source/experiment.py --parent parent --source source --output new_mse --steps 1200 --train-n 512 --val-n 32 --limit 16
python source/refine_receiver.py --parent parent --source source --mse-run new_mse --output new_ce --steps 400
This starts a new receiver run. It never updates the frozen Arabic model.
The recorded CE400 run continued from a saved 100-update predecessor with
its own optimizer/RNG state. Its exact supplied predecessor and continuation
record are retained; a fresh uninterrupted run is a new stochastic run and
need not produce bit-identical weights. Torch/platform versions also matter.
Do not select hyperparameters from the archived final test results.

BASE MODEL AND REFERENCES
Public backbone: UBC-NLP/AraT5v2-base-1024
Pinned revision: 3c74d91ba69456bf63c4657e37b0af39faecb26d
https://huggingface.co/UBC-NLP/AraT5v2-base-1024
SemHARQ paper inspiration: https://arxiv.org/html/2404.08490v2
Convolutional code reference: https://www.mathworks.com/help/comm/ug/convolutional-codes.html
Soft Viterbi reference: https://nvlabs.github.io/sionna/v2.1.0/phy/api/fec/conv/index.html

Keep this ZIP and Arabic_Final_Code.ipynb. Your original For_Doctor.zip also
retains the earlier work. The previous 100-update user screenshot is not raw
result evidence and its unreceived ZIP is not silently included here.
'''
    (RELEASE/'READ_ME_FIRST.txt').write_text(readme)
    (RELEASE/'requirements.txt').write_text('transformers==4.57.6\npeft==0.17.1\ntokenizers==0.22.1\nhuggingface-hub==0.36.0\nsentencepiece==0.2.1\nsacrebleu==2.6.0\nnumpy\n# Install torch >=2.6 separately for your CPU/CUDA environment.\n')
    # The bootstrap notebook embeds this digest; exclude it to avoid a hash cycle.
    files={p.relative_to(RELEASE).as_posix():sha(p) for p in sorted(RELEASE.rglob('*'))
        if p.is_file() and p.name not in ['MANIFEST.json','Arabic_Final_Code.ipynb'] and '__pycache__' not in p.parts}
    (RELEASE/'MANIFEST.json').write_text(json.dumps({'version':info['version'],'sha256':files},indent=2))
    from build_notebook import build
    build()
    target=ROOT/'Arabic_Final_Project.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(RELEASE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(RELEASE).as_posix())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name,expected in files.items():assert hashlib.sha256(z.read(name)).hexdigest()==expected
    print('RELEASE READY',target,target.stat().st_size,'files',len(files)+2)

if __name__=='__main__':main()
