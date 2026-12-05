"""Small notebook; model/checkpoints remain separate from readable code."""
import hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PACKAGE=HERE/'release'

def build():
    expected=hashlib.sha256((PACKAGE/'MANIFEST.json').read_bytes()).hexdigest()
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(True)})
    def code(text):
        compile(text,'final notebook','exec')
        cells.append({'cell_type':'code','metadata':{},'source':text.splitlines(True),'outputs':[],'execution_count':None})
    md('''# Arabic Network Project — final runnable code

**No new training is required. CPU is supported.**

1. Choose **Runtime → Run all**.
2. When asked, upload **Arabic_Final_Project.zip** supplied with this notebook.
3. In Step 4, enter an Arabic sentence, select SNR and press **Run demo**.
4. Press **Save my results ZIP** after your demonstrations.

The notebook loads the frozen trained Arabic model and receiver. It displays actual noisy-channel neural reconstruction and separately labelled coded-text references, including a lossless Arabic subword codec. Every repeated channel symbol is counted. Higher-quality protected neural transmission uses substantially more communication. The results included in the package state the measured limitations and the scope of the Arabic adaptation.

The first neural demonstration downloads the pinned public AraT5 backbone (about 1.47 GB). Keep Colab open. Google Drive login and a GPU are not required. This notebook never starts training or evaluates the reserved test automatically.
''')
    code('''# 1. Restore the final project package. No Drive login.
import os,sys,json,hashlib,io,zipfile,shutil,subprocess,html
from pathlib import Path
from google.colab import files
from IPython.display import display,HTML,clear_output
ROOT=Path('/content/arabic_final_project_v3')
EXPECTED_MANIFEST_SHA='''+repr(expected)+'''
def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def valid_package(path):
    manifest=path/'MANIFEST.json'
    return (manifest.is_file() and file_sha(manifest)==EXPECTED_MANIFEST_SHA
        and all((path/n).is_file() and file_sha(path/n)==v for n,v in json.loads(manifest.read_text())['sha256'].items()))
if not valid_package(ROOT):
    print('Select Arabic_Final_Project.zip. Keep the ZIP file; do not upload an old notebook or old dataset ZIP.')
    uploaded=files.upload();restored=False
    for name,data in uploaded.items():
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if 'MANIFEST.json' not in z.namelist():continue
                if hashlib.sha256(z.read('MANIFEST.json')).hexdigest()!=EXPECTED_MANIFEST_SHA:continue
                if len(z.infolist())>1000 or sum(i.file_size for i in z.infolist())>250_000_000:raise ValueError('Unexpected package size')
                ROOT.mkdir(parents=True,exist_ok=True)
                for item in z.infolist():
                    target=(ROOT/item.filename).resolve()
                    if not target.is_relative_to(ROOT.resolve()) or ((item.external_attr>>16)&0o170000)==0o120000:raise ValueError('Unsafe ZIP entry')
                    if item.is_dir():target.mkdir(parents=True,exist_ok=True)
                    else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(item))
                restored=valid_package(ROOT)
                if restored:break
        except zipfile.BadZipFile:continue
    del uploaded
    if not restored:raise ValueError('Run this cell again and choose the supplied Arabic_Final_Project.zip.')
print('Final project restored. Trained weights and saved results verified.')
''')
    code('''# 2. Prepare the private Python worker. GPU optional; no restart.
RUNTIME=Path('/content/arabic_final_worker_v3')
PYTHON=RUNTIME/'bin/python'
if not PYTHON.is_file():
    subprocess.check_call([sys.executable,'-m','venv','--without-pip','--system-site-packages',str(RUNTIME)])
subprocess.check_call([sys.executable,'-m','pip','--python',str(PYTHON),'install','--quiet',
    'transformers==4.57.6','peft==0.17.1','tokenizers==0.22.1','huggingface-hub==0.36.0',
    'sentencepiece==0.2.1','sacrebleu==2.6.0'])
ENV={**os.environ,'USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1',
    'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
subprocess.check_call([str(PYTHON),'-c',"import torch; from packaging.version import Version; assert Version(torch.__version__.split('+')[0])>=Version('2.6'); print('Worker ready. GPU available:',torch.cuda.is_available())"],env=ENV)
subprocess.check_call([str(PYTHON),str(ROOT/'source/test_digital.py')],env=ENV)
subprocess.check_call([str(PYTHON),str(ROOT/'source/test_receiver.py')],env=ENV)
subprocess.check_call([str(PYTHON),str(ROOT/'source/test_erasure_receiver.py')],env=ENV)
subprocess.check_call([str(PYTHON),str(ROOT/'source/test_subword.py'),'--vocabulary',str(ROOT/'parent/tokenizer/spiece.model')],env=ENV)
print('Software checks passed. No training was started.')
''')
    code('''# 3. Read the measured results already included in your package.
release=json.loads((ROOT/'RELEASE_STATUS.json').read_text())
display(HTML('<h3>Recorded test results — 0% whole-frame loss</h3><p>'+html.escape(release['plain_language_conclusion'])+'</p>'))
rows=release['final_test_summary']
header='<tr><th>Method</th><th>SNR (dB)</th><th>Mean chrF ↑</th><th>Complex data symbols ↓</th></tr>'
body=''.join('<tr><td>'+html.escape(r['method'])+'</td><td>'+str(r['snr_db'])+'</td><td>'+format(r['chrf'],'.2f')+'</td><td>'+format(r['data_complex_channel_uses'],'.1f')+'</td></tr>' for r in rows)
display(HTML('<table border="1" cellpadding="7">'+header+body+'</table>'))
print('Scope:',release['evaluation_scope'])
print('Full assumptions and limitations: READ_ME_FIRST.txt')
if 'neural_packet_loss_summary' in release:
    print('Additional packet-loss development checks (separate from the frozen test):')
    for row in release['neural_packet_loss_summary']:
        if row['method']=='neural_protected':
            print('Neural | loss',format(100*row['packet_loss'],'.0f')+'%','| SNR',row['snr_db'],
                '| mean chrF',round(row['chrf'],2),'| validation trials',row['rows'])
''')
    md('''## 4. Enter your Arabic sentence

The protected neural mode repeats physical feature symbols to reduce noise. Its output is an experimental reconstruction and can change facts or wording. The coded-text references use error correction and CRC; failed delivery is shown clearly. The Arabic subword codec preserves the exact input by transmitting any text-normalization corrections. Its shared vocabulary has a one-time setup cost.

**Packet loss now applies to our neural model and all coded-text comparisons.** A setting of 30% gives each transmitted frame a 30% chance of being lost. The actual lost and received counts are printed. Repetitions can recover the sentence even when some frames disappear.

The neural frame is one complete feature copy; coded frames contain encoded text. Frame lengths differ, so this is a frame-loss sensitivity experiment. Set loss to **0%** to reproduce the original no-erasure channel setting. No new training is needed.
''')
    code('''# 4. Type a sentence and press Run demo. Then save the results.
import ipywidgets as widgets
sentence=widgets.Textarea(value='شمسان لا ياكل الحرام',description='Arabic:',layout=widgets.Layout(width='95%',height='75px'))
snr=widgets.Dropdown(options=[('-6 dB: weak',-6),('0 dB: medium',0),('6 dB: stronger',6)],value=6,description='SNR:')
loss=widgets.Dropdown(options=[('0%',0.),('10%',.1),('30%',.3)],value=.3,description='Packet loss:')
digital_only=widgets.Checkbox(value=False,description='Coded text only (fast; skip neural model download)')
run_button=widgets.Button(description='Run demo',button_style='primary')
save_button=widgets.Button(description='Save my results ZIP',button_style='success')
output=widgets.Output()
display(HTML('<p><b>Packet-loss update active:</b> the selected loss applies to our neural model and all coded comparisons.</p>'))
def run_demo(_):
    with output:
        clear_output(wait=True)
        if not sentence.value.strip():print('Enter one Arabic sentence first.');return
        run_button.disabled=True
        try:
            destination=ROOT/'user_examples';destination.mkdir(exist_ok=True)
            import time
            result_path=destination/('sentence_'+str(time.time_ns())+'.json')
            log_path=destination/'last_demo.log'
            command=[str(PYTHON),'-u',str(ROOT/'source/infer.py'),'--root',str(ROOT),'--text',sentence.value,
                '--snr',str(snr.value),'--packet-loss',str(loss.value),'--seed','44','--output',str(result_path)]
            if digital_only.value:command.append('--digital-only')
            print('Transmitting your sentence. The first neural run also downloads the public backbone. Please wait.')
            with log_path.open('w') as handle:
                result=subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT,env=ENV)
            if result.returncode:
                print('The worker stopped. Saved diagnostics:');print(chr(10).join(log_path.read_text().splitlines()[-18:]));return
            measured=json.loads(result_path.read_text())
            display(HTML('<p><b>Original</b></p><div dir="rtl" style="font-size:20px">'+html.escape(measured['reference'])+'</div>'))
            for row in measured['rows']:
                title={'neural_protected':'Trained neural receiver — experimental','utf8_coded_harq':'Raw UTF-8 — coded reference','compressed_utf8_coded_harq':'Compressed UTF-8 — coded reference','adaptive_subword_coded_harq':'Lossless Arabic subword — coded reference'}[row['method']]
                text=row['reconstruction'] or '[Delivery failed; no accepted text]'
                display(HTML('<hr><b>'+html.escape(title)+'</b><div dir="rtl" style="font-size:20px">'+html.escape(text)+'</div>'))
                print('chrF:',round(row['chrf'],2),'| Data symbols:',row['data_complex_channel_uses'],
                    '| Feedback bits:',row['feedback_bits'],'| Gain bits:',row['gain_manifest_bits'])
                print('Frames sent:',row['physical_transmissions'],'| Received:',row['received_transmissions'],
                    '| Lost:',row['erased_transmissions'],'| Loss probability:',str(round(100*row['packet_loss_probability']))+'%')
                if row['method']=='neural_protected':print('Physical feature repetitions:',row['physical_repetitions'],'| Wording is not CRC verified.')
                else:print('CRC accepted:',row['delivery_verified'],'| Decoder rounds:',row['decoder_rounds'])
            print('Saved this example. Press Save my results ZIP before closing Colab.')
        finally:run_button.disabled=False
def save_results(_):
    with output:
        archive=shutil.make_archive('/content/Arabic_Final_Project_With_My_Examples','zip',root_dir=ROOT)
        print('Downloading:',Path(archive).name)
        files.download(archive)
run_button.on_click(run_demo);save_button.on_click(save_results)
display(sentence,snr,loss,digital_only,widgets.HBox([run_button,save_button]),output)
''')
    md('''The package also contains reproducible receiver training commands and frozen evaluation scripts. Running the notebook performs inference and software checks only. The held-out evaluation and scientific scope are recorded in the results files; a successful demo does not establish superiority over the coded-text references.
''')
    for i,c in enumerate(cells):c['id']='arabic-final-'+str(i)
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'colab':{'name':'Arabic_Final_Code.ipynb'}},'cells':cells}
    path=HERE.parent/'Arabic_Final_Code.ipynb';path.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    (PACKAGE/'Arabic_Final_Code.ipynb').write_bytes(path.read_bytes())
    print(path,path.stat().st_size)

if __name__=='__main__':build()
