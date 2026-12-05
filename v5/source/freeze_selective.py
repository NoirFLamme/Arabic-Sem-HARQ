"""Immutable prospective freeze before fresh test content is opened."""
import argparse,json,zipfile,hashlib
from datetime import datetime,timezone
from pathlib import Path
from experiment import dump,sha


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args();root=args.root
    done=json.loads((root/'results/selective_development/COMPLETE.json').read_text())
    if not done['completed'] or done['scope']!='validation':raise ValueError('Complete development before freezing')
    protocol=json.loads((root/'selective/PROTOCOL.json').read_text())
    excluded=set(json.loads((root/'source/previously_examined_test_protocol.json').read_text())['selected_ids'])
    excluded.update(json.loads((root/'results/final_test/selection.json').read_text())['ids'])
    if len(excluded)!=96:raise ValueError('Review exclusions: expected prior 64+32')
    assets=['parent/dataset_source.zip','parent/codec_best.pt','parent/adapter_best/adapter_model.safetensors',
        'parent/tokenizer/spiece.model','receiver/receiver_best.pt','selective/selective_best.pt','selective/PROTOCOL.json','selective/training_config.json']
    # Build independence exclusions from TRAIN/VALIDATION only, before test access.
    articles=set();text_hashes=set()
    with zipfile.ZipFile(root/'parent/dataset_source.zip') as archive:
        for split in ['train.jsonl','validation.jsonl']:
            name=next(n for n in archive.namelist() if Path(n).name==split)
            for line in archive.read(name).decode().splitlines():
                if line.strip():
                    row=json.loads(line);articles.add(str(row['article_id']))
                    text_hashes.add(hashlib.sha256(' '.join(row['text'].split()).encode()).hexdigest())
    frozen={'version':'v4_selective_fde_fir','frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'test_intent':protocol['new_test_intent'],'protocol':protocol['protocol'],'excluded_test_ids':sorted(excluded),
        'excluded_trainval_article_ids':sorted(articles),'excluded_trainval_text_hashes':sorted(text_hashes),
        'source_hashes':{p.relative_to(root).as_posix():sha(p) for p in sorted((root/'source').glob('*.py'))},
        'weight_hashes':{n:sha(root/n) for n in assets},'development_summary_sha256':sha(root/'results/selective_development/summary.json'),
        'scope':'Arabic selective FDE/FIR adaptation; CRC stop. Not original vehicle/multitask training.',
        'new_test_read_at_freeze':False,'training_or_tuning_after_test_allowed':False}
    target=root/'selective/FROZEN_FOR_TEST.json'
    if target.exists():raise ValueError('Freeze exists; never replace it silently')
    dump(target,frozen);print('FROZEN_FOR_FRESH_TEST',sha(target),flush=True)


if __name__=='__main__':main()
