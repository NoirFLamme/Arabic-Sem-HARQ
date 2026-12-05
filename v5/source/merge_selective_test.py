"""Merge all predeclared SNR shards; no filtering, ranking or retuning."""
import argparse,json
from pathlib import Path
from experiment import dump
from evaluate_selective import verify_freeze,summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();root=args.root;out=args.output
    freeze=json.loads((root/'selective/FROZEN_FOR_TEST.json').read_text());verify_freeze(root,freeze)
    rows=[];selection=None;reports=[]
    for name,snr in [('minus6',-6),('zero',0),('plus6',6)]:
        folder=out/'shards'/name;done=json.loads((folder/'COMPLETE.json').read_text())
        assert done['completed'] and done['shard_snr']==snr
        assert json.loads((folder/'protocol.json').read_text())==freeze
        chosen=json.loads((folder/'selection.json').read_text())
        if selection is None:selection=chosen
        else:assert chosen==selection
        chunk=[json.loads(s) for s in (folder/'trials.jsonl').read_text().splitlines() if s]
        assert len(chunk)==done['actual_rows']==32*2*2*7
        assert all(r['snr_db']==snr for r in chunk)
        rows+=chunk;reports.append(done)
    assert len(rows)==2688
    keys={(r['method'],r['position'],r['trial'],r['snr_db'],r['packet_loss_probability']) for r in rows}
    assert len(keys)==len(rows)
    with (out/'trials.jsonl').open('w') as handle:
        for row in rows:handle.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    dump(out/'selection.json',selection);dump(out/'protocol.json',freeze);dump(out/'summary.json',summary(rows))
    dump(out/'COMPLETE.json',{'completed':True,'actual_rows':len(rows),'expected_rows':2688,'scope':'fresh_test',
        'test_used_for_training':False,'model_selection_after_test':False,'shards':reports,'summary':summary(rows)})
    print('ALL_PREDECLARED_TEST_SHARDS_MERGED',len(rows),flush=True)


if __name__=='__main__':main()
