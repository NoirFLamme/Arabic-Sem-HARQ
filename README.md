# Arabic SemHARQ ACK checks

This package adds two stopping-rule experiments to the Arabic V5 dynamic FIR implementation. All three arms keep the same AraT5 checkpoint, codec, FDE, FIR and repair cap. A check can veto an ACK that the existing SNR/entropy rule would send. Packet selection stays the same on the shared prefix of a trial.

| Arm | What it checks |
| --- | --- |
| Baseline | Existing SNR and average decoder entropy rule |
| Receiver only | Adds a small logistic classifier using signal quality, mean and upper-tail token entropy, minimum chosen-token probability, change from the previous reconstruction, FDE risk, observed-feature fraction, and round index |
| Learned tag | Adds a learned verification score from the received 32-bit tag and the candidate sentence. The tag is a hard binary projection trained from Arabic word and character features. The verifier scores the weighted agreement between the sender's tag and the candidate's tag. |

The learned tag is inspired by Jiang et al.'s Sim32 design. This implementation uses hashed Arabic n-grams and a small learned projection. It is not a reproduction of their Transformer verifier. The tag arm adds an 8-bit CRC and triple repetition BPSK. Every physical data copy carries a protected tag that shares its frame erasure. Non-erased tags receive independent Rician fading and Gaussian noise, and the receiver combines their soft evidence. A missing valid tag prevents ACK. Every physical copy, including erased ones, costs 120 extra **forward symbols**. This comparison accounts for payload and tag symbols separately, under the same perfect channel state information and feedback assumptions as V5.

Both checks are trained on exact-recovery labels from V5 rollouts. The tag also trains on exact positives and controlled number or negation changes. Exactness is a training proxy. Non-exact ACKs can include paraphrases; the evaluation exports examples for judging which ones changed meaning. A fixed 12-pair Arabic challenge set checks paraphrases and changes to names, numbers, places, roles and negation with an ideal received tag. Those pairs are a diagnostic and are excluded from fitting and threshold selection.

## Run on Slurm

Extract this separate project next to your existing dynamic-FIR project. From the new directory, point Slurm at the Python environment that worked on your compute nodes. For a local AraT5 backbone, reuse your existing SEMHARQ_BASE setting if needed.

~~~bash
cd ~/projects
unzip Arabic_SemHARQ_ACK_Checks.zip
cd Arabic_SemHARQ_ACK_Checks
export SEMHARQ_PYTHON="$HOME/projects/Arabic_SemHARQ_Dynamic_FIR/.venv-slurm/bin/python"
"$SEMHARQ_PYTHON" smoke_test.py
sbatch --export=ALL -p A5000 -A grp_ayazkhan ack_checks.slurm 32 16 16
~~~

The job arguments are training, calibration and evaluation limits. The small job is a workflow check. If it completes, submit the larger run:

~~~bash
sbatch --export=ALL -p A5000 -A grp_ayazkhan ack_checks.slurm 192 64 64
~~~

The job runs collection, fitting and evaluation in sequence. Collection runs through available rounds even if the current ACK rule would have stopped. Fitting trains the two check models and picks a threshold for each on the disjoint calibration articles. Each threshold minimizes non-exact ACKs while retaining at least 90% of the baseline exact ACK count on calibration. The calibration file indicates when this target is unsupported or infeasible. Evaluation runs the three arms closed-loop on the same articles and channel seeds at 6 dB and 0%/30% frame erasure. The default uses the bundled V5 train/validation/test splits. This separates the new checks' fit and evaluation examples. For publication, report that these are bundled V5 articles and use genuinely unseen external articles for an independent test. To select them, pass a fourth job argument with a JSONL path.

~~~bash
sbatch --export=ALL -p A5000 -A grp_ayazkhan ack_checks.slurm 192 64 128 heldout_arabic.jsonl
~~~

Custom JSONL rows contain a text field and preferably article_id and an optional integer seed. Training and calibration can also use external files with --train-cases and --calibration-cases in the collect command. Exact text hashes and article IDs are checked for overlap. Run the stage-specific --help commands to change SNR, erasure rate, repair policy or cap. With external data, give article IDs consistently across splits.

## Reports

The log is semharq-ack-JOB_ID.log. Results are under runs/JOB_ID.

- results/summary.csv reports exact ACKs, non-exact ACKs, chrF, rounds, forward symbols including the tag, and feedback bits.
- results/paired_deltas.csv compares each new rule with the baseline on the same trial.
- results/paired_trials.jsonl contains original and reconstructed sentences, per-round signals, vetoes, frame erasures and packet indices.
- results/review_nonexact_acks.csv queues accepted non-exact reconstructions for human review. Fill meaning_changed and error_type before making a semantic-success claim.
- checks/calibration.json records threshold selection and calibration support. checks/contrast_scores.csv shows how the learned tag scores deliberately changed or paraphrased Arabic pairs without channel noise.

Report exact ACK count and total forward symbols alongside non-exact ACKs. A lower false-accept count can result from accepting fewer messages. Treat the pilot as an integration check. Select model or stopping settings on calibration only.

## Reference

Peiwen Jiang, Chao-Kai Wen, Shi Jin and Geoffrey Ye Li. Deep Source-Channel Coding for Sentence Semantic Transmission With HARQ. IEEE Transactions on Communications, 2022. https://doi.org/10.1109/TCOMM.2022.3180997
