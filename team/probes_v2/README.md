# probes_v2: dry-run JSONs for the 9 public students (DRY RUN ONLY)
X0 = leave-pair-out (out-of-sample) prior beliefs, identity; X1 = zero cells <0.1; X2/X3 = sharpen p'=rq/(rq+1-q) with r=3/10; X4/X5 = hard threshold at 0.15/0.30; X6 = X2 + controls empty.
F1/F2 = positive/negative probability curves; F3/F4 = token-amount tests.
Run each with DistillationPrediction(json).submit(dry_run=True) and record public_score + public_student_scores. Decision: if X2 or X3 beats X0 by >= 2 public points, apply that transform in make_submission (ranking/class-balanced metric); otherwise keep calibrated q.
