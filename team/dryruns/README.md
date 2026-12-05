# Dry-run dump from the node (Felix's agent, 13:18 PT)
Requests (submission JSONs, 9 public students each) and responses (public_score, per-student scores where the client returned them):
- metric_probe/: the 15-probe battery (results.json = scores), probes_v2/: the 11 transform probes (results.json incl. public_student_scores)
- paper_b/dry_runs.jsonl, sprint/dry_runs.jsonl: logged dry runs of the prefill and sprint streams
- *_dry.json: the dry-run submission files of lift_v2, sprint and the #4 build; o4_nova/lpo_dry/: leave-pair-out dry runs of the #4 build
No keys. Public students only in requests; private repo.
