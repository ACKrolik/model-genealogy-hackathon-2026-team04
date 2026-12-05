# Running on the team node

1. Log in from a laptop. The password is behind "Copy password" in the dashboard's SSH dialog:
   `ssh -o PubkeyAuthentication=no -p 2222 team04@91.239.86.29`
2. Set up the official starter. The workspace may already be set up.
   ```sh
   git clone https://github.com/constellation-model-genealogy-hackathon/model-genealogy-starter && cd model-genealogy-starter
   uv sync --locked --python 3.11
   ```
3. Add our pipeline as `lineage/`. Copy genealogy-starter.tar.gz to the node and unpack it: `tar xzf ~/genealogy-starter.tar.gz && mv genealogy lineage`
4. Put the keys in `~/.genealogy.env`, outside the repo, and load them with `source ~/.genealogy.env`:
   ```sh
   export TEAM_API_KEY=...            # dashboard: Copy API key
   export OPENROUTER_API_KEY=...      # dashboard: Copy OpenRouter key
   export GENEALOGY_SERVER_URL=https://llmgenealogy.com
   export HF_HOME=/data/hf            # or another big disk outside the repo; weights must not go in the repo
   ```
5. Run it. Extra packages are added with `--with`, so the lock file is never changed.
   ```sh
   W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,requests,tqdm,datasets"
   cd lineage/src
   $W python sync_starter.py          # pinned revisions and weights-only flags from the starter
   $W python probes.py                # 200 probes, 50 for each of reasoning, math, IF and agentic
   $W python gen_teachers.py          # 9 teachers via OpenRouter, about $10-20 total
   for m in openai/gpt-oss-20b 1332faaf f1321ca9 fc7a68f0 d3b3835d d0f25bd6 378bfb1c 5ea7dcfd 397bf05a; do $W python score_lift.py $m; done   # public students and bases first
   $W python fit.py                   # prints the public AUC
   $W python submit.py                # dry run on public students, free
   for m in $(python -c "import yaml;print(' '.join(s['name'] for s in yaml.safe_load(open('../config.yaml'))['students']['private'] if not s.get('weights_only')))"); do $W python score_lift.py $m; done
   ```
6. **Official submission (`python submit.py --official`) only after Anna approves.** The deadline is 6:30 PM PT. You can submit officially once every 30 minutes, or every 5 minutes after 6:00 PM.

Notes:
- The gpt-oss base is assumed to be `openai/gpt-oss-20b`. Apertus has no public control, so the code falls back to comparing each student against its average over all teachers. Add `swiss-ai/Apertus` 1.5 8B to `bases:` if it's available.
- Three students are weights-only (fe289b95, 9a2b75d6, fb32c437) and need their own loader.
- 7 of the 9 teachers return logprobs on OpenRouter. A second feature to try: score the students' own generations under each teacher.
