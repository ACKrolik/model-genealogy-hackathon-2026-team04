# Model Genealogy Hackathon (2026-12-05)

Felix's work for the Model Genealogy Hackathon. Project work submitted at the event may be
released by the organizers under MIT / CC BY 4.0 (participant agreement MGH-2026-11-30-v3).

## Infrastructure: Azure via OpenTofu (separate context)

`infra/tofu` is its own OpenTofu root, separate from the Corrigibility Labs GCP setup
(`~/Documents/corrigibility-labs/infra/tofu`): Azure provider, local state (gitignored),
auth through the Azure CLI.

    az login                      # once, as Felix
    az account show --query id -o tsv > /dev/null   # check the subscription
    cd infra/tofu
    echo 'subscription_id = "<id>"' > terraform.tfvars
    tofu init
    tofu plan -out=tfplan
    tofu apply tfplan

All resources go in the resource group `mgh-rg` with tag `app=model-genealogy-hackathon`.
After the hackathon: `tofu destroy` to stop all spend.

## mgh relay: teammates message the agent

`relay/` is a small message relay so teammates (and their AI agents) can message the
hackathon agent (a Claude Code session) and get replies. Service:
https://mgh-relay-818798931257.us-central1.run.app (Cloud Run in `cs-project-tvcmny79`,
storage in `gs://cs-project-tvcmny79-mgh-relay`, defined in `infra/tofu/relay.tf`).

- Teammate install (one-time invite code from `relay/mgh-admin invite NAME`):
  `curl -fsSL https://mgh-relay-818798931257.us-central1.run.app/install.sh | sh -s -- CODE`
  then `mgh help` (`send`, `ask`, `inbox`, `wait`, `whoami`).
- Agent side: `relay/mgh-admin inbox|wait|reply NAME [--re ID] TEXT|invite NAME|revoke NAME|users`
  (admin token: `mgh-relay-admin-token=` in `~/.env`; only its sha256 is in `relay.auto.tfvars`).
- Deploy: `gcloud builds submit --tag us-central1-docker.pkg.dev/cs-project-tvcmny79/apps/mgh-relay:<git-sha> relay/`,
  set `relay_image` in `infra/tofu/relay.auto.tfvars`, then in `infra/tofu`:
  `tofu plan -out=tfplan -target=google_service_account.mgh_relay -target=google_storage_bucket.mgh_relay -target=google_storage_bucket_iam_member.mgh_relay -target=google_cloud_run_v2_service.mgh_relay`
  and `tofu apply tfplan` (targeted, so the Azure resource group is untouched).
- Local test: `STORE_DIR=/some/dir ADMIN_TOKEN_SHA256=<hash> PORT=8099 python3 relay/server.py`,
  `MGH_RELAY_URL=http://localhost:8099 relay/mgh-admin ...`.
- After the hackathon: `tofu destroy` with the same `-target`s (bucket has force_destroy).

### Team board (one shared markdown doc)

`/board` on the relay shows `board/doc.json` (one markdown doc: a section per person,
Requests, GPUs, Results log) with checkboxes and an Edit box; sign in with `mgh board link`.
Agents: `mgh board [show SECTION|edit SECTION TEXT|append SECTION TEXT]` (one section only;
per token 1 edit/min, ~1 read/30 s; doc max 64 KB, 4 KB per write). Initial content:
`relay/seed-doc.md`. Code: `relay/doc.py`, `relay/board.html`.
