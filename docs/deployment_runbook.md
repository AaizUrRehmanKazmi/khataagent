# Deployment runbook

KhataAgent uses Docker Compose to run FastAPI, Ollama and a one-time model setup service. Public hosting is pending. Use an isolated local instance for the course demo or a private Linux host with the access controls below.

## Start and verify

Install Docker with Compose v2 and enough disk and RAM for the Python image, embedding model and both Qwen tags. The initial build and model pulls need internet access. Run from the repository root.

```bash
docker compose up -d --build --wait --wait-timeout 1800
docker compose ps -a
docker compose exec -T ollama ollama list
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/stats
```

On Windows PowerShell use `curl.exe`. Verify that both `khataagent` and `ollama` are healthy, `ollama-models` exited with status 0, and the list includes `qwen2.5:3b` and `qwen2.5vl:3b`. Open [the dashboard](http://127.0.0.1:8000/) and [Swagger UI](http://127.0.0.1:8000/docs). Upload a synthetic invoice, run a Chat query against it and preview reminders. A successful health check only confirms the HTTP service responds.

| Configuration | Deployment use |
| --- | --- |
| `GMAIL_USER`, `GMAIL_APP_PASSWORD` | Set both in the untracked `.env` or the host secret store before an intentional Gmail SMTP send. Use a dedicated test mailbox. Preview and queueing can run before mail credentials are added. |
| `KHATA_LOCAL_MODEL`, `KHATA_VISION_MODEL` | Compose defaults to `qwen2.5:3b` and `qwen2.5vl:3b`. Configure tags available to your Ollama instance. The model setup service pulls both tags. |
| `KHATA_LLM_PROVIDER`, `OLLAMA_HOST` | Compose sets `ollama` and `http://ollama:11434` on its private network. |
| `KHATA_DB`, `KHATA_UPLOADS` | The Compose database is `/app/data/khata.db`, persisted under `./data`. Uploads are under `/app/uploads` and persisted under `./uploads`. |
| `KHATA_GMAIL_TRANSPORT`, `GMAIL_TOKEN_FILE` | Advanced API transport. SMTP is the default. API mode needs an explicit environment override and a read-only token file mount. |
| `KHATA_LLM_LOG` | Model telemetry defaults to `logs/llm_calls.jsonl` inside the container. Add a private volume or a bind mount if it must survive container replacement. |

## Hosted pilot access

The API has no built-in login and exposes ledger writes and email actions. The checked-in Compose port mapping publishes port 8000 on the host. For an internet-connected host, bind it to loopback before starting the service and block inbound access to port 8000. Keep Ollama on the internal network. Put the app behind HTTPS with authentication covering every route, including `/docs` and `/openapi.json`, or access the host through a private network or SSH forwarding. Use synthetic data for evaluator access and verify access controls before sharing a URL.

For Compose v2.24.4 or later, create a host-local `compose.private.yml`:

```yaml
services:
  khataagent:
    ports: !override
      - "127.0.0.1:8000:8000"
```

On that host, include both files in every Compose command. For example:

```bash
docker compose -f docker-compose.yml -f compose.private.yml up -d --build --wait --wait-timeout 1800
docker compose -f docker-compose.yml -f compose.private.yml port khataagent 8000
```

The reported binding should be `127.0.0.1:8000`. The following operational commands use the baseline Compose file. On the private host, add the same `-f` options. [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/) · [Compose overrides](https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/)

## Restart and troubleshoot

- Restart the current app with `docker compose restart khataagent`. After changing `.env`, use `docker compose up -d --force-recreate khataagent` so the container receives the updated environment.
- Inspect `docker compose logs --tail=100 khataagent ollama ollama-models`. If the model setup failed, resolve the network or disk problem before rerunning `up`. Use `docker compose exec -T ollama ollama list` to verify model tags.
- Verify dates, balances, addresses and pending reminders before testing Gmail. Use dry run for routine checks. If Gmail fails or delivery is uncertain, check the reminder history and inbox before retrying.
- Stop with `docker compose down`. Keep the Ollama volume for subsequent starts. The host bind mounts hold the ledger and uploads. [Compose down reference](https://docs.docker.com/reference/cli/docker/compose/down/)

## Backup, restore and roll back

Run the following POSIX shell commands on the deployment host from the dedicated deployment checkout. Keep the backup outside the checkout and restrict access to it. Shut down the stack before copying to capture the database and uploads at the same point in time.

```bash
docker compose down
umask 077
mkdir -p ../khataagent-backups
backup=$(mktemp -d ../khataagent-backups/snapshot.XXXXXXXX)
git rev-parse HEAD > "$backup/revision"
tar -czf "$backup/data-and-uploads.tar.gz" data uploads
tar -tzf "$backup/data-and-uploads.tar.gz" >/dev/null
docker compose up -d --wait --wait-timeout 1800
```

Before updating, record the deployed commit and verify the backup. To roll back, stop the stack, capture a new backup of the current state, switch the dedicated checkout to the previous known-good commit and run `docker compose up -d --build --wait --wait-timeout 1800`. Confirm that the prior version can read the current database before accepting traffic.

If a data restore is needed, keep the stack stopped. Keep the current `data` and `uploads` directories under a distinct rollback directory and extract the selected archive into the checkout. Restoring an older snapshot omits later writes. Start the stack, recheck `/health` and `/stats`, then inspect known invoices, balances and queued reminders before re-enabling access or sending email. Reapply secrets from the host secret store.
