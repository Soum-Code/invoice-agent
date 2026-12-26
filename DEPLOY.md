# Put it on a server

**Not tried yet on a real server.** On 25 December 2026 the whole setup ran on one laptop with the trained model: HTTPS, login,
upload, reading on the processor, approval and export all worked, with one synthetic invoice.
You need an AWS account and a domain name. Both are yours to open, and both can cost money.

## 1. The server

- Ubuntu 24.04, 16 GB memory, 40 GB disk. The model needs about 4 GB of memory, and more memory does not make it faster.
- Open only ports 80 and 443 to everyone. Open port 22 to your own address only.
- Point your domain's A record to the server.
- Set a budget alert in AWS Billing before you start the server.

There is no GPU in this plan. On a 16-thread laptop processor one real invoice took about 80 seconds. A small server has fewer
threads, so expect it to be slower, and measure it before you promise anything.

## 2. Install

```bash
curl -fsSL https://get.docker.com | sudo sh
git clone YOUR_REPOSITORY invoice-agent && cd invoice-agent
mkdir gguf      # copy qwen3.5-4b-invoices-Q4_K_M.gguf (the trained model) and mmproj-F16.gguf here
```

Make a file named `.env` on the server. Never put it in git.

```
DB_PASSWORD=     # letters and digits only; make one with: openssl rand -hex 24
DOMAIN=invoices.example.com
OUR_GSTIN=       # the business that receives the invoices; every invoice must be addressed to it
AUTO_APPROVE=0    # 1 has no effect without OUR_GSTIN
DELETE_AFTER_HOURS=
```

## 3. Start

```bash
alias dc='sudo docker compose -f docker-compose.yml -f docker-compose.prod.yml'
dc up -d --build
dc exec app python -m invoice.users YOUR_NAME     # asks for a password
curl https://invoices.example.com/health
```

## 4. Look after it

| Task | Command |
|---|---|
| See problems | `dc logs --tail 100 worker app` |
| Back up | `mkdir -p backups && dc exec -T db pg_dump -U postgres -Fc postgres > backups/$(date +%F).dump` |
| Restore | `dc stop app worker && dc exec -T db pg_restore -U postgres -d postgres --clean --if-exists < backups/FILE.dump && dc start app worker` |
| Update | `git checkout main && git pull && dc up -d --build` |
| Go back | `git checkout OLD_COMMIT && dc up -d --build` |

Backup and restore were tested on a laptop on 26 December 2026, on the same database and on an empty one.
Copy backups to another place. A backup on the same server is lost with it. Backups contain invoice photos.

## Before real invoices from a business

- Get written permission from the business.
- Set `DELETE_AFTER_HOURS` for a public demo, and use synthetic invoices only.
- Keep `AUTO_APPROVE=0` until RESULTS.md shows an error limit the business accepts.
