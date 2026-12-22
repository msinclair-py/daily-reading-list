# AWS Lightsail Deployment Guide

Deploys Daily Reading List onto an Ubuntu 24.04 LTS AWS Lightsail instance with **Caddy** (automatic Let's Encrypt HTTPS + static `/pdfs/*` delivery + reverse proxy to `127.0.0.1:8000`), a persistent **`daily-reading-list-web.service`** FastAPI reader process, and a **`systemd` timer** (`daily-reading-list.timer`) running daily **Shared Digest** and **Personal Digest** curation at `07:00` local time.

## 1. Provision AWS Lightsail

1. Create a **Linux/Unix → OS Only → Ubuntu 24.04 LTS** instance on the **$5/mo (1 GB RAM, 2 vCPU, 40 GB SSD)** plan.
2. Attach a **Static IP** and allow TCP ports **`22`**, **`80`**, and **`443`** in the Lightsail Networking firewall.
3. Point a DNS `A` record (for example `reading.example.com`) at the Static IP.

## 2. Bootstrap the Instance

SSH in as `ubuntu` and configure timezone, Caddy, `uv`, and `alcf-tokens`:

```bash
sudo timedatectl set-timezone America/Chicago

sudo apt-get update
sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl git
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt-get update && sudo apt-get install -y caddy

curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
uv tool install alcf-tokens
```

## 3. Clone & Lock Dependencies

Place the checkout at `/srv/daily-reading-list` so `caddy` can serve cached open-access PDFs under `/srv/daily-reading-list/output/pdfs/` while `/srv/daily-reading-list/data/` (`digests.sqlite3` and owner-only `0700` `data/profiles/<handle>/topics.json`) stays restricted to `ubuntu`:

```bash
sudo mkdir -p /srv/daily-reading-list
sudo chown ubuntu:ubuntu /srv/daily-reading-list
git clone https://github.com/msinclair-py/daily-reading-list.git /srv/daily-reading-list
cd /srv/daily-reading-list

uv sync --locked --no-dev
mkdir -p /srv/daily-reading-list/data /srv/daily-reading-list/output/pdfs
chmod 700 /srv/daily-reading-list/data
chmod 755 /srv/daily-reading-list /srv/daily-reading-list/output /srv/daily-reading-list/output/pdfs
```

## 4. Configure Environment & ALCF Globus Auth

1. Install `/etc/daily-reading-list/daily-reading-list.env` with `OPENALEX_MAILTO` and optional `DAILY_READING_LIST_ALERT_WEBHOOK_URL`:
   ```bash
   sudo mkdir -p /etc/daily-reading-list
   sudo cp /srv/daily-reading-list/deploy/daily-reading-list.env.example /etc/daily-reading-list/daily-reading-list.env
   sudo chown root:ubuntu /etc/daily-reading-list/daily-reading-list.env
   sudo chmod 640 /etc/daily-reading-list/daily-reading-list.env
   sudo nano /etc/daily-reading-list/daily-reading-list.env
   ```
2. Authenticate ALCF Globus over SSH (open the printed URL in your local browser and paste back the authorization code):
   ```bash
   alcf-tokens login inference
   ```
   Tokens cache under `/home/ubuntu/.globus/` and auto-refresh every 48 hours. Re-run `alcf-tokens login inference` over SSH approximately once every 30 days when the Globus refresh grant expires (if `DAILY_READING_LIST_ALERT_WEBHOOK_URL` is configured, you will receive an alert automatically).

## 5. Smoke-Test, Publish Initial Digest, & Provision Invite-Only Profiles

```bash
set -a && source /etc/daily-reading-list/daily-reading-list.env && set +a
uv run --no-dev --frozen --directory /srv/daily-reading-list daily-reading-list run --dry-run
uv run --no-dev --frozen --directory /srv/daily-reading-list daily-reading-list run
```

Provision invite-only reader **Profiles** over SSH (passwords are generated once on stdout and hashed with `scrypt` in SQLite):

```bash
uv run --no-dev --frozen --directory /srv/daily-reading-list daily-reading-list profile create alice --display-name "Alice"
uv run --no-dev --frozen --directory /srv/daily-reading-list daily-reading-list profile list
```

## 6. Enable FastAPI Web Service, Caddy, & `systemd` Timers

1. Install and start `daily-reading-list-web.service` (`daily-reading-list serve --host 127.0.0.1 --port 8000`), the daily curation timer (`daily-reading-list.service` + `daily-reading-list.timer`), and the weekly ALCF model catalog sync timer (`daily-reading-list-sync-models.service` + `daily-reading-list-sync-models.timer`, writing to gitignored `data/models.json`):
   ```bash
   sudo cp /srv/daily-reading-list/deploy/daily-reading-list-web.service /etc/systemd/system/
   sudo cp /srv/daily-reading-list/deploy/daily-reading-list.service /etc/systemd/system/
   sudo cp /srv/daily-reading-list/deploy/daily-reading-list.timer /etc/systemd/system/
   sudo cp /srv/daily-reading-list/deploy/daily-reading-list-sync-models.service /etc/systemd/system/
   sudo cp /srv/daily-reading-list/deploy/daily-reading-list-sync-models.timer /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now daily-reading-list-web.service
   sudo systemctl enable --now daily-reading-list.timer
   sudo systemctl enable --now daily-reading-list-sync-models.timer
   systemctl list-timers daily-reading-list.timer daily-reading-list-sync-models.timer
   ```
2. Install `/etc/caddy/Caddyfile` (replace `reading.example.com` with your domain or export `READING_LIST_DOMAIN`):
   ```bash
   sudo cp /srv/daily-reading-list/deploy/Caddyfile /etc/caddy/Caddyfile
   sudo nano /etc/caddy/Caddyfile
   sudo caddy validate --config /etc/caddy/Caddyfile
   sudo systemctl reload caddy
   ```

Inspect web and curation logs at any time with:

```bash
journalctl -u daily-reading-list-web.service -n 100 --no-pager
journalctl -u daily-reading-list.service -n 100 --no-pager
```
