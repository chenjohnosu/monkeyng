# Administrator guide

How to install, update, back up and restore monkeyNG on one Windows PC with an NVIDIA GPU (tested on an RTX 4090, 24 GB).
For the team's own guide, see [docs/user_guide](docs/user_guide/).

| Part | Where it runs | Address |
| --- | --- | --- |
| Ollama (the language model) | Windows | port 11434 |
| `monkey-webui` (Open WebUI: chat, documents, accounts) | Docker in WSL | `https://<pc-name>:3000` |
| `monkey-reports` (report page and jobs) | Docker in WSL | `https://<pc-name>:3100` |
| `monkey-gateway` (queue in front of Ollama) | Docker in WSL | internal only |
| `monkey-https` (encrypts both pages) | Docker in WSL | ports 3000 and 3100 |

Commands marked *PowerShell* run in Windows; all others run in WSL, in the project folder.

## Install

1. **Ollama.** Install it from [ollama.com](https://ollama.com), then in *PowerShell*:
   ```powershell
   ollama pull gemma4:31b-it-qat
   [Environment]::SetEnvironmentVariable("OLLAMA_HOST", "0.0.0.0:11434", "User")
   [Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
   [Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
   [Environment]::SetEnvironmentVariable("LLAMA_ARG_CTX_CHECKPOINTS", "3", "User")
   [Environment]::SetEnvironmentVariable("LLAMA_ARG_CACHE_RAM", "1024", "User")
   ```
   Quit Ollama from the system tray and start it again. The last two keep long chats from filling the PC's memory, which Ollama
   reports as `CUDA error: out of memory`. They apply to every model on the PC.
2. **Docker** in WSL 2, with Compose. Python 3.11 or later is also needed in WSL (`python3 --version`).
3. **Secret key.** Do this once and keep the file; a new key signs everyone out.
   ```bash
   [ -f .env ] || (umask 077; echo "WEBUI_SECRET_KEY=$(openssl rand -hex 32)" > .env)
   ```
4. **Backup folder.** Name it once; all commands use it.
   ```bash
   mkdir -p /mnt/c/Users/<you>/monkeyng-backups
   echo "MONKEY_BACKUP_DIR=/mnt/c/Users/<you>/monkeyng-backups" >> .env
   ```
5. **HTTPS.** Use the full name that people type in the browser.
   ```bash
   echo "MONKEY_HOST=<pc-name>" >> .env
   sudo scripts/admin.py https-request <pc-name> --subject "/C=US/ST=<state>/O=<organization>"
   ```
   This makes the private key and a temporary certificate, so traffic is encrypted from the start, but browsers show a warning. See
   [HTTPS](#https) for the real certificate.
6. **Start everything.** The first build downloads several gigabytes.
   ```bash
   sudo scripts/admin.py update
   ```
7. **Administrator account and settings.**
   ```bash
   sudo scripts/admin.py add-user you@example.com "Your Name" --admin
   sudo scripts/admin.py setup
   ```
   `setup` turns off sign-up and API keys, connects Open WebUI to the gateway, lets members use knowledge bases and share them with chosen
   colleagues, and installs the chat tool, the "Analysis Running" message, the link to the report page, the Monkey Analyst model and three made-up example interviews. Other settings
   stay as they are. Run it again at any time; `setup --check` only shows what differs.
8. **Network.** In *PowerShell* as administrator, choose who may connect. List only networks you control, separated by commas:
   ```powershell
   New-NetFirewallRule -DisplayName "monkeyNG" -Direction Inbound -Protocol TCP -LocalPort 3000,3100 -RemoteAddress <network>,<network> -Action Allow
   ```
   Ollama has no login. If no other computer needs it, do not open port 11434 to the network.
9. **Daily backup**, see below. Then add people with `add-user`.

## Administer

Everything is done on this PC with `sudo`; no web page is needed.

| Command: `sudo scripts/admin.py ...` | What it does |
| --- | --- |
| `users` | Lists the accounts |
| `add-user EMAIL "NAME"` | Creates an account; press Enter at the password to get a temporary one. `--admin` makes an administrator |
| `password EMAIL` | Sets a new password and signs the person out |
| `role EMAIL user` (or `admin`, `pending`) | Changes what the account may do; `pending` blocks it |
| `https`, `https-request`, `https-install` | See [HTTPS](#https) |
| `jobs`, `cancel-job N`, `delete-job N` | Lists, stops or deletes reports |
| `check-report N` | Checks a finished report, see below |
| `setup`, `setup --check` | Applies or checks the settings |
| `backup`, `backups`, `restore FILE` | See below |
| `archive-model`, `check-archive` | Keeps the model for a study, see [Back up](#back-up) |
| `update`, `rollback` | See below |

Members of the PC's `docker` group can do the same without `sudo`, so give that group to administrators only. Web accounts with the administrator
role can still change settings in Open WebUI, and see all reports on the report page.

### Check a report without showing it to anyone

`sudo scripts/admin.py check-report N` checks report N on this PC with the local model. Use it when a developer or an outside assistant has to know
whether the analysis works, but may not see the documents.

- **It prints only fixed sentences and numbers**, such as `Quotes not word for word: 0`: no names, file names or quotes, so you can pass it on. For a
  failed job it gives the type of error and the place in the code, never the message.
- **The private review** appears on the Reports page as **Open review**. It shows every doubtful result with its quote, and ten random results for you
  to judge. It quotes the documents, so do not share it. It is deleted with the report.

It checks that quotes are word for word, that every document was read to its end, that labels fit their quotes, and that no code was lost when parts
were joined. The local model can repeat its own mistakes, so judge the ten results yourself.

## HTTPS

All traffic to both pages is encrypted. An old `http://` link to the same port is sent on to `https://`.

1. Send `certs/server.csr` to your organization's certificate authority, and ask for a server certificate in PEM (Base64) form with its chain.
   The private key, `certs/server.key`, never leaves the PC; nobody needs it, the authority included.
2. Install the answer. It is checked against the key first, and the pages restart in a few seconds:
   ```bash
   sudo scripts/admin.py https-install FILE
   ```
`sudo scripts/admin.py https` shows how long the certificate is valid, and `setup --check` warns 30 days before it ends. To renew it, send the same
request again. `certs/` is not in the backups: on a new PC, make a new request.

**Plain HTTP instead.** On a trusted internal network you can turn encryption off. Logins and documents then cross the network readable to
anyone who can listen in. Add this line to `.env` (remove it to go back to HTTPS), then run `docker compose up -d --no-build`:
```
COMPOSE_FILE=docker-compose.yml:docker-compose.http.yml
```
Pages then open at `http://<pc-name>:3000` and `:3100`. Anyone who used the HTTPS address must first clear the browser's cookies and cached files
for that address, or the browser keeps going back to HTTPS or refuses the login.

The browser's own copy of a page, the documents on disk and the backups are not encrypted by this; use BitLocker for the disk.

## Update

```bash
sudo scripts/admin.py update
```
It stops if a report is waiting or running or someone is chatting. Otherwise it backs up, builds, restarts the services (about a minute)
and checks them. If it says so, run `sudo scripts/admin.py setup` afterwards. Commit changes first: every report records the git commit.

To go back to the version before the last update (the data stays as it is): `sudo scripts/admin.py rollback`

**Update Open WebUI itself.** The version is pinned in `Dockerfile` so that it changes only on purpose. Find the new digest with
`docker buildx imagetools inspect ghcr.io/open-webui/open-webui:v<version>-cuda`, replace the one in `Dockerfile`, make a new `constraints.txt`
(its first lines say how), and test before going live: monkeyNG relies on Open WebUI's internals. A new version may change the database, so
going back also needs a restore.

## Back up

A backup holds the reports with their provenance, chats, accounts, notes, documents, the search index and cached summaries. It does not
hold `.env`, the language models or the Windows settings. **Backups contain participant data**: keep them on a drive your data rules allow.

Schedule it daily in *PowerShell*, from the project's `scripts` folder (Windows sees WSL files under `\\wsl.localhost\<distro>`):
```powershell
powershell -ExecutionPolicy Bypass -File .\schedule_backup.ps1 -Distro Debian -ProjectDir /home/<you>/projects/monkeyng -BackupDir /mnt/c/Users/<you>/monkeyng-backups
```
It runs at 02:00, or as soon as possible afterwards if the PC was off, and only while you are signed in to Windows (a locked screen is fine).
Results go to `backup.log` in the backup folder. Backups older than 14 days are deleted, but never the newest. A report that someone deletes
therefore stays in backups for up to 14 days.

**Deleting for good.** Deleting a report removes the report, its provenance and its copies of the documents. One line stays in a log: who deleted it,
when, and the names of the analysis and knowledge base. Uploaded documents, chats and notes are deleted separately in Open WebUI. Summaries of
documents are kept for reuse, also after a report is deleted. To clear them when a study ends, while no report is running:
```bash
sudo docker exec monkey-reports sh -c 'rm -rf /app/backend/data/monkey_cache/*'
```
Then delete the older backups.

```bash
sudo scripts/admin.py backup                  # make one now
sudo scripts/admin.py backups                 # the newest should be from today
python3 scripts/backup.py verify FILE         # check every file in it
```

**Archive the model for a study.** Backups do not hold the language model. To be able to repeat an analysis later, archive it at the start of the study,
for example on an external drive. It needs about 19 GB and a few minutes:
```bash
sudo scripts/admin.py archive-model --to /mnt/e/archive
sudo scripts/admin.py check-archive FOLDER         # later: is it still intact?
```
The archive holds the model that monkeyNG uses, the code that is running now, checksums of every file, and a `README.txt` on how to use it again. Reports
record the same model fingerprint, monkeyNG version and Ollama version. It holds no documents: keep the provenance zip of each report as well.

Do not update the model, Ollama or monkeyNG in the middle of a study. If you have to, write down the date and make another archive.

## Restore

```bash
sudo scripts/admin.py restore FILE
```
This replaces **all** current reports, chats, accounts and documents. It checks the backup, asks for confirmation, saves the current state as
another backup, and restarts the services. Use this command rather than copying databases by hand: an Open WebUI database older than the
report database makes the Notes link delete reports.

**On a new PC:** do install steps 1 to 6, restore, run `sudo scripts/admin.py setup`, then do steps 8 and 9.

## When something is wrong

| Sign | Do this |
| --- | --- |
| The browser warns about the certificate | The temporary certificate is still in use: see [HTTPS](#https) |
| A page does not open | `docker compose ps`, then `docker compose logs --tail 50 <service>` |
| Chat says "Analysis Running" for long | A report is running. `sudo scripts/admin.py jobs`, then `cancel-job N` if needed |
| `CUDA error: out of memory` | Check the two memory settings of install step 1, restart Ollama, and close other programs |
| Answers are very slow | `ollama ps` (*PowerShell*) must show `100% GPU` |
| A member sees no models or no Knowledge page | `sudo scripts/admin.py setup --check` |
| Analysis diagnostics | `docker exec monkey-reports python -m monkey_core.doctor` |

Optional: the directions in `openwebui/skills.md` can be added by hand under **Workspace → Skills**.

## Import old m4 projects (optional)

API keys are off. Turn them on for this import only (**Settings → Admin**), create a personal key, run the import, then delete the key and
run `sudo scripts/admin.py setup`, which turns them off again.
The import needs a direct connection to Open WebUI, which is not published. Open one on this PC for the import, and close it afterwards:
```bash
docker run -d --rm --name monkey-import --network monkeyng_default -p 127.0.0.1:3001:3001 caddy:2 \
  caddy reverse-proxy --from http://:3001 --to open-webui:8080
.venv/bin/python scripts/migrate_m4_to_openwebui.py --m4-project NAME --kb-name "Name (m4)" \
  --webui-url http://localhost:3001 --api-key KEY --cache-dir ./migrated_cache
docker cp ./migrated_cache/. monkey-webui:/app/backend/data/monkey_cache/
docker stop monkey-import
```
