# Administrator guide

How to install, update, back up and restore monkeyNG on one Windows PC with an NVIDIA GPU (tested on an RTX 4090, 24 GB).
For the team's own guide, see [docs/user_guide](docs/user_guide/).

| Part | Where it runs | Address |
| --- | --- | --- |
| Ollama (the language model) | Windows | port 11434 |
| `monkey-webui` (Open WebUI: chat, documents, accounts) | Docker in WSL | `http://<pc-name>:3000` |
| `monkey-reports` (report page and jobs) | Docker in WSL | `http://<pc-name>:3100` |
| `monkey-gateway` (queue in front of Ollama) | Docker in WSL | internal only |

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
5. **Start everything.** The first build downloads several gigabytes.
   ```bash
   sudo scripts/admin.py update
   ```
6. **Administrator account and settings.**
   ```bash
   sudo scripts/admin.py add-user you@example.com "Your Name" --admin
   sudo scripts/admin.py setup
   ```
   `setup` turns off sign-up and API keys, connects Open WebUI to the gateway, lets members use knowledge bases and share them with chosen
   colleagues, and installs the chat tool, the "Analysis Running" message, the link to the report page and the Monkey Analyst model. Other settings
   stay as they are. Run it again at any time; `setup --check` only shows what differs.
7. **Network.** In *PowerShell* as administrator, allow the team's subnet. Traffic is plain HTTP: trusted networks only.
   ```powershell
   New-NetFirewallRule -DisplayName "monkeyNG" -Direction Inbound -Protocol TCP -LocalPort 3000,3100 -RemoteAddress <subnet> -Action Allow
   ```
8. **Daily backup**, see below. Then add people with `add-user`.

## Administer

Everything is done on this PC with `sudo`; no web page is needed.

| Command: `sudo scripts/admin.py ...` | What it does |
| --- | --- |
| `users` | Lists the accounts |
| `add-user EMAIL "NAME"` | Creates an account; press Enter at the password to get a temporary one. `--admin` makes an administrator |
| `password EMAIL` | Sets a new password and signs the person out |
| `role EMAIL user` (or `admin`, `pending`) | Changes what the account may do; `pending` blocks it |
| `jobs`, `cancel-job N`, `delete-job N` | Lists, stops or deletes reports |
| `setup`, `setup --check` | Applies or checks the settings |
| `backup`, `backups`, `restore FILE` | See below |
| `update`, `rollback` | See below |

Members of the PC's `docker` group can do the same without `sudo`, so give that group to administrators only. Web accounts with the administrator
role can still change settings in Open WebUI, and see all reports on the report page.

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

```bash
sudo scripts/admin.py backup                  # make one now
sudo scripts/admin.py backups                 # the newest should be from today
python3 scripts/backup.py verify FILE         # check every file in it
```

## Restore

```bash
sudo scripts/admin.py restore FILE
```
This replaces **all** current reports, chats, accounts and documents. It checks the backup, asks for confirmation, saves the current state as
another backup, and restarts the services. Use this command rather than copying databases by hand: an Open WebUI database older than the
report database makes the Notes link delete reports.

**On a new PC:** do install steps 1 to 5, restore, run `sudo scripts/admin.py setup`, then do steps 7 and 8.

## When something is wrong

| Sign | Do this |
| --- | --- |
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
```bash
.venv/bin/python scripts/migrate_m4_to_openwebui.py --m4-project NAME --kb-name "Name (m4)" \
  --webui-url http://localhost:3000 --api-key KEY --cache-dir ./migrated_cache
docker cp ./migrated_cache/. monkey-webui:/app/backend/data/monkey_cache/
```
