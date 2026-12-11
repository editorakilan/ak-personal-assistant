# Personal AI Assistant Telegram Bot

A zero-cost, single-user personal AI assistant on Telegram built with `python-telegram-bot` (long polling), `google-genai` (Gemini free tier), `APScheduler` with SQLite/PostgreSQL persistence, and `python-dotenv`.

## Features

- **Strict Single-User Security:** Responds only to your `TELEGRAM_CHAT_ID` from `.env`; ignores everyone else. Never logs tokens.
- **Voice Notes (Tamil / Tanglish / English):** Sends OGG voice notes directly to Gemini (`audio/ogg`), supports `/mode` (`tamil`, `tanglish`, `english`), custom terms via `vocab.txt`, rejects overly long clips (`MAX_VOICE_SECONDS`), and executes reminders/commands spoken in the voice note.
- **Persistent Reminders (`Asia/Kolkata`):** Understands Tamil, Tanglish, and English time expressions (e.g. `"naalaiku 6 mani ku..."`), supports categories (`job`, `work`, `personal`) and recurrence (`daily`, `weekly`, `weekdays`), persists across restarts in SQLite, and sends inline buttons (**Done**, **Snooze 10m**, **Snooze 1h**, **Tomorrow**).
- **Job Tracker:** Tracks `company`, `role`, and `status` in SQLite and schedules follow-up reminders via `add_job_followup`; view anytime with `/jobs`.
- **Contacts (`contacts.json`):** Matches contacts by name or Tamil/English aliases. `call_contact` replies with a tappable phone number; `send_message` sends directly on Telegram if `telegram_id` is set, or generates a pre-filled `wa.me` link.
- **Google Calendar & Booking Links:** Creates events on Google Calendar via free OAuth (`add_calendar_event`) and returns search-only links (`booking_links`) with no payments.
- **Memory, Rate Limits & Usage Alert:** Keeps the last 10 messages per chat, handles Gemini `429` errors gracefully, and tracks daily Gemini API requests (including voice notes) with an automatic **80%** warning.

---

## Project Structure

```text
AK-Agent/
├── bot/
│   ├── __init__.py
│   ├── calendar_service.py  # Google Calendar OAuth + event creation + booking search links
│   ├── config.py            # .env loader, secret-redacting logging, vocab.txt loader
│   ├── contacts.py          # contacts.json / CONTACTS_JSON Tamil/English alias lookup
│   ├── db.py                # SQLAlchemy Core persistence (SQLite local or PostgreSQL cloud)
│   ├── gemini_service.py    # Gemini audio transcription, chat memory, tool calling, 429 handling
│   ├── handlers.py          # Telegram commands, voice/text handlers, inline reminder buttons
│   ├── health.py            # Built-in HTTP /health server when PORT is set (Render)
│   ├── main.py              # Application wiring, menu sync & long polling entrypoint
│   ├── scheduler.py         # APScheduler AsyncIOScheduler + SQLAlchemy job store
│   └── tools.py             # Gemini function-calling registry & implementations
├── deploy/
│   └── ak-assistant.service # systemd unit for Always-Free Linux VMs
├── tests/
│   ├── test_cloud_support.py
│   ├── test_features.py
│   └── test_voice_and_reminders.py
├── .env.example
├── .gitignore
├── contacts.example.json
├── pytest.ini
├── requirements.txt
├── run.bat
├── run.ps1
├── run.sh
└── vocab.txt
```

---

## Setup Guide (Zero Cost)

### 1. Create a Telegram Bot via `@BotFather` & Get Your Chat ID

1. Open Telegram and message **`@BotFather`**.
2. Send `/newbot`, choose a display name and a username ending in `bot`.
3. Copy the **Bot Token** (`123456789:ABC...`).
4. To find your numeric **`TELEGRAM_CHAT_ID`**:
   - Message **`@userinfobot`** (or `@RawDataBot`) on Telegram and copy your numeric `Id`, **or** send a message to your new bot and visit `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser to read `"chat": {"id": ...}`.

### 2. Get a Free Gemini API Key from Google AI Studio

1. Go to [Google AI Studio](https://aistudio.google.com/).
2. Click **Get API key** -> **Create API key** (free tier requires no billing).
3. Recommended free-tier models for `.env`:
   - `gemini-3.5-flash-lite` (fastest, generous free-tier RPD)
   - `gemini-3.5-flash` (stronger reasoning/tool calling)
4. Set `DAILY_USAGE_LIMIT` in `.env` to match your model's free-tier daily quota so the 80% warning fires accurately.

### 3. Set Up Google Calendar Credentials (Free OAuth)

1. Go to [Google Cloud Console](https://console.cloud.google.com/) and create a free project (no billing card needed).
2. Navigate to **APIs & Services -> Library**, search for **Google Calendar API**, and click **Enable**.
3. Go to **APIs & Services -> OAuth consent screen**:
   - Choose **External**, fill in app name & your email, and save.
   - Under **Test users**, add your own Gmail address (essential while the app is in Testing mode).
4. Go to **APIs & Services -> Credentials -> Create Credentials -> OAuth client ID**:
   - Application type: **Desktop app**.
   - Download the JSON file, rename it to `credentials.json`, and place it in the project root (`d:\AK-Agent\credentials.json`).
5. Run the one-time local OAuth login from your terminal:
   ```powershell
   .\.venv\Scripts\python.exe -m bot.calendar_service
   ```
   Sign in with your Google account in the browser. This saves `token.json` locally (gitignored).

### 4. Configure `.env`, `contacts.json`, and `vocab.txt`

1. Copy `.env.example` to `.env` and fill in your values:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Copy `contacts.example.json` to `contacts.json` and add your contacts with Tamil/English aliases:
   ```powershell
   Copy-Item contacts.example.json contacts.json
   ```
3. Edit `vocab.txt` to add names, places, and technical words for cleaner voice transcription.

---

## Environment Variables Reference (`.env` / Render)

| Variable | Required | Default | Description & Where to Get It |
| --- | --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Yes | — | Bot token from `@BotFather` (`/newbot`) |
| `TELEGRAM_CHAT_ID` | Yes | — | Your numeric Telegram ID from `@userinfobot` (only this chat can use the bot) |
| `GEMINI_API_KEY` | Yes | — | Free API key from [Google AI Studio](https://aistudio.google.com/) |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model (`gemini-3.5-flash-lite` or `gemini-3.5-flash`) |
| `TIMEZONE` | No | `Asia/Kolkata` | IANA timezone for reminders and calendar events |
| `MAX_VOICE_SECONDS` | No | `300` | Max accepted Telegram voice note duration in seconds |
| `DEFAULT_TRANSCRIPTION_MODE` | No | `tamil` | Initial `/mode` (`tamil`, `tanglish`, or `english`) |
| `DAILY_USAGE_LIMIT` | No | `250` | Daily Gemini request budget for the 80% warning alert |
| `DATABASE_URL` | Cloud only | *(empty -> SQLite)* | Supabase/PostgreSQL URI; special chars in passwords and Supabase TLS are handled automatically |
| `PORT` | Cloud only | *(unset)* | Auto-set by Render (`10000`); starts the built-in `/health` HTTP server |
| `CONTACTS_JSON` | No | *(empty)* | Single-line JSON array of contacts for cloud hosts without `contacts.json` |
| `GOOGLE_CREDENTIALS_JSON` | No | *(empty)* | Contents of `credentials.json` for cloud hosts |
| `GOOGLE_TOKEN_JSON` | No | *(empty)* | Contents of `token.json` for cloud hosts |
| `DATABASE_PATH` | No | `data/assistant.db` | Local SQLite DB file path (used when `DATABASE_URL` is unset) |
| `SCHEDULER_DB_PATH` | No | `data/scheduler.db` | Local APScheduler SQLite DB path (used when `DATABASE_URL` is unset) |
| `VOCAB_FILE` | No | `vocab.txt` | Path to custom vocabulary file |
| `CONTACTS_FILE` | No | `contacts.json` | Path to local contacts JSON file |
| `GOOGLE_CREDENTIALS_FILE` | No | `credentials.json` | Path to Google OAuth desktop client JSON |
| `GOOGLE_TOKEN_FILE` | No | `token.json` | Path to saved Google Calendar OAuth token JSON |

---

## Running the Bot

### Windows (PowerShell or CMD)

```powershell
.\run.ps1
```
Or double-click / run `run.bat`, or run directly:
```powershell
.\.venv\Scripts\python.exe -m bot.main
```

### Linux / macOS

```bash
chmod +x run.sh
./run.sh
```

---

## 24/7 Cloud Hosting (No Credit Card: Render Free + Supabase Free + cron-job.org)

If you don't want to add any credit/debit card, you can host the bot 24/7 for **$0** using three no-card free services:

1. **Free Postgres Database — [Supabase](https://supabase.com/)** (no card, keeps reminders/jobs/memory across restarts):
   - Create a free project -> **Connect** -> choose **Type: URI** and **Method: Session pooler** (`port 5432`) -> copy the `postgresql://...` URI and replace `[YOUR-DATABASE-PASSWORD]` with your password. (Passwords with special characters like `@` and Supabase's TLS certificate chain are handled automatically.)
2. **Free Bot Hosting — [Render](https://render.com/)** (no card, 750 free hours/month):
   - **New + -> Web Service** -> connect your GitHub repo.
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python -m bot.main`
   - **Instance Type:** **Free**
   - **Health Check Path:** `/health`
   - **Environment Variables:**
     - `TELEGRAM_BOT_TOKEN` = your bot token
     - `TELEGRAM_CHAT_ID` = your chat ID
     - `GEMINI_API_KEY` = your AI Studio key
     - `GEMINI_MODEL` = `gemini-3.5-flash-lite`
     - `DATABASE_URL` = your Supabase Session Pooler URI
     - *(Optional)* `CONTACTS_JSON` = JSON string of your contacts array
     - *(Optional)* `GOOGLE_TOKEN_JSON` = contents of `token.json`
     *(Render sets `PORT` automatically, which starts the built-in `/health` HTTP server.)*
3. **Required for 24/7 Keep-Alive — [cron-job.org](https://cron-job.org/) (or [UptimeRobot](https://uptimerobot.com/))** (no card):
   - Render's Free plan sleeps after **15 minutes** without HTTP traffic (while asleep, long polling stops and scheduled reminders won't fire until Render wakes up).
   - Create a free cron job / HTTP monitor hitting `https://<your-render-app>.onrender.com/health` every **5 minutes** (this keeps Render awake 24/7 and keeps Supabase active).

> **Important:** Stop the bot on your laptop before starting Render, since only one instance can poll Telegram with the same bot token at a time.

---

## Updating & Adding Features Later

When your bot is hosted on Render (connected to GitHub):
1. Open `d:/AK-Agent` in Antigravity (or your editor) and make your changes.
2. Run tests locally: `.\.venv\Scripts\python.exe -m pytest -v`
3. Commit and push to GitHub:
   ```powershell
   git add .
   git commit -m "Describe your change"
   git push
   ```
4. **Render automatically detects the push and redeploys your live bot in ~1–2 minutes**—no manual server steps needed.

---

## 24/7 Cloud Hosting (Option 1: Always-Free Linux VM)

To keep the bot running 24/7 while travelling or when your laptop is off, deploy it to an **Always-Free Ubuntu VM**:
- **Oracle Cloud Always Free** (Ubuntu 22.04/24.04 VM) — recommended, generous free RAM/CPU.
- **Google Cloud `e2-micro` Always Free** (in `us-west1`, `us-central1`, or `us-east1`, 30 GB Standard Persistent Disk).

> **Important:** Run only **one** instance with your `TELEGRAM_BOT_TOKEN` at a time. Stop the bot on your laptop before starting it on the VM, otherwise Telegram returns a `getUpdates` conflict.

### 1. Push Code to a Private GitHub Repo (from your laptop)

`.gitignore` already excludes `.env`, `contacts.json`, `credentials.json`, `token.json`, and `data/*.db` so secrets stay off GitHub:

```powershell
git init
git add .
git commit -m "Initial personal AI assistant bot"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-private-repo>.git
git push -u origin main
```

### 2. Set Up the Ubuntu VM

SSH into your VM and install Python + Git:

```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip git
git clone https://github.com/<your-username>/<your-private-repo>.git ~/AK-Agent
cd ~/AK-Agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Copy Your Local Secrets to the VM (from your laptop)

Run this in PowerShell on your laptop (replace `<vm-user>@<vm-ip>` and SSH key path as needed):

```powershell
scp .env contacts.json <vm-user>@<vm-ip>:~/AK-Agent/
```

*(If you use Google Calendar, run `.\.venv\Scripts\python.exe -m bot.calendar_service` once on your laptop first to generate `token.json`, then copy `credentials.json` and `token.json` to `~/AK-Agent/` too.)*

### 4. Run 24/7 with `systemd` (auto-restarts on crash or reboot)

Update `User=` and paths in `deploy/ak-assistant.service` if your Linux username is not `ubuntu`, then install and start the service on the VM:

```bash
sudo cp ~/AK-Agent/deploy/ak-assistant.service /etc/systemd/system/ak-assistant.service
sudo systemctl daemon-reload
sudo systemctl enable --now ak-assistant
sudo systemctl status ak-assistant
```

View live logs anytime with:

```bash
journalctl -u ak-assistant -f
```

---

## Bot Commands

| Command | Description |
| --- | --- |
| `/start` or `/help` | Show available commands and current voice mode |
| `/mode` | Show current transcription mode |
| `/mode tamil` | Tamil script for Tamil words, English words stay English (default) |
| `/mode tanglish` | Everything in Roman/Latin letters |
| `/mode english` | Translate speech to English |
| `/list` | List all pending reminders |
| `/list job` / `work` / `personal` | List pending reminders filtered by category |
| `/today` | List today's pending reminders |
| `/delete <id>` | Delete a scheduled reminder |
| `/jobs` | List tracked job applications and follow-up dates |
| `/jobstatus <id> <status>` | Update a tracked job status (`interview`, `offer`, etc.) |
| `/call <name>` | Look up a contact's tappable phone number (zero Gemini quota) |
| `/msg <name> <text>` | Send via Telegram or generate a `wa.me` link (zero Gemini quota) |
| `/book <query>` | Get search-only booking links (zero Gemini quota) |
| `/usage` | Show today's Gemini API request and voice note count |
| `/clear` | Clear short-term per-chat memory (last 10 messages) |

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
