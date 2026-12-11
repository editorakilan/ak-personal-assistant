# Personal AI Assistant Telegram Bot

A zero-cost, single-user personal AI assistant on Telegram built with `python-telegram-bot` (long polling), `google-genai` (Gemini free tier), `APScheduler` with SQLite persistence, and `python-dotenv`.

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
│   ├── contacts.py          # contacts.json Tamil/English alias lookup, tappable phone, wa.me/TG
│   ├── db.py                # SQLite schema & CRUD (reminders, jobs, memory, usage, settings)
│   ├── gemini_service.py    # Gemini audio transcription, chat memory, tool calling, 429 handling
│   ├── handlers.py          # Telegram commands, voice/text handlers, inline reminder buttons
│   ├── main.py              # Application wiring & long polling entrypoint
│   ├── scheduler.py         # APScheduler AsyncIOScheduler + SQLAlchemy SQLite job store
│   └── tools.py             # Gemini function-calling registry & implementations
├── tests/
│   ├── test_features.py
│   └── test_voice_and_reminders.py
├── .env.example
├── .gitignore
├── contacts.example.json
├── requirements.txt
├── run.bat
├── run.ps1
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
   - Create a free project -> **Connect** -> copy the **Session pooler** or **Direct connection** PostgreSQL URI (`postgresql://...`).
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
     - `DATABASE_URL` = your Supabase PostgreSQL URI
     - *(Optional)* `CONTACTS_JSON` = JSON string of your contacts array
     - *(Optional)* `GOOGLE_TOKEN_JSON` = contents of `token.json`
     *(Render sets `PORT` automatically, which starts the built-in `/health` HTTP server.)*
3. **Free Keep-Alive — [cron-job.org](https://cron-job.org/)** (no card, prevents Render Free from sleeping after 15 min idle):
   - Create a free cron job hitting `https://<your-render-app>.onrender.com/health` every **5 minutes** (this also pings Postgres so Supabase stays active).

> **Important:** Stop the bot on your laptop before starting Render, since only one instance can poll Telegram with the same bot token at a time.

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
