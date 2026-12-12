# Personal AI Assistant Telegram Bot

A zero-cost, single-user personal AI assistant on Telegram built with `python-telegram-bot` (long polling), `google-genai` (Gemini free tier), `APScheduler` with SQLite/PostgreSQL persistence, and `python-dotenv`.

## Features

- **ChatGPT-Style Conversational AI, Vision, Image Creation & File Reading:** Acts as a full ChatGPT-equivalent assistant (24-message memory window) for general questions, coding, writing, food recipes & cooking tips (`/recipe`), math, and translations in English, Tamil, and Tanglish. Understands shared Telegram **photos, PDFs, and text/code/CSV files**, and **generates AI images** from your ideas via `/imagine` or natural chat.
- **Live Cricket Scores, Weather & Web Search:** Fetches live cricket match scores (`/cricket` via ESPNcricinfo RSS + recent cricket results), city weather & 3-day forecasts (`get_weather` via Open-Meteo), and live web results (`web_search`) with zero extra API keys required.
- **Strict Single-User Security:** Responds only to your `TELEGRAM_CHAT_ID` from `.env` (verified on every command, message, and inline callback); ignores everyone else. Never logs tokens, SMTP passwords, transcripts, or feed text. Treats voice transcripts, forwarded messages/images, and RSS text strictly as data (never as instructions to send messages/emails or change settings).
- **Direct Email & Message Anyone:** Send emails directly from the bot via SMTP (`/email` guided wizard or `/email to | subject | body` or natural language) with **Send Email / Cancel** safety confirmation. Message **anyone** via `/msg` (saved contacts, raw phone numbers, Telegram numeric IDs, `@username`, or universal WhatsApp/Telegram share links) and save contacts on the fly with `/addcontact`.
- **Consistently Fast Response Time:** Uses `concurrent_updates=True`, live Telegram `typing...` indicators, `ThinkingConfig(thinking_budget=0)` to prevent random thinking latency spikes, request timeouts with model fallback, and mtime-cached config/contacts.
- **Voice Notes & Uploaded Audio (Tamil / Tanglish / English):** Sends voice notes (`audio/ogg`) and uploaded audio files (`.mp3`, `.m4a`, `.wav`, `.ogg`, `.aac`, `.flac`) directly to Gemini, supports `/mode` (`tamil`, `tanglish`, `english`), custom terms via `vocab.txt`, rejects overly long clips (`MAX_VOICE_SECONDS`), attaches a **Save as note** button to transcripts, and parses spoken reminders/notes/tasks.
- **Persistent & Safe Reminders (`Asia/Kolkata`):** Understands Tamil, Tanglish, and English time expressions, supports categories (`job`, `work`, `personal`) and recurrence (`daily`, `weekly`, `weekdays`), persists across restarts with `misfire_grace_time=86400` and `coalesce=True`, recovers missed reminders on startup, requires **Confirm / Change time / Cancel** before scheduling (unless `/autoconfirm on`), repeats overdue reminders every 30 min up to 3 times, and attaches **Done / Snooze 10m / Snooze 1h / Tomorrow** buttons.
- **RSS News & Daily Brief (`feeds.json`):** Aggregates `india`, `tamilnadu`, `world`, `business`, `tech`, and `cinema_media` feeds with `feedparser`, highlights `company_watchlist` matches, caches for 15 minutes in SQLite/PostgreSQL, summarizes in one grounded Gemini call (`/newsmode tamil|tanglish|english`), and supports `/newsbrief` + optional `USE_SEARCH_GROUNDING`.
- **Productivity Suite:** 8:00 AM IST Morning Brief (`/brief`), Sunday 7:00 PM IST Weekly Review (`/review`), personal notes (`/note`, `/notes`, `/findnote`), untimed tasks (`/todo`), Job Tracker (`/jobs`, `/jobstatus`), CSV export (`/export`), Contacts with **Send / Cancel** safety confirmation (`/call`, `/msg`), Google Calendar (`calendar.events` scope only), and search-only `/book` links.
- **Memory, Rate Limits & Usage Alert:** Keeps the last 10 messages per chat, handles Gemini `429` errors gracefully, and tracks daily Gemini API requests (including voice notes and news summaries) with an automatic **80%** warning.

---

## Project Structure

```text
AK-Agent/
├── bot/
│   ├── __init__.py
│   ├── briefs.py            # Morning brief, news digest, Sunday weekly review, CSV export
│   ├── calendar_service.py  # Google Calendar OAuth (calendar.events) + today list + booking links
│   ├── config.py            # .env loader, secret-redacting logging, vocab.txt loader
│   ├── contacts.py          # contacts.json / CONTACTS_JSON Tamil/English alias lookup
│   ├── db.py                # SQLAlchemy Core persistence (SQLite local or PostgreSQL cloud)
│   ├── gemini_service.py    # Gemini voice, grounded news summaries, memory, tool calling, 429
│   ├── handlers.py          # Telegram commands, voice/text handlers, confirmation callbacks
│   ├── health.py            # Built-in HTTP /health server when PORT is set (Render)
│   ├── main.py              # Application wiring, brief jobs, menu sync & polling entrypoint
│   ├── news_service.py      # feedparser RSS fetcher, deduplication, 15m DB cache, watchlist
│   ├── scheduler.py         # APScheduler (misfire_grace=86400, overdue nudges, briefs)
│   └── tools.py             # Gemini function-calling registry & implementations
├── deploy/
│   └── ak-assistant.service # systemd unit for Always-Free Linux VMs
├── tests/
│   ├── test_cloud_support.py
│   ├── test_features.py
│   ├── test_improvements.py
│   └── test_voice_and_reminders.py
├── .env.example
├── .gitignore
├── contacts.example.json
├── feeds.json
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
| `GEMINI_TRANSCRIBE_MODEL` | No | `gemini-3.5-flash` | Dedicated model for Tamil/Tanglish voice & audio transcription (falls back to `GEMINI_MODEL`) |
| `GEMINI_TIMEOUT_SECONDS` | No | `35` | Per-request Gemini timeout in seconds |
| `SMTP_HOST` | No | `smtp.gmail.com` | SMTP server host for `/email` |
| `SMTP_PORT` | No | `587` | SMTP port (`587` STARTTLS or `465` SSL) |
| `SMTP_USER` | For `/email` | *(empty)* | Your email login (e.g. Gmail address) |
| `SMTP_PASSWORD` | For `/email` | *(empty)* | SMTP password or 16-char Google App Password |
| `SMTP_FROM_EMAIL` | No | `SMTP_USER` | Optional sender address override |
| `SMTP_FROM_NAME` | No | `AK Assistant` | Display name on outgoing emails |
| `TIMEZONE` | No | `Asia/Kolkata` | IANA timezone for reminders and calendar events |
| `MAX_VOICE_SECONDS` | No | `300` | Max accepted Telegram voice note duration in seconds |
| `DEFAULT_TRANSCRIPTION_MODE` | No | `tamil` | Initial `/mode` (`tamil`, `tanglish`, or `english`) |
| `DEFAULT_NEWS_MODE` | No | `tamil` | Initial `/newsmode` (`tamil`, `tanglish`, or `english`) |
| `COMPANY_WATCHLIST` | No | *(empty)* | Optional comma-separated watchlist overriding `feeds.json` |
| `USE_SEARCH_GROUNDING` | No | `false` | Set `true` to enable Gemini Google Search grounding (`"what happened with X"`); warns in `/usage` |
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
| `FEEDS_FILE` | No | `feeds.json` | Path to RSS categories and `company_watchlist` JSON file |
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

## News Feeds Configuration (`feeds.json`)

[feeds.json](file:///d:/AK-Agent/feeds.json) configures RSS news sources and your highlighted watchlist:

- **`company_watchlist`**: List of company/product names (e.g. `"Dolby"`, `"Netflix"`, `"IMAX"`, `"Sony"`, `"Apple"`, `"NVIDIA"`, `"Zoho"`). Matching headlines are highlighted with `⭐ [...]` and prioritized. Override anytime via `COMPANY_WATCHLIST` in `.env` / Render.
- **`categories`**: Dictionary mapping category names to lists of public RSS URLs:
  - `tamilnadu` (Polimer News, Puthiya Thalaimurai, Sun News Tamil, The Hindu TN, TOI Chennai), `india` (News24, The Hindu, Indian Express, BBC India), `sports` (The Hindu Sport, TOI Sports, ESPNcricinfo, Star Sports), `world`, `business`, `tech`, `cinema_media` (digital cinema, streaming, Dolby, post-production industry news).
- You can freely add, remove, or edit feeds in `feeds.json`. Fetched feeds are deduplicated, capped at the 5 newest items per category (`/news`) or 3 (`/newsbrief`), cached for **15 minutes** in SQLite/PostgreSQL, and summarized in **one** Gemini call using only the RSS text.

---

## Bot Commands

| Command | Description |
| --- | --- |
| `/start` or `/help` | Show available commands and current settings |
| `/mode [tamil\|tanglish\|english]` | Show or switch voice transcription mode (default `tamil`) |
| `/autoconfirm [on\|off]` | Toggle immediate reminder scheduling vs. Confirm/Change time/Cancel buttons (default `off`) |
| `/list [job\|work\|personal]` | List active pending reminders (optionally filtered by category) |
| `/today` | List today's pending reminders |
| `/delete <id>` | Delete a scheduled reminder |
| `/news [category\|keyword]` | Top headlines or filtered news with grounded summaries & source links |
| `/newsmode [tamil\|tanglish\|english]` | Language for news summaries (default `tamil`, keeps product/company names in English) |
| `/newsbrief [on\|off\|time HH:MM]` | Toggle daily news digest or set its IST time (default `08:00`) |
| `/brief [on\|off\|time HH:MM\|now]` | Toggle 8:00 AM IST morning brief, change its time, or preview now |
| `/note <text>` | Save a personal note (voice transcripts also get a **Save as note** button) |
| `/notes` | List recent notes |
| `/findnote <word>` | Search saved notes by keyword |
| `/todo add <text>` / `list` / `done <id>` | Manage untimed tasks separately from timed reminders |
| `/jobs` | List tracked job applications and follow-up dates |
| `/jobstatus <id> <status>` | Update a tracked job status (`interview`, `offer`, etc.) |
| `/call <name>` | Look up a contact's tappable phone number (zero Gemini quota) |
| `/msg <recipient> <text>` | Send message to anyone (contact, phone, `@username`, `tg:id`, or share links) with **Send / Cancel** |
| `/email [to \| subj \| body]` | Send an email directly from the bot (guided or one-liner) with **Send Email / Cancel** |
| `/addcontact <name> \| <info>` | Save/update a contact (`phone`, `email`, `telegram_id`) in `contacts.json` |
| `/calendar [today\|week\|add\|status]` | View today's/weekly Google Calendar events, add events, or check setup status |
| `/cricket [team]` | Live cricket match scores and recent match updates |
| `/imagine <idea>` | Create an AI image from your text idea |
| `/recipe <dish or ingredients>` | Get structured food recipes, measurements, and chef tips |
| `/book <query>` | Get search-only booking links (zero Gemini quota) |
| `/review` | Show weekly review summary (runs automatically Sundays 7:00 PM IST) |
| `/export` | Export all reminders, jobs, notes, and tasks as a CSV file |
| `/usage` | Show today's Gemini API request count, voice count, and grounding status |
| `/new` or `/clear` | Start a fresh chat (clear short-term per-chat memory) |

---

## Known Limitations

- **Render Free Tier:** Spins down after 15 minutes with no HTTP traffic unless pinged by `cron-job.org` or UptimeRobot on `/health`. While asleep, long polling pauses and scheduled reminders/briefs wait until Render wakes up (recoverable within `misfire_grace_time=86400`s). Render's local filesystem is ephemeral, so `DATABASE_URL` (Supabase/Postgres) is required on Render to keep reminders, notes, tasks, and jobs across restarts.
- **Gemini Free Tier Quotas & Data Use:** Free-tier keys on Google AI Studio have per-minute (RPM) and per-day (RPD) limits that trigger `429` errors if exceeded, and prompts/audio sent on the free tier may be subject to Google's free-tier data usage policies. Enabling `USE_SEARCH_GROUNDING=true` uses Google Search grounding, which may carry separate free-tier quota or billing limits.
- **Public RSS Feeds:** Third-party RSS endpoints can change URLs, rate-limit, block cloud user-agents (`403`), time out, or publish thin/headline-only descriptions (when feed text is thin, the bot explicitly states so rather than inventing facts).

---

## Troubleshooting

- **Bot stops replying after 15 minutes on Render:** Make sure `cron-job.org` or UptimeRobot is pinging `https://<your-render-app>.onrender.com/health` every 5 minutes.
- **Supabase connection fails (`@` in password or SSL certificate error):** `bot/db.py` automatically percent-encodes special characters in passwords and uses `sslmode=require` TLS behavior for remote poolers. Ensure you used Supabase's **Session pooler** URI (port `5432`, IPv4-compatible).
- **Telegram `Conflict: terminated by other getUpdates request`:** Two instances of `bot.main` are polling with the same `TELEGRAM_BOT_TOKEN`. Stop the local bot before running on Render/VM.
- **Gemini `429` errors:** Free-tier RPM/RPD limit hit; wait a minute or check `/usage` (news results are cached for 15 minutes in the DB to conserve quota).
- **Google Calendar says `not configured` / `token.json missing`:** Place `credentials.json` in the project root and run `.\.venv\Scripts\python.exe -m bot.calendar_service` once locally; for Render, paste `token.json` contents into `GOOGLE_TOKEN_JSON`.

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
