# Hosting GITA on Render — step by step

GITA is a Streamlit app. Render deploys it from a Git repository.
`render.yaml` in this folder is already set up, so the Blueprint path
below is the shortest route.

## 0. What you need

- A GitHub account and this project pushed to a repository
  (e.g. `gita-ai`). Push **all** files of this folder, including
  `render.yaml`, `requirements.txt`, `data/` (verses, embeddings,
  training data) and `assets/`.
- A Render account (free tier is enough for the demo).
- No email/SMTP setup is needed: sign-up is direct (no OTP step),
  and no emails are sent by the app.

## 1. Push to GitHub (from your computer)

```powershell
cd <the GitaAI folder>
git init
git add .
git commit -m "GITA v6.24"
git branch -M main
git remote add origin https://github.com/<your-name>/gita-ai.git
git push -u origin main
```

`.gitignore` in this folder already keeps accounts, chats and learning
data out of the repo — a fresh deployment always starts with no
accounts, and the first visitor signs up on the live site.

## 2. Deploy on Render — Blueprint (recommended)

1. Render dashboard → **New → Blueprint** → connect the `gita-ai` repo.
2. Render reads `render.yaml` and creates one **Web Service** (Free):
   - Build: `pip install -r requirements.txt && python scripts/prepare_model.py`
     (the second step downloads the ~240 MB search model during the
     build, so the first visitor does not wait for it)
   - Start: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`
   - Python 3.12.7
3. Click **Apply**. The first build takes several minutes (model
   download). When the logs say the service is live, open the
   `https://gita-ai.onrender.com` link (your exact address is shown
   in the dashboard).

## 2b. Deploy manually (if you prefer)

Render dashboard → **New → Web Service** → connect the repo, then set
the same values by hand:

- **Build Command:** `pip install -r requirements.txt && python scripts/prepare_model.py`
- **Start Command:** `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`
- **Instance type:** Free
- **Environment variable:** `PYTHON_VERSION` = `3.12.7`

## 3. Test the live site

1. Open the link, **Create an account** (any username + password
   of 6+ characters), finish the one-time setup, and ask a question.
2. Check Learn Gita Daily shows verse 1 of 701.
3. Sign out and sign back in with the same account.

## Honest notes before you rely on the hosted version

- **Free tier sleeps.** After ~15 minutes idle the service spins
  down; the next visitor waits ~30–60 seconds for it to wake.
- **Memory.** The ~240 MB embedding model is downloaded at build
  time and loaded when the app starts. On the free 512 MB instance
  this is tight — if answers crash or the service restarts under
  load, upgrade the instance; the Starter tier removes most of this
  risk.
- **Accounts & learning data are files.** They are stored under
  `data/` on the service's disk. On Render's free tier that disk is
  *ephemeral*: accounts, chats and learning are reset whenever the
  service restarts or redeploys. For data that must survive, attach
  a Render persistent disk (paid tiers) and point the app at it, or
  move accounts to a real database — that is the known next step for
  a public deployment.
- **Forgotten passwords cannot be recovered** on the hosted site
  either: the encryption key comes from the password, and there is
  no reset. Keep demo passwords written down.
- **Test locally first.** Run `run_gita.bat` on your computer and
  click through sign-in, chat and all pages before deploying.
