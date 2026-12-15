# Put GeoGT on the web (Streamlit Community Cloud, free)

Users open one link, sign in with a User ID and password, then use the dashboard in the browser.

## 1. Make a GitHub repository (private)
1. Create a free account at github.com, then **New repository** -> name `geogt-web` -> **Private**.
2. Upload everything in this folder (drag and drop in the browser works):
   `app.py`, `gt_indices.py`, `gt_visuals.py`, `requirements.txt`, `.gitignore`,
   `make_password_hash.py`, `.streamlit/config.toml`, `data/.gitkeep`
   (Do NOT upload `secrets.toml` and do not upload your Excel files.)

## 2. Create the app
1. Go to share.streamlit.io and sign in with GitHub.
2. **Create app** -> choose the repository -> branch `main` -> main file `app.py`.
3. Open **Advanced settings** -> **Secrets**, paste the text from `.streamlit/secrets.toml.example`
   (this is the login: user `admin`). Save, then **Deploy**.

## 3. Share the link
You get a link such as `https://geogt-xxxx.streamlit.app`.
Send it with the User ID and password. In app settings -> Sharing you can also restrict viewers to
named e-mail addresses (extra protection on top of the login).

## 4. Data (the Excel file)
The Excel is NOT stored on GitHub, so your data is not exposed there.
Each user uploads the GT Excel with **Data -> Upload** after signing in (it stays only in their session).
If everyone should see the same file without uploading, put it in a *private* repo under `data/`
(remove the `data/*.xlsx` line in `.gitignore`). Free hosting then holds a copy of your data on GitHub
and Streamlit servers - only do this if that is acceptable.

## Change or add users / password
    python make_password_hash.py  newuser  "new password"
Paste the printed `[users]` line into the app Secrets (keep the same `salt` line, or replace both).
Change the `admin` password before sharing widely - it was typed in a chat.

## Things to know
- Free tier: about 1 GB memory, sleeps after a few days without visitors (opens again in ~30 s).
- Remarks (Mark Final) live in the user's browser session. Click **Prepare updated Excel** then
  **Download** to keep them. They are not written back to a shared file.
- Not in the web version: satellite data extraction (heavy; keep the desktop app for that), the hover
  inspector (use the values table), and writing directly to a file on your PC.
- Run locally to test:  `pip install -r requirements.txt` then `streamlit run app.py`
  (save the secrets text as `.streamlit/secrets.toml` first).
