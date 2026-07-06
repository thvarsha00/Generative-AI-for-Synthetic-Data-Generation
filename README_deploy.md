# Deploying Synthetic Data Lab (Streamlit version)

## Run it locally first
```
pip install -r requirements.txt
streamlit run synthetic_data_app.py
```
It opens at http://localhost:8501

## Deploy for free (Streamlit Community Cloud)
1. Create a public GitHub repo and push these three files:
   - `synthetic_data_app.py`
   - `requirements.txt`
   - (optionally this README)
2. Go to https://share.streamlit.io and sign in with your GitHub account.
3. Click **New app** → select your repo and branch → set **Main file path** to `synthetic_data_app.py`.
4. Click **Deploy**. In a minute or two you'll get a live link like
   `https://your-app-name.streamlit.app` that you can put in your project report or share with your instructor.

## Alternative free hosts
- **Hugging Face Spaces** (choose the Streamlit SDK when creating a Space) — good if you want the project alongside other ML demos.
- **Render.com** — works for a Streamlit app using a Web Service with the start command `streamlit run synthetic_data_app.py --server.port $PORT --server.address 0.0.0.0`.

## Note on the browser-only HTML version
The `synthetic_data_lab.html` file needs no deployment at all — it runs entirely in the browser.
You can:
- Open it directly by double-clicking the file, or
- Upload it to any static host (GitHub Pages, Netlify drag-and-drop, Vercel) for a public link in seconds.
