# Digit Recognition: HOG+SVM vs CNN (Streamlit)

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
First launch trains both models (~30 s) and saves them in `models/`.

## Deploy free on Streamlit Community Cloud
1. Create a GitHub repo and upload `app.py` and `requirements.txt`
   (optionally the `models/` folder after a first local run; otherwise the app trains on first start).
2. Go to https://share.streamlit.io, sign in with GitHub, click **New app**.
3. Pick the repo, branch `main`, main file `app.py`, then **Deploy**.
4. Share the URL you get.

Tip: if the build is slow or hits memory limits, use the CPU build of PyTorch by putting these two lines at the top of requirements.txt:
```
--extra-index-url https://download.pytorch.org/whl/cpu
torch
```
