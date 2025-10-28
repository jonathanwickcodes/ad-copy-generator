
# 🅰️ Multi-Variant Ad Copy Generator (Streamlit)

Generate on-brand ad headlines & CTAs from a short brief. Runs on free CPU tiers.

## Quickstart (local)
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud (free)
1. Push these files to a **public GitHub repo**.
2. Go to https://share.streamlit.io/ → **New app** → connect your repo/branch → set **main file path** to `app.py`.
3. (Optional) In **Advanced settings**, add a secret:
   - `MODEL_ID = google/flan-t5-small`  (faster cold starts)
4. Click **Deploy**. First boot may take a minute while the model downloads.

## Usage
- Fill the *Campaign brief*, pick *Tone*, *Platform*, and *Character limit*.
- Click **Generate** to get multiple variants.
- Download a CSV for quick paste into ad platforms.

## Notes
- Default model is `google/flan-t5-base`. For speed, use `google/flan-t5-small`.
- Everything runs on CPU; no API keys required.
- If you see model load errors, your host may have limited RAM. Switch to `flan-t5-small`.

## Customization
- Edit prompt rules in `build_prompt(...)` to enforce brand guardrails.
- Add export formats (e.g., XLSX) or platform-specific field limits.
- Swap the model: any seq2seq instruction model on 🤗 should work.
