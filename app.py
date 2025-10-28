
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="Ad Copy Generator", page_icon="🅰️", layout="centered")

# -------------------- Sidebar: Model loading --------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_id = st.text_input("Hugging Face model", value=st.secrets.get("MODEL_ID", "google/flan-t5-base"))
    max_new_tokens = st.slider("Max new tokens", 32, 512, 160, 8)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.8, 0.05)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
    k = st.slider("Variants", 1, 12, 6, 1)
    st.caption("Tip: If cold starts are slow, try `google/flan-t5-small`.")

@st.cache_resource(show_spinner=True)
def load_model(model_id_: str):
    tok = AutoTokenizer.from_pretrained(model_id_)
    # Device-agnostic: CPU on free tiers
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id_)
    return tok, model

try:
    tok, model = load_model(model_id)
    model_loaded = True
except Exception as e:
    st.error(f"Failed to load model `{model_id}`. Try a smaller model (e.g., google/flan-t5-small).\n\nError: {e}")
    model_loaded = False

# -------------------- Main UI --------------------
st.title("🅰️ Multi-Variant Ad Copy Generator")
st.write("Generate on-brand ad headlines & CTAs from a short brief.")

col1, col2 = st.columns(2)
with col1:
    tone = st.selectbox("Tone", ["Friendly","Professional","Playful","Bold","Witty","Confident","Urgent"])
    platform = st.selectbox("Platform", ["Generic","Google Search","LinkedIn","Meta (FB/IG)","X (Twitter)"])
with col2:
    char_limit = st.slider("Max characters per variant", 40, 2000, 90, step=5)
    include_cta = st.checkbox("Include CTA line", value=True)

brief = st.text_area("Campaign brief (product, audience, offer, key benefits)", height=140, placeholder="e.g., New AI note-taking app for busy consultants. 30-day free trial. Emphasize speed & privacy.")

brand_rules = st.text_area(
    "Brand voice examples or rules (optional)",
    placeholder="e.g., Short sentences. Avoid hype words like 'revolutionary'. Prefer verbs. No exclamation marks."
)

examples = st.checkbox("Use light few-shot examples (improves structure)", value=True)

def build_prompt(brief, tone, char_limit, platform, include_cta, brand_rules, k, examples):
    guide = f"""You are a seasoned performance copywriter.
Write {k} distinct ad variants for {platform}.
Each variant must include a headline under {char_limit} characters{ ' and a concise CTA line' if include_cta else ''}.
Tone: {tone}.
Constraints: Avoid spammy punctuation. Be specific. Mirror the brief. {('Brand voice: ' + brand_rules) if brand_rules else ''}
Return as a numbered list."""
    if examples:
        guide += """
Examples:
1) Headline: "Automate your invoices in minutes" | CTA: "Start free"
2) Headline: "Close deals 2× faster with one inbox" | CTA: "Try the demo"
"""
    prompt = f"""{guide}

Brief:
{brief}
"""
    return prompt.strip()

def generate_variants(prompt, k, max_new_tokens, temperature, top_p):
    if not prompt.strip():
        return []
    inputs = tok(prompt, return_tensors="pt")
    # generate k samples
    outputs = model.generate(
        **inputs,
        do_sample=True,
        num_return_sequences=k,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tok.eos_token_id,
    )
    texts = [tok.decode(o, skip_special_tokens=True) for o in outputs]
    return texts

# -------------------- Actions --------------------
colA, colB = st.columns([1,1])
with colA:
    run = st.button("🚀 Generate")
with colB:
    clear = st.button("🧹 Clear")

if clear:
    st.experimental_rerun()

if run and model_loaded:
    with st.spinner("Writing variants..."):
        prompt = build_prompt(brief, tone, char_limit, platform, include_cta, brand_rules, k, examples)
        outs = generate_variants(prompt, k, max_new_tokens, temperature, top_p)

    # Post-process: try to split into headline/cta pairs if present
    rows = []
    for i, text in enumerate(outs, start=1):
        # extract lines that look like "Headline: ..." and "CTA: ..."
        headline, cta = "", ""
        # Basic heuristics
        lines = [l.strip("- ").strip() for l in text.splitlines() if l.strip()]
        for l in lines:
            low = l.lower()
            if "headline:" in low:
                headline = l.split(":",1)[1].strip()
            elif "cta:" in low:
                cta = l.split(":",1)[1].strip()
        # Fallback: entire line if no labels found
        if not headline and lines:
            headline = lines[0]
        rows.append({"Variant #": i, "Headline": headline[:char_limit], "CTA": cta})

    st.subheader("Results")
    for row in rows:
        st.markdown(f"**{row['Variant #']}. {row['Headline']}**")
        if include_cta and row["CTA"]:
            st.caption(f"CTA: {row['CTA']}")

    df = pd.DataFrame(rows)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download CSV", data=csv, file_name=f"ad_variants_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", mime="text/csv")

    with st.expander("🔍 Prompt used (for reproducibility)"):
        st.code(build_prompt(brief, tone, char_limit, platform, include_cta, brand_rules, k, examples))

st.markdown("---")
st.caption("Tip: For fastest cold starts on free CPU, set model to `google/flan-t5-small`.")
