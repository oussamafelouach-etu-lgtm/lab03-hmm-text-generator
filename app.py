"""Lab 03 - Chaotic Text Generator: a test bench for text generators.  Run:  streamlit run app.py"""
import random
import re

import pandas as pd
import streamlit as st

from src.pipeline import (HMM, NGramGenerator, coarse, generation_metrics, load_tagged,
                          split_by_document)

st.set_page_config(page_title="Chaotic Text Generator", layout="wide")

MODELS = ["Plain HMM", "Role-split HMM", "Trigram"]
METRIC_LABELS = {
    "valid_tag_pattern": "Valid tag pattern",
    "plausible_subject_verb": "Plausible subject-verb",
    "novel_sentences": "Novelty",
    "distinct_2": "Distinct-2",
}


@st.cache_resource
def get_models():
    docs = load_tagged()
    train, test = split_by_document(docs)
    plain, split = HMM(train), HMM(train, split_states=True)
    ng = NGramGenerator([w for w, _ in train])
    patterns = {" ".join(t) for _, t in train}
    return train, plain, split, ng, patterns


train, hmm_plain, hmm_split, ngram, train_patterns = get_models()


def generate(model, n, temperature, seed):
    """Return a list of dicts (sentence, hidden tags, coarse tags, words) for one model."""
    rng = random.Random(int(seed))
    rows = []
    for _ in range(n):
        if model == "Trigram":
            words = ngram.sample_sentence(rng, temperature)
            tags = hmm_split.viterbi(words) if words else []   # hidden tags recovered with Viterbi
            states = tags
        else:
            hmm = hmm_split if model == "Role-split HMM" else hmm_plain
            words, states = hmm.sample_with_states(rng, temperature)
            tags = coarse(states)
        rows.append({"words": words, "states": states, "tags": tags})
    return rows


def batch_metrics(rows):
    samples = [(r["words"], r["tags"]) for r in rows]
    return generation_metrics(samples, train, hmm_split)


@st.cache_data(show_spinner=False)
def comparison(n, temperature, seed):
    return {m: batch_metrics(generate(m, n, temperature, seed)) for m in MODELS}


@st.cache_data(show_spinner=False)
def temperature_curve(n, seed):
    temps = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
    data = {m: [batch_metrics(generate(m, n, t, seed))["valid_tag_pattern"] for t in temps] for m in MODELS}
    return pd.DataFrame(data, index=temps)


def tokenize(text):
    return re.findall(r"[a-z']+|[.!?]", text.lower())


# ------------------------------------------------------------------ header
st.title("Chaotic Text Generator")
st.caption("A test bench for text generators: generate with a POS-HMM or a trigram model, inspect the hidden "
           "tags, measure quality on a whole batch, and tag your own sentences with Viterbi.")
st.warning("The corpus is synthetic and the grammar is tiny. Metrics such as valid tag pattern are defined "
           "relative to this corpus and do not measure the quality of real English.")

# ------------------------------------------------------------------ control panel
with st.sidebar:
    st.header("Control panel")
    model = st.selectbox("Model", MODELS, index=1)
    temperature = st.slider("Temperature", 0.3, 3.0, 1.0, 0.1,
                            help="Sampling weights are count^(1/T). Low T = safe and repetitive, high T = varied and error-prone.")
    seed = st.number_input("Random seed", 0, 10_000, 42)
    n_sent = st.slider("Number of sentences", 10, 500, 100, 10)
    go = st.button("Generate", type="primary", width="stretch")

tab_gen, tab_tag, tab_cmp = st.tabs(["Generate", "Tagger (Viterbi)", "Compare models"])

# ------------------------------------------------------------------ generate tab
with tab_gen:
    if go:
        rows = generate(model, n_sent, temperature, seed)
        st.session_state["batch"] = {"model": model, "T": temperature, "seed": int(seed),
                                     "n": n_sent, "rows": rows}
    batch = st.session_state.get("batch")
    if not batch:
        st.info("Choose the settings in the left panel and press **Generate**.")
    else:
        rows = batch["rows"]
        st.subheader(f"{batch['model']} - T={batch['T']}, seed={batch['seed']}, {batch['n']} sentences")
        m = batch_metrics(rows)
        cols = st.columns(4)
        for col, (key, label) in zip(cols, METRIC_LABELS.items()):
            col.metric(label, f"{m[key]:.1%}" if key != "distinct_2" else f"{m[key]:.3f}")
        with st.expander("What do these metrics mean?"):
            st.markdown(
                "- **Valid tag pattern**: share of sentences whose tag sequence appears in the training set (16 patterns).\n"
                "- **Plausible subject-verb**: share whose (first noun, first verb) pair appears in the training set.\n"
                "- **Novelty**: share of sentences that are *not* copied verbatim from the training set.\n"
                "- **Distinct-2**: distinct word bigrams / all word bigrams (diversity).")
        df = pd.DataFrame({
            "#": range(1, len(rows) + 1),
            "Sentence": [" ".join(r["words"]) for r in rows],
            "Hidden tags": [" ".join(r["states"]) for r in rows],
            "Valid pattern": ["✅" if " ".join(r["tags"]) in train_patterns else "❌" for r in rows],
        })
        st.dataframe(df, hide_index=True, width="stretch", height=420)
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"generated_{batch['model'].replace(' ', '_').lower()}_T{batch['T']}_seed{batch['seed']}.csv",
                           mime="text/csv")

# ------------------------------------------------------------------ tagger tab
with tab_tag:
    st.subheader("Viterbi tagger")
    text = st.text_input("Type a sentence", "the dogs watch the birds .")
    tokens = tokenize(text)
    if not tokens:
        st.info("Type at least one word.")
    else:
        unknown = [w for w in tokens if w not in hmm_plain.vocab]
        if unknown:
            st.warning("Word(s) not in the vocabulary: " + ", ".join(f"**{w}**" for w in dict.fromkeys(unknown))
                       + ". Their tag is a guess from the context only.")
        try:
            tags = hmm_plain.viterbi(tokens)
        except Exception as exc:  # never crash the app on user input
            st.error(f"Could not tag this sentence: {exc}")
        else:
            table = pd.DataFrame([tokens, tags], index=["Word", "Tag"],
                                 columns=[f"{i + 1}" for i in range(len(tokens))])
            st.table(table.style.apply(
                lambda col: ["background-color: #ffe08a; color: #000" if tokens[int(col.name) - 1] in unknown else ""
                             for _ in col], axis=0))
            st.caption("Highlighted words are out of vocabulary. Try 'the dogs watch the birds .' then "
                       "'the children bring the watch .' to see the ambiguous word *watch* tagged NOUN or VERB by context.")
    with st.expander("Vocabulary"):
        st.write(", ".join(sorted(hmm_plain.vocab)))

# ------------------------------------------------------------------ comparison tab
with tab_cmp:
    st.subheader("The three models at the same settings")
    st.caption(f"T={temperature}, seed={int(seed)}, {n_sent} sentences each (uses the control panel values).")
    comp = comparison(n_sent, temperature, int(seed))
    cdf = pd.DataFrame(comp).T.rename(columns=METRIC_LABELS)
    st.dataframe(cdf.style.format({"Valid tag pattern": "{:.1%}", "Plausible subject-verb": "{:.1%}",
                                   "Novelty": "{:.1%}", "Distinct-2": "{:.3f}"}), width="stretch")
    st.subheader("Valid tag pattern against temperature")
    st.line_chart(temperature_curve(n_sent, int(seed)), x_label="Temperature", y_label="Valid tag pattern")
