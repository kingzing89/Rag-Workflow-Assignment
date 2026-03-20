import os
import sys
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

EXCEL_PATH  = "FO_Intelligence_Dataset_Template.xlsx"
INDEX_PATH  = "fo_index.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL  = "llama-3.1-8b-instant"
TOP_K       = 8

model = None


def get_model():
    global model
    if model is None:
        model = SentenceTransformer(EMBED_MODEL)
    return model


def load_dataset(path):
    df = pd.read_excel(path, sheet_name="Family Office Data", header=1)
    df = df.dropna(subset=[df.columns[0]])
    df.columns = [str(c).strip() for c in df.columns]
    return df


def v(row, col):
    for c in row.index:
        if col.lower() in c.lower():
            val = row[c]
            if pd.notna(val) and str(val).strip() not in ("", "nan", "Not publicly disclosed", "Not disclosed"):
                return str(val).strip()
    return ""


def row_to_text(row):
    parts = [f"FAMILY OFFICE: {v(row, 'FO Name')}"]

    fields = [
        ("Type", "FO Type"),
        ("Founding Family", "Founding Family"),
        ("Founded", "Year Founded"),
        ("Website", "Website URL"),
        ("LinkedIn", "LinkedIn URL"),
        ("Description", "Description"),
        ("Investment Thesis", "Investment Thesis"),
        ("Sectors", "Sector Focus"),
        ("Stage", "Investment Stage"),
        ("AUM Range", "AUM Range"),
        ("Check Size", "Check Size Range"),
        ("Geographic Focus", "Geographic Focus"),
        ("Portfolio Companies", "Portfolio Companies"),
        ("Co-Investors", "Co-Investors"),
        ("Recent News", "Recent News Headline"),
        ("Filing Date", "Recent Filing Date"),
        ("Data Confidence", "Confidence Score"),
        ("Sources", "Sources Used"),
        ("Notes", "Validation Notes"),
    ]
    for label, col in fields:
        val = v(row, col)
        if val:
            parts.append(f"{label}: {val}")

    city    = v(row, "City")
    state   = v(row, "State")
    country = v(row, "Country")
    loc     = ", ".join(x for x in [city, state, country] if x)
    if loc:
        parts.insert(4, f"Location: {loc}")
        # Repeat location so it has stronger influence on similarity scoring
        parts.insert(5, f"Based in: {city} {state}")

    deal = v(row, "Last Known Deal Date")
    desc = v(row, "Last Known Deal Description")
    if deal:
        parts.append(f"Last Known Deal: {deal} — {desc}")

    contacts = []
    for n in [1, 2, 3]:
        name  = v(row, f"Contact {n} Full Name")
        title = v(row, f"Contact {n} Job Title")
        phone = v(row, f"Contact {n} Phone")
        if name:
            contacts.append(f"{name} ({title}){' | ' + phone if phone else ''}")
    if contacts:
        parts.append(f"Key Contacts: {'; '.join(contacts)}")

    return "\n".join(parts)


def row_to_metadata(row):
    keys = ["FO Name", "FO Type", "City", "State", "Country", "AUM Range", "Confidence Score"]
    return {k: v(row, k) for k in keys}


def ingest(excel_path=EXCEL_PATH):
    print(f"Loading {excel_path}...")
    df = load_dataset(excel_path)
    print(f"  {len(df)} records found")

    texts = [row_to_text(r) for _, r in df.iterrows()]
    metas = [row_to_metadata(r) for _, r in df.iterrows()]

    print("  Embedding records...")
    embeddings = get_model().encode(texts, show_progress_bar=True, normalize_embeddings=True)

    index = {
        "embeddings": embeddings,
        "texts":      texts,
        "metadatas":  metas,
    }

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f)

    print(f"Done — {len(texts)} records saved to {INDEX_PATH}")
    return index


def load_index():
    with open(INDEX_PATH, "rb") as f:
        return pickle.load(f)


def expand_query(question):
    """
    Expand location shorthand so embeddings match correctly.
    e.g. 'New York' -> also includes 'NY', 'new york city', 'NYC'
    """
    expansions = {
        "new york":     "New York NY NYC new york city",
        "california":   "California CA",
        "texas":        "Texas TX",
        "florida":      "Florida FL",
        "illinois":     "Illinois IL Chicago",
        "colorado":     "Colorado CO Denver",
        "massachusetts":"Massachusetts MA Boston",
        "georgia":      "Georgia GA Atlanta",
        "north carolina":"North Carolina NC Charlotte",
        "connecticut":  "Connecticut CT Greenwich Westport",
        "washington":   "Washington WA Seattle",
        "pennsylvania": "Pennsylvania PA Philadelphia",
        "ohio":         "Ohio OH",
        "virginia":     "Virginia VA",
        "utah":         "Utah UT",
        "arizona":      "Arizona AZ Scottsdale Phoenix",
        "south carolina":"South Carolina SC Charleston",
        "new jersey":   "New Jersey NJ",
        "tennessee":    "Tennessee TN Nashville",
        "michigan":     "Michigan MI",
        "kansas":       "Kansas KS",
        "alabama":      "Alabama AL Birmingham",
        "iowa":         "Iowa IA",
        "indiana":      "Indiana IN",
        "louisiana":    "Louisiana LA New Orleans",
        "south dakota": "South Dakota SD Sioux Falls",
        "new hampshire":"New Hampshire NH",
        "maryland":     "Maryland MD Baltimore",
        "missouri":     "Missouri MO St Louis",
    }
    q = question.lower()
    for key, expansion in expansions.items():
        if key in q:
            question = question + " " + expansion
    return question


def search(question, index, top_k=TOP_K):
    expanded  = expand_query(question)
    query_vec = get_model().encode([expanded], normalize_embeddings=True)
    scores    = np.dot(index["embeddings"], query_vec.T).flatten()
    top_idx   = np.argsort(scores)[::-1][:top_k]

    docs  = [index["texts"][i]     for i in top_idx]
    metas = [index["metadatas"][i] for i in top_idx]
    dists = [float(scores[i])      for i in top_idx]

    return docs, metas, dists


def query(question, index=None, top_k=TOP_K, api_key=None):
    if index is None:
        index = load_index()

    docs, metas, scores = search(question, index, top_k)

    context = "\n\n---\n\n".join(
        f"[Record {i+1} | Score: {round(s, 3)}]\n{doc}"
        for i, (doc, s) in enumerate(zip(docs, scores))
    )

    system = (
        "You are a family office intelligence analyst. "
        "Answer only from the records provided in the context. "
        "Cite family offices by name. Be concise and factual. "
        "If the records do not contain enough information to fully answer, say so."
    )

    prompt = f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer from the records above only."

    key = api_key or os.environ.get("GROQ_API_KEY", "")
    if not key:
        return {
            "answer":    "GROQ_API_KEY not set. Add your key to the .env file.",
            "sources":   [],
            "docs":      docs,
            "distances": scores
        }

    g = Groq(api_key=key)
    r = g.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt}
        ],
        max_tokens=1500,
        temperature=0.1
    )

    return {
        "answer":    r.choices[0].message.content,
        "sources":   [m.get("FO Name", "") for m in metas],
        "docs":      docs,
        "distances": scores
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        path = sys.argv[2] if len(sys.argv) > 2 else EXCEL_PATH
        ingest(path)
    else:
        index = load_index()
        print("Family Office Intelligence — type 'quit' to exit\n")
        while True:
            q = input("Query > ").strip()
            if q.lower() in ("quit", "exit", "q"):
                break
            if not q:
                continue
            r = query(q, index=index)
            print(f"\n{r['answer']}\n\nSources: {', '.join(r['sources'][:5])}\n{'-' * 50}")