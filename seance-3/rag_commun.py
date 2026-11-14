"""Briques communes de la séance 4 : le rangement, pas le cours.

Chaque brique est d'abord écrite et expliquée dans un script, puis reprise ici
pour que les scripts suivants s'en servent sans tout réécrire. Rien d'autre.
Les sections indiquent le script où lire chaque brique.
"""

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pypdf import PdfReader

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_PATH = ROOT / "data" / "evaluation.jsonl"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_PATH = ROOT / "data" / "resultats.json"

EMBEDDING_ID = "intfloat/multilingual-e5-small"
RERANKER_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
LLM_ID = "HuggingFaceTB/SmolLM3-3B"


# ---------------------------------------------------------------- données (script 01)
@dataclass
class Chunk:
    doc: str
    text: str
    section: str = ""
    meta: dict = field(default_factory=dict)


def normalize(text):
    """Forme de comparaison : minuscules, sans markdown, espaces uniques."""
    text = text.lower().replace("’", "'").replace("*", "").replace("`", "")
    return " ".join(text.split())


def load_eval(split=None, answerable=None):
    rows = [json.loads(line) for line in EVAL_PATH.read_text().splitlines()]
    if split:
        rows = [r for r in rows if r["split"] == split]
    if answerable is not None:
        rows = [r for r in rows if bool(r["docs"]) == answerable]
    return rows


def is_relevant(chunk, row):
    """Un chunk est pertinent s'il vient du bon document et contient la preuve.

    La preuve est un passage court du document : l'annotation ne dépend donc
    d'aucun découpage, et on peut comparer des découpages entre eux.
    """
    if chunk.doc not in row["docs"]:
        return False
    text = normalize(chunk.text)
    return any(normalize(e) in text for e in row["evidence"])


# ---------------------------------------------------------------- ingestion (scripts 01, 02)
def read_notebook_cells(path):
    """Renvoie la liste (type, source) des cellules d'un notebook."""
    notebook = json.loads(Path(path).read_text())
    return [(c["cell_type"], "".join(c["source"])) for c in notebook["cells"] if "".join(c["source"]).strip()]


def read_pdf_pages(path):
    """Renvoie le texte de chaque page d'un PDF, sans les pages vides."""
    pages = (" ".join((p.extract_text() or "").split()) for p in PdfReader(path).pages)
    return [(i + 1, text) for i, text in enumerate(pages) if text]


def load_raw_documents(include_code=True):
    """Le chargement le plus simple : un document = une longue chaîne."""
    docs = {}
    for path in sorted(CORPUS_DIR.iterdir()):
        if path.suffix == ".ipynb":
            cells = read_notebook_cells(path)
            docs[path.stem] = "\n\n".join(src for kind, src in cells if include_code or kind == "markdown")
        elif path.suffix == ".pdf":
            docs[path.stem] = "\n\n".join(text for _, text in read_pdf_pages(path))
    return docs


def load_sections(include_code=True, dedup_pages=True):
    """Un document = une liste de sections (titre, texte), selon sa structure.

    Notebook : une nouvelle section à chaque titre markdown.
    PDF : une section par page. Une diapositive animée répète la précédente
    avec un élément de plus : on ne garde que la dernière version.
    """
    sections = []
    for path in sorted(CORPUS_DIR.iterdir()):
        if path.suffix == ".ipynb":
            title, parts = "Introduction", []
            for kind, src in read_notebook_cells(path):
                if kind == "markdown" and src.lstrip().startswith("#"):
                    if parts:
                        sections.append((path.stem, title, "\n\n".join(parts)))
                    title, parts = src.lstrip().splitlines()[0].lstrip("# ").strip(), []
                if kind == "markdown" or include_code:
                    parts.append(src)
            if parts:
                sections.append((path.stem, title, "\n\n".join(parts)))
        elif path.suffix == ".pdf":
            pages = read_pdf_pages(path)
            for i, (number, text) in enumerate(pages):
                following = pages[i + 1][1] if i + 1 < len(pages) else ""
                if dedup_pages and text in following:
                    continue
                sections.append((path.stem, f"page {number}", text))
    return sections


# ---------------------------------------------------------------- découpage (scripts 01, 02)
class TokenCounter:
    """Compte en tokens du modèle d'embedding : c'est lui qui tronque."""

    def __init__(self, model_id=EMBEDDING_ID):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.model_max_length = 10**9  # on compte, on n'envoie rien au modèle

    def __call__(self, text):
        return len(self.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])

    def offsets(self, text):
        return self.tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)["offset_mapping"]


def fixed_chunks(text, counter, size, overlap=0):
    """Fenêtres de `size` tokens, sans regarder le sens."""
    offsets = counter.offsets(text)
    chunks, start = [], 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        chunks.append(text[offsets[start][0] : offsets[end - 1][1]])
        if end == len(offsets):
            break
        start = end - overlap
    return chunks


def recursive_chunks(text, counter, size, overlap=0, separators=("\n\n", "\n", ". ", " ")):
    """Coupe aux frontières les plus naturelles possible, puis recolle.

    On essaie les paragraphes, puis les lignes, les phrases, les mots. Les
    morceaux sont ensuite regroupés tant qu'ils tiennent dans `size` tokens.
    """

    def split(piece, seps):
        if counter(piece) <= size:
            return [piece]
        if not seps:
            return fixed_chunks(piece, counter, size)
        out = []
        for part in piece.split(seps[0]):
            if part.strip():
                out.extend(split(part, seps[1:]))
        return out

    chunks, current, current_size = [], [], 0
    for part in split(text, list(separators)):
        n = counter(part)
        if current and current_size + n > size:
            chunks.append("\n".join(current))
            kept, kept_size = [], 0
            for previous in reversed(current):  # le chevauchement reprend des morceaux entiers
                m = counter(previous)
                if kept_size + m > overlap:
                    break
                kept, kept_size = [previous, *kept], kept_size + m
            current, current_size = kept, kept_size
        current.append(part)
        current_size += n
    if current:
        chunks.append("\n".join(current))
    return chunks


def build_chunks(counter, size=200, overlap=30, include_code=True, add_header=True):
    """Le découpage retenu au script 02 : structure, récursif, titre en tête."""
    chunks = []
    for doc, section, text in load_sections(include_code=include_code):
        header = f"[{doc} | {section}]\n" if add_header else ""
        body_size = size - counter(header) if add_header else size
        for piece in recursive_chunks(text, counter, body_size, overlap):
            chunks.append(Chunk(doc=doc, section=section, text=header + piece))
    return chunks


# ---------------------------------------------------------------- embeddings (script 01)
class Embedder:
    """`embed_passages` et `embed_queries` du script 01, avec un cache disque par contenu.

    Le cache évite de recalculer ce qui n'a pas changé : c'est aussi ce qu'on
    fait en production. Sa clé contient le modèle : changer de modèle, c'est
    tout réindexer.
    """

    def __init__(self, model_id=EMBEDDING_ID, query_prefix="query: ", passage_prefix="passage: "):
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.query_prefix, self.passage_prefix = query_prefix, passage_prefix
        self.model = SentenceTransformer(model_id)

    def _encode(self, texts):
        key = hashlib.sha256((self.model_id + "\0" + "\0".join(texts)).encode()).hexdigest()[:24]
        path = CACHE_DIR / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def passages(self, texts):
        return self._encode([self.passage_prefix + t for t in texts])

    def queries(self, texts):
        return self._encode([self.query_prefix + t for t in texts])


# ---------------------------------------------------------------- récupération (scripts 01, 04)
def dense_ranking(query_vector, matrix):
    """Tous les chunks, du plus proche au plus lointain (vecteurs normalisés)."""
    return np.argsort(-(matrix @ query_vector))


WORD = re.compile(r"[\w.=√²-]+", re.UNICODE)
STOPWORDS = set("le la les un une des du de d l à a au aux et ou en on il elle ce que qui quoi quel quelle quels quelles est sont dans pour par sur se s n ne pas plus avec comme y t faut-il peut-il mon ma mes je".split())


def tokenize_bm25(text):
    words = [w.strip(".-") for w in WORD.findall(normalize(text).replace("'", " "))]
    return [w for w in words if w and w not in STOPWORDS]


class BM25:
    """BM25 : TF-IDF avec saturation du compte et correction de la longueur."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize_bm25(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.average = self.lengths.mean()
        n = len(self.docs)
        frequency = Counter(word for doc in self.docs for word in doc)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in frequency.items()}

    def scores(self, query):
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.average)
        for word in tokenize_bm25(query):
            if word in self.idf:
                tf = np.array([doc[word] for doc in self.docs], dtype=float)
                out += self.idf[word] * tf * (self.k1 + 1) / (tf + norm)
        return out

    def ranking(self, query):
        return np.argsort(-self.scores(query))


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion : ne regarde que les rangs, jamais les scores."""
    scores = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            scores[int(index)] = scores.get(int(index), 0.0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Reranker:
    """Cross-encoder : lit la question ET le chunk ensemble."""

    def __init__(self, model_id=RERANKER_ID):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_id)

    def scores(self, query, texts):
        return self.model.predict([(query, t) for t in texts], batch_size=32, show_progress_bar=False)


# ---------------------------------------------------------------- évaluation (scripts 01, 02)
def evaluate(rows, rank_fn, chunks, ks=(1, 3, 5, 10)):
    """Recall@k et MRR. `rank_fn(row)` renvoie les indices de chunks triés.

    Une seule preuve est attendue par question : Recall@k se lit « part des
    questions dont une preuve est dans les k premiers ».
    """
    hits = {k: 0 for k in ks}
    reciprocal = 0.0
    failures = []
    for row in rows:
        first = None
        for rank, index in enumerate(rank_fn(row)[: max(50, max(ks))]):
            if is_relevant(chunks[index], row):
                first = rank + 1
                break
        if first:
            reciprocal += 1 / first
        for k in ks:
            hits[k] += bool(first and first <= k)
        if not first or first > 5:
            failures.append((row["id"], first))
    n = len(rows)
    return {f"recall@{k}": hits[k] / n for k in ks} | {"mrr": reciprocal / n, "echecs": failures}


def show(name, metrics):
    print(f"{name:42s} R@1 {metrics['recall@1']:.2f}  R@3 {metrics['recall@3']:.2f}  R@5 {metrics['recall@5']:.2f}  R@10 {metrics['recall@10']:.2f}  MRR {metrics['mrr']:.2f}")


def save_chunks(path, chunks, matrix, question_ids, query_matrix):
    """Sauvegarde sans PyTorch à la relecture : voir le script 03."""
    np.savez(path, matrix=matrix, query_matrix=query_matrix, question_ids=np.array(question_ids))
    Path(path).with_suffix(".json").write_text(json.dumps([c.__dict__ for c in chunks], ensure_ascii=False))


def load_chunks(path):
    data = np.load(path)
    chunks = [Chunk(**c) for c in json.loads(Path(path).with_suffix(".json").read_text())]
    return chunks, data["matrix"], [str(q) for q in data["question_ids"]], data["query_matrix"]


def save_result(version, **values):
    """Ajoute une ligne au tableau qu'on remplit de script en script."""
    table = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    table[version] = values
    RESULTS_PATH.write_text(json.dumps(table, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- génération (script 01)
class LLM:
    """`generate` du script 01. Un LLM local avec `transformers`. Déterministe : on veut comparer.

    Les réponses sont gardées sur disque : relancer un script ne regénère que
    ce qui a changé. Même prompt, même modèle, donc même réponse.
    """

    def __init__(self, model_id=LLM_ID):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device).eval()

    def __call__(self, system, user, max_new_tokens=120):
        key = hashlib.sha256("\0".join([LLM_ID, system, user, str(max_new_tokens)]).encode()).hexdigest()[:24]
        path = CACHE_DIR / f"llm_{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        result = self._generate(system, user, max_new_tokens)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False))
        return result

    def _generate(self, system, user, max_new_tokens):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        start = time.perf_counter()
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, pad_token_id=self.tokenizer.eos_token_id)
        new = output[0, inputs.input_ids.shape[1] :]
        return {
            "text": self.tokenizer.decode(new, skip_special_tokens=True).strip(),
            "input_tokens": inputs.input_ids.shape[1],
            "output_tokens": len(new),
            "seconds": time.perf_counter() - start,
        }


# ---------------------------------------------------------------- pipeline final (script 04)
class Retriever:
    """Le pipeline retenu au script 04 : dense + BM25, RRF, puis reranking."""

    def __init__(self, chunks, embedder, reranker=None, candidates=10, matrix=None):
        self.chunks, self.embedder, self.reranker, self.candidates = chunks, embedder, reranker, candidates
        self.texts = [c.text for c in chunks]
        self.matrix = embedder.passages(self.texts) if matrix is None else matrix
        self.bm25 = BM25(self.texts)

    def search(self, query, k=5):
        """Renvoie (indices des k meilleurs chunks, meilleur score du reranker)."""
        vector = self.embedder.queries([query])[0]
        fused = rrf([dense_ranking(vector, self.matrix)[:100], self.bm25.ranking(query)[:100]])
        candidates = fused[: self.candidates]
        if self.reranker is None:
            return candidates[:k], None
        scores = self.reranker.scores(query, [self.texts[i] for i in candidates])
        order = np.argsort(-scores)
        return [candidates[i] for i in order[:k]], float(scores.max())


# ---------------------------------------------------------------- prompt (script 05)
STRICT = (
    "Tu réponds à des étudiants à partir des extraits numérotés fournis, et uniquement à partir d'eux. "
    "Réponds en français, en une à trois phrases. Termine chaque phrase par le numéro de l'extrait utilisé entre crochets. "
    "Exemple de format : « Le dropout met des activations à zéro [2]. Il est désactivé en évaluation [2]. » "
    "Si les extraits ne contiennent pas la réponse, réponds exactement : « Je ne sais pas. »"
)


def format_context(chunks):
    """Numérote les extraits : c'est ce numéro que le LLM citera."""
    return "\n\n".join(f"[{i + 1}] {chunk.text}" for i, chunk in enumerate(chunks))


def user_message(context, question):
    return f"Extraits :\n{context}\n\nQuestion : {question}"


# ---------------------------------------------------------------- notation (scripts 05, 07)
def is_correct(text, row):
    return any(word.lower() in text.lower() for word in row["answer_any"])


def citations(text, n_chunks):
    return [int(c) for c in re.findall(r"\[(\d+)\]", text) if 0 < int(c) <= n_chunks]


def grade(row, result, found):
    """Note une réponse exactement comme le script 05, quelle que soit la pile qui l'a produite."""
    cited = citations(result["text"], len(found))
    return row | result | {
        "correct": is_correct(result["text"], row) if row["docs"] else False,
        "refused": "je ne sais pas" in result["text"].lower(),
        "retrieved": any(is_relevant(c, row) for c in found),
        "cited": bool(cited),
        "cited_ok": any(is_relevant(found[c - 1], row) for c in cited),
    }


def refusal(row):
    """Sous le seuil : on refuse sans appeler le LLM."""
    return row | {"text": "Je ne sais pas.", "refused": True, "correct": False, "cited": False, "cited_ok": False, "retrieved": False, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}


def summarize_test(answers):
    """Les colonnes du tableau final, calculées comme au script 05."""
    with_answer = [a for a in answers if a["docs"]]
    without_answer = [a for a in answers if not a["docs"]]
    generated = [a for a in with_answer if a["input_tokens"]]
    return {
        "correct": float(np.mean([a["correct"] for a in with_answer])),
        "cite": float(np.mean([a["cited"] for a in with_answer])),
        "bonne_citation": float(np.mean([a["cited_ok"] for a in with_answer])),
        "hors_sujet_refuses": sum(a["refused"] for a in without_answer),
        "hors_sujet": len(without_answer),
        "refus_a_tort": sum(a["refused"] for a in with_answer),
        "latence_s": float(np.mean([a["seconds"] for a in generated])),
        "tokens_entree": float(np.mean([a["input_tokens"] for a in generated])),
    }


# ---------------------------------------------------------------- métrique souple (script 07)
def squeeze(text):
    """Ne garde que lettres et chiffres : ignore ce que les loaders ajoutent autour du texte."""
    return re.sub(r"\W+", "", text.replace("\\n", " ").lower())


def contains_evidence(chunk, row):
    if chunk.doc not in row["docs"]:
        return False
    text = squeeze(chunk.text)
    return any(squeeze(e) in text for e in row["evidence"])


def recall_lenient(rows, rank_fn, chunks, k=5):
    return float(np.mean([any(contains_evidence(chunks[i], r) for i in rank_fn(r)[:k]) for r in rows]))
