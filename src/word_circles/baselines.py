"""B3 sublexical (phone 4-gram) and B4 lexical (cohort) word-boundary baselines, as graded scores.

Utterances are phone streams with `#` after every word. For each phone x_t with oracle history h
(the true earlier boundaries), the prior is the expectation that a word ends before x_t and the posterior is
P(# before x_t | h, x_t). B3 reads them off a phone 4-gram; B4 off the training words that share the current
word's prefix. Scores go out in the graded-score parquet layout of `word_circles.graded`. `held-out` scores the
train utterances `tune` held out, with models fit on the rest, for tuning boundary picking on train.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from word_circles.causal import timit_stem

HOP = 320
BOUNDARY = "#"
START = "<s>"
ORDER = 4
DISCOUNTS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
HELD_OUT_FRACTION = 0.1
COLUMNS = {"stem": "object", "frame": "int64", "graded_score": "float64", "layer": "int64"}


def librispeech_stem(file, utt_id):
    """The LibriSpeech utterance id, `<speaker>-<chapter>-<utterance>`, as the alignments and caches name it."""
    return utt_id


STEM_FUNCTIONS = {"timit": timit_stem, "librispeech": librispeech_stem}


def utterance_words(ex):
    """The utterance's words as lists of (phone, start, stop): no `[SIL]`-style markers, empty words dropped."""
    words = [[(p["phone"], p["start"], p["stop"]) for p in w if not p["phone"].startswith("[")]
             for w in ex["word_phonemic_detail"]]
    return [w for w in words if w]


def training_stream(words, order=ORDER):
    """`<s>` * (order - 1), then each word's phones followed by `#`."""
    stream = [START] * (order - 1)
    for word in words:
        stream.extend(phone for phone, _, _ in word)
        stream.append(BOUNDARY)
    return stream


class KneserNey:
    """Interpolated Kneser-Ney n-gram over a closed vocabulary, with one fixed discount at every order."""

    def __init__(self, streams, vocab, order=ORDER, discount=0.75):
        self.vocab = list(vocab)
        self.index = {s: i for i, s in enumerate(self.vocab)}
        self.order = order
        self.discount = discount
        top = Counter(tuple(stream[i:i + order]) for stream in streams for i in range(len(stream) - order + 1))
        self.counts = {order: self._by_context(top)}
        for n in range(1, order):
            # continuation count of an n-gram: the number of distinct words that precede it
            distinct = {tuple(stream[i:i + n + 1]) for stream in streams for i in range(len(stream) - n)}
            self.counts[n] = self._by_context(Counter(g[1:] for g in distinct))
        self.totals = {n: {c: sum(ws.values()) for c, ws in by.items()} for n, by in self.counts.items()}
        self._cache = {}

    @staticmethod
    def _by_context(counts):
        by = defaultdict(dict)
        for gram, c in counts.items():
            if gram[-1] != START:  # padding is never predicted
                by[gram[:-1]][gram[-1]] = c
        return by

    def distribution(self, history):
        """P(. | history) over `vocab`, as a (V,) array that sums to 1."""
        history = tuple(history[-(self.order - 1):])
        if history not in self._cache:
            p = np.full(len(self.vocab), 1 / len(self.vocab))
            for n in range(1, self.order + 1):
                context = history[len(history) - (n - 1):] if n > 1 else ()
                words = self.counts[n].get(context)
                if not words:
                    continue
                total = self.totals[n][context]
                new = self.discount * len(words) / total * p
                for w, c in words.items():
                    new[self.index[w]] += (c - self.discount) / total
                p = new
            self._cache[history] = p
        return self._cache[history]


def phone_scores(model, words):
    """Per-phone dicts (phone_idx, phone, start, stop, label, prior, posterior), excluding the utterance's first phone."""
    hist = [START] * (model.order - 1)
    rows, n = [], 0
    for j, word in enumerate(words):
        for i, (phone, start, stop) in enumerate(word):
            n += 1
            if j == 0 and i == 0:
                hist.append(phone)
                continue
            p_h = model.distribution(hist)
            prior = p_h[model.index[BOUNDARY]]
            x = model.index[phone]
            if i == 0:
                hist.append(BOUNDARY)
                joint = prior * model.distribution(hist)[x]
                hist.append(phone)
            else:
                joint = prior * model.distribution(hist + [BOUNDARY])[x]
                hist.append(phone)
            rows.append({"phone_idx": n - 1, "phone": phone, "start": start, "stop": stop, "label": int(i == 0),
                         "prior": prior, "posterior": joint / (joint + p_h[x])})
    return rows


class Cohort:
    """Training word tokens' pronunciations, counted by prefix."""

    def __init__(self, tokens):
        self.mass = Counter()
        self.exact = Counter(tokens)
        for token in tokens:
            for k in range(1, len(token) + 1):
                self.mass[token[:k]] += 1
        self.n_tokens = len(tokens)

    def p_init(self, phone):
        return self.mass[(phone,)] / self.n_tokens


def cohort_scores(cohort, words, fallback_rows):
    """Per-phone dicts (prior, posterior, fallback) aligned with `phone_scores` rows, which supply the fallback values.

    The prefix p is the phones since the last true boundary, so at a word-initial phone it is the previous word.
    """
    out, k = [], 0
    for j, word in enumerate(words):
        phones = tuple(phone for phone, _, _ in word)
        for i, x in enumerate(phones):
            if j == 0 and i == 0:
                continue
            p = tuple(q for q, _, _ in words[j - 1]) if i == 0 else phones[:i]
            a = cohort.exact[p] * cohort.p_init(x)
            b = cohort.mass[p + (x,)]
            if cohort.mass[p] and a + b:
                out.append({"prior": cohort.exact[p] / cohort.mass[p], "posterior": a / (a + b), "fallback": False})
            else:
                out.append({"prior": fallback_rows[k]["prior"], "posterior": fallback_rows[k]["posterior"],
                            "fallback": True})
            k += 1
    return out


def vocabulary(streams):
    return sorted({s for stream in streams for s in stream} - {START})


def held_out_log_loss(model, held_out_streams):
    """Mean negative log-likelihood of every non-`<s>` symbol in the held-out streams."""
    total, count = 0.0, 0
    for stream in held_out_streams:
        for t in range(model.order - 1, len(stream)):
            if stream[t] == START:
                continue
            total -= np.log(model.distribution(stream[:t])[model.index[stream[t]]])
            count += 1
    return total / count


def split_held_out(items, fraction=HELD_OUT_FRACTION):
    """(fit, held_out): every k-th item is held out, so the split is deterministic."""
    k = round(1 / fraction)
    return [x for i, x in enumerate(items) if i % k], [x for i, x in enumerate(items) if i % k == 0]


def tune_discount(streams, discounts=DISCOUNTS, order=ORDER):
    """The discount minimising held-out log loss, and the loss at every discount."""
    fit, held_out = split_held_out(streams)
    vocab = vocabulary(streams)
    losses = {d: held_out_log_loss(KneserNey(fit, vocab, order, d), held_out) for d in discounts}
    return min(losses, key=losses.get), losses


def load_utterances(dataset_dir, stem_for, keep=None, exclude=None, audio=False):
    """[(stem, words, n_samples)] from an HF dataset, in dataset order; `keep` / `exclude` filter by stem."""
    import datasets

    columns = ["file", "id", "word_phonemic_detail"]
    ds = datasets.load_from_disk(str(dataset_dir))
    meta = ds.select_columns(columns)
    out = []
    for k, ex in enumerate(meta):
        stem = stem_for(ex["file"], ex["id"])
        if (keep is not None and stem not in keep) or (exclude is not None and stem in exclude):
            continue
        n_samples = len(ds[k]["input_values"]) if audio else None
        out.append((stem, utterance_words(ex), n_samples))
    return out


def read_stems(path):
    return set(Path(path).read_text().split()) if path else None


def tune(train_dir, out, corpus, eval_stems=None, train_stems=None):
    train = load_utterances(train_dir, STEM_FUNCTIONS[corpus], keep=read_stems(train_stems), exclude=read_stems(eval_stems))
    streams = [training_stream(words) for _, words, _ in train]
    discount, losses = tune_discount(streams)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"order": ORDER, "discount": discount, "n_train_utterances": len(train),
                                     "held_out_log_loss": {str(d): v for d, v in losses.items()}}, indent=1) + "\n")


def fit_models(train, discount, vocab=None):
    """B3 (Kneser-Ney at `discount`, over `vocab` or the training symbols) and B4 (cohort) fit on `train` utterances."""
    streams = [training_stream(words) for _, words, _ in train]
    model = KneserNey(streams, vocab or vocabulary(streams), ORDER, discount)
    cohort = Cohort([tuple(phone for phone, _, _ in word) for _, words, _ in train for word in words])
    return model, cohort


def score_phones(model, cohort, words):
    """(b3, b4) per-phone rows for one utterance; B4 falls back to B3 where its cohort has no evidence."""
    b3 = phone_scores(model, words)
    return b3, [{**r, **c} for r, c in zip(b3, cohort_scores(cohort, words, b3))]


def phone_table(rows):
    """Per-phone rows as a table, with the gap log posterior - log prior (NaN where either is zero)."""
    table = pd.DataFrame(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.log(table["posterior"]) - np.log(table["prior"])
    table["gap"] = gap.where(np.isfinite(gap))
    return table


def held_out_tables(train, discount):
    """({"b3", "b4"}: phone table, held-out stems): `tune_discount`'s held-out utterances scored by models fit on the
    rest, over the vocabulary of all of `train` as in `tune_discount`."""
    fit, held = split_held_out(train)
    model, cohort = fit_models(fit, discount, vocabulary([training_stream(words) for _, words, _ in train]))
    phones = {"b3": [], "b4": []}
    for stem, words, _ in held:
        for name, rows in zip(phones, score_phones(model, cohort, words)):
            phones[name].extend({"stem": stem, **r} for r in rows)
    return {name: phone_table(rows) for name, rows in phones.items()}, [stem for stem, _, _ in held]


def held_out(train_dir, tune_json, out_dir, corpus, eval_stems=None, train_stems=None):
    """Write {b3,b4}_heldout_phones.parquet and heldout_stems.txt for the utterances `tune` held out."""
    train = load_utterances(train_dir, STEM_FUNCTIONS[corpus], keep=read_stems(train_stems), exclude=read_stems(eval_stems))
    tables, stems = held_out_tables(train, json.loads(Path(tune_json).read_text())["discount"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(out_dir / f"{name}_heldout_phones.parquet", index=False)
    (out_dir / "heldout_stems.txt").write_text("".join(f"{stem}\n" for stem in stems))


def frame_span(start, stop, n_frames):
    f0 = start // HOP
    return f0, min(max(f0 + 1, stop // HOP), n_frames)


def graded_frames(stem, spans, scores, n_frames, layers):
    """Rows (stem, frame, graded_score, layer): each phone's score held over its frame span, later phones winning."""
    held = np.full(n_frames, np.nan)
    for (f0, f1), score in zip(spans, scores):
        held[f0:f1] = score
    frames = np.flatnonzero(~np.isnan(held))
    return pd.concat([pd.DataFrame({"stem": stem, "frame": frames, "graded_score": held[frames], "layer": layer})
                      for layer in layers], ignore_index=True)


def auroc(labels, scores):
    ranks = rankdata(scores)
    n_pos = labels.sum()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(labels) - n_pos)))


def average_precision(labels, scores):
    order = np.argsort(-scores, kind="stable")
    hits = labels[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def export(train_dir, eval_dir, tune_json, out_dir, corpus, layers, eval_stems=None, train_stems=None):
    stem_for = STEM_FUNCTIONS[corpus]
    eval_keep = read_stems(eval_stems)
    train = load_utterances(train_dir, stem_for, keep=read_stems(train_stems), exclude=eval_keep)
    evals = load_utterances(eval_dir, stem_for, keep=eval_keep, audio=True)
    discount = json.loads(Path(tune_json).read_text())["discount"]
    model, cohort = fit_models(train, discount)

    phones = {"b3": [], "b4": []}
    frames = {(m, kind): [] for m in phones for kind in ("prior", "posterior")}
    for stem, words, n_samples in evals:
        b3, b4 = score_phones(model, cohort, words)
        n_frames = n_samples // HOP
        spans = [frame_span(r["start"], r["stop"], n_frames) for r in b3]
        for name, rows in (("b3", b3), ("b4", b4)):
            phones[name].extend({"stem": stem, **r} for r in rows)
            for kind in ("prior", "posterior"):
                frames[name, kind].append(graded_frames(stem, spans, [r[kind] for r in rows], n_frames, layers))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"n_train_utterances": len(train), "n_eval_utterances": len(evals), "discount": discount}
    for name, rows in phones.items():
        table = phone_table(rows)
        table.to_parquet(out_dir / f"{name}_phones.parquet", index=False)
        labels = table["label"].to_numpy()
        summary.update({"n_eval_phones": len(table), "n_eval_boundaries": int(labels.sum())})
        summary[name] = {kind: {"auroc": auroc(labels, scores), "ap": average_precision(labels, scores)}
                         for kind in ("prior", "posterior", "gap")
                         for scores in [np.nan_to_num(table[kind].to_numpy(), nan=-np.inf)]}
        if name == "b4":
            fallback = table["fallback"].to_numpy()
            summary[name]["fallback_rate"] = float(fallback.mean())
            summary[name]["fallback_rate_at_boundaries"] = float(fallback[labels == 1].mean())
        for kind in ("prior", "posterior"):
            pd.concat(frames[name, kind], ignore_index=True).astype(COLUMNS).to_parquet(
                out_dir / f"{name}_{kind}_frame_graded_scores.parquet", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "export", "held-out"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--corpus", choices=sorted(STEM_FUNCTIONS), required=True)
        cmd.add_argument("--train", type=Path, required=True, help="HF dataset dir the LM is estimated on")
        cmd.add_argument("--train-stems", type=Path, default=None, help="train only on these stems; default all")
        cmd.add_argument("--eval-stems", type=Path, default=None,
                         help="stems to score; train utterances with these stems are excluded")
    sub.choices["tune"].add_argument("out", type=Path, help="tune.json")
    sub.choices["export"].add_argument("--eval", type=Path, required=True, help="HF dataset dir to score")
    for name in ("export", "held-out"):
        sub.choices[name].add_argument("--tune", type=Path, required=True, help="tune.json from `tune`")
    sub.choices["held-out"].add_argument("out_dir", type=Path)
    sub.choices["export"].add_argument("--layers", type=lambda v: [int(x) for x in v.split(",")], required=True,
                                        help="comma-separated layers; the score is written once per layer")
    sub.choices["export"].add_argument("out_dir", type=Path)
    args = parser.parse_args()
    if args.command == "tune":
        tune(args.train, args.out, args.corpus, args.eval_stems, args.train_stems)
    elif args.command == "held-out":
        held_out(args.train, args.tune, args.out_dir, args.corpus, args.eval_stems, args.train_stems)
    else:
        export(args.train, args.eval, args.tune, args.out_dir, args.corpus, args.layers, args.eval_stems, args.train_stems)


if __name__ == "__main__":
    main()
