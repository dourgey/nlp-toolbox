"""Dictionary matching and a supervised, add-alpha HMM."""

from collections import Counter
from math import log

from .data import Trie, bio_constraints, bio_to_spans, nonoverlapping, spans_to_bio


def train_dictionary(records, entries):
    return {
        "entries": sorted(
            set(entries)
            | {
                (row["text"][entity["start"]:entity["end"]], entity["type"])
                for row in records
                for entity in row["entities"]
            }
        )
    }


def predict_dictionary(state, records, *, nested):
    trie = Trie(state["entries"])
    results = []
    for row in records:
        matches = list(trie.matches(row["text"]))
        if nested:
            results.append(matches)
            continue
        results.append(nonoverlapping(sorted(matches, key=lambda span: (span[0] - span[1], span))))
    return results


def train_hmm(records, tags, alpha):
    starts = Counter()
    steps = {tag: Counter() for tag in tags}
    endings = Counter()
    emissions = {tag: Counter() for tag in tags}
    chars = set()
    for row in records:
        sequence = spans_to_bio(row)
        if not sequence:
            continue
        starts[sequence[0]] += 1
        endings[sequence[-1]] += 1
        for previous, current in zip(sequence, sequence[1:]):
            steps[previous][current] += 1
        for char, tag in zip(row["text"], sequence):
            emissions[tag][char] += 1
            chars.add(char)
    allowed_start, allowed_steps = bio_constraints(tags)
    start_total = sum(starts.values()) + alpha * sum(allowed_start)
    start_log = [log((starts[tag] + alpha) / start_total) if allowed else None
                 for tag, allowed in zip(tags, allowed_start)]
    step_log = []
    end_log = []
    for previous, allowed_row in zip(tags, allowed_steps):
        total = sum(steps[previous].values()) + endings[previous] + alpha * (sum(allowed_row) + 1)
        step_log.append([log((steps[previous][tag] + alpha) / total) if allowed else None
                         for tag, allowed in zip(tags, allowed_row)])
        end_log.append(log((endings[previous] + alpha) / total))
    emission_log, unknown_log = [], []
    for tag in tags:
        total = sum(emissions[tag].values()) + alpha * (len(chars) + 1)
        unknown_log.append(log(alpha / total))
        emission_log.append({char: log((count + alpha) / total) for char, count in emissions[tag].items()})
    return {
        "start": start_log,
        "step": step_log,
        "end": end_log,
        "emission": emission_log,
        "unknown": unknown_log,
    }


def predict_hmm(state, records, tags):
    sequences = []
    start_scores = [float("-inf") if value is None else value for value in state["start"]]
    for row in records:
        text = row["text"]
        if not text:
            sequences.append([])
            continue
        scores = [start + obs.get(text[0], unknown)
                  for start, obs, unknown in zip(start_scores, state["emission"], state["unknown"])]
        backtrace = []
        for char in text[1:]:
            best_scores, best_previous = [], []
            for current, (obs, unknown) in enumerate(zip(state["emission"], state["unknown"])):
                best_score, previous = max(
                    (score + state["step"][index][current], index)
                    for index, score in enumerate(scores)
                    if state["step"][index][current] is not None
                )
                best_scores.append(best_score + obs.get(char, unknown))
                best_previous.append(previous)
            scores = best_scores
            backtrace.append(best_previous)
        last = max(range(len(tags)), key=lambda index: scores[index] + state["end"][index])
        decoded = [last]
        for previous in reversed(backtrace):
            decoded.append(previous[decoded[-1]])
        sequences.append(bio_to_spans([tags[index] for index in reversed(decoded)]))
    return sequences


def character_features(text, index):
    char = text[index]
    values = [
        "bias",
        f"char={char}",
        f"lower={char.lower()}",
        f"digit={char.isdigit()}",
        f"upper={char.isupper()}",
        f"space={char.isspace()}",
    ]
    values.extend(f"near{offset}={text[index + offset]}"
                  for offset in (-2, -1, 1, 2) if 0 <= index + offset < len(text))
    if index == 0:
        values.append("start")
    if index == len(text) - 1:
        values.append("end")
    return values
