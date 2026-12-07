import argparse
import csv
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).parent / "data"


def read_samples(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def trigrams(text):
    text = unicodedata.normalize("NFC", text.casefold())
    counts = Counter()
    for word in "".join(c if c.isalpha() else " " for c in text).split():
        padded = "^" + word + "$"
        counts.update(padded[i:i + 3] for i in range(len(padded) - 2))
    return counts


class LanguageModel:
    def __init__(self, rows):
        counts = defaultdict(Counter)
        self.documents = Counter()
        for row in rows:
            language = row["language"]
            counts[language].update(trigrams(row["text"]))
            self.documents[language] += 1
        self.vocabulary = set().union(*counts.values())
        self.weights = {}
        for language, features in counts.items():
            total = sum(features.values()) + len(self.vocabulary)
            self.weights[language] = {
                feature: math.log((features[feature] + 1) / total)
                for feature in self.vocabulary
            }

    def predict(self, text):
        features = {k: v for k, v in trigrams(text).items() if k in self.vocabulary}
        if not features:
            return "unknown"
        scores = {
            language: math.log(self.documents[language]) +
            sum(weights[k] * v for k, v in features.items())
            for language, weights in self.weights.items()
        }
        return max(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser(description="Three-language text classifier")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate")
    commands.add_parser("predict").add_argument("text")
    args = parser.parse_args()
    model = LanguageModel(read_samples("train.tsv"))
    if args.command == "predict":
        print(model.predict(args.text))
        return
    rows = read_samples("test.tsv")
    matrix = Counter((r["language"], model.predict(r["text"])) for r in rows)
    labels = sorted(model.documents)
    print("actual/pred", *labels, "unknown", sep="\t")
    for label in labels:
        print(label, *(matrix[label, p] for p in labels + ["unknown"]), sep="\t")
    correct = sum(matrix[label, label] for label in labels)
    baseline = model.documents.most_common(1)[0][0]
    hits = sum(r["language"] == baseline for r in rows)
    print(f"Accuracy: {correct}/{len(rows)} | Majority baseline: {hits}/{len(rows)}")


if __name__ == "__main__":
    main()
