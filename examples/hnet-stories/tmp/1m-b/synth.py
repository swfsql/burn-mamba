#!/usr/bin/env python3
"""Write a training text cache that mixes TinyStories with synthetic stories
that repeat new words (the data incentive for in-context tokenization, Fig 11).

usage: synth.py [--k K | --share F] [--seed S] [--src NAME] [--dir DIR] [--show N]

--share F sets K so that F of the mixed stories are synthetic
(K = 262144 * F / (1 - F)).

The synthetic stories: 12.5% letter-block motifs, 12.5% digit-block motifs,
15% repeated-format lines, 60% stories with made-up entities.

- Reads DIR/NAME (default `train-262144-cased.txt` in the burn-dataset cache
  of the corpus), the stories joined by the RS byte (0x1E).
- Adds K synthetic stories (default 20000, ~7%) at random positions and
  writes DIR/train-<262144+K>-cased.txt. Give `stories=<262144+K>` to gen.py
  (`train_stories` of training_config.json) to train on it. The binary reads
  a cache whose record count equals its name, and never rebuilds it.
- `--show N` prints N synthetic stories and writes nothing.

Each synthetic story has 1 or 2 made-up entities and mentions each one 4 to 8
times: a capitalized name (`Trevalok`), a lowercase new noun (`a snibbet`), a
multi-word place or title (`New Kesparo Bay`, `Captain Drelm Ostavik`) or a
thing (`the Quillorn Star Kettle`). A few stories repeat one line format with
a changing number, as the Cartesia order-number example does. The made-up
words never equal a name of the chunk probe. The characters stay in the
alphabet of the corpus.
"""
import os
import random
import sys

SEP = "\x1e"
BASE = 262144
CACHE = os.path.expanduser("~/.cache/burn-dataset/tinystories-gpt4-clean")

# The made-up words of `--chunk-probe` (kept out of the training data).
PROBE = {
    "borvexila", "mipralune", "velnorith", "krixel", "bartholomew", "zorbly",
    "vantrell", "glimmerfen", "hurricane", "elizabeth", "whiskers", "isabella",
    "bullseye", "lily",
}

ONSETS = ["b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z",
          "br", "dr", "fl", "gl", "gr", "kl", "pl", "pr", "qu", "sk", "sl", "sn", "sp", "st", "tr",
          "th", "sh", "ch", "vr", "zh", ""]
VOWELS = ["a", "e", "i", "o", "u", "a", "e", "i", "o", "ai", "ea", "ou", "oo", "y"]
CODAS = ["", "", "", "n", "r", "l", "x", "s", "m", "th", "sk", "nd", "rk", "lt", "b", "g"]


def word(rng, lo=2, hi=4):
    while True:
        w = "".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS)
                    for _ in range(rng.randint(lo, hi)))
        if 5 <= len(w) <= 12 and w not in PROBE and not any(p in w for p in PROBE):
            return w


HEROES = ["a little girl", "a little boy", "a kind dog", "a small cat", "a brave bird",
          "a happy bunny", "a curious fox", "an old turtle", "a tiny mouse", "a friendly bear"]
PLACES = ["the park", "the forest", "the garden", "the beach", "the hill", "the river",
          "the school", "the town", "the farm", "the lake"]
THINGS = ["ball", "kite", "box", "book", "hat", "shell", "rock", "cup", "toy", "flower"]
COLORS = ["red", "blue", "green", "yellow", "shiny", "big", "small", "soft", "bright", "old"]
FEEL = ["happy", "sad", "excited", "scared", "proud", "surprised", "tired", "calm"]
COMMON = ["Lily", "Tom", "Mia", "Ben", "Sam", "Anna", "Max", "Sue", "Tim", "Lucy"]


def filler(rng):
    c = rng.choice(COMMON)
    return rng.choice([
        f"The sun was warm and the sky was {rng.choice(['blue', 'clear', 'bright'])}.",
        f"{c} came to {rng.choice(PLACES)} to play.",
        f"They found a {rng.choice(COLORS)} {rng.choice(THINGS)} under a tree.",
        f"Everyone felt {rng.choice(FEEL)}.",
        "They laughed and played all day.",
        f"{c} said, \"Let's go to {rng.choice(PLACES)}!\"",
        "The wind made the leaves dance.",
        f"Then it was time to go home.",
    ])


def entity(rng):
    """(first mention, later mention, kind) of one made-up entity."""
    kind = rng.choice(["name", "name", "noun", "noun", "place", "title", "thing"])
    if kind == "name":
        n = word(rng).capitalize()
        return n, n, kind
    if kind == "noun":
        n = word(rng)
        return n, n, kind
    if kind == "place":
        n = word(rng, 2, 3).capitalize()
        p = rng.choice([f"New {n} Bay", f"{n} Hill", f"the {n} Forest", f"Old {n} Town", f"{n} Lake"])
        return p, p, kind
    if kind == "title":
        p = f"{rng.choice(['Captain', 'Queen', 'King', 'Doctor', 'Uncle', 'Princess'])} " \
            f"{word(rng, 1, 2).capitalize()} {word(rng, 2, 3).capitalize()}"
        return p, p, kind
    p = f"the {word(rng, 2, 3).capitalize()} {rng.choice(['Moon', 'Star', 'Sun', 'Sky', 'Sea'])} " \
        f"{rng.choice(['Lantern', 'Kettle', 'Crown', 'Mirror', 'Drum', 'Bell'])}"
    return p, p, kind


def mention(rng, e, kind):
    if kind == "name":
        return rng.choice([
            f"{e} loved to play in {rng.choice(PLACES)}.",
            f"One day, {e} found a {rng.choice(COLORS)} {rng.choice(THINGS)}.",
            f"{e} smiled and ran to show {rng.choice(['her', 'his'])} mom.",
            f"\"Look!\" said {e}.",
            f"{e} felt {rng.choice(FEEL)}.",
            f"{rng.choice(COMMON)} and {e} were best friends.",
            f"{e} went to {rng.choice(PLACES)} with {rng.choice(COMMON)}.",
            f"At night, {e} went to sleep.",
        ])
    if kind == "noun":
        return rng.choice([
            f"The {e} was {rng.choice(COLORS)}.",
            f"I saw a {e} near {rng.choice(PLACES)}.",
            f"{rng.choice(COMMON)} gave the {e} some food.",
            f"The {e} jumped and played.",
            f"Here is the {e}.",
            f"Nobody had seen a {e} before.",
            f"The {e} made a funny sound.",
        ])
    cap = e[0].upper() + e[1:]
    return rng.choice([
        f"{rng.choice(COMMON)} loved {e}.",
        f"{cap} was {rng.choice(['big', 'beautiful', 'quiet', 'old', 'bright'])}.",
        f"Every day, {rng.choice(COMMON)} went to see {e}.",
        f"They talked about {e} all day.",
        f"\"I love {e}!\" said {rng.choice(COMMON)}.",
        f"{cap} was the best.",
    ])


def motif_letters(rng):
    """1-3 runs of a made-up 3-5 letter block repeated (Cartesia `Letter
    blocks`): `LURDLURDLURD…\\nEnd.`"""
    out = []
    for _ in range(rng.randint(1, 3)):
        block = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.randint(3, 5)))
        out.append(block * rng.randint(8, 30) + "\nEnd.")
    return "\n\n".join(out)


def motif_digits(rng):
    """A run of 2-4 made-up 4-digit motifs in random order (Cartesia `Digit
    blocks`): `2526352639873526…`."""
    motifs = ["".join(rng.choice("0123456789") for _ in range(4)) for _ in range(rng.randint(2, 4))]
    return "".join(rng.choice(motifs) for _ in range(rng.randint(20, 80)))


def story(rng):
    roll = rng.random()
    if roll < 0.125:
        return motif_letters(rng)
    if roll < 0.25:
        return motif_digits(rng)
    if roll < 0.40:
        noun = rng.choice(["order", "ticket", "box", "train", "room"])
        line = rng.choice([
            "The {n} number that is ready for collection is {k}.",
            "The {n} for today is number {k}.",
            "Please come to {n} {k} now.",
        ])
        k0 = rng.randint(100, 9000)
        return "\n".join(line.format(n=noun, k=k0 + i * rng.randint(1, 3)) for i in range(rng.randint(5, 9)))
    ents = [entity(rng) for _ in range(rng.randint(1, 2))]
    first, _, kind = ents[0]
    intro = {
        "name": f"Once upon a time, there was {rng.choice(HEROES)} named {first}.",
        "noun": f"Once upon a time, {rng.choice(COMMON)} found a {first}.",
    }.get(kind, f"Once upon a time, there was {first}.")
    out = [intro]
    plan = []
    for i, (e, _, k) in enumerate(ents):
        plan += [(e, k)] * (rng.randint(4, 8) - (1 if i == 0 else 0))
    rng.shuffle(plan)
    for e, k in plan:
        out.append(mention(rng, e, k))
        if rng.random() < 0.35:
            out.append(filler(rng))
    out.append(rng.choice(["The end.", "They lived happily.", "It was a good day."]))
    return " ".join(out)


def main():
    args = sys.argv[1:]
    opt = {"--k": "20000", "--share": "", "--seed": "0", "--src": f"train-{BASE}-cased.txt", "--dir": CACHE,
           "--show": ""}
    while args:
        k = args.pop(0)
        if k not in opt or not args:
            sys.exit(__doc__)
        opt[k] = args.pop(0)
    if opt["--share"]:
        share = float(opt["--share"])
        opt["--k"] = str(round(BASE * share / (1 - share)))
    rng = random.Random(int(opt["--seed"]))
    if opt["--show"]:
        for _ in range(int(opt["--show"])):
            print(story(rng), end="\n\n")
        return
    k = int(opt["--k"])
    src = os.path.join(opt["--dir"], opt["--src"])
    stories = open(src).read().split(SEP)
    assert len(stories) == BASE, f"{src}: {len(stories)} stories, not {BASE}"
    slots = set(rng.sample(range(BASE + k), k))
    real = iter(stories)
    stories = [story(rng) if i in slots else next(real) for i in range(BASE + k)]
    dst = os.path.join(opt["--dir"], f"train-{BASE + k}-cased.txt")
    with open(dst + ".part", "w") as f:
        f.write(SEP.join(stories))
    os.replace(dst + ".part", dst)
    print(f"synth: wrote {dst} ({len(stories)} stories, {k} synthetic)")


if __name__ == "__main__":
    main()
