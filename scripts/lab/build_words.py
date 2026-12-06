"""Builds backend/arabic_words.txt: the ordinary Arabic words, most frequent first. The app uses it to tell a
project's own names from everyday words (backend/app/project.py).

  uv pip install --python .venv\\Scripts\\python.exe --target runtime\\lab\\wf wordfreq
  .venv\\Scripts\\python scripts\\lab\\build_words.py [least Zipf frequency, default 2.5]

Source: the "large" Arabic list of wordfreq 3.1.1 (Robyn Speer and others; Wikipedia, subtitles, news, web pages and
Twitter, so dialect words are in it). The list's data is under CC BY-SA 4.0, which the header of the file repeats."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime" / "lab" / "wf"))
from wordfreq import top_n_list, zipf_frequency  # noqa: E402

least = float(sys.argv[1]) if len(sys.argv) > 1 else 2.5
words = [w for w in top_n_list("ar", 10 ** 7, wordlist="large")
         if re.fullmatch("[ء-يپچڤگ]+", w) and zipf_frequency(w, "ar", wordlist="large") >= least]
head = ["# Ordinary Arabic words, most frequent first (Zipf frequency %.1f or more)." % least,
        "# Derived from wordfreq 3.1.1 by Robyn Speer and others, https://github.com/rspeer/wordfreq",
        "# Data licence: Creative Commons Attribution-ShareAlike 4.0. Built by scripts/lab/build_words.py."]
(ROOT / "backend" / "arabic_words.txt").write_text("\n".join(head + words) + "\n", encoding="utf-8")
print(len(words), "words")
