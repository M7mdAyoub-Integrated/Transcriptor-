"""Another Arabic model against what the app does now, on public clips with known text (same clips, same scoring).

  python scripts/lab/compare.py ids                 -> runtime/lab/compare_ids.json (the clips both will be scored on)
  python scripts/lab/compare.py score <label>       -> table for runtime/lab/out/<label>.json against the app's text

The app's text per clip comes from earlier lab runs: the round-4 recipe for the Emirati code-switched clips
(runtime/lab/merge_dump.json, made by merge_eval.py mixat_hold) and the Iraqi add-on's own text for Iraqi and formal
Arabic clips."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LAB, clean_reference, load_manifests  # noqa: E402
from score import fmt, utt_stats  # noqa: E402


def app_text():
    out = dict(json.loads((LAB / "merge_dump.json").read_text(encoding="utf-8"))["smart: all of it only if English is heard"])
    for label in ("ft_iq200", "ft_plain"):
        out.update({k: v["text"] for k, v in json.loads((LAB / "out" / f"{label}.json").read_text(encoding="utf-8"))["utts"].items()})
    return out


def clips():
    now = app_text()
    picked = [it for it in load_manifests("mixat_hold") if it["id"] in now]
    picked += [it for it in load_manifests("iq200") if it["id"] in now][:45]
    picked += [it for it in load_manifests("fleurs_tune") if it["id"] in now and it["group"] == "arabic_msa"]
    return picked, now


def main():
    picked, now = clips()
    if sys.argv[1] == "ids":
        (LAB / "compare_ids.json").write_text(json.dumps([it["id"] for it in picked]))
        print(len(picked), "clips,", round(sum(it["dur"] for it in picked) / 60, 1), "minutes")
        return
    other = json.loads((LAB / "out" / f"{sys.argv[2]}.json").read_text(encoding="utf-8"))["utts"]
    print(f"{'clips':28s} {'system':18s}    n  words    WER  WERf   CER  ENrec ENprc lat/k  s/audio s")
    for group in sorted({(it["set"], it["group"]) for it in picked}):
        for name, texts in (("app now", now), (sys.argv[2], {k: v["text"] for k, v in other.items()})):
            total = {"n": 0}
            for it in picked:
                if (it["set"], it["group"]) == group and it["id"] in texts and it["id"] in other:
                    s = utt_stats(clean_reference(it["ref"], it["dataset"]), texts[it["id"]])
                    s["dur"], s["time"] = it["dur"], other[it["id"]].get("time", 0.0) if name != "app now" else 0.0
                    total["n"] += 1
                    for k, v in s.items():
                        total[k] = total.get(k, 0) + v
            if total["n"]:
                print(f"{':'.join(group)[:28]:28s} {name[:18]:18s} {fmt(total)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
