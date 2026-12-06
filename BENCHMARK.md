# Benchmark (2026-11-25)

**Hardware:** RTX 4060 8 GB (driver 610.88), i7-12700, 32 GB RAM, Windows 11. **Software:** Python 3.12.13, faster-whisper 1.2.1, ctranslate2 4.9.1, cuBLAS 12.9.2.10, cuDNN 9.28.1.4. **Model:** Systran/faster-whisper-large-v3 @ `edaa852ec7e145841d8ffdb056a99866b5f0a478`, float16.

**Data:** FLEURS `ar_eg` and `en_us` validation split (CC-BY-4.0, human read speech and references). Tuning 282 s / 495 words; holdout 193 s / 317 words with no shared sentences. Mixed recordings are real Arabic and English sentences alternated with 0.5 s gaps.

**Caveats:** FLEURS Arabic is read, formal Arabic. **No Iraqi dialect and no within-sentence code-switching was measured**: the Iraqi corpora found were gated or lacked a clear license. Holdout comes from the same split (other splits returned server errors), so speaker independence is not guaranteed. Samples are tiny; no significance claimed. Difficult/noisy speech untested.

Candidates (beam 5, temperature fallback, auto language, multilingual): **A** previous text off, default VAD. **B** = A with previous text on. **C** = A, but each pause-bounded speech span is decoded separately (300 ms silence, 200 ms pad, spans <2 s merged backwards, max 28 s), giving each span its own language detection.

Normalized WER (CER); EN recall = exact English reference words kept, approximate.

| Set | A | B | C |
|---|---|---|---|
| Tune, all | 34.6% (29.1) | 42.0% (36.4) | **11.7% (6.6)** |
| Tune, mixed | 57.5% (55.2) | 59.1% (56.1) | **11.6% (8.8)** |
| Tune, Arabic | 9.8% (1.8) | 12.2% (4.3) | **8.9% (1.6)** |
| Tune, English | **8.9% (1.9)** | 35.4% (27.8) | 15.0% (7.2) |
| Tune, mixed EN recall | 0% | 0% | **90%** |
| Tune S/D/I | 37/133/1 | 54/149/5 | 39/17/2 |
| Tune raw WER; RTF | 43.4%; 0.090 | 49.9%; 0.098 | 21.9%; 0.138 |
| Holdout, all | 28.4% (24.8) | – | **15.8% (10.3)** |
| Holdout, mixed | 43.5% (39.4) | – | **23.2% (16.1)** |
| Holdout, Arabic | 11.5% | – | **9.8%** |
| Holdout, English | 7.6% | – | **3.8%** |
| Holdout, mixed EN recall | 8.8% | – | **66.2%** |
| Holdout S/D/I; RTF | 24/62/4; 0.105 | – | 27/22/1; 0.139 |

**Chosen: C.** A and B assign one language to each 30 s window and drop or translate the other. C costs about 50% more time, and was worse on tuning English (17 vs 10 errors of 113 words) though better on holdout English. Observed in C: an occasional misread short span, e.g. one invented "Thank you." No 3-word repetition loops in any run.

**Resources:** load 4–5 s; GPU total peak 7.2 GB including ~3.0 GB other apps (nvidia-smi, 0.5 s sampling); process RAM peak ~3.0 GB. After benchmarking, files over 10 minutes are processed in 10-minute blocks cut at pauses: a synthetic 4 h array previously peaked at 12 GB RAM with a 200 s uncancellable start; now 3.1 GB over its first ~22 minutes (145 s, RTF ~0.11). Blocks leave shorter files unchanged; their accuracy effect on longer ones was not scored. A 50-minute recording is *estimated* at 6–9 minutes; no full long recording was run.

**Repeat on your own verified recordings:** create a manifest `[{"id","split","group","audio","reference"}]`, then `.venv\Scripts\python scripts\benchmark.py manifest.json` (`--segmentation null` gives A). Normalization rules are documented in that script; `scripts\prepare_fleurs.py` rebuilds this set.

## Round 2: English written in English letters (user-requested; supersedes choice C)
Data: 365 s tuning / 221 s holdout of real Emirati Arabic-English code-switching (sqrk/mixat-tri, CC-BY-NC-SA-4.0, different dataset splits; references contain some annotation brackets and one noisy clip set). Still **not Iraqi**.

**Chosen H:** each speech span is decoded alone with its own detected language; weak guesses of a third language become Arabic/English; a code-switched Iraqi hint is applied to Arabic spans only; spans split at 500 ms, 300 ms pad, 3 s minimum, 15 s maximum.

| Set | C | H |
|---|---|---|
| Mixat holdout: English recall | 18.6% | **72.1%** |
| Mixat holdout: WER (CER) | 21.9% (16.9) | 21.5% (**13.1**) |
| Mixat tune: English recall; WER | 42.5%; 54.4% | **70.5%; 45.6%** |
| FLEURS tune: WER | 11.7% | **9.5%** |
| FLEURS tune, English only: WER | 15.0% | **8.0%** |
| FLEURS holdout: WER | **15.8%** | 16.4% |

Rejected: hint on every span (Mixat tune EN recall 75.5%, but FLEURS English WER 19.5%), plain word list as hint (44.6% recall), same hint with C spans (EN recall 76.3% but WER 49.7%), 28 s / 5 s spans (WER 45.2%, but lost text on English: 33.6%). Holdouts were used to compare two finalists and C, so they are no longer fully untouched. `english_words.json` replacement and the block path were not scored.

## Round 3 (2026-11-30): Iraqi-trained model; prompt echo fixed (supersedes rounds 1-2 for the app)
**Found:** on real Iraqi speech the round-2 hint sentence made Whisper repeat the hint instead of transcribing: 20 of 47 Iraqi clips, word errors 26.8% -> 52.5%, and the app's echo filter then dropped that speech. Round 2 had only been tested on Emirati and formal Arabic.

**Now:** `models/w3-iraqi` = `oddadmix/whisper-large-v3-arabic-dialectal-v2` (Apache-2.0; Whisper large-v3 trained further on 13 Arabic dialects, 20 h Iraqi), converted to CTranslate2 float16. It was not trained here. Decoding: Arabic clips use the tokens `<|ar|><|en|>`; a clip called Arabic with English probability >= 0.02 is decoded both ways and the more confident text kept (this model's detector leans to Arabic: English speech scored 0.04-0.91 English, Arabic speech <= 0.001); the hint is only a second pass whose text is used when it agrees with the plain text and merely writes more words in Latin letters; a built-in list (`backend/english_words.json`) rewrites common English words left in Arabic letters; known invented subtitle credits are dropped.

**Data (all fetched without login, local use only):** Iraqi = `oddadmix/dialectal-arabic-lahgtna-v2` test rows (47 clips, 13.3 min, joined into 8 recordings) and `oddadmix/lahgtna-v3-small` held-out test rows (87 clips, 23.7 min). No licence is stated for either and the cards do not say who made the transcripts; noise tags were removed. Code-switching = the round-2 Mixat recordings (Emirati). Formal Arabic and English = FLEURS, 2 recordings each (small).

Whole app engine, normalised WER (CER); EN = English words kept in Latin letters (recall / precision).

| Set | large-v3, no hint | Iraqi-trained + `<|en|>` | + English doubt | + guarded hint (chosen) |
|---|---|---|---|---|
| Iraqi recordings (1,993 words) | 27.7% (10.5) | 16.7% (5.5) | 16.7% (5.5) | **16.7% (5.5)** |
| Code-switched holdout (415 words) | 19.3%; EN 37/89% | 18.8%; EN 28/86% | 18.8%; EN 28/86% | **16.9% (9.7); EN 44/83%** |
| Code-switched tune (750 words) | 50.3%; EN 45/85% | 48.5%; EN 33/67% | 48.5%; EN 33/67% | 47.5%; EN 48/72% |
| Formal Arabic (355 words) | **10.1%** | 11.3% | 11.3% | 11.3% |
| English (382 words) | **8.1%** | 14.9% | 9.9% | 9.9% |
| Seconds per audio second, Iraqi | 0.21 | 0.22 | 0.21 | 0.39 |

Single clips, no VAD: Iraqi 47 clips 26.8% -> 15.3% (paired bootstrap 95% CI of the change -14.4 to -8.8 points); held-out Iraqi 87 clips: large-v3 28.6% (CER 10.0), Iraqi-trained 17.7% (CER 5.1), a change of -10.8 points (95% CI -13.2 to -8.8). With spelling conventions folded (g/ch/p letters, ta marbuta, hamza) the 47-clip figures are 23.7% -> 13.0%, so the gain is not only orthography.

**Caveats.** The Iraqi test clips come from the same collection the model was trained on (the 47 may even overlap its training clips; the 87 are the publisher's held-out split), so real meetings will score worse than 16.7%; the model card reports 25.4% WER for Iraqi with its own scoring. English-in-Latin recall on the Mixat holdout is lower than round 2's 72% because that figure came from the unguarded hint. English precision fell on the tune set (more Latin words that the reference has in Arabic letters). Other languages than Arabic and English are no longer reliable. Arabic clips are decoded twice, so a 60-minute recording takes roughly 25 minutes. Blends of the two models (`scripts/lab/soup.py`, 50% and 75%) were built but not evaluated end to end. Rejected: hint with echo re-decode (39.7% on Iraqi clips), two language tokens on large-v3 alone (28.3%, no gain).

Repeat: `python scripts/lab/build_sets.py`, `scripts/lab/make_sessions.py`, `scripts/lab/run_engine.py --sets iq_test_s,mixat_old,fleurs_s4 --label x`, `scripts/lab/score.py runtime/lab/out/x.json`.

## Round 4 (2026-11-30): original Whisper for every language, Iraqi add-on only for Arabic
**Why.** Round 3 replaced the model with the Iraqi-trained copy for everything, which made English worse (8.1% -> 9.9%) and other languages unreliable. Now `Systran/faster-whisper-large-v3` (OpenAI Whisper large-v3, unchanged) is the main model again: it detects the language of every clip and transcribes it. Only clips it calls Arabic go to the add-on `models/w3-iraqi`. One model is on the GPU at a time (swap once per recording, a few seconds; total GPU memory in use peaked at about 6.5 GB including ~2.4 GB of other apps).

**English inside Arabic.** For each Arabic clip the original model also decodes once with the code-switched example sentence. That text is never output. If it contains Latin words and is not an echo of the example, the add-on decodes with `<|ar|><|en|>`, its own hinted decoding is used when it agrees with its plain one, and Latin words from the original model's text are grafted in where they align with an Arabic-letter word that sounds the same (consonant skeletons, `backend/app/english.py`). Otherwise the add-on's plain decoding is used. On 47 Iraqi clips the graft changed nothing (after one false graft, of a word from an echoed hint, was fixed by ignoring echoes).

**Language rule.** A clip's detected language is taken at once when it is Arabic/English with probability >= 0.5 or any other language >= 0.8; otherwise the clip follows the languages heard in at least 10% of the recording, or Arabic/English if nothing was certain. The original model's detector gave Arabic >= 0.92 on all 134 Iraqi test clips.

**Quiet speech.** Run over a whole recording, the voice detector missed a sentence 50 times quieter than its neighbours (found on a Turkish test recording; the same loss sat in the English and formal-Arabic test recordings of every earlier round). Every stretch of at least 2 s that it calls silent is now checked again on its own. That alone took English from 8.1% to 3.9%, formal Arabic from 10.1% to 9.0% and Turkish from 18.4% to 9.7%; Iraqi and code-switched results did not change.

Whole app engine, same recordings as round 3; WER (CER); EN = English words in Latin letters (recall / precision).

| Set | large-v3 alone | Round 3 | Round 4 (chosen) |
|---|---|---|---|
| Iraqi recordings (1,993 words) | 27.7% (10.5) | 16.7% (5.5) | **16.7% (5.6)** |
| Code-switched holdout (415 words) | 19.3%; EN 37/89% | 16.9% (9.7); EN 44/83% | **14.5% (6.7); EN 67/88%** |
| Code-switched tune (750 words, noisy references) | 50.3%; EN 45/85% | 47.5%; EN 48/72% | 45.7%; EN 61/72% |
| Formal Arabic (355 words) | 10.1% | 11.3% | **9.0%** |
| English (382 words) | 8.1% | 9.9% | **3.9%** |
| Seconds per audio second, Iraqi | 0.21 | 0.39 | 0.42 |

Larger code-switched check, single clips from the Mixat test split (66 code-switched clips, 1,612 words; 24 Arabic-only Gulf clips, 528 words), recipes combined offline from the two models' outputs:

| Recipe | Code-switched WER (CER) | EN recall / precision | Gulf Arabic WER |
|---|---|---|---|
| large-v3 alone | 26.6% (14.7) | 51 / 92% | 21.6% |
| add-on alone, plain | 28.7% (17.7) | 29 / 86% | 19.3% |
| add-on with its own guarded hint (round 3) | 22.5% (10.9) | 62 / 89% | 19.9% |
| round 4 recipe | **21.0% (8.7)** | **70 / 90%** | **19.3%** |

Through the whole app engine (measured before the quiet-speech change below), the same Mixat test-split clips joined in order into 16 recordings (33.7 min): code-switched 24.7% WER (CER 11.1), EN 69 / 79% (2,503 words); Arabic-only Gulf 17.0% (CER 5.3) with 1.7 Latin words per 1,000 (1,162 words). Most of the extra Latin words come from clips the detector calls English although they contain some Arabic: Whisper then writes the Arabic part in English ("the people around me"). That behaviour is unchanged from earlier rounds and is not fixed.

**Other languages through the app engine** (FLEURS read speech, 12 sentences per language joined into 2 recordings): French 4.3% WER, Turkish 9.7% WER. Kurdish is not one of Whisper's 100 languages: Sorani clips scored about 105% WER and were detected as Pashto (10 of 12) or Persian (2 of 12). Kurdish-trained Whisper copies exist on the Hub (Sorani and Kurmanji) and could be added as another add-on, but the detector cannot recognise Kurdish, so the recording's language would have to be given to the app.

**Caveats.** As in round 3 for the Iraqi data (same collection as the add-on's training data; real meetings will score worse). Mixat is Emirati, not Iraqi; its train-split references are unreliable (that is the "tune" row). FLEURS samples are small. Grafted English words rely on a sound-alike test, so an Arabic name the original model writes in Latin letters could be copied (not seen in the test clips). Arabic recordings take about 0.4 s per audio second; other languages about 0.1-0.15.

## Round 5 (2026-11-30): time stamps, speaker labels, Word output

**What changed.** The transcript is laid out in paragraphs and can carry the time of each paragraph and a speaker label, as a Word document or a text file (README, "The transcript"). Word accuracy is untouched unless speaker labels are on: then clips are also cut where the speaker changes.

**Telling speakers apart.** pyannote's own pipeline, the best known, needs a Hugging Face account and accepted terms, which this project rules out. Used instead: pyannote's segmentation model 3.0 (MIT licence, redistributed by the sherpa-onnx project) with a voice-print model and clustering, run by sherpa-onnx on the processor.

Test data: VoxConverse (English broadcast debates and interviews with reference speaker times; one data file of the dev split for choosing settings, one of the test split kept aside). Each recording is cut to its first 3 minutes and used when 1 to 6 people speak in them. Measured on the turns the app would use, on 10 ms frames where exactly one person speaks: **wrong** = share of that speech given to another speaker, after the most favourable one-to-one matching of found and real speakers; **missed** = share with no speaker found.

Voice-print model, number of speakers given, 24 dev recordings (56 min of speech):

| Voice-print model | Wrong | Missed |
|---|---|---|
| WeSpeaker CAM++ (VoxCeleb, LM) | 18.0% | 0.1% |
| WeSpeaker ResNet34 (VoxCeleb, LM), the one pyannote 3.1 uses | 10.7% | 0.2% |
| NeMo TitaNet-large | 3.3% | 0.2% |
| **3D-Speaker CAM++ (Chinese + English, about 200,000 speakers; Apache-2.0)** | **1.7%** | 0.2% |

A fifth, 3D-Speaker ERes2NetV2, was stopped unfinished: it ran more than three times slower than the others.

Counting the speakers (clustering threshold), same 24 recordings; "count" = recordings where the number of speakers found is right / too high / too low:

| Threshold | Wrong | Count right / high / low |
|---|---|---|
| 0.4 | 7.4% | 7 / 17 / 0 |
| 0.5 (sherpa-onnx default) | 4.0% | 16 / 8 / 0 |
| 0.6 | 2.5% | 18 / 4 / 2 |
| 0.65 | 2.6% | 18 / 3 / 3 |
| **0.7** | **2.4%** | **19 / 1 / 4** |
| 0.75 | 3.5% | 17 / 1 / 6 |
| 0.8 | 4.7% | 14 / 1 / 9 |
| 0.9 | 10.6% | 9 / 1 / 14 |

Step of the 10-second listening window (dev 24 recordings / the 17 kept aside); time is for the speaker step alone on this PC:

| Step | Wrong, number given | Wrong, counted | Minutes per hour of audio |
|---|---|---|---|
| 0.1 (pyannote's default) | 4.1% / 5.5% | 2.6% / 5.8% | 5.7 |
| **0.25** | **1.7% / 4.8%** | **2.4% / 5.8%** | 2.7 |
| 0.5 | 3.2% / not run | 2.9% / not run | 1.7 |

**Chosen settings** (CAM++, threshold 0.7, step 0.25), all 41 recordings (24 used for choosing, 17 kept aside), by how many people speak in the three minutes:

| People speaking | Recordings | Wrong, number given | Wrong, counted by the app | Count right |
|---|---|---|---|---|
| 1 | 6 | 0.0% | 1.8% | 5 of 6 |
| 2 | 11 | 2.8% | 3.0% | 10 of 11 |
| 3 | 8 | 3.7% | 4.5% | 4 of 8 |
| 4 to 6 | 16 | 3.7% | 4.6% | 9 of 16 |
| All | 41 | 3.0% | 3.8% | 28 of 41 |
| of which kept aside | 17 | 4.8% | 5.8% | 9 of 17 |

Stating the number of speakers removes the counting mistakes; with three or more speakers the app's own count was right only about half the time.

Other things tried and not kept: giving a short piece of speech to the piece it touches instead of to its own speaker's turn (1.73% against 1.67%); dropping speakers with very little speech (more recordings miscounted, because real speakers with a single short contribution exist).

**Through the whole app engine: words printed under the right speaker.** Each transcribed stretch gets one speaker; its words are spread evenly over the stretch and compared with the reference speaker at that moment. Speakers counted by the app.

| Recordings | Words | Right speaker | Same, without cutting clips at speaker changes | Word errors with / without the cut |
|---|---|---|---|---|
| English conversations, 2-4 speakers (8 VoxConverse dev recordings) | 3,949 | **98.9%** | 93.4% | not scored |
| Formal Arabic, two voices alternating (5 recordings) | 669 | **100%** | 98.8% | 13.2% / 13.2% |
| Saudi Arabic, two voices alternating (3 recordings) | 852 | 91.2% | 90.4% | 9.5% / 9.3% |

In the Saudi set two recordings were entirely right and one was counted as three speakers (75% right). The Arabic recordings are assembled from single clips (`scripts\lab\make_interview.py`): no Arabic conversation with speaker labels could be read without an account, so clips were grouped into voices with a voice-print model the app does not use (NeMo TitaNet-large) and two clearly different voices were alternated, whole clips at a time. The Iraqi test clips could not be used this way: by the same test nearly all of them (85 of 134) are one voice, which also means the Iraqi word-error figures of rounds 3 and 4 describe one speaker.

**Windows background throttling.** Windows 11 runs programs that have no window on screen at reduced speed on the efficiency cores. A fixed calculation took 18.6 s from a background shell and 4.3 s after opting out (`SetProcessInformation`, power throttling off). The speaker step went from 0.70 to 0.31 s per audio second on one thread and from 0.26 to 0.095 at its best thread count (careful step); transcribing a 116 s Iraqi recording went from 56.0 s to 46.6 s (0.48 to 0.40 per audio second, same 270 words, measured twice each way). The server and the speaker process now opt out at start. During these measurements other programs on the PC held about 2.6 GB of graphics memory and half of the graphics card's time, so absolute speeds are lower than on an idle machine.

**Through the running app** (after restart): Saudi two-voice recording, 125 s, 2 speakers stated, time stamps: 4.5 s for the speaker step, 53 s in all; English two-speaker sample, 55 s, speakers counted: 2 found, 8.8 s in all; formal Arabic, 104 s, no options: 36 s. The Word files opened in Word (Office 16) without a repair prompt and were checked page by page as PDF: Arabic paragraphs start at the right margin and English words inside them keep their place.

**Caveats.** The speaker figures come from English broadcast recordings, three minutes each, and from Arabic recordings assembled from clips; no real Iraqi interview with known speakers was available, and two people sharing one microphone in a room are harder to tell apart than the assembled voices. Moments where two people talk at once are not scored. In one sample the first two seconds of a new speaker's turn were printed under the previous speaker: turn boundaries can be off by a few words. The voice-print model was trained on Chinese and English speech.

## Round 6 (2026-12-01): three real interviews, no transcripts

The user supplied three real Iraqi interviews (40, 59 and 70 minutes, stereo MP3) for training, without transcripts. A speech model cannot be taught words from sound alone: training pairs each stretch of sound with its correct text. Training on the app's own output would teach the model its own mistakes, and with under three hours of sound the published gains of that method (which needs tens of hours) are not to be expected. So the recordings were used for what sound alone allows: checking every part of the app on real interviews, with scripts that print numbers only and never words (`scripts\lab\kii_probe.py`, `kii_listen.py`, `kii_position.py`).

**What was measured on them.**

| Check | Result |
|---|---|
| Speech lost by the voice detector (speech the speaker step hears outside every clip) | 0.1%, 0.1%, 0.9% |
| Language heard per clip, 12-minute stretch of each (211 clips) | Arabic, sure: 99.7%; English, sure: 0.2%; another language: 0.0%; unsure: 0.1% |
| Iraqi add-on: empty, repetitive or low-confidence clips | 0%, 0%, 0% (median confidence -0.14) |
| Clips in which the original model finds English words | 34%, 13%, 20% of clips; its example sentence echoed in 0-1% |
| Words on which the two speech models differ | 33%, 24%, 30% (29% overall) |
| The same on the public Iraqi test clips, where the add-on makes 13% word errors by this scoring and the original model 24% | 20% |

The last two rows are the only hint at word accuracy without a transcript: the two models disagree half as often again on these interviews as on the test clips, so the interviews are harder and more word errors than on the test clips must be expected. How many cannot be said without a corrected transcript.

**Speaker labels on long recordings.** Round 5 tuned the automatic speaker count on three-minute cuts. On these interviews it found 3, 7 and 7 speakers. A voice print averaged over up to a minute of each found speaker shows why: the two main voices of each interview are 0.22 to 0.49 alike (cosine), while most of the extra "speakers" are 0.87 to 0.97 like one of them: the same person split by the clustering. Fix (automatic count only): after clustering, speakers whose voice prints are at least 0.7 alike are joined, and a speaker with less than 1% of the speech joins the voice it is most like.

| Whole VoxConverse recordings, speakers counted by the app | Wrong | Count right / high / low |
|---|---|---|
| 41 dev recordings (1-10 speakers, 1-18 min), before | 3.25% | 27 / 6 / 8 |
| the same, with joining | 2.96% | 29 / 4 / 8 |
| 20 kept-aside test recordings (1-10 speakers, up to 20 min), before | 6.32% | 6 / 7 / 7 |
| the same, with joining | 5.33% | 5 / 4 / 11 |

Joining at 0.6 or below merges real people (more counts too low); 0.7 to 0.8 behave alike; a 2% rule removes real speakers. On the kept-aside recordings the 1% rule turns counts that were too high into counts that are too low (without it: 5.36%, 6 / 7 / 7): panel debates have real speakers who say one sentence. It is kept because in two-person interviews the small extra speakers are about equally like both voices, probably both people talking at once; stating the number of speakers switches all joining off. On the three interviews the count becomes 2, 3 and 2.

**A check that needs no transcript: where each voice sits.** The interviews are stereo and each person is louder on one channel (by 3 to 9 dB), which the speaker step does not use because it hears the two channels mixed. So the left-right balance of each piece of speech is independent evidence. Inside 5-minute windows (one recorder was moved during an interview: a speaker's balance went from +6 to 0 to -5 dB), the share of speech whose balance is nearer its own speaker's than the other's:

| Interview | "2 speakers" stated | Counted by the app, with joining |
|---|---|---|
| 40 min | 98.5% | 98.8% (2 speakers) |
| 59 min | 98.6% | 96.8% (3 speakers; the third has 2.5% of the speech and sits on the informant's side) |
| 70 min | 97.5% | 97.1% (2 speakers) |

Only pieces of 1.5 s or more are counted, and balance is evidence, not proof: two people on the same side would not be told apart by it.

**Can the transcripts be corrected without listening?** The user asked for the three transcripts to be corrected by the assistant instead of by a listener. Tested first on public clips whose true text was kept hidden: wherever the app's text and the original model's text differ, a fluent reader chose one of the two versions, never adding words neither model wrote (`scripts\lab\fuse.py`).

| Public clips | Words | App | Chosen by reading | Best possible by choosing | Original model |
|---|---|---|---|---|---|
| Code-switched Emirati podcast (40 clips) | 934 | 20.8% | 18.2% | 16.7% | 24.8% |
| Iraqi (30 clips) | 1,227 | 17.4% | 17.2% | 15.6% | 27.5% |

Reading removes about one error in eight on mixed Arabic-English speech and almost none on Iraqi clips; a listener removes nearly all. In a sample of 30 clips from the real interviews (4 minutes of each, read for this purpose and then deleted) the original model's version read better in roughly 7% of the places where the two differ, about 2% of all words: on these interviews the add-on is clearly the better of the two, and the original model tends to rewrite dialect into formal Arabic. Text chosen this way is not a correct transcript, so it was not used for training: the model would learn the reader's guesses, and with under three hours of sound no measurable gain is to be expected.

**Newer Arabic models (found 2026-12-01, not tested here).** The Open Universal Arabic ASR Leaderboard (six public test sets, none Iraqi) lists Whisper large-v3 at 36.9% average word errors and several 2026 models near 23%: Jais-ASR (IFM, Apache-2.0, 5.7 billion parameters, lists Iraqi and keeps English in Latin letters; its 4-bit versions need about 5 GB of graphics memory through a patched llama.cpp, or about 14 GB of downloads through PyTorch), Audar-ASR-V1-Turbo (2.35 billion parameters; a custom licence that is accepted by downloading, so it was not downloaded) and Cohere's Arabic model (needs an account). The add-on used here is not on that leaderboard, so whether any of them does better on Iraqi interviews is unknown until tested on this PC.

## Round 7 (2026-12-01): trial of Jais-ASR as the Arabic model (not adopted)

Jais-ASR (IFM, Apache-2.0, version `1323995f`, 5.7 billion parameters) was downloaded into `models\lab\jais-asr` and run from a separate environment (`runtime\lab\gpu`: PyTorch 2.14 with CUDA 12.6, transformers 5.16.1, bitsandbytes), without touching the app. Its full 16-bit form needs about 12 GB of graphics memory, so it was run with the text decoder's layers in 4-bit (bitsandbytes NF4), the word table in main memory and the audio encoder and output layer in 16-bit: 4.7 GB of graphics memory, 0.12 to 0.19 s per audio second (the app's Arabic path: 0.40). Arabic as the language, English kept in Latin letters (`code_switch`). Script: `scripts\lab\jais.py`; scoring: `scripts\lab\compare.py`.

Public clips with known text, same clips and scoring for both (word errors / with spelling conventions folded / letter errors):

| Clips | Words | App now | Jais-ASR, 4-bit |
|---|---|---|---|
| Formal Arabic, read (FLEURS, 40) | 704 | 10.2 / 10.2 / 3.4 | **8.4 / 8.2** / 5.2 |
| Iraqi (45; one voice, from the collection the app's add-on was trained on) | 1,947 | **18.3 / 16.4 / 6.2** | 27.0 / 24.0 / 9.9 |
| Emirati, Arabic only (24) | 528 | **19.3 / 15.0 / 6.4** | 21.6 / 17.4 / 7.3 |
| Emirati, code-switched (66) | 1,612 | **21.0 / 18.6 / 8.7**; English kept 70%, right 90% | 24.3 / 22.1 / 10.3; English kept 64%, right 84% |

The real interviews have no transcript, so both models' text for 68 clips (4 minutes of each interview) was compared by reading: the two differ on 27% of words; for 33 clips the differences were shown with the sides hidden by a random draw (the two writing styles can still be told apart, so the reading is not fully blind). Of 114 places where they differ, the app's version read right in 27 (69 words), Jais-ASR's in 17 (29 words), and no preference could be given in 70. Each model was sometimes right where the other wrote nonsense, and both stumble on names of organisations and people.

Verdict: on this PC Jais-ASR is faster and better on formal Arabic, but not better than the current app on dialect clips or on the interviews, so the app was left unchanged. Limits of the trial: the 4-bit form is not the model at its best (its makers report about one point more errors for their own 4-bit version), the Iraqi clips favour the app's add-on, and the reading of the interviews is a judgment, not a measurement.

**Clean-up.** The trial's model folder, its separate environment and its cached downloads (about 20 GB in all) were deleted on the user's request the same day. The scripts and the results above remain; repeating the trial means downloading about 14 GB again.

**Restore point.** Before the trial the app was saved as `backups\app-2026-12-01-before-jais.zip` (`scripts\snapshot.py`); `scripts\restore.ps1` puts that state back and restarts the app.

## Round 8 (2026-12-01): the project's own documents; word loops; repeat runs

**Request.** The user supplied the inception report of the project all their interviews and group discussions belong to (Arabic, 58,161 words), then its data collection tools (17,121 words: the guides the field teams follow, loosely), "to be used for training".

**What documents can and cannot do.** They hold no speech, so they cannot train the speech model. They do show how the project writes its names and abbreviations, which is where both speech models tried so far fail most (round 7). The app now reads the documents in the folder `project` and writes those terms the way the documents do (`backend\app\project.py`; rules in the README, "Project documents"). From the two documents it takes 169 terms: 108 abbreviations and names in Latin letters (EMIS 284 uses, ICSEF 90, INSET 87 ...) and 61 Arabic words that everyday Arabic does not have (the programme's name, 314 uses; the rest are rare word forms).

**The three real interviews (20,132 words).** Before, the programme's name was said 58 times and written as two everyday words 56 times (in Latin letters twice). After a new run through the app:

| | Before | After |
|---|---|---|
| Programme's name in one spelling | 0 of 58 | 57 of 58 (one was heard with an extra ending and is left) |
| UNICEF garbled into two pieces | 4 | 2 (the other two lack a sound or carry an extra one and are left) |
| The evaluating firm's name in the documents' letter case | 2 of 4 | 3 of 4 (one in lower case is left: it could be the English word) |
| Other words changed by the step | | 0 |

The data collection tools add nothing for these three interviews (0 further changes); the abbreviations will matter in interviews with ministry and directorate staff.

**Keeping everyday words safe.** The hard rule is the one for an abbreviation said as a word and written in Arabic letters. Matching consonants alone made 10 wrong changes in the interviews (`قاعة بعدادية` became CPD, `مملوئة` MEL, `تتوضح` TDH) and 3 in unrelated test speech. The final rule also demands: not an everyday word (106,000-word list) and not a word of the documents; no letter for an Arabic-only sound; a vowel written out, each written vowel in a place and of a kind the abbreviation has; the abbreviation can be pronounced and is used 10 times or more in the documents (20 with two consonants). Checks, repeatable with `scripts\lab\project_check.py`:

| Check | Result |
|---|---|
| Unrelated speech: 15 stored outputs of earlier rounds (Iraqi, Gulf, formal Arabic, other languages; three models), 53,868 words | 0 changes |
| Every Arabic word of the public wordfreq list (620,000) read as a term by that rule | 64; 29 are kept back as everyday or document words; the other 35 are spellings of UNESCO, UNICEF, EMIS, INES and EdTech, and seven rare words |
| Standard test (formal Arabic, Iraqi, Emirati code-switched, French, Turkish) before / after | identical: Iraqi 16.7 / 16.7, formal Arabic 9.0 / 9.0, code-switched 34.6 / 34.6 |
| Tests | 159 pass |

**Not tested on real recordings.** Abbreviations such as EMIS, INSET or CPD: the three interviews are with civil society organisations and do not use them. Those rules rest on the unit tests and the checks above; the first interview with ministry or directorate staff is the real test. Left as heard: `ICF` (3 times in one interview, probably the forum ICSEF) and `UNESCO` in Latin letters next to `اليونسكو` (the documents write it in Arabic letters; correct Latin words are not rewritten, only the project's own name is unified).

**One name, two spellings.** The report writes the programme's name mostly in Arabic letters, the tools in Latin letters. The app takes the form used most, which would be Arabic here; `prefer` in the settings overrides it. Asked which they wanted, the user chose the Latin spelling, so `prefer` is `latin`. The three transcripts were brought to that spelling with `scripts\lab\reterm.py` (57 places, no other word changed), which rewrites a transcript only after reproducing its text file byte for byte and its Word file's text exactly.

**Word loops and repeat runs.** Comparing the first new run with the old transcripts word by word showed 8 differences the new step did not cause, all in clips where the model is unsure and retries with a random draw; in one of them it wrote one word 111 times in a row. Two changes to the engine: the draw is seeded, so a recording gives the same text every time, and up to four words written eight times or more in a row are written once (the longest real run in the three interviews is five). Checked: a 3-minute stretch transcribed twice gave the same 354 words; in the new run of the affected interview the longest run of one word is 4. Speed is unchanged: 14, 19 and 24 minutes for 40, 59 and 70 minutes of recording; the new step itself takes about a second per three hours of speech.

**Restore point.** `backups\app-2026-12-01-before-project-terms.zip` is the app before this round.

## Round 9 (2026-12-01): slips in single words; one name, one spelling

**Request.** In one interview the app wrote `وأشكرت جدا إنه بدت تسمحيلي أسجل` where the speaker said "I thank you". The user asked for the words in the transcripts to be checked and for such minor slips to be fixed by the app itself.

**Why not a spell-checker.** 5.1% of the words in the three interview transcripts are not in the 106,000-word list of everyday Arabic, and most of them are correct Iraqi forms. A checker that pulls unlisted words towards listed ones would damage far more than it mends. The right word has to come from the recording itself, and the sound has to agree with it.

**Asking the model again.** The speech model can be asked how likely it finds a given text for a clip (CTranslate2 `align`; `Decoder.likelihood` in `backend\app\transcription.py`). For the clip of the example, compared with the model's own text, in the model's units (natural logarithms; 0 would be "as likely as what it wrote"):

| Instead of `وأشكرت` | Score |
|---|---|
| `وأشكرچ` ("I thank you" to a woman, the Iraqi way) | −1.24 |
| `وأشكرك` | −2.39 |
| `وأشكر` | −3.25 |
| `وأشكرج` | −4.40 |
| `وشكرت` | −6.84 |
| `وأشارت` | −20.08 |

The right word is close behind the slip, a word that only looks similar is far behind. It works the other way round too: a correct dialect form is not given up for a common word that resembles it (`حتكون` against `تكون`: −10.95; `عليچ` against `عليه`: −7.63).

**The step** (`backend\app\repair.py`; README, "Slips in single words"). An Arabic word of four letters or more that is not an everyday word, not a word of the project's documents, and in the recording only once; a word one letter away that the same recording uses twice or more; taken if the model scores the clip with it at −1.5 or better.

**Speech with known text.** Seven long recordings put together from five public test sets (Iraqi twice, Saudi, Emirati code-switched, formal Arabic): 102.1 minutes, 13,005 words, 2,298 errors (17.67%) without the step. A change is "right" when the known text has the new word and not the old one, "wrong" when it has the old one and not the new one, "neither" otherwise. The step as first built:

| Margin | Changes | Right | Wrong | Neither | Errors |
|---|---|---|---|---|---|
| 0.5 | 3 | 2 | 0 | 1 | 2,297 |
| 1.0 | 6 | 4 | 0 | 2 | 2,296 |
| 1.5 | 7 | 4 | 1 | 2 | 2,297 |
| 2.0 | 8 | 5 | 1 | 2 | 2,297 |
| 3.0 | 15 | 7 | 2 | 6 | 2,302 |
| 6.0 | 23 | 10 | 3 | 10 | 2,304 |

The margin is 1.5: the user's example needs 1.24, and beyond 2 the step starts guessing.

**Other sources for the replacement, tried and dropped** (margin 1.5; right / wrong / neither): the word the other speech model wrote for the same clip 16 / 9 / 11; the list of everyday words 4 / 1 / 5; the project's documents 0 / 2 / 0; the recording itself 4 / 1 / 2. Only the recording is right much more often than wrong, and it needs no list that someone has to keep.

**How far this can go.** Of the 2,298 errors about 86 (under 4%) are one letter away from a word the same recording uses. The rest are words heard as other real words, missing or extra words and spelling conventions, and none of those can be found this way. The step removes glaring one-off slips; it does not move the error rate.

**First run on the three interviews: 28 words changed (8, 11 and 9).** Read one by one: about 20 clear slips mended, 4 harmless spellings unified, and three kinds of damage, each of which got a safeguard:

| Problem found | Example | Safeguard |
|---|---|---|
| An everyday word with a pronoun ending was taken for a slip | `منظماتكم` to `منظمتكم`, `وليسه` to `وليس`; on known text `حلاله` to `حلال`, the one wrong change in the table | such a word is never treated as a slip (`repair.carries`) |
| The Iraqi form of a word was swapped for the standard one | `نحچي` to `نحكي` | the `چ` and `ك` forms of one word never replace each other (`repair.dialect`) |
| One half of a name the model wrote in two pieces was "mended" into an everyday word, after which the names step no longer joined the pieces | `اليونيسف` came out as `اليونس يف` | a word the later steps rewrite is left to them (`repair.kept`) |

With the safeguards, on known text at margin 1.5: 4 changes, 2 right, 0 wrong, 2 neither; 2,298 errors (17.67%), as without the step. The safeguards also give up two right changes (`معناتها` to `معناته`, `قصاتنا` to `قصتنا`). That is the price of a plain promise: a normal-looking word is never changed.

**Final run on the three interviews, through the app: 22 words changed.** In brackets how often the recording uses the word that was put in.

| Interview | Changed | Words |
|---|---|---|
| 40 minutes | 8 | `وأشكرت` to `وأشكرچ` (4), `وزامة` to `وزارة` (21), `تنقول` to `نقول` (6), `التدريئ` to `التدريب` (11), `منتدل` to `منتدى` (25), `بتنفيق` to `بتنسيق` (3), `منظمت` to `منظمة` (24), `الطلاع` to `اطلاع` (3) |
| 59 minutes | 7 | `تتصير` to `تصير` (8), `إستفادين` to `استفادينا` (8), `إزين` to `زين` (16), `بنشتغليها` to `بنشتغلها` (7), `نڨول` to `نقول` (14), `حضرتش` to `حضرتچ` (13), `وأشكرت` to `وأشكرچ` (6) |
| 70 minutes | 7 | `الشفاك` to `الشباك` (2), `تربيا` to `تربية` (62), `هوايض` to `هواي` (7), `الضبل` to `الضبط` (12), `الملاحج` to `المناحج` (2), `إييه` to `إيه` (139), `وتگزر` to `وتقدر` (3) |

Not every one is a gain: `الملاحج` to `المناحج` replaces one garbled form of `المناهج` by another that the recording has twice, and `إزين` and `إييه` are fillers. None was judged against the sound by a person. Apart from these words, the rare letters and the name below, the transcripts are word for word those of round 8, except one passage of fillers in the 40-minute interview whose earlier text dated from before the seeded draw (round 8).

**Rare letter forms.** The Iraqi add-on now and then writes a letter in a form Arabic readers do not use: `ٱ` in 20 words of the three transcripts, `ڨ` in 4. `familiar()` in `backend\app\transcription.py` writes `ٱ` as `ا`, `ڨ` as `گ`, and the Persian `ک` and `ی` as `ك` and `ي`, in Arabic clips only; the Iraqi letters `چ گ پ ڤ` stay. The three transcripts held 24 such letters and now hold none. Left alone: Cyrillic or Turkish letters in three words of the 70-minute interview, from clips the app took for another language.

**One name, three spellings.** UNICEF is said five times in two of the interviews and stood there as `اليونيسف` twice, `اليونس يف` twice and `اليونسيف` once. Round 8 could not touch the last two forms: the list of everyday words holds `يونس`, `يف` and the press's other spelling `اليونسيف`, and everyday words were never changed. New rule 5 of the project step (`backend\app\project.py`): a word, or two pieces, that reads as a term the documents write in Arabic letters and has the letters of the documents' spelling in another order is that term. All five are `اليونيسف` now. `ينسف` ("blows up"), which sounds like the name, stays (unit test); in 1,621 stored outputs of all rounds (75,232 words of unrelated speech) the rule changes nothing.

**Checks on the final code.**

| Check | Result |
|---|---|
| Standard test with the repair step and its safeguards, against round 8 | identical in every group: Iraqi 16.7, formal Arabic 9.0, English 3.9, code-switched 34.6, French 4.3, Turkish 9.7 |
| Standard test with the rare letters and rule 5 as well | identical again in every group; the only figure that moved is the letter error rate of the Kurdish clips (51.2 to 50.8), which the app cannot transcribe anyway |
| The three interviews through the app | 13.9, 19.3 and 24.3 minutes for 39.8, 59.2 and 70.4 minutes of sound, as in round 8 |
| Same recording twice | the 70-minute interview, sent again through the restarted app, gave the same text file and the same Word text, byte for byte |
| `scripts\lab\reterm.py transcripts --check` | 0 paragraphs would change: the files in `transcripts` are what the final code writes |
| Tests | 172 pass |

**Restore point.** `backups\app-2026-12-01-word-repair.zip` is the app as it stands after this round. Removing `"repair"` from `backend\config.json` switches the repair step off; the rare letters and rule 5 stay.

## Side test (2026-12-02): an invented Iraqi dialogue read by a computer voice

The user supplied `iraqi_transcript.mp3` (72.7 min) with `iraqi_arabic_transcript.pdf`. The PDF says its text was written for training and testing transcription: four invented people (an interviewer, Ali, Um Zainab, Ahmed), 211 turns. The user says the text is more correct than the voice. The PDF's text comes out clean with `pdftotext -raw`, each line reversed and its digit runs turned back. Without headings, names, times and [stage directions] it is 7,620 words. The app as it stands after round 9 took it through the job API with speakers on "auto" in 24.6 minutes.

| Score against the PDF | Word error | Letter error |
|---|---|---|
| Plain | 13.7% | 4.1% |
| Spelling-tolerant | 12.4% | 3.7% |

For comparison, the known-text set of real recordings stands at 17.67%.

**The voice.** The PDF writes 167 words with the Iraqi letters گ / چ:
- 18 came out as words the PDF wrote, in some spelling;
- 60 came out with that letter missing and the rest of the word right ("نحي" for نحچي 11 times, "ادر" for أگدر 11 times);
- 89 differ in other ways.

These letters are not in standard Arabic, and the letter-missing words point to the voice skipping them. Leaving the گ / چ words out, the word error is about 11%. Two other changes can't be put down to the voice or the app without listening: إنو written as "انوي" (21 times), and هاي / دا / اي written as هي / ده / ايه. The PDF's "الانترنت" is written "الـ internet" on purpose (the app's built-in English-words list, `backend/english_words.json`).

**Speakers.** The app gave 3 labels for 4 people:
- one label holds Ali (98% of its matched words);
- one holds Um Zainab (100%);
- the third holds both Ahmed (70%) and the interviewer (27%), whose voices may be the same or alike.

**Use.** This recording is good for a quick check, not for training: the voice is a computer's, and its slips would teach the app words that don't exist. The app's transcript is in `transcripts\iraqi_transcript.docx` and `.txt`.

## Side test (2026-12-02): two YouTube recordings with typed captions

The user sent links to Iraqi podcasts. Two of the videos have Arabic captions the channel uploaded, typed by a person; the others have only YouTube's automatic captions, which are machine-made and were not used. With the user's yes, yt-dlp fetched the audio, saved as MP3 at 160 kbit/s. Everything is in `youtube\`. The app as after round 9 transcribed both with speakers on "auto". All scores are spelling-tolerant.

| Recording | Length | App time | Caption words | Word error | Leaving out extra words | Letter error |
|---|---|---|---|---|---|---|
| qMIrVVnKYUE, IRAQI Podcast: Iraqi, one voice | 19.1 min | 7.4 min | 2,661 | 24.2% | 17.2% | 11.4% |
| JWY4QQQdxgo, Murabba (Thmanyah): Saudi host, Iraqi guest | 90.1 min | 30.2 min | 8,683 | 49.5% | 23.4% | 29.5% |

**The captions tidy the speech.** They leave out:
- fillers (يعني 119 times and ايه 37 times in the long one);
- the hesitation sounds the app writes;
- repeats;
- a sponsor ad.

The app's extra words (7.1% and 26.6% of the caption words) are mostly these, so "leaving out extra words" (swapped plus missing words) is the fairer figure. For the Iraqi episode it is close to the known-text set's 17.67%. The long video's caption times run 60 s late: they start at 1:00 where the speech starts at 0:00. Scoring shifts them; without the shift, its teaser looked like 208 lost words.

**No speech was lost.** Only 1.4% and 2.5% of caption words are missing from the app's text, and the longest missing run is 3-4 words.

**Many swaps are spelling conventions, not mishearing.**
- Where the Iraqi captions write چان / چنت / چانت / چانوا, the app writes كان / كنت / كانت / كانوا 11 times (of 34 such words).
- They write numbers as words where the app writes digits (ثلاثة وعشرين for 23).
- Spellings differ: برة / برا, تلفون / تليفون.
- The Saudi captions write هذه / أن / فيه where the speech and the app have هذي / إنه / في.

The app's own slips include the episode's key word مهزّأ (written "مهز" and "المهزك").

**Speakers.** The one-voice episode got one label, and the podcast got two (host and guest).

**Hesitation sounds.** The app writes sounds like آآ, ااا and امم, and once "Uh":
- 60 times in the 90-minute podcast;
- 25, 4 and 29 times in the user's three interviews;
- none in the Iraqi episode.

Nothing in the app leaves them out yet.

## Training the Arabic add-on on Iraqi YouTube captions (2026-12-03)

180 videos with person-typed captions (11.6 h, 2,297 pieces) trained a LoRA copy of the Iraqi add-on. 312 pieces from 7 other videos (1.5 h) were held back for testing, and every copy was measured through the app's own decoder.

| | Current add-on | Trained copy (round 1) | Two-pass (simulated) |
|---|---|---|---|
| Wrong or missing words (SDf) | 19.5% | 18.4% | 18.4% |
| Word error rate, spellings folded | 25.2% | 22.5% | 22.6% |
| Hesitation sounds per 1000 words | 1.5 | 0 | 1.6 |
| Processing time (share of the audio) | 0.15 | 0.15 | 0.30 |

- **Accuracy:** the trained copy is better on 6 of the 7 test videos and equal on the 7th. A statistical check puts the gain at 0.6 to 1.7 points of wrong or missing words.
- **Hesitations:** typed captions never contain hesitation sounds, so training removes them. Three rounds tried to stop this, and all reached 0 within half a pass:
  - round 2 put back the 19 sounds the add-on itself wrote in the training text;
  - round 3 also started the text without a space, as the add-on writes it, and kept the add-on's own chance of a hesitation at 95 gaps.
- **Two-pass:** words come from the trained copy, and the hesitation sounds the current add-on hears are put back in. It was simulated on the saved test outputs and keeps both qualities, at twice the processing time.
- **The app still uses the current add-on.** The trained copy is in `runtime\lab\w3-iraqi-tuned`.

**Two-pass on the user's interviews** (2026-12-04; 20 minutes of each of the three, through the app's whole engine; counts only):

| | The app now | Two-pass |
|---|---|---|
| Words | 6,720 | 6,274 (7% fewer) |
| Hesitation sounds | 30 | 26 |
| Words in Latin letters | 123 | 131 |
| Time for 60 min of audio | 17 min | 23 min |

- Words that differ between the two: 15%.
- The two-pass keeps most hesitation sounds. It writes 7% fewer words, which may be fillers and repeats that typed captions leave out (يعني, repeated words) rather than corrections. Check where they come from, in counts only, before switching.
- Built in the app as a setting, off by default: `hesitation_models` (and optionally `hesitation_decoding`) in backend/config.json; code in backend/app/hesitation.py. Restore point: backups/app-2026-12-03-before-two-pass.zip.
