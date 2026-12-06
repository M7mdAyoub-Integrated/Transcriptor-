# Integrated Transcription

Local web page: upload one recording, receive its transcript as a Word document (.docx) or a text file (.txt, UTF-8 with BOM, CRLF), with time stamps and speaker labels if wanted. Everything runs on this PC, the speech models on its NVIDIA GPU through Faster Whisper; no cloud services.

**Speech models.** The main model is OpenAI's Whisper large-v3, unchanged: it detects the language of every stretch of speech and transcribes about 100 languages. For Arabic speech only, an Iraqi-trained add-on (the same Whisper large-v3 trained further on Arabic dialects, 20 hours of Iraqi among them) is swapped in, because it gets far more Iraqi words right. English words inside Arabic speech are written in Latin letters.

## Run
- `Setup.bat`: installs and verifies everything (needs NVIDIA driver, Node, uv). Safe to rerun.
- The Arabic add-on `models\w3-iraqi` is built once with `powershell -File scripts\build_model.ps1` (about 9 GB of downloads from two public Apache-2.0 checkpoints, pinned in `scripts\lab\fetch_sources.py`). It is already built on this PC.
- `Start.bat`: starts the server and opens http://127.0.0.1:8080 (next free port if taken). `Stop.bat` stops it.
- `scripts\diagnostics.ps1`, `scripts\test.ps1`: GPU check and tests.
- Restore points: `.venv\Scripts\python scripts\snapshot.py <label>` saves the app's code, settings and built page as a zip in `backups\`; `powershell -File scripts\restore.ps1 backups\<file>.zip` puts that state back and restarts the app (add `-Check` to only compare). `backups\app-2026-12-01-before-jais.zip` is the app as it was before a trial of another Arabic model (`BENCHMARK.md`, round 7), `backups\app-2026-12-01-before-project-terms.zip` the app before it read project documents (round 8).
- Tested on Windows 11, RTX 4060 8 GB, 32 GB RAM, Python 3.12. Needs about 5 GB of free video memory; with less it falls back to a lighter precision by itself. Other programs that use the graphics card heavily (video wallpapers, games, remote-desktop streaming) slow transcription down.
- Windows runs programs without a window at reduced speed on the processor's efficiency cores (measured here: 4.5 times slower). The server and the speaker process opt out of that (`full_speed` in `backend\app\config.py`).

## The transcript
Once a recording is chosen, the page asks three things and remembers the answers:
- **Time of each paragraph**: every paragraph is headed by the moment it starts.
- **Speakers**: not labelled, labelled with the number of speakers counted by the app, or labelled with a number you state (2 to 6). Stating the number is more reliable than counting: on test recordings the app's own count was right for 10 of 11 two-person recordings but only about half the time with three or more people. Speakers are called `Speaker 1`, `Speaker 2`, ... in the order they first speak; the app cannot know names.
- **File type**: Word (.docx) or text (.txt). There is no default: the page asks the first time. The chosen file downloads by itself when the transcript is ready, and the other type can be fetched from the finished page for 10 minutes.

A paragraph ends when the speaker changes, after a pause of 2 seconds, or once it has run for 45 seconds (`layout` in `backend\config.json`; `speaker_label` renames "Speaker", for example to "المتحدث"). In the text file the heading (`Speaker 1 [00:12:34]`) stands on its own line above its paragraph, so right-to-left text and left-to-right labels never share a line. In the Word file Arabic paragraphs read from the right margin, the speaker is bold and the time grey; the document uses three styles, "Title", "Note" and "Turn", so changing a style in Word restyles every heading at once.

**How speakers are told apart.** Before transcription, a separate process listens to the whole recording on the processor (not the graphics card): pyannote's segmentation model 3.0 (MIT licence) finds who speaks when, the 3D-Speaker project's CAM++ voice-print model (Apache-2.0) compares the voices, and clustering groups them (all three run by sherpa-onnx; models in `models\speakers`, fetched and checked by `Setup.bat`). It takes about 3 minutes per hour of recording. The speech is then cut where the speaker changes, so no stretch of text holds two speakers, and every stretch gets the speaker who talks most in it. Without these models the app works as before and the page does not offer speaker labels.

Settings (`speakers` in `backend\config.json`): `threshold` decides how different two voices must be to count as two people when the app counts them (higher means fewer speakers); `shift` is the step of the 10-second listening window (0.25: on the test recordings it was at least as accurate as the finer 0.1 and twice as fast); `same_voice` and `least_share` apply when the app counts the speakers: found speakers whose voice prints are at least that alike are joined, and one with less than that share of the speech joins the voice it is most like (on hour-long interviews the first count split two people into up to seven); `shortest_turn_seconds` is the shortest turn kept; `threads` is optional (six by default, more brought no gain).

Limits of speaker labels: a voice heard for less than a second ("mm", "yes") is given to the neighbouring speaker; when two people talk at once the words go to one of them; similar voices, a distant microphone or background noise cause mistakes; a turn can begin or end a word or two early or late. Accuracy on test recordings: `BENCHMARK.md`, round 5.

## Phones
The page works on phones. Checked on 2026-12-04 in Chrome set up as an Android phone, 390 and 360 pixels wide:
- **Recordings from a phone** are accepted as they are: iPhone voice memos (.m4a, also the lossless kind), iPhone videos (.mov), Android recorder files (.m4a, .3gp), Android videos (.mp4), WhatsApp voice notes (.opus) and recordings made in a browser (.webm). Each one went through the whole app and came back as Word and text. Older Android recorders and call recorders save .amr: the app reads it, but it was checked only with a made-up file without speech, because nothing here can make real AMR speech.
- **Choosing a file**: phones show "Choose your recording" instead of drag and drop.
- **The screen stays on** while the recording uploads and is transcribed, where the browser allows it (Chrome on Android; Safari on iPhone from iOS 16.4). A phone that locks itself pauses the page, which can break the upload. If you leave the page anyway, come back within 10 minutes of the transcript being ready.
- **Downloads**: the transcript downloads by itself, and the buttons on the finished page download either type again. On an iPhone, Safari puts downloads in the Files app, under Downloads.
- **Not checked**: Safari on a real iPhone, because the app only listens on this computer. Once the page is hosted, one test upload from an iPhone settles it.
- After any change to the page, run `BuildFrontend.bat` so `NETLIFY_READY`, the copy for hosting, gets it too.

## Project documents
Put the documents of the project your recordings belong to in the folder `project`: a report, the interview guides, as Word (.docx) or text (.txt) files. The app reads them when it starts and again whenever one is added, changed or removed; nothing else has to be done. `project` now holds two documents: the project's inception report and its data collection tools (the guides for the interviews, group discussions and surveys).

**What the app takes from them.** Two kinds of terms:
- names that everyday Arabic does not have and the documents use five times or more (the programme's own name, for example);
- abbreviations and names in Latin letters with two or more capitals, such as `EMIS`, `ICSEF`, `ToT`.

**What it changes in a transcript.** Only places where the speech model plainly wrote one of those terms in another way:
1. a name written in pieces or with other hamzas is written as the documents write it (if the documents write `إيتعديل`, then `آي تعديل` becomes `إيتعديل`; pieces that are all everyday words are joined only for a name the documents use fifty times or more);
2. an abbreviation spelled out in Arabic letter names becomes the abbreviation (`سي بي دي` becomes `CPD`);
3. an abbreviation said as a word and written in Arabic letters becomes the abbreviation (`الإيمس` becomes `الـ EMIS`), but only if those letters are not an Arabic word, the abbreviation is used ten times or more in the documents (twenty for one with two consonants) and the spelling fits it vowel by vowel;
4. a term the documents write in Arabic letters far more often than in Latin ones keeps its Arabic spelling (`اليونيسف`, also when the model garbled it into two pieces), and an abbreviation in another letter case gets the documents' case (`Emis` becomes `EMIS`);
5. such a term written with the same letters in another order gets the documents' spelling, in one word or in two pieces: `اليونسيف` and `اليونس يف` become `اليونيسف`.

**One name, one spelling.** A name the documents write both ways gets the form they use most, unless `prefer` under `project` in `backend\config.json` says `"latin"` or `"arabic"`. It is set to `"latin"`, so the programme's name is written in Latin letters everywhere, also where the model wrote it in Arabic letters. The setting applies to the project's own names, not to everyday words such as `اليونسكو`. After changing it, or after adding a document, `.venv\Scripts\python scripts\lab\reterm.py transcripts` writes the terms into transcripts that already exist without transcribing again (it first proves it can reproduce each file exactly, so nothing but the terms can change).

Everyday Arabic words and words the documents use themselves are never changed, so `التعليم` stays `التعليم` although it sounds like the programme's name. Rule 5 is the one exception: the list of everyday words also holds names as the press spells them (`اليونسيف`), and a word that reads as a term of the documents and has exactly its letters is that term. Everyday words are those in `backend\arabic_words.txt`: the 106,000 most frequent Arabic words of the public wordfreq lists (Robyn Speer and others; data under CC BY-SA 4.0; dialect words included; rebuilt by `scripts\lab\build_words.py`).

**What it cannot do.** The documents do not train the speech model: a model learns to hear from recordings with their correct text, not from a report. They tell the app how to *write* the project's terms once it has heard them. A term the model heard as different, ordinary words stays wrong, and so do people's names, which no report lists.

Privacy: the documents never leave this PC, the page cannot fetch them, and the log and `/api/health` only give the number of terms. Settings (`project` in `backend\config.json`): `folder`; optional `prefer`, and `name_uses`, `join_uses`, `said_uses`, `short_uses`, `case_uses`, `arabic_times` (the thresholds above). Removing the folder's documents switches the step off. Tests and numbers: `BENCHMARK.md`, round 8 (rule 5: round 9); `scripts\lab\project_check.py terms` lists the terms found.

## Slips in single words
A speech model writes what it hears letter by letter, so a word it is unsure of comes out as a near miss: `وأشكرت` for `وأشكرچ`, `وزامة` for `وزارة`. The right word is usually in the same recording several times. After transcribing, the app therefore looks at every Arabic word that

- has four letters or more,
- is not an everyday word (the 106,000-word list above) and not a word of the project's documents, and
- is in the recording only once,

and searches the same recording for a word one letter away (a letter changed, added or dropped, or two neighbours swapped; what Arabic attaches in front, `و`, `ال`, `بال`, stays where it is) that is used twice or more. It then puts both versions of that clip to the speech model and asks how likely it finds each. The other word is taken only if the model finds it nearly as likely as what it wrote itself. A word that merely looks similar fails that test by a wide margin: `حتكون` stays `حتكون` although the recording is full of `تكون`, because the model heard the extra sound. The replacement never comes from a dictionary or a list someone has to keep: only a word the same recording uses can take another word's place.

**Never changed, whatever the model says:**
- an everyday word with "your", "its", "them" behind it: `منظماتكم` next to ten `منظمتكم` may be exactly what was said;
- the Iraqi and the standard way of saying one word: `نحچي` stays `نحچي` next to `نحكي`;
- a word the project's names will rewrite anyway, such as one half of a garbled `اليونيسف`.

**What to expect.** The glaring one-off slips go, a handful per interview. The overall error rate does not move: most wrong words are not near misses of a word the recording has, and a word heard as another real word cannot be found this way. Numbers on speech with known text and on the three interviews: `BENCHMARK.md`, round 9.

Settings (`repair` in `backend\config.json`): `least_uses` (2: how often the recording must use the other word) and `margin` (1.5: how much less likely the model may find the other word, in its own units; 1.5 is about four and a half times). Removing `repair` switches the step off and gives the transcripts of round 8 again.

## Static frontend (you deploy it)
1. Run `BuildFrontend.bat` (optionally `BuildFrontend.bat https://api.example.com`); it refreshes `D:\transcript\NETLIFY_READY` and keeps a valid existing origin.
2. Set `apiBaseUrl` in `NETLIFY_READY\config.json` to your HTTPS backend origin (no path), then drag the folder into Netlify Drop. Until it is set, uploads are disabled. Changing it needs no rebuild, only redeploying the folder.
3. Or connect this GitHub repository to Netlify instead of using Netlify Drop: `netlify.toml` makes Netlify publish `NETLIFY_READY` as it is, with no build. On Cloudflare Pages, leave the build command empty and set the build output directory to `NETLIFY_READY`. Push after every `BuildFrontend.bat` run or `config.json` change, so the site updates.

Hosted use also needs, from you: an HTTPS gateway that **authenticates users before any request reaches this backend**, and these environment variables before `Start.bat`: `ALLOWED_ORIGINS=https://your-site.netlify.app` and `ALLOWED_HOSTS=api.example.com` (Host header the gateway forwards). Job tokens protect individual jobs; they do not authorize uploads. The frontend sends no cookies, so a cookie-based gateway login on another origin needs integration work. Check the gateway's body-size limit. Remote operation is not verified.

## Privacy and limits
Uploads live in `runtime\jobs` and are deleted as soon as the transcript exists or on failure/cancel; the transcript (both file types) after 10 minutes or on reset. The speaker process receives the sound through a pipe, never as a file. Logs hold only stage/error codes and timings. Ordinary deletion is not secure erasure. Limits: 2 GB, 4 hours, 1 active + 3 waiting jobs, 8 GB temporary storage, 10 GB free-disk reserve (`backend\app\config.py`). Cancelling waits for the current decoding step. Keep the page open until download.

Fonts: Gill Sans MT is used where installed; no font files are redistributed. Accuracy evidence and caveats: `BENCHMARK.md`.

## How a recording is transcribed (`backend\config.json`)
1. Speech is cut at pauses into clips of 3-15 seconds (`segmentation`), and also where the speaker changes when speaker labels are on.
2. The original model (`model_path`) detects each clip's language. A weak guess of an unexpected language is replaced by the languages the rest of the recording is spoken in, or by `preferred_languages` when nothing is certain.
3. Clips in a language without an add-on are transcribed by the original model. This is what keeps every other language working.
4. Clips in a language listed in `language_models` (now only `"ar"`) are transcribed by that add-on. The graphics card holds one model at a time, so the add-on is loaded once per recording (a few seconds) and the original model is restored afterwards. If an add-on is missing, the original model transcribes those clips.
5. English inside Arabic: the original model also decodes each Arabic clip with a code-switched example sentence (`hint`). That text is never used directly, because on Iraqi speech Whisper sometimes repeats the example instead of transcribing. It only shows whether the clip contains English; if so, English words are copied into the add-on's text where they line up with an Arabic-letter word that sounds the same (`english_graft`), and the add-on's own hinted decoding is used when it agrees with its plain one (`guarded_hint`). `backend\english_words.json` is a built-in safety net for common words; it needs no maintenance.
6. In the clips an add-on transcribed (Arabic), a word written once and oddly, one letter away from a word the recording uses several times, is put to the model again and replaced if the model agrees (see "Slips in single words").
7. In Arabic clips, the names and abbreviations of the project's documents are written the way the documents write them (see "Project documents").

Two safeguards apply to every clip. The model sometimes gets stuck and writes one word or phrase dozens of times (seen: one word 111 times in a row); up to four words written eight times or more in a row are written once. And when the model is unsure of a clip it tries again with some randomness: the draw is the same every time, so transcribing a recording twice gives the same text. In Arabic clips, a letter the model wrote in a form Arabic readers do not use (`ٱ` for `ا`, the North African `ڨ` for `گ`, the Persian `ک` and `ی`) is written the usual way; the Iraqi letters `چ`, `گ`, `پ`, `ڤ` stay.

**Adding a language later (for example Kurdish).** Whisper itself does not know Kurdish: on Sorani test clips it scored 105% word errors and took the speech for Pashto or Persian (`BENCHMARK.md`, round 4). A Kurdish-trained copy of Whisper can be added as another entry in `language_models`, but because the detector cannot recognise Kurdish, the app would also need to be told that a recording is Kurdish (a choice on the page, or treating "Pashto" as Kurdish). That is not built yet.

Accuracy experiments live in `scripts\lab` (test-set download, scoring, model comparison); they are not used by the app.
