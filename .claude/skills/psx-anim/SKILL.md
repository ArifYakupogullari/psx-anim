---
name: psx-anim
description: Work on Arif's PS1-style animated film "From Hybrid to Hive" in ~/psx-anim (its own repo, outside the PhD vault). Covers the ~105 s short cut (scripts/film/short.yaml shots, lines, captions, speech bubbles, overlays, sound cues, the song), writing and re-voicing lines with Qwen3-TTS on Vera, then re-cutting, re-mixing and checking the result. Also covers the long film, Kimodo motions, staging, overlays and Blender renders. Use it whenever Arif mentions psx-anim, the short, the film or "the video", Erik, Sofia, Lasse, Spot, the hive, the narrator, the voices or the song. Also use it for a shot number like 6.2 or 8.6, for any change to a line, picture, timing or sound in the animation, or when he types /psx-anim, even if he doesn't name the project.
---

# psx-anim: the "From Hybrid to Hive" film

Arif's side project, not PhD work. It's a PS1-style animation about Erik, a site manager who climbs from
paper-bound "Hybrid BIM" up the levels to Total BIM and then "the hive". Everything lives in `~/psx-anim`:
- headless Blender for the 3D,
- Kimodo text-to-motion and Qwen3-TTS voices on a GPU (the `gpu/` folder). Arif runs them on the Vera
  cluster through `gpu/site.sh`, which is local and not in git. Without that file the same scripts run on
  one Linux PC with a big NVIDIA GPU (README "GPU steps"),
- ffmpeg and standard-library Python for the cut and the sound.

## Start here

1. `cd ~/psx-anim`. Every command below runs from there; the session may have been opened somewhere else.
2. Read the README sections **Short cut**, **Voices**, **GPU steps** and **Unresolved**, then `scripts/film/short.yaml` and
   `scripts/audio/voices.yaml`. The README is the source of truth for commands and current numbers. If it
   disagrees with this skill, trust the README, then fix this skill. It has two copies: the one Claude
   loads (`~/.claude/skills/psx-anim/SKILL.md`) and the one in the repo
   (`~/psx-anim/.claude/skills/psx-anim/SKILL.md`). Keep them identical.
3. For 3D work (shots, staging, characters, Kimodo), read the matching README section first: Film,
   Overlays, Cast, GPU steps.

## Arif's standing rules

These come from Arif himself. Keep them without being reminded.

- **Secrets:** never hardcode or print them. The Hugging Face token lives in a gitignored env file.
  Logins, SSH 2FA and passwords are his. Don't mention tokens or "token hygiene" at all.
- **Installs and downloads:** ask before each one, and say what it is, where it comes from and how big
  it is. Prefer official sources. These are left out on purpose:
  - numpy on the Mac (scripts run in Blender's Python or the standard library);
  - Kokoro (never);
  - Whisper on Vera (optional, about 1.6 GB, only with his OK).
- **Small, verifiable steps:** after any render, open the image yourself (Read the PNG), check it, and fix
  problems before moving on. Don't ask him to check something you can check.
- **Copied code:** studying other people's code is fine. If you copy code, say so, so the licence gets
  tracked (the README licence table, `assets/LICENSES.md`).
- **Commits and pushes:** only when he asks. The repo is meant for his GitHub (ArifYakupogullari), so
  personal or cluster details stay in gitignored files (`gpu/site.sh`).
- **New or changed spoken words:** Arif approves the wording before it is voiced. Offer two or three
  options with AskUserQuestion, recommended first. He often answers in his own words: keep his meaning,
  tidy the grammar, and confirm if you changed more than that.
- **Music:** he picks it himself. The current song is an 8-bit cover of "Money For Nothing". It is not
  cleared (see `assets/LICENSES.md`) and stays out of git. Raise the licence only when publishing comes up.

## Story decisions not to undo

- **The hive** means the information is already out there (every scan, issue and delivery is a signal).
  Connecting the signals and weighing their strength lets the site think. It is never an authoritarian
  site where people lose their say.
- **Humans stay in the loop.** Automation drafts and people verify: "The report drafts itself. Erik just
  checks it." Never write that nobody did something.
- **Level 4 (6.2) is about material that knows where it goes and connects.** That knowledge comes through
  its *IFC recipe*, Arif's term for the link from an IFC object to its resources, time and cost. The
  short-only overlays `wall_panel_route` and `inventory_routes` show it. All figures on overlays are
  placeholders.
- **The song runs throughout the short.** Its 0:34 lands on Erik's inspiration
  (`music_sync: ["3.4", 84, 34.0]`), and the score's own stingers stay out of the short.
- **Format and look:** 16:9 (no vertical), the PS1 look, and big burned-in captions timed to the voice.
- **Kimodo's text encoder can't be swapped for Gemma:** that would mean retraining.

## Changing the short

1. Edit `scripts/film/short.yaml`; its header documents every field. If spoken text changed or a line
   is new, get Arif's OK on the words and re-voice it ("Voicing lines" below). A timing-only change needs
   no new voice.
2. Re-cut and re-mix:
   ```bash
   python3 scripts/tools/cut_short.py            # -> renders/short_v2.mp4 (silent); prints line starts, slips, NOTE overlaps
   python3 scripts/audio/mix_film.py --short --video renders/short_v2.mp4   # -> renders/short_v2_sound.mp4
   ```
   After a new voice run, first run `python3 scripts/audio/voices.py pick <runs>` (below).
3. Check without listening:
   ```bash
   python3 scripts/tools/check_short.py mix                       # want: no overlaps, lowest line >= ~7 dB, -16 LUFS, peak <= -1 dBFS
   python3 scripts/tools/check_short.py frames 6.2:80 8.6:125     # every changed moment -> renders/check/frames.png
   ```
   Read `renders/check/frames.png` and look at captions, bubbles, banners and overlays at each changed spot.
   A line under 6 dB will be hard to hear. Raise that voice's `gain` in `voices.yaml` or move the line
   away from a loud effect.
4. Send `renders/short_v2_sound.mp4` to Arif with SendUserFile (display: render).
5. Update the README: the **Short cut** numbers (length, LUFS, voice levels) and **Unresolved**. Put new
   decisions of Arif's in the README or in `short.yaml` comments, because every new chat reads those.

Timing lessons from earlier edits:
- **Frame numbers:** `f`, `in` and `out` count frames of the *rendered shot* (`renders/film/<shot>/####.png`),
  not of the cut. A shot can only be extended up to its rendered frame count
  (`ls renders/film/<shot>/*.png | wc -l`).
- **Line length:** the narrator speaks about 2.2-2.6 words/s. A 14-word line takes about 5.4 s, so check
  the gap before the next line or picture beat.
- **Overlaps:** a line slips later if the same voice is still talking. Narrator and character lines must
  not overlap; `cut_short.py` (NOTE) and `check_short.py mix` both report it.
- **Bubbles:** a bubble pops 2 frames before its voice and stays 36 frames + 2 per character. It can hide
  behind a result banner (`banner_t`) or a caption. Example: "Good boy!" moved to f118, when Erik bends
  down.
- **Captions:** at most 28 characters per caption chunk, so a long line becomes several captions.
- **Overlay positions:** a short-only overlay goes in a shot's `overlay:` list. Positions are pixels at
  480x270, so fixed positions only work on a static camera.

## Voicing lines (Qwen3-TTS on Vera)

`gpu/config.sh` reads `gpu/site.sh` (Arif's Vera settings: host, user, account, A40, storage). It works
when sourced from zsh, which is this tool's shell. Keep personal values in `site.sh` only: the rest of
the repo goes to GitHub.

**Connection.** Claude drives Vera through Arif's shared SSH socket and never logs in itself. The socket
lives 8 h. A half-dead socket makes ssh fall back to a password login, and a failed login counts against
his account. So every ssh below carries `-o BatchMode=yes` (never prompt), and the check runs first:
```bash
cd ~/psx-anim && source gpu/config.sh && [ -S "$GPU_SOCK" ] && ssh -o BatchMode=yes -o ConnectTimeout=8 -S "$GPU_SOCK" -O check "$GPU_USER@$GPU_HOST"
```
If it prints anything but `Master running`, don't retry and don't run `gpu/sync.sh`. Give Arif this to
run in his terminal (he does the password and 2FA), then wait for his word:
```bash
cd ~/psx-anim && source gpu/config.sh && ssh -M -S "$GPU_SOCK" -o ControlPersist=8h -fN "$GPU_USER@$GPU_HOST"
```

**Steps.** Line ids are `<shot>_<voice>`, with `_2` added when a voice speaks twice in a shot. Narrator
lines are stored as `<id>@narrator`, but the bare id (`8.6_narrator`) works in ONLY and in `check_short.py`.
A name in ONLY that matches nothing stops the submit on the login node, before any job is queued.
1. Write the lines file and push it:
   ```bash
   python3 scripts/audio/voices.py lines && gpu/sync.sh push
   ```
2. Submit only the changed lines. Name re-voice runs `fixN`; existing runs are listed in
   `audio/voices/raw/`.
   ```bash
   source gpu/config.sh && ssh -o BatchMode=yes -S "$GPU_SOCK" "$GPU_USER@$GPU_HOST" \
     "cd $STORE && ONLY=8.6_narrator,6.2_narrator bash gpu/tts_submit.sh gpu/tts/lines.json fix3"
   ```
   ONLY goes through the environment (a comma-in-`--export` bug is already fixed). Check that the output
   says `N lines` with the N you expect, then note the job id.
   A full run (36 lines x 3 takes) takes about 8 min on an A40; a few lines take a few minutes, mostly
   model loading.
3. Wait in the background (run_in_background) instead of polling by hand:
   ```bash
   cd ~/psx-anim && source gpu/config.sh && J=<jobid>; v() { ssh -o BatchMode=yes -S "$GPU_SOCK" "$GPU_USER@$GPU_HOST" "$@"; }; while v "squeue -h -j $J" | grep -q .; do sleep 30; done; v "tail -5 $STORE/logs/tts_$J.log"
   ```
4. Pull the takes and check them, then look at `renders/check/takes.png`:
   ```bash
   gpu/sync.sh voices fix3
   python3 scripts/tools/check_short.py takes fix3 8.6_narrator 6.2_narrator
   ```
   Pauses can be acting. A take that is SUSPECT, or that has a smear of noise before the words, is broken.
5. Pick the takes, stacking the runs in the cut. A later run's lines replace earlier ones. The current
   stack is `"run"` in `audio/voices/current.json` (e.g. `full1+fix1+fix2`):
   ```bash
   python3 scripts/audio/voices.py pick full1 fix1 fix2 fix3
   ```
   To force a take, add it to `takes_pick` in `voices.yaml`, e.g. `{"8.6_narrator": 2}`.
   Then re-cut, re-mix and check as above.

Notes:
- **Narrator:** a clone of candidate 1 of the sample run `samples1` (`ref_run`), so it stays the same
  voice across runs.
- **Characters:** each take is designed afresh from the character's description plus the line's `act`
  note, so a re-voiced character line can sound different from before. Say so when it matters.
- **What has been checked:** Whisper isn't installed. The checks are the suspect rule, the pause count and
  the spectrogram, so takes are checked by measurement, not by ear. Say that in reports unless Arif has
  listened.

## A new film

Arif writes new scripts in a separate chat with `docs/script-writing-prompt.md`: he pastes the whole file,
and the chat interviews him and returns a shooting script in a fixed form. When he brings one back:
1. Read it against the prompt's checklist. List what fails, the open questions (section 5.6) and every NEW
   asset (5.5) before building anything.
2. Map the sections:
   - shots (4) go to a new shot list like `scripts/film/shots.yaml`;
   - spoken lines (5.1, with `say` and `act`) go to the `lines:` of the cut;
   - motions (5.2) go to a new `gpu/prompts_<film>.yaml`;
   - cast voices (2) go to `scripts/audio/voices.yaml`;
   - expressions (5.4) go to `scripts/lib/cast_faces.py`.
3. Build in small steps: one set or shot first, render a test frame, look at it, then the rest.

Keep the prompt up to date when the pipeline gains or loses something (assets, limits, sound names).

## Long film and 3D

The commands are in the README (Film, Rendering, Overlays, Audio, Kimodo on Vera). Blender renders are
slow. Render a test frame first (`shot.py -- --shot 5.2 --frames 70,90` or `--all --frames mid`), look at
it, and only then render a whole shot. Run `scripts/tools/anim_check.py` after staging changes. The long
film (`renders/film_v1_sound.mp4`) still has the macOS Daniel narrator and no music. Leave it alone unless
Arif asks.

## Reporting to Arif

He reads short, plain sentences. Say:
- what changed, in his words (the line, the picture, the moment);
- the numbers that matter (length, lowest voice level, LUFS);
- what is not verified: not listened to by ear, the song licence not cleared, nothing committed.

Send the video instead of describing it.
