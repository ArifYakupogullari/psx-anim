#!/usr/bin/env python3
"""Voice every line of the film with Qwen3-TTS (runs inside tts.sif on a GPU: this machine or a cluster node).

    python gpu/tts_generate.py --lines gpu/tts/lines.json --out $STORE/out/tts/RUN \
        --design REPO@REV --base REPO@REV [--custom REPO@REV] [--asr REPO@REV] [--only narrator,lasse] [--validate]

lines.json (written on the Mac by scripts/audio/voices.py from scripts/audio/voices.yaml + the edit):
  {"language": "English", "takes": 3, "gen": {...generation kwargs...},
   "voices": {"narrator": {"mode": "clone", "instruct": "...", "ref_text": "...", "candidates": 3, "pick": 1,
                           "ref_run": null},
              "mats":     {"mode": "design", "instruct": "..."}},
   "lines": [{"id": "n01", "voice": "narrator", "text": "...", "act": "optional acting note"}]}

mode "clone"  (a voice with several lines): the VoiceDesign model speaks ref_text from the voice
              description `candidates` times (cast/<voice>_<k>.wav, to audition); the Base model then
              clones candidate `pick` (or cast/<voice>_<pick>.wav of an earlier run, `ref_run`) for every
              line, so all lines share one voice. `act` notes are ignored (Base takes no instructions).
mode "design" (one or two lines): every take is designed directly from the description + the
              line's `act` note, so the acting can be described per line.
mode "custom" (CustomVoice model): one of Qwen's preset voices (`speaker`, e.g. Ryan, Aiden) on every
              line, with `instruct` + the line's `act` note as the instruction: consistent and emotional.
              Skipped with a note if the CustomVoice weights are not in the HF cache.
Each line gets `takes` takes with fixed seeds (lines/<id>_t<k>.wav). If Whisper is in the HF cache,
every take is transcribed and scored (word error rate vs the text) so a wrong or skipped word shows
without listening. Everything is listed in manifest.json.
"""
import argparse
import gc
import json
import re
import sys
import time
import zlib
from pathlib import Path

NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
       "8": "eight", "9": "nine", "10": "ten"}


def norm_words(s):
    s = s.lower().replace("—", " ").replace("–", " ").replace("-", " ").replace("…", " ")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return [NUM.get(w, w) for w in s.split()]


def wer(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return round(d[len(h)] / max(1, len(r)), 3)


def seed_for(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % 100000


def validate(cfg):
    errs = []
    voices, lines = cfg.get("voices", {}), cfg.get("lines", [])
    for v, vc in voices.items():
        if vc.get("mode") not in ("clone", "design", "custom"):
            errs.append(f"voice {v}: mode must be clone, design or custom")
        if vc.get("mode") == "custom" and not vc.get("speaker"):
            errs.append(f"voice {v}: custom voices need a speaker (e.g. Ryan)")
        if not vc.get("instruct"):
            errs.append(f"voice {v}: no instruct (voice description)")
        if vc.get("mode") == "clone" and not vc.get("ref_text"):
            errs.append(f"voice {v}: clone voices need ref_text")
    ids = [ln["id"] for ln in lines]
    errs += [f"duplicate line id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    errs += [f"line {ln['id']}: unknown voice {ln['voice']}" for ln in lines if ln["voice"] not in voices]
    errs += [f"line {ln['id']}: empty text" for ln in lines if not ln.get("text", "").strip()]
    return errs


def local(spec):
    from huggingface_hub import snapshot_download
    repo, _, rev = spec.partition("@")
    return snapshot_download(repo, revision=rev or None, local_files_only=True)


def load_tts(spec):
    import torch
    from qwen_tts import Qwen3TTSModel
    try:
        import flash_attn  # noqa: F401
        attn = "flash_attention_2"
    except ImportError:
        attn = "sdpa"
    path = local(spec)
    print(f"loading {spec.split('@')[0]} ({attn}) from {path}", flush=True)
    return Qwen3TTSModel.from_pretrained(path, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation=attn)


def free(model):
    import torch
    del model
    gc.collect()
    torch.cuda.empty_cache()


def seeded(seed):
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write(path, wav, sr):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return round(len(wav) / sr, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lines", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--design", default="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    ap.add_argument("--base", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--custom", default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    ap.add_argument("--asr", default="")
    ap.add_argument("--only", default="", help="comma list of voices or line ids")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.lines).read_text())
    errs = validate(cfg)
    if errs:
        sys.exit("lines file problems:\n  " + "\n  ".join(errs))
    voices, lang = cfg["voices"], cfg.get("language", "English")
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    # a name in --only is a voice, a line id, or a line id without its "@<voice>" (narrator lines are
    # 8.6_narrator@narrator, one per auditioned narrator voice; 8.6_narrator takes all of them)
    names = lambda ln: {ln["voice"], ln["id"], ln["id"].split("@")[0]}  # noqa: E731
    missing = sorted(x for x in only if not any(x in names(ln) for ln in cfg["lines"]))
    if missing:
        sys.exit(f"--only: no voice or line id {', '.join(missing)} in {a.lines} "
                 f"(ids look like 8.6_erik or 8.6_narrator; voices.py lines writes them)")
    lines = [ln for ln in cfg["lines"] if not only or only & names(ln)]
    print(f"{len(lines)} lines, {len({ln['voice'] for ln in lines})} voices: OK")
    if a.validate:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lines.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    takes_default, gen = int(cfg.get("takes", 3)), cfg.get("gen", {})
    used = {ln["voice"] for ln in lines}
    clone_v = [v for v in voices if v in used and voices[v]["mode"] == "clone"]
    manifest = dict(language=lang, design=a.design, base=a.base, asr=a.asr or None, voices={}, takes=[])
    t0 = time.time()

    # --- 1. VoiceDesign: audition clips for clone voices, all takes of design voices ---
    m = load_tts(a.design)
    for v in clone_v:
        vc = voices[v]
        files = []
        if vc.get("ref_run"):
            print(f"  {v}: reference from run {vc['ref_run']}, candidate {vc.get('pick', 1)}")
        else:
            for k in range(1, int(vc.get("candidates", 3)) + 1):
                seeded(seed_for(v, "cast", k))
                wavs, sr = m.generate_voice_design(text=vc["ref_text"], instruct=vc["instruct"], language=lang, **gen)
                d = write(out / "cast" / f"{v}_{k}.wav", wavs[0], sr)
                files.append(dict(file=f"cast/{v}_{k}.wav", dur=d))
                print(f"  cast {v}_{k}  {d:.2f}s", flush=True)
        manifest["voices"][v] = dict(mode="clone", instruct=vc["instruct"], ref_text=vc["ref_text"],
                                     pick=int(vc.get("pick", 1)), ref_run=vc.get("ref_run"), cast=files)
    for ln in lines:
        vc = voices[ln["voice"]]
        if vc["mode"] != "design":
            continue
        manifest["voices"].setdefault(ln["voice"], dict(mode="design", instruct=vc["instruct"]))
        instruct = vc["instruct"] + (" " + ln["act"] if ln.get("act") else "")
        for k in range(1, int(ln.get("takes", takes_default)) + 1):
            s = seed_for(ln["id"], ln["text"], k)
            seeded(s)
            wavs, sr = m.generate_voice_design(text=ln["text"], instruct=instruct, language=lang, **gen)
            f = f"lines/{ln['id']}_t{k}.wav"
            d = write(out / f, wavs[0], sr)
            manifest["takes"].append(dict(id=ln["id"], voice=ln["voice"], text=ln["text"], take=k, seed=s, file=f,
                                          dur=d, sr=sr, instruct=instruct))
            print(f"  {ln['id']}_t{k}  {d:.2f}s  {ln['voice']}: {ln['text']}", flush=True)
    free(m)

    # --- 1b. CustomVoice: preset voices with per-line instructions ---
    custom_v = [v for v in voices if v in used and voices[v]["mode"] == "custom"]
    if custom_v:
        try:
            m = load_tts(a.custom)
        except Exception as e:  # noqa: BLE001
            m = None
            print(f"CustomVoice model not available ({type(e).__name__}): skipping {', '.join(custom_v)} "
                  f"(run gpu/tts_setup.sh custom to enable)")
        if m is not None:
            print("preset speakers:", ", ".join(m.get_supported_speakers()), flush=True)
            for ln in lines:
                vc = voices[ln["voice"]]
                if vc["mode"] != "custom":
                    continue
                manifest["voices"].setdefault(ln["voice"], dict(mode="custom", speaker=vc["speaker"], instruct=vc["instruct"]))
                instruct = vc["instruct"] + (" " + ln["act"] if ln.get("act") else "")
                for k in range(1, int(ln.get("takes", takes_default)) + 1):
                    s = seed_for(ln["id"], ln["text"], k)
                    seeded(s)
                    wavs, sr = m.generate_custom_voice(text=ln["text"], speaker=vc["speaker"], language=lang,
                                                       instruct=instruct, **gen)
                    f = f"lines/{ln['id']}_t{k}.wav"
                    d = write(out / f, wavs[0], sr)
                    manifest["takes"].append(dict(id=ln["id"], voice=ln["voice"], text=ln["text"], take=k, seed=s, file=f,
                                                  dur=d, sr=sr, instruct=instruct))
                    print(f"  {ln['id']}_t{k}  {d:.2f}s  {ln['voice']}: {ln['text']}", flush=True)
            free(m)

    # --- 2. Base: clone each clone voice's picked reference for all its lines ---
    if clone_v:
        import soundfile as sf
        m = load_tts(a.base)
        for v in clone_v:
            vc = voices[v]
            pick = int(vc.get("pick", 1))
            ref = (out.parent / vc["ref_run"] if vc.get("ref_run") else out) / "cast" / f"{v}_{pick}.wav"
            wav, sr0 = sf.read(str(ref), dtype="float32")
            prompt = m.create_voice_clone_prompt(ref_audio=(wav, sr0), ref_text=vc["ref_text"])
            manifest["voices"][v]["ref_file"] = str(ref)
            for ln in [x for x in lines if x["voice"] == v]:
                for k in range(1, int(ln.get("takes", takes_default)) + 1):
                    s = seed_for(ln["id"], ln["text"], k)
                    seeded(s)
                    wavs, sr = m.generate_voice_clone(text=ln["text"], language=lang, voice_clone_prompt=prompt, **gen)
                    f = f"lines/{ln['id']}_t{k}.wav"
                    d = write(out / f, wavs[0], sr)
                    manifest["takes"].append(dict(id=ln["id"], voice=v, text=ln["text"], take=k, seed=s, file=f,
                                                  dur=d, sr=sr))
                    print(f"  {ln['id']}_t{k}  {d:.2f}s  {v}: {ln['text']}", flush=True)
        free(m)

    # --- 3. Whisper check (only if its weights were downloaded: tts_setup.sh asr) ---
    asr_path = None
    if a.asr:
        try:
            asr_path = local(a.asr)
        except Exception:  # noqa: BLE001
            print("whisper not in the HF cache: takes are not transcribed (run gpu/tts_setup.sh asr to enable)")
    if asr_path:
        import torch
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model=asr_path, torch_dtype=torch.float16, device=0)
        import soundfile as sf
        for t in manifest["takes"]:
            wav, sr = sf.read(str(out / t["file"]), dtype="float32")       # raw array: no ffmpeg needed
            r = asr({"raw": wav, "sampling_rate": sr}, generate_kwargs={"language": "english", "task": "transcribe"})
            t["heard"] = r["text"].strip()
            t["wer"] = wer(t["text"], t["heard"])
        bad = [t for t in manifest["takes"] if t["wer"] > 0.2]
        print(f"whisper: {len(manifest['takes']) - len(bad)}/{len(manifest['takes'])} takes within 20 % WER")
        for t in bad:
            print(f"  {t['id']}_t{t['take']}  WER {t['wer']}: said '{t['heard']}'  wanted '{t['text']}'")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"{len(manifest['takes'])} takes in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
