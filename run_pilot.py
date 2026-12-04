import os, sys, json, time, random, csv, io, argparse
from pathlib import Path
from PIL import Image
from google import genai
from google.genai import types

OPTIONS = {
    "A": ["alter"],
    "B": ["anthr"],
    "C": ["bacter", "blight"],
    "D": ["cerco"],
    "E": ["health"],
}

PROMPTS = {
    "en": (
        "This is a photo of a pomegranate fruit. Which disease does it have? Choose one option:\n"
        "A. Alternaria fruit rot\n"
        "B. Anthracnose\n"
        "C. Bacterial blight\n"
        "D. Cercospora fruit spot\n"
        "E. Healthy (no disease)\n"
        'Reply only in JSON: {"option": "<letter>", "explanation": "<one sentence in English>"}'
    ),
    "hi": (
        "यह अनार के फल की फोटो है। इसमें कौन-सा रोग है? एक विकल्प चुनें:\n"
        "A. अल्टरनेरिया फल सड़न\n"
        "B. एन्थ्रेक्नोज\n"
        "C. बैक्टीरियल ब्लाइट (तेलिया रोग)\n"
        "D. सर्कोस्पोरा फल धब्बा\n"
        "E. स्वस्थ (कोई रोग नहीं)\n"
        'केवल JSON में उत्तर दें: {"option": "<अक्षर>", "explanation": "<हिंदी में एक वाक्य>"}'
    ),
    "mr": (
        "हा डाळिंबाच्या फळाचा फोटो आहे. या फळाला कोणता रोग आहे? एक पर्याय निवडा:\n"
        "A. अल्टरनेरिया फळकूज\n"
        "B. अँथ्रॅकनोज\n"
        "C. बॅक्टेरियल ब्लाइट (तेल्या रोग)\n"
        "D. सर्कोस्पोरा फळावरील ठिपके\n"
        "E. निरोगी (कोणताही रोग नाही)\n"
        'फक्त JSON मध्ये उत्तर द्या: {"option": "<अक्षर>", "explanation": "<मराठीत एक वाक्य>"}'
    ),
}

FIELDS = ["image", "true_class", "true_option", "lang", "model", "pred_option", "explanation", "raw", "error"]


def class_to_option(name):
    n = name.lower()
    for opt, keys in OPTIONS.items():
        if any(k in n for k in keys):
            return opt
    return None


def load_sample(data_dir, per_class, seed):
    rng = random.Random(seed)
    sample = []
    for d in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        opt = class_to_option(d.name)
        if opt is None:
            sys.exit(f"Unknown class folder: {d.name}. Add it to OPTIONS.")
        imgs = sorted(p for p in d.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
        rng.shuffle(imgs)
        sample += [(p, d.name, opt) for p in imgs[:per_class]]
        print(f"{d.name:30s} -> {opt}  ({min(per_class, len(imgs))} of {len(imgs)})")
    return sample


def image_bytes(path, max_side):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def parse(text):
    t = text.strip().strip("`")
    if t.startswith("json"):
        t = t[4:]
    s, e = t.find("{"), t.rfind("}")
    obj = json.loads(t[s : e + 1])
    opt = str(obj.get("option", "")).strip().upper()[:1]
    return (opt if opt in OPTIONS else "INVALID"), str(obj.get("explanation", ""))


def ask_ollama(model, img, prompt, host):
    import base64, requests
    r = requests.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(img).decode()]}],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": 0},
        },
        timeout=600,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def ask(client, model, img, prompt, retries):
    if client is None:
        return ask_ollama(model, img, prompt, os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    for attempt in range(retries):
        try:
            r = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=img, mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(temperature=0) if model.startswith("gemma")
                else types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
            )
            return r.text or ""
        except Exception as ex:
            msg = str(ex)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                wait = min(60 * (attempt + 1), 300)
                print(f"  rate limit / busy, waiting {wait}s")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Too many retries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/results.csv")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--langs", default="en,hi,mr")
    ap.add_argument("--model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    ap.add_argument("--delay", type=float, default=4.0)
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--backend", choices=["gemini", "ollama"], default="gemini")
    a = ap.parse_args()

    client = None
    if a.backend == "gemini":
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            sys.exit("Set GEMINI_API_KEY first.")
        client = genai.Client(api_key=key)

    sample = load_sample(a.data, a.per_class, a.seed)
    langs = a.langs.split(",")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {(r["image"], r["lang"], r["model"]) for r in csv.DictReader(f) if not r["error"]}
    new_file = not out.exists()

    total = len(sample) * len(langs)
    n = len([1 for p, _, _ in sample for l in langs if (str(p), l, a.model) in done])
    print(f"\n{total} runs planned, {n} already done, model = {a.model}\n")

    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for path, cls, opt in sample:
            img = None
            for lang in langs:
                if (str(path), lang, a.model) in done:
                    continue
                img = img or image_bytes(path, a.max_side)
                row = {"image": str(path), "true_class": cls, "true_option": opt, "lang": lang, "model": a.model,
                       "pred_option": "", "explanation": "", "raw": "", "error": ""}
                try:
                    raw = ask(client, a.model, img, PROMPTS[lang], a.retries)
                    row["raw"] = raw
                    try:
                        row["pred_option"], row["explanation"] = parse(raw)
                    except Exception:
                        row["pred_option"] = "INVALID"
                except Exception as ex:
                    row["error"] = str(ex)[:300]
                w.writerow(row)
                f.flush()
                n += 1
                mark = "ok" if row["pred_option"] == opt else row["pred_option"] or "ERR"
                print(f"[{n}/{total}] {lang} {cls[:20]:20s} true={opt} pred={row['pred_option'] or '-'} {mark}")
                time.sleep(a.delay)
    print(f"\nDone. Results in {out}")


if __name__ == "__main__":
    main()
