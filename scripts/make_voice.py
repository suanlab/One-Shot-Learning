"""녹화 스크립트를 SuanVoice(voice.suanlab.com)로 보내 슬라이드 한 장에 음성 파일 하나씩 만듭니다.

파이썬 기본 모듈만 씁니다. 따로 설치할 것이 없습니다.

준비 (한 번만): 키를 환경 변수에 넣습니다. 키를 코드나 명령 줄에 직접 적지 않습니다.
    윈도우:  setx SUANVOICE_KEY "발급받은 키"      (새 터미널부터 적용)
    맥/리눅스: export SUANVOICE_KEY="발급받은 키"
  또는 이 파일 옆이나 지금 폴더의 .env 파일에 SUANVOICE_KEY=... 한 줄.

사용법:
    python make_voice.py 1 --dry-run          # 보낼 글만 확인 (서버에 안 보냄)
    python make_voice.py 1 --slides 1-3 --preview   # 첫 문장만 만들어 목소리 확인
    python make_voice.py 1                    # #01 전체
    python make_voice.py 1-5 12               # 여러 편
    python make_voice.py all                  # 찾은 스크립트 전부
    python make_voice.py "경로/녹화 스크립트.md" --format mp3

스크립트 찾는 곳: 지금 폴더와 이 파일이 있는 폴더(와 그 위 폴더) 아래의
    「NN 제목/… - 녹화 스크립트.md」 (드라이브)  또는  episodes/NN-이름/script.md (저장소)

결과: 스크립트 옆 「음성」 폴더 (저장소 안에서는 media/voice)
    01-001.wav, 01-002.wav, …   슬라이드 번호와 같은 번호
    voice.json                   장마다 길이(초) · 글 지문 · 작업 번호
다시 실행하면 이미 만든 장은 건너뛰고, 글이 바뀐 장만 새로 만듭니다.
서버는 만든 음성을 7일만 보관하므로 만들자마자 내려받습니다.

읽는 규칙: 【 】 화면 동작은 읽지 않습니다. 기호를 말로 바꾸는 규칙은 아래 RULES 표에 있고,
    코드 · 16진수 · 수식처럼 편마다 다른 읽는 법은 스크립트 옆 voice_rules.json 에 적습니다
    ([["찾을 정규식", "바꿀 말"], …]). 이 파일 옆의 voice_rules.json 은 모든 편에 적용됩니다.
    이 파일 옆의 voice_rules_all.json ({"02": [[…]], …})에는 편 번호별 규칙을 한꺼번에 둘 수 있습니다.
    영어 낱말 · 약어 · 파일 이름의 한글 소리는 voice_dict.json 에 적습니다 ({"CPU": "씨피유", …}).
    규칙을 먼저 적용하고, 남은 영문 낱말을 사전으로 바꿉니다. 사전에 없으면 글자 이름으로 읽습니다.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_URL = "https://voice.suanlab.com"
MAX_TEXT = 1500      # 한 번에 보낼 수 있는 글자 수 (서버 제한)
MAX_SENTENCE = 240   # 한 문장 글자 수 (서버 권장)
POLL_SECONDS = 2

# 기호를 말로 바꾸는 규칙. 위에서부터 차례로 적용합니다. (정규식, 바꿀 말)
RULES = [
    (r"\*\*|`", ""),                                             # 마크다운 굵게 · 코드 표시
    (r"\[([^\]\n]+)\]\(https?://[^)\s]+\)", r"\1"),              # [글](링크) → 글
    (r"(?<=[가-힣])\s?\([A-Za-z][A-Za-z0-9 .'\-]*\)", ""),       # 원샷 러닝(One-Shot Learning) → 원샷 러닝. (H, W) 같은 값은 남김
    (r"[「」『』\"“”]", ""),
    (r"(?<=\d),(?=\d{3}(?!\d))", ""),                            # 2,300개 → 2300개 (쉼표를 쉬는 곳으로 읽지 않게)
    (r"#0*(\d+)", r"\1번"),                                      # #01 → 1번
    (r"(?<=\d)\s*~\s*(?=\d)", "에서 "),                          # 0 ~ 9 → 0에서 9
    (r"\s+~\s+", "에서 "),                                       # 수십 ~ 수백 배 → 수십에서 수백 배
    (r"(?<=\d)\s?%p", " 퍼센트포인트"),
    (r"(?<=\d)\s?%", " 퍼센트"),
    (r"\s*·\s*", ", "),                                          # 컴퓨터 · 프로그래밍 → 컴퓨터, 프로그래밍
    (r"\s*[→↔]\s*", ", "),
    (r"\s*×\s*", " 곱하기 "),
    (r"\s*÷\s*", " 나누기 "),
    (r"±\s*", "플러스 마이너스 "),
    (r"[−–](?=\d)", "마이너스 "),
    (r"(?<=[가-힣])\s?[-–]\s?(?=[가-힣])", " "),                   # 레드-블랙 트리 → 레드 블랙 트리
    (r"\s*[…⋯]", ""),                                           # 0.3333… 하고 → 0.3333 하고 (문장을 끊지 않음)
    *[(c, str(i)) for i, c in enumerate("①②③④⑤⑥⑦⑧⑨", 1)],          # ① → 1
    *[(c, n) for c, n in {"α": "알파", "β": "베타", "γ": "감마", "δ": "델타", "ε": "엡실론", "θ": "세타", "λ": "람다",
                          "μ": "뮤", "π": "파이", "ρ": "로", "σ": "시그마", "τ": "타우", "φ": "파이", "ω": "오메가",
                          "Σ": "시그마", "Δ": "델타", "Ω": "오메가", "ㄱ": "기역", "ㄴ": "니은", "ㄷ": "디귿",
                          "★": "별", "✔": "체크 표시", "✘": "엑스 표시", "↻": "", "○○": "무슨 "}.items()],
]
# 읽는 규칙과 사전을 모두 적용한 뒤 남은 기호를 정리합니다.
CLEANUP = [
    (r"([가-힣][가-힣 ]+)\s?\(\1\)", r"\1"),                     # PagedAttention(페이지드 어텐션) → 한 번만
    (r"(?<=[가-힣])-(?=[가-힣])", " "),                           # Q-러닝 → 큐 러닝
    (r"\s?%", " 퍼센트"),
    (r"_+", " "),
    (r"\s*/\s*", " 슬래시 "),
    (r"[ \t]{2,}", " "),
    (r"\s+([,.?!])", r"\1"),
]


# ── 스크립트 읽기 ──────────────────────────────────────────────────────────────

def parse_script(md):
    """녹화 스크립트를 (편 번호, [(슬라이드 번호, 제목, 읽을 문단들)])로 나눕니다."""
    m = re.search(r"^# #(\d+)", md, flags=re.M)
    episode = m.group(1).zfill(2) if m else None
    slides, cur = [], None
    for line in md.splitlines():
        h = re.match(r"^### \[(\d+)\]\s*(.*)$", line)
        if h:
            cur = (int(h.group(1)), h.group(2).strip(), [])
            slides.append(cur)
        elif re.match(r"#{1,6}\s", line):
            cur = None                      # 챕터 제목 등: 읽지 않음 ("#03에서 …"로 시작하는 말은 제목이 아님)
        elif cur is not None:
            line = re.sub(r"【[^】]*】", "", line).strip()   # 화면 동작은 읽지 않음
            if line:
                cur[2].append(line)
    return episode, slides


def speakable(paragraphs, rules=RULES):
    """문단들을 TTS에 보낼 글 하나로 만듭니다."""
    out = []
    for p in paragraphs:
        for pat, rep in rules:
            p = re.sub(pat, rep, p)
        p = re.sub(r"\s*,(\s*,)+", ",", p)
        p = re.sub(r"[ \t]+", " ", p).strip()
        p = re.sub(r"\.{2,}", ".", p)
        if p:
            out.append(p)
    return "\n".join(out)


def pronounce(text, extra):
    """편마다 다른 읽는 규칙(코드 · 16진수 · 영어 약어를 한글 소리로)을 문장 단위로 적용합니다.
    문장 수는 바뀌지 않습니다 (영상에서 문장 번호로 동작을 맞추기 때문)."""
    if not extra:
        return text
    out = []
    for para in text.split("\n"):
        sents = []
        for s in _sentences(para):
            for pat, rep in extra:
                s = re.sub(pat, rep, s)
            sents.append(s)
        out.append(" ".join(sents))
    return "\n".join(out)


# 영문 낱말 하나: main.py · np.array · Big-O · learning_rate 처럼 이어 쓴 것까지 한 덩어리로 봅니다.
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[._\-/'][A-Za-z0-9]+)*")
LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz",
                   "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 제트".split()))
JOINERS = {".": " 점 ", "_": " ", "-": " ", "/": " 슬래시 ", "'": ""}


def _lookup(word, words):
    for key in (word, word.lower(), word.upper(), word.capitalize()):
        if key in words:
            return words[key]
    return None


def say_word(token, words):
    """영문 낱말을 한글 소리로. 사전 → 이음표로 나눈 조각 → 글자 이름 순으로 찾습니다."""
    hit = _lookup(token, words)
    if hit is not None:
        return hit
    out = []
    for part in re.split(r"([._\-/'])", token):
        if part in JOINERS:
            out.append(JOINERS[part])
            continue
        hit = _lookup(part, words)
        if hit is not None:
            out.append(hit)
            continue
        for run in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", part):   # camelCase · 숫자 나누기
            hit = _lookup(run, words)
            out.append(hit if hit is not None else run if run.isdigit()
                       else " ".join(LETTERS[c] for c in run.lower()))
            out.append(" ")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def load_rules(md_path, files=()):
    """읽는 규칙: 이 파일 옆 voice_rules.json(공통) → 스크립트 옆 voice_rules.json(그 편) → --rules,
    그리고 마지막에 읽는 사전 voice_dict.json(이 파일 옆 → 스크립트 옆, 뒤의 것이 우선)."""
    rules, words = [], {}
    for f in [HERE / "voice_rules.json", Path(md_path).parent / "voice_rules.json", *map(Path, files or ())]:
        if f.is_file():
            rules += [tuple(r) for r in json.loads(f.read_text(encoding="utf-8"))]
    book = HERE / "voice_rules_all.json"          # 모든 편의 규칙을 한 파일에: {"02": [[정규식, 바꿀 말], …], …}
    if book.is_file() and Path(md_path).is_file():
        m = re.search(r"^# #(\d+)", Path(md_path).read_text(encoding="utf-8"), flags=re.M)
        if m:
            rules += [tuple(r) for r in json.loads(book.read_text(encoding="utf-8")).get(m.group(1).zfill(2), [])]
    for f in [HERE / "voice_dict.json", Path(md_path).parent / "voice_dict.json"]:
        if f.is_file():
            words.update(json.loads(f.read_text(encoding="utf-8")))
    if words:
        rules.append((WORD, lambda m: say_word(m.group(0), words)))
    return rules + CLEANUP if rules else rules


def _sentences(text):
    parts = re.split(r"(?<=[.?!])\s+|\n+", text)
    return [s.strip() for s in parts if s.strip()]


def _shorten(sentence, limit=MAX_SENTENCE):
    """너무 긴 문장을 쉼표(없으면 띄어쓰기)에서 끊어 여러 문장으로 만듭니다."""
    out = []
    while len(sentence) > limit:
        cut = sentence.rfind(",", 0, limit)
        if cut < limit // 3:
            cut = sentence.rfind(" ", 0, limit)
        if cut < limit // 3:
            cut = limit - 1
        head = sentence[:cut].rstrip(" ,")
        out.append(head if head[-1:] in ".?!" else head + ".")
        sentence = sentence[cut + 1:].strip()
    if sentence:
        out.append(sentence)
    return out


def chunks(text, max_text=MAX_TEXT, max_sentence=MAX_SENTENCE):
    """서버 제한(한 번에 1,500자, 한 문장 240자)에 맞게 글을 나눕니다. 보통은 한 덩어리입니다."""
    sents = [s for raw in _sentences(text) for s in _shorten(raw, max_sentence)]
    out, cur = [], ""
    for s in sents:
        if cur and len(cur) + 1 + len(s) > max_text:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        out.append(cur)
    return out


# ── SuanVoice API ─────────────────────────────────────────────────────────────

class ApiError(RuntimeError):
    pass


class AuthError(ApiError):
    pass


class Client:
    def __init__(self, key, base=BASE_URL, timeout=60, job_timeout=900, poll=POLL_SECONDS):
        self.key, self.base = key, base.rstrip("/")
        self.timeout, self.job_timeout, self.poll = timeout, job_timeout, poll

    def _request(self, method, path, body=None, tries=6):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.key}", "Accept": "*/*"}
        if data is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        wait = 2.0
        for attempt in range(tries):
            req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                detail = e.read(600).decode("utf-8", "replace").strip()
                if e.code in (401, 403):
                    raise AuthError(f"키를 확인해 주세요 (HTTP {e.code}). {detail}") from None
                if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                    try:
                        after = float(e.headers.get("Retry-After") or 0)
                    except ValueError:
                        after = 0.0
                    time.sleep(min(max(wait, after), 120))
                    wait *= 2
                    continue
                raise ApiError(f"HTTP {e.code} {method} {path}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < tries - 1:
                    time.sleep(wait)
                    wait *= 2
                    continue
                raise ApiError(f"서버에 연결하지 못했습니다 ({method} {path}): {e}") from None

    def speech(self, text, key, preview=False, fmt="wav"):
        """글 하나를 음성으로 만들어 (소리 바이트, 작업 정보)를 돌려줍니다."""
        res = json.loads(self._request("POST", "/v1/speech", {"text": text, "key": key, "preview": preview}))
        job_id = res.get("id")
        if not job_id:
            raise ApiError(f"작업 번호가 없는 응답: {res}")
        deadline = time.monotonic() + self.job_timeout
        while True:
            job = json.loads(self._request("GET", f"/v1/jobs/{job_id}"))
            state = job.get("state")
            if state == "done":
                break
            if state in ("failed", "cancelled", "expired"):
                raise ApiError(f"작업 {job_id} {state}: {job.get('error') or ''}".strip())
            if time.monotonic() > deadline:
                raise ApiError(f"작업 {job_id}: {self.job_timeout}초 안에 끝나지 않았습니다 (상태 {state})")
            time.sleep(self.poll)
        audio = self._request("GET", f"/v1/jobs/{job_id}/" + ("mp3" if fmt == "mp3" else "audio"))
        return audio, job


def join_wav(parts, dest):
    """WAV 여러 개를 이어 하나로 저장하고 길이(초)를 돌려줍니다."""
    import io
    frames, params = [], None
    for b in parts:
        with wave.open(io.BytesIO(b)) as w:
            p = w.getparams()
            if params and p[:3] != params[:3]:
                raise ApiError("이어 붙일 WAV들의 형식이 서로 다릅니다")
            params = params or p
            frames.append(w.readframes(w.getnframes()))
    with wave.open(str(dest), "wb") as w:
        w.setparams(params)
        for f in frames:
            w.writeframes(f)
    return sum(len(f) for f in frames) / (params.sampwidth * params.nchannels * params.framerate)


# ── 한 편 만들기 ───────────────────────────────────────────────────────────────

def out_dir_for(md_path):
    d = md_path.parent
    return d / "media" / "voice" if (d / "notebook.ipynb").exists() else d / "음성"


def _save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def parse_ranges(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def fmt_time(seconds):
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def run_episode(md_path, args, client, rules):
    episode, slides = parse_script(md_path.read_text(encoding="utf-8"))
    episode = episode or re.sub(r"\D", "", md_path.parent.name)[:2].zfill(2)
    if args.slides:
        slides = [s for s in slides if s[0] in args.slides]
    extra = load_rules(md_path, args.rules)
    items = [(n, title, pronounce(speakable(paras), extra)) for n, title, paras in slides]
    items = [(n, title, text) for n, title, text in items if text]
    total_chars = sum(len(t) for _, _, t in items)
    print(f"\n#{episode}  {md_path.name}  {len(items)}장 · {total_chars:,}자")

    if args.dry_run:
        for n, title, text in items:
            print(f"\n[{n}] {title}  ({len(text)}자, {len(chunks(text))}덩어리)\n{text}")
        return 0, 0

    out = Path(args.out) if args.out else out_dir_for(md_path)
    if args.preview:
        out = out / "preview"          # 미리 듣기는 본 파일과 섞지 않음
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "voice.json"
    manifest = {"episode": episode, "slides": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ext = args.format

    def one(item):
        n, title, text = item
        sha = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        name = f"{episode}-{n:03d}.{ext}"
        old = manifest["slides"].get(str(n))
        if not args.force and old and old.get("sha") == sha and old.get("file") == name and (out / name).exists():
            return n, "skip", old
        parts = chunks(text)
        if args.preview:
            parts = parts[:1]
        mode = "p" if args.preview else "f"
        audios, jobs = [], []
        for i, part in enumerate(parts):
            key = f"osl-{episode}-{n:03d}-{i}-{mode}-{hashlib.sha1(part.encode('utf-8')).hexdigest()[:12]}"
            audio, job = client.speech(part, key, preview=args.preview, fmt=ext if len(parts) == 1 else "wav")
            audios.append(audio)
            jobs.append(job)
        files = [name]
        if len(audios) == 1:
            (out / name).write_bytes(audios[0])
            duration = jobs[0].get("duration")
        elif ext == "wav":
            duration = join_wav(audios, out / name)
        else:                           # mp3로는 잇지 않고 WAV로 이어 저장
            name = f"{episode}-{n:03d}.wav"
            files = [name]
            duration = join_wav(audios, out / name)
        info = {"title": title, "file": files[0], "sha": sha, "chars": len(text), "duration": duration,
                "jobs": [j.get("id") for j in jobs], "model": jobs[0].get("model")}
        return n, "done", info

    made = failed = 0
    stop = None
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [(item, pool.submit(one, item)) for item in items]
        for (n, title, text), fut in futures:
            try:
                n, status, info = fut.result()
            except AuthError as e:
                stop = e
                for _, f in futures:
                    f.cancel()
                break
            except Exception as e:      # 한 장이 실패해도 나머지는 계속
                failed += 1
                print(f"  [{n:>3}] 실패: {e}")
                continue
            if status == "done":
                made += 1
                manifest["slides"][str(n)] = info
                _save_json(manifest_path, manifest)
                d = info.get("duration")
                print(f"  [{n:>3}] {info['file']}  {fmt_time(d) if d else '-':>5}  {title}")
    if stop:
        raise stop
    known = [v.get("duration") or 0 for v in manifest["slides"].values()]
    print(f"  만든 것 {made} · 건너뛴 것 {len(items) - made - failed} · 실패 {failed}"
          f" · 이 편 음성 길이 {fmt_time(sum(known))}  →  {out}")
    return made, failed


# ── 스크립트 찾기 · 키 읽기 ─────────────────────────────────────────────────────

def find_scripts(roots):
    found = {}
    for root in roots:
        if not root.is_dir():
            continue
        for p in list(root.glob("*/*녹화 스크립트.md")) + list(root.glob("episodes/*/script.md")):
            m = re.match(r"(\d{2})", p.parent.name)
            if m:
                found.setdefault(m.group(1), p)
    return found


def resolve_targets(targets, roots):
    found, out = None, []
    for t in targets:
        p = Path(t)
        if p.is_file():
            out.append(p)
            continue
        if p.is_dir():
            cands = sorted(p.glob("*녹화 스크립트.md")) + sorted(p.glob("script.md"))
            if not cands:
                sys.exit(f"스크립트를 찾지 못했습니다: {p}")
            out.append(cands[0])
            continue
        if found is None:
            found = find_scripts(roots)
        if t == "all":
            nums = sorted(found)
        elif re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", t):
            nums = [f"{n:02d}" for n in sorted(parse_ranges(t))]
        else:
            sys.exit(f"편 번호나 스크립트 파일 경로가 아닙니다: {t}")
        for n in nums:
            if n not in found:
                sys.exit(f"#{n} 스크립트를 찾지 못했습니다. 찾아본 곳: " + ", ".join(str(r) for r in roots))
            out.append(found[n])
    return out


def load_key(roots):
    key = os.environ.get("SUANVOICE_KEY", "").strip()
    if key:
        return key
    for d in roots:
        env = d / ".env"
        if env.is_file():
            for line in env.read_text(encoding="utf-8").splitlines():
                m = re.match(r"\s*SUANVOICE_KEY\s*=\s*['\"]?([^'\"\s]+)", line)
                if m:
                    return m.group(1)
    return ""


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="녹화 스크립트를 SuanVoice 음성으로 만듭니다.")
    ap.add_argument("targets", nargs="+", help="편 번호(1, 1-5, all) 또는 녹화 스크립트 파일 · 폴더 경로")
    ap.add_argument("--slides", type=parse_ranges, help="만들 슬라이드 번호 (예: 1-10,15)")
    ap.add_argument("--format", choices=["wav", "mp3"], default="wav")
    ap.add_argument("--preview", action="store_true", help="장마다 첫 문장만 (목소리 확인용, preview 폴더에 저장)")
    ap.add_argument("--dry-run", action="store_true", help="서버에 보내지 않고 읽을 글만 출력")
    ap.add_argument("--force", action="store_true", help="이미 만든 장도 다시 만들기")
    ap.add_argument("--out", help="결과 폴더 (기본: 스크립트 옆 「음성」)")
    ap.add_argument("--workers", type=int, default=1, help="동시에 만들 장 수 (기본 1)")
    ap.add_argument("--rules", nargs="*", help="읽는 규칙을 더할 JSON 파일: [[정규식, 바꿀 말], …]")
    ap.add_argument("--base", default=os.environ.get("SUANVOICE_URL", BASE_URL), help=argparse.SUPPRESS)
    ap.add_argument("--job-timeout", type=int, default=900, help="한 장을 기다리는 최대 시간(초)")
    args = ap.parse_args(argv)

    roots = list(dict.fromkeys([Path.cwd(), HERE, HERE.parent]))
    rules = None
    paths = resolve_targets(args.targets, roots)

    client = None
    if not args.dry_run:
        key = load_key(roots)
        if not key:
            sys.exit("SUANVOICE_KEY가 없습니다. 환경 변수나 .env 파일에 넣어 주세요 (파일 맨 위 설명 참고).")
        client = Client(key, args.base, job_timeout=args.job_timeout)

    made = failed = 0
    try:
        for p in paths:
            m, f = run_episode(p, args, client, rules)
            made, failed = made + m, failed + f
    except AuthError as e:
        sys.exit(f"중단: {e}")
    except KeyboardInterrupt:
        sys.exit("\n중단했습니다. 다시 실행하면 이어서 만듭니다.")
    if not args.dry_run:
        print(f"\n끝: 새로 만든 음성 {made}개, 실패 {failed}개")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
