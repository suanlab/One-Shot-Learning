"""슬라이드 덱을 실제로 넘기며 강의하는 영상을 만듭니다: 음성 + 마우스 스포트라이트 · 드래그 형광펜.

덱(HTML)을 헤드리스 크롬으로 열고, 동작표(cues.json)대로 마우스를 움직이며 한 프레임씩 찍습니다.
화면의 시계와 애니메이션을 프레임 단위로 직접 밀기 때문에 컴퓨터가 느려도 결과는 같습니다.

준비물
    덱        scripts/make_slides.py 로 만든 슬라이드 HTML
    스크립트   녹화 스크립트(script.md)  — 문장을 나누는 데 씁니다
    음성      scripts/make_voice.py 결과 폴더 (NN-001.wav …)
    동작표     cues.json (아래 형식)

사용법
    uv run scripts/record_lecture.py --deck deck.html --script script.md --voice 음성 --cues cues.json \
        --slides 1-5 --out out/                      # 장면(슬라이드)마다 out/scene-001.mp4 …
    uv run scripts/record_lecture.py … --join out/lecture.mp4   # 장면을 이어 붙이고 소리를 넣음

동작표 형식 (슬라이드 번호 → 설정)
    {"2": {"pre": 0.7, "post": 0.45, "cues": [
        {"s": 1, "spot": "9층", "to": "1층", "hold": 0.6},             # 길게 눌러 스포트라이트, to까지 훑기
        {"s": 2, "on": "1번 자리", "spot": "#01 여기", "hold": 1.8},    # 문장 안 「1번 자리」를 말할 때
        {"s": 5, "on": "실습", "select": "실습: 내 컴퓨터 해부하기"},     # 드래그해서 형광펜
        {"s": 6, "point": "보안과 AI 시대의 컴퓨터 사용"},               # 가리키기만
        {"s": 3, "spot": {"xy": [515, 475]}, "then": [{"s": 4, "on": "CPU", "to": {"xy": [950, 475]}}]},
        {"s": 7, "key": "ArrowRight"},                                  # 그림 단계 넘기기
        {"s": 2, "click": "다시 보내기"},                                 # 버튼 누르기
        {"s": 4, "frame": 3},                                           # 저절로 넘어가는 프레임 그림을 말에 맞춰 넘기기
        {"s": 5, "play": 0}                                             # 슬라이드의 소리 예제(0번째 <audio>)를 틀기
    ]}}
  play: 재생 단추를 누르고, 그 소리가 끝날 때까지 말을 멈췄다가 이어 갑니다(영상 소리에 섞어 넣음).
        말과 겹쳐 틀려면 "pause": false, 일부만 들려주려면 "len": 초, 크기는 "level"(기본 3500, 16비트 RMS).
  시각: s = 문장 번호(0부터), on = 그 문장 안의 말(그 말을 할 때), dt = 더할 초.
  대상: 글(슬라이드에 보이는 글자 그대로) · {"text": …, "nth": 1} · {"sel": CSS, "nth": 0} · {"xy": [x, y]} (1920×1080 기준)
"""
import argparse
import base64
import json
import math
import os
import random
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_voice as mv  # noqa: E402

W, H, FPS = 1920, 1080, 30
PRESS_MS = 380          # 덱이 스포트라이트를 켜는 「길게 누르기」 시간
SR = 24000              # 최종 소리 트랙 샘플레이트 (음성과 같게)

# ── 문장 시각 잡기 ─────────────────────────────────────────────────────────────

def read_wav(path):
    with wave.open(str(path)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1).astype(np.int16)
    return x, sr


def silences(x, sr, win=0.01, min_gap=0.16):
    n = int(sr * win)
    k = len(x) // n
    rms = np.sqrt((x[:k * n].astype(np.float32).reshape(k, n) ** 2).mean(axis=1))
    quiet = rms < max(np.percentile(rms, 95) * 0.045, 40)
    gaps, i = [], 0
    while i < k:
        if quiet[i]:
            j = i
            while j < k and quiet[j]:
                j += 1
            if (j - i) * win >= min_gap:
                gaps.append((i * win, j * win))
            i = j
        else:
            i += 1
    return gaps


def _weight(s):
    """읽는 데 걸리는 시간의 어림: 숫자 · 영어는 글자 수보다 길게 읽힙니다."""
    return sum(2.2 if c.isdigit() else 1.6 if c.isascii() and c.isalpha() else 0.35 if c in " ,." else 1 for c in s) + 3


def align(x, sr, text):
    """문장마다 시작 · 끝 시각을 구합니다. 문장 경계를 쉬는 구간에 맞추고,
    쉬는 구간이 없는 경계는 앞뒤 기준점 사이를 글자 수 비례로 나눕니다."""
    sents = mv._sentences(text)
    dur = len(x) / sr
    gaps = silences(x, sr)
    lead = gaps[0][1] if gaps and gaps[0][0] < 0.05 else 0.0
    tail = gaps[-1][0] if gaps and gaps[-1][1] > dur - 0.05 else dur
    inner = [g for g in gaps if g[0] > lead + 0.3 and g[1] < tail - 0.3]
    cw = np.concatenate([[0.0], np.cumsum([_weight(s) for s in sents])])
    rate = (tail - lead) / cw[-1]
    nb = len(sents) - 1
    nodes = [(0, lead, 0.0, None)] + [(b, 0.5 * (gs + ge), ge - gs, (gs, ge)) for b in range(1, nb + 1) for gs, ge in inner]
    nodes.append((nb + 1, tail, 0.0, None))
    best, prev = [1e18] * len(nodes), [-1] * len(nodes)
    best[0] = 0.0
    order = sorted(range(len(nodes)), key=lambda i: (nodes[i][0], nodes[i][1]))
    for j in order[1:]:
        bj, tj, lj, _ = nodes[j]
        for i in order:
            bi, ti, _, _ = nodes[i]
            if bi >= bj or ti >= tj or best[i] > 1e17:
                continue
            span = rate * (cw[bj] - cw[bi])
            c = best[i] + (((tj - ti) - span) / (0.45 + 0.08 * span)) ** 2 + 2.0 * (bj - bi - 1) - 1.5 * min(lj, 0.7) / 0.7
            if c < best[j]:
                best[j], prev[j] = c, i
    pts, j = {0: (lead, lead), nb + 1: (tail, tail)}, len(nodes) - 1
    while j > 0:
        j = prev[j]
        if j > 0:
            pts[nodes[j][0]] = nodes[j][3]
    keys = sorted(pts)
    starts, ends = [lead] + [0.0] * nb, [0.0] * nb + [tail]
    for b in range(1, nb + 1):
        if b in pts:
            end, start = pts[b]
        else:
            lo, hi = max(k for k in keys if k < b), min(k for k in keys if k > b)
            end = start = pts[lo][1] + (pts[hi][0] - pts[lo][1]) * (cw[b] - cw[lo]) / (cw[hi] - cw[lo])
        ends[b - 1], starts[b] = end, start
    return [{"t": float(starts[i]), "end": float(ends[i]), "text": s} for i, s in enumerate(sents)], dur


def cue_time(cue, sents):
    """동작표의 s · on · dt를 음성 안의 시각(초)으로 바꿉니다."""
    s = sents[min(cue.get("s", 0), len(sents) - 1)]
    t = s["t"]
    if cue.get("on"):
        src = s["text"] if cue["on"] in s["text"] else s.get("raw", s["text"])   # 읽는 규칙을 적용하기 전 글에서도 찾음
        i = src.find(cue["on"])
        if i < 0:
            raise SystemExit(f"문장 {cue.get('s')}에 「{cue['on']}」이 없습니다: {s['text']}")
        t += (s["end"] - s["t"]) * i / max(1, len(src))
    return t + cue.get("dt", 0.0)


# ── 화면 안에서 도는 코드: 커서 그림 · 애니메이션 밀기 · 대상 찾기 ───────────────

PAGE_JS = r"""
(() => {
  if (window.__rec) return;
  const st = document.createElement('style');       /* 그림 안을 누른 뒤 생기는 초점 테두리는 영상에 넣지 않음 */
  st.textContent = '.deck [tabindex]:focus{outline:none!important}';
  document.head.appendChild(st);
  const cur = document.createElement('div');
  cur.id = '__rec_cursor';
  cur.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none;will-change:transform';
  const ARROW = '<svg width="40" height="40" viewBox="0 0 24 24" style="display:block;filter:drop-shadow(0 1px 2px rgba(0,0,0,.35))">' +
    '<path d="M3 2 L3 19 L7.6 14.9 L10.6 21.6 L13.3 20.4 L10.4 13.8 L16.6 13.8 Z" fill="#111" stroke="#fff" stroke-width="1.4" stroke-linejoin="round"/></svg>';
  const IBEAM = '<svg width="40" height="40" viewBox="0 0 24 24" style="display:block;margin:-20px 0 0 -20px;filter:drop-shadow(0 0 1px #fff)">' +
    '<path d="M8 3 H11 Q12 3 12 4.2 Q12 3 13 3 H16 M12 4 V20 M8 21 H11 Q12 21 12 19.8 Q12 21 13 21 H16" fill="none" stroke="#111" stroke-width="1.7" stroke-linecap="round"/></svg>';
  const CUR = window.__recCursor || {};
  const img = c => '<img src="' + c.src + '" style="display:block;margin:' + (-c.hot[1]) + 'px 0 0 ' + (-c.hot[0]) + 'px">';
  let kind = '';
  const seen = new WeakMap(), done = new WeakSet();
  let dirty = 0;
  new MutationObserver(() => { dirty++; }).observe(document.documentElement, {subtree: true, childList: true, attributes: true, characterData: true});
  /* 그림 위에서 누른 채 움직여도 브라우저의 「그림 끌기」가 시작되지 않게 (스포트라이트가 꺼지는 것을 막음) */
  document.addEventListener('dragstart', e => e.preventDefault(), true);
  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = cb => { dirty++; return raf(cb); };
  window.__rec = {
    attach() { if (!cur.isConnected) document.body.appendChild(cur); },
    /* 한 프레임: CSS 애니메이션 · 전환을 dt(ms)만큼 직접 밀고, 커서를 옮기고, 화면이 바뀌었는지 알려 줌 */
    tick(dt, x, y, k) {
      let active = 0;
      for (const a of document.getAnimations()) {
        if (done.has(a)) continue;
        let t = seen.get(a);
        if (t === undefined) { try { a.pause(); } catch (e) {} t = 0; }
        t += dt; seen.set(a, t);
        try {
          const end = a.effect ? a.effect.getComputedTiming().endTime : Infinity;
          if (isFinite(end) && t >= end) { a.finish(); done.add(a); } else { a.currentTime = t; }
          active++;
        } catch (e) { done.add(a); }
      }
      if (k !== kind) { kind = k; cur.innerHTML = k === 'ibeam' ? (CUR.ibeam ? img(CUR.ibeam) : IBEAM) : (CUR.arrow ? img(CUR.arrow) : ARROW); }
      const tf = 'translate(' + x + 'px,' + y + 'px)';
      if (cur.style.transform !== tf) cur.style.transform = tf;
      const d = dirty; dirty = 0;
      return active + d;
    },
    /* 대상(글 · CSS · 좌표)의 화면 위치: 줄마다 사각형 하나 */
    find(spec) {
      const sec = document.querySelector('.deck>section.active');
      if (!sec) return null;
      if (spec.xy) return [{x: spec.xy[0], y: spec.xy[1], w: 0, h: 0}];
      if (spec.sel) {
        const el = sec.querySelectorAll(spec.sel)[spec.nth || 0];
        if (!el) return null;
        const r = el.getBoundingClientRect();
        if (spec.fx !== undefined) return [{x: r.left + r.width * spec.fx, y: r.top + r.height * (spec.fy === undefined ? 0.5 : spec.fy), w: 0, h: 0}];
        return [{x: r.left, y: r.top, w: r.width, h: r.height}];
      }
      const tw = document.createTreeWalker(sec, NodeFilter.SHOW_TEXT, {acceptNode(n) {
        const p = n.parentElement;
        if (!p || p.closest('template,script,style,.rail,.num,.wm,.s-wm,.s-dg')) return NodeFilter.FILTER_REJECT;
        const cs = getComputedStyle(p);
        return cs.visibility === 'hidden' || cs.display === 'none' ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
      }});
      const nodes = []; let full = '';
      while (tw.nextNode()) { nodes.push([tw.currentNode, full.length]); full += tw.currentNode.nodeValue; }
      let idx = -1, from = 0;
      for (let k = 0; k <= (spec.nth || 0); k++) { idx = full.indexOf(spec.text, from); if (idx < 0) return null; from = idx + 1; }
      const loc = pos => { for (let i = nodes.length - 1; i >= 0; i--) if (nodes[i][1] <= pos) return [nodes[i][0], pos - nodes[i][1]]; };
      const r = document.createRange(), a = loc(idx), b = loc(idx + spec.text.length - 1);
      r.setStart(a[0], a[1]); r.setEnd(b[0], b[1] + 1);
      const lines = [];
      for (const q of r.getClientRects()) {
        if (q.width < 0.5) continue;
        const L = lines.find(l => Math.abs(l.y + l.h / 2 - (q.top + q.height / 2)) < Math.max(l.h, q.height) * 0.5);
        if (L) { const x1 = Math.max(L.x + L.w, q.right), y1 = Math.max(L.y + L.h, q.bottom);
                 L.x = Math.min(L.x, q.left); L.y = Math.min(L.y, q.top); L.w = x1 - L.x; L.h = y1 - L.y; }
        else lines.push({x: q.left, y: q.top, w: q.width, h: q.height});
      }
      return lines.length ? lines : null;
    },
    /* 저절로 넘어가는 프레임 그림(sv-play)을 넘겨받아, 말에 맞춰 원하는 프레임을 보여 줌 */
    frame(k) {
      const sec = document.querySelector('.deck>section.active');
      if (!this._fr || !this._fr.im.isConnected) {
        const el = sec.querySelector('.fig-host .sv-play,.s-fh .sv-play'), tpl = sec.querySelector('template');
        if (!el || !tpl) return -1;
        const m = tpl.innerHTML.match(/var F=(\[[^\]]*\])/);
        if (!m) return -1;
        const im = el.querySelector('img');
        Object.defineProperty(im, 'src', {configurable: true, set() {}, get() { return im.getAttribute('src'); }});
        this._fr = {im, F: JSON.parse(m[1])};
      }
      const F = this._fr.F;
      this._fr.im.setAttribute('src', F[Math.max(0, Math.min(F.length - 1, k))]);
      return F.length;
    },
    texts() { const sec = document.querySelector('.deck>section.active'); return sec ? sec.innerText : ''; }
  };
})();
"""


# ── 동작표 → 커서 궤적 · 누르기/떼기 ────────────────────────────────────────────

def _ease(u):
    return u * u * u * (u * (6 * u - 15) + 10)       # 사람 손처럼 천천히 출발해 천천히 멈춤


class Track:
    """커서가 지나갈 구간들과, 시각이 정해진 사건(누르기 · 떼기 · 키 · 선택 지우기)."""

    def __init__(self, pos, rng):
        self.pos, self.free, self.rng = pos, 0.0, rng
        self.segs, self.events, self.kinds, self.late = [], [], [], []

    def move(self, to, arrive=None, dur=None, straight=False, start=None):
        d = math.dist(self.pos, to)
        if dur is None:
            dur = min(0.95, max(0.32, 0.30 + d / 2400))
        t0 = max(self.free, (arrive - dur) if arrive is not None else (start if start is not None else self.free))
        bend = 0.0 if straight or d < 60 else self.rng.uniform(-0.06, 0.06) * d
        if arrive is not None and t0 + dur > arrive + 0.5:      # 앞 동작이 안 끝나 늦게 도착
            self.late.append((round(arrive, 1), round(t0 + dur - arrive, 1)))
        self.segs.append((t0, t0 + dur, self.pos, tuple(to), bend))
        self.pos, self.free = tuple(to), t0 + dur
        return t0 + dur

    def wait(self, until):
        self.free = max(self.free, until)

    def event(self, t, kind, arg=None):
        self.events.append((t, kind, arg))

    def at(self, t):
        p = self.segs[0][2] if self.segs else self.pos
        for t0, t1, a, b, bend in self.segs:
            if t < t0:
                break
            if t >= t1:
                p = b
                continue
            u = _ease((t - t0) / (t1 - t0))
            nx, ny = -(b[1] - a[1]), b[0] - a[0]
            n = math.hypot(nx, ny) or 1.0
            k = bend * math.sin(math.pi * u)
            return (a[0] + (b[0] - a[0]) * u + nx / n * k, a[1] + (b[1] - a[1]) * u + ny / n * k)
        return p

    def kind_at(self, t):
        return "ibeam" if any(a <= t < b for a, b in self.kinds) else "arrow"


def _center(r):
    return (r["x"] + r["w"] / 2, r["y"] + r["h"] / 2)


def _spot_path(rects):
    """스포트라이트로 글을 훑을 길: 짧으면 가운데 한 점, 길면 줄 따라 왼쪽에서 오른쪽."""
    pts = []
    for r in rects:
        cy = r["y"] + r["h"] / 2
        if r["w"] < 260 or r["h"] > 90:
            pts.append((r["x"] + r["w"] / 2, cy))
        else:
            pts += [(r["x"] + 110, cy), (r["x"] + r["w"] - 110, cy)]
    return pts


def cue_pauses(cues, sents, resolved):
    """play 동작이 말을 멈추는 구간: [(말 기준 시각, 멈춘 초)]."""
    return sorted((cue_time(c, sents), len(r["clip"]) / SR + 0.5)
                  for c, r in zip(cues, resolved) if "play" in c and c.get("pause", True))


def compile_cues(cues, sents, t_audio, total, resolved, start_pos, rng):
    tr = Track(start_pos, rng)
    tr.sounds = []
    pauses = cue_pauses(cues, sents, resolved)
    at = lambda c: t_audio + shifted(cue_time(c, sents), pauses)        # noqa: E731  말이 멈춘 만큼 민 시각
    times, held = [at(c) for c in cues], {}
    for i in sorted((i for i, c in enumerate(cues) if "play" in c), key=lambda i: (cue_time(cues[i], sents), i)):
        tp = cue_time(cues[i], sents)                                   # 같은 자리의 소리는 차례로 틉니다
        times[i] = t_audio + shifted(tp, pauses, False) + held.get(tp, 0.0)
        if cues[i].get("pause", True):
            held[tp] = held.get(tp, 0.0) + len(resolved[i]["clip"]) / SR + 0.5
    order = sorted(range(len(cues)), key=lambda i: (times[i], "play" not in cues[i]))
    for n, i in enumerate(order):
        cue, tg = cues[i], resolved[i]
        T = times[i]
        nxt = times[order[n + 1]] if n + 1 < len(order) else total
        if "key" in cue:
            tr.event(T, "key", cue["key"])
        elif "frame" in cue:
            tr.event(T, "frame", cue["frame"])
        elif "point" in cue:
            r = tg["main"][0]                 # 글자를 가리지 않게 글 바로 아래를 짚음
            tr.move(_center(r) if r["w"] == 0 else (r["x"] + min(r["w"] * 0.5, 70), r["y"] + r["h"] * 0.95), arrive=T)
        elif "play" in cue:                   # 소리 예제 틀기: 재생 단추(플레이어 왼쪽 끝)를 누름
            r = tg["main"][0]
            t_at = tr.move((r["x"] + min(26, r["w"] / 2), r["y"] + r["h"] / 2), arrive=T + 0.1)
            tr.event(t_at + 0.05, "down")
            tr.event(t_at + 0.15, "up")
            tr.sounds.append((t_at + 0.2, tg["clip"]))
            tr.wait(t_at + 0.5)
        elif "click" in cue:                  # 버튼 누르기 (짧게 눌렀다 뗌)
            t_at = tr.move(_center(tg["main"][0]), arrive=T)
            tr.event(t_at + 0.05, "down")
            tr.event(t_at + 0.15, "up")
            tr.wait(t_at + 0.4)
        elif "spot" in cue:
            path = _spot_path(tg["main"])
            if tg.get("to"):
                path = [path[0]] + _spot_path(tg["to"])[-1:]
            t_down = tr.move(path[0], arrive=T - PRESS_MS / 1000)
            tr.event(t_down, "down")
            tr.wait(t_down + PRESS_MS / 1000 + 0.25)
            for p in path[1:]:
                d = math.dist(tr.pos, p)
                tr.move(p, dur=cue.get("sweep", min(2.4, max(0.7, d / 420))), straight=True)
            for w, wt in zip(cue.get("then", []), tg.get("then", [])):
                tw = at(w)
                tr.move(_spot_path(wt)[0], arrive=max(tw, tr.free + 0.3), dur=w.get("glide", 0.55))
            t_up = max(tr.free + cue.get("hold", 0.9), t_down + PRESS_MS / 1000 + 0.6)
            if "until" in cue:
                t_up = max(t_up, at(cue["until"]))
            tr.event(t_up, "up")
            tr.wait(t_up + 0.15)
        elif "select" in cue:
            a, b = tg["main"][0], tg["main"][-1]
            p0 = (a["x"] + 1.5, a["y"] + a["h"] / 2)
            p1 = (b["x"] + b["w"] - 1.0, b["y"] + b["h"] / 2)
            t_down = tr.move(p0, arrive=T - 0.12)
            tr.kinds.append([t_down - 0.12, 0])
            tr.event(t_down + 0.08, "down")
            tr.wait(t_down + 0.16)
            width = sum(r["w"] for r in tg["main"])
            t_end = tr.move(p1, dur=cue.get("drag", min(1.5, max(0.45, width / 800))), straight=True)
            tr.event(t_end + 0.1, "up")
            tr.kinds[-1][1] = t_end + 0.45
            keep = cue.get("keep")
            t_clear = t_end + keep if keep else max(t_end + 1.2, min(nxt - 0.9, t_end + 5.0))
            tr.event(min(t_clear, total - 0.1), "clear")
            tr.wait(t_end + 0.3)
    tr.events.sort(key=lambda e: e[0])
    return tr


# ── 녹화 ───────────────────────────────────────────────────────────────────────

def _spec(v):
    return {"text": v} if isinstance(v, str) else v


class Recorder:
    def __init__(self, deck, out, quality=92, cursor=None):
        from playwright.sync_api import sync_playwright
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(args=["--force-color-profile=srgb", "--hide-scrollbars"])
        ctx = self.browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1)
        self.page = ctx.new_page()
        self.page.clock.install(time=1_800_000_000_000)
        self.page.goto(Path(deck).resolve().as_uri())
        self.page.wait_for_load_state("load")
        self.page.wait_for_timeout(1500)
        self.page.keyboard.press("h")                         # 상단 바 숨기고 슬라이드만
        if cursor and (Path(cursor) / "cursor.json").exists():      # 쓰던 커서 그림 (예: 윈도우 라임색 커서)
            conf = json.loads((Path(cursor) / "cursor.json").read_text(encoding="utf-8"))
            for v in conf.values():
                v["src"] = "data:image/png;base64," + base64.b64encode((Path(cursor) / v.pop("file")).read_bytes()).decode()
            self.page.evaluate("c => { window.__recCursor = c }", conf)
        self.page.evaluate(PAGE_JS)
        self.page.evaluate("__rec.attach()")
        self.page.clock.pause_at(1_800_000_000_000 + 600_000)  # 이제부터 시계는 우리가 밉니다
        self.cdp = ctx.new_cdp_session(self.page)
        self.quality = quality
        self.pos = (1480.0, 860.0)
        self.clock_ms = 0.0
        self.page.mouse.move(*self.pos)

    def close(self):
        self.browser.close()
        self.pw.stop()

    def _advance(self, ms, kind="arrow"):
        self.page.clock.run_for(ms)
        return self.page.evaluate("([dt,x,y,k]) => __rec.tick(dt,x,y,k)", [ms, self.pos[0], self.pos[1], kind])

    def _goto(self, n):
        self.page.evaluate(f"location.hash = '#s{n}'")

    def _settle(self, seconds=4.0):
        for _ in range(int(seconds * 10)):
            self._advance(100)

    def resolve(self, n, cues):
        """슬라이드를 미리 한 번 열어 대상들의 위치를 구합니다 (녹화에는 들어가지 않음)."""
        self._goto(n)
        self._settle()
        out, missing = [], []
        for cue in cues:
            if "key" in cue:
                self.page.keyboard.press(cue["key"])
                self._settle(2.0)
                out.append(None)
                continue
            if "frame" in cue:
                out.append(None)
                continue
            main = cue.get("point") or cue.get("spot") or cue.get("select") or cue.get("click")
            if "play" in cue:                 # 숫자면 이 장의 k번째 <audio>
                main = {"sel": "audio", "nth": cue["play"]} if isinstance(cue["play"], int) else cue["play"]
            r = {"main": self.page.evaluate("s => __rec.find(s)", _spec(main))}
            if "play" in cue and r["main"]:
                src = self.page.evaluate(
                    "s => { const a = [...document.querySelectorAll('.deck section.active ' + (s.sel || 'audio'))][s.nth || 0];"
                    " return a ? (a.currentSrc || a.src) : null }", _spec(main))
                clip = decode_audio(src).astype(np.float64)       # 말소리보다 지나치게 크지 않게 줄임 (키우지는 않음)
                rms = float(np.sqrt(np.mean(clip ** 2))) if len(clip) else 0.0
                r["clip"] = (clip * min(1.0, cue.get("level", 3500) / max(rms, 1.0))).astype(np.int16)
                if cue.get("len"):
                    r["clip"] = r["clip"][: round(cue["len"] * SR)]
            if not r["main"]:
                missing.append(main)
            if cue.get("to"):
                r["to"] = self.page.evaluate("s => __rec.find(s)", _spec(cue["to"]))
                if not r["to"]:
                    missing.append(cue["to"])
            if cue.get("then"):
                r["then"] = [self.page.evaluate("s => __rec.find(s)", _spec(w["to"])) for w in cue["then"]]
                missing += [w["to"] for w, x in zip(cue["then"], r["then"]) if not x]
            out.append(r)
        if missing:
            raise LookupError(f"슬라이드 {n}: 화면에서 찾지 못한 대상 {missing}")
        self._goto(n + 1 if n == 1 else n - 1)               # 다른 장으로 나갔다가 녹화 때 다시 들어옴
        self._settle(0.6)
        return out

    def record(self, n, conf, sents, audio_dur, seed=0):
        cues = conf.get("cues", [])
        pre, post = conf.get("pre", 0.7), conf.get("post", 0.45)
        resolved = self.resolve(n, cues)
        pauses = cue_pauses(cues, sents, resolved)
        total = pre + audio_dur + sum(d for _, d in pauses) + post
        frames = math.ceil(total * FPS)
        tr = compile_cues(cues, sents, pre, total, resolved, self.pos, random.Random(seed * 7919 + n))
        if tr.late:
            print(f"  ! 슬라이드 {n}: 늦게 도착하는 동작 (시각, 늦은 초) {tr.late}")
        last = max([tr.free] + [e[0] for e in tr.events])
        if last + 0.3 > total:                                  # 마지막 동작이 끝날 때까지 장면을 조금 늘림
            total = last + 0.3
            frames = math.ceil(total * FPS)
        tmp = self.out / f"scene-{n:03d}.tmp.mp4"
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
             "-vf", "scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-r", str(FPS),
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(tmp)],
            stdin=subprocess.PIPE)
        events, ei, down, shots, last = tr.events, 0, False, 0, None
        self._goto(n)                                          # 장면 시작: 이 장으로 넘어옴
        for f in range(frames):
            t = f / FPS
            changed = f == 0
            x, y = tr.at(t)
            if abs(x - self.pos[0]) > 0.05 or abs(y - self.pos[1]) > 0.05:
                self.pos = (x, y)
                self.page.mouse.move(x, y)
                changed = True
            while ei < len(events) and events[ei][0] <= t:
                _, kind, arg = events[ei]
                ei += 1
                changed = True
                if kind == "down" and not down:
                    self.page.mouse.down()
                    down = True
                elif kind == "up" and down:
                    self.page.mouse.up()
                    down = False
                elif kind == "key":
                    self.page.keyboard.press(arg)
                elif kind == "frame":
                    self.page.evaluate("k => __rec.frame(k)", arg)
                elif kind == "clear":
                    self.page.evaluate("getSelection().removeAllRanges()")
            ms = round(1000 * (f + 1) / FPS) - round(1000 * f / FPS)
            busy = self._advance(ms, tr.kind_at(t))
            if changed or busy or last is None:
                last = base64.b64decode(self.cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": self.quality, "optimizeForSpeed": True})["data"])
                shots += 1
            ff.stdin.write(last)
        if down:
            self.page.mouse.up()
        self.page.evaluate("getSelection().removeAllRanges(); document.querySelectorAll('audio').forEach(a => { a.pause(); a.currentTime = 0 })")
        ff.stdin.close()
        if ff.wait() != 0:
            raise SystemExit("ffmpeg 실패")
        os.replace(tmp, self.out / f"scene-{n:03d}.mp4")
        self.sound = (pauses, tr.sounds)                      # 이 장면의 소리 트랙을 만들 때 씀
        return {"slide": n, "frames": frames, "shots": shots, "pre": pre, "dur": frames / FPS}


def decode_audio(src):
    """<audio>의 data URI를 SR · 모노 · 16비트 샘플로 풉니다 (wav · mp3 · ogg 모두 ffmpeg가 읽음)."""
    if not src or not src.startswith("data:"):
        raise LookupError("소리 예제는 data URI로 들어 있어야 합니다")
    raw = base64.b64decode(src.split(",", 1)[1])
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                       input=raw, capture_output=True)
    if r.returncode != 0:
        raise SystemExit("ffmpeg가 소리 예제를 읽지 못했습니다: " + r.stderr.decode(errors="replace")[:200])
    return np.frombuffer(r.stdout, dtype=np.int16)


def shifted(t, pauses, inclusive=True):
    """말이 멈춘 시간만큼 뒤로 민 시각 (pauses: [(말 기준 시각, 멈춘 초)])."""
    return t + sum(d for tp, d in pauses if tp < t or (inclusive and tp == t))


def scene_audio(wav, pre, frames, pauses=(), sounds=()):
    """장면 길이에 딱 맞는 소리: 앞뒤를 무음으로 채우고, 말을 멈춘 자리에 소리 예제를 섞습니다."""
    n = round(frames / FPS * SR)
    out = np.zeros(n, dtype=np.int32)
    cuts = sorted({0, len(wav), *(min(len(wav), round(tp * SR)) for tp, _ in pauses)})
    for a, b in zip(cuts, cuts[1:]):                      # 말을 멈춘 곳에서 잘라 뒤 조각을 밀어 넣음
        at = round((pre + shifted(a / SR, pauses)) * SR)
        seg = wav[a:b][: max(0, n - at)]
        out[at:at + len(seg)] += seg
    for t, clip in sounds:
        at = round(t * SR)
        seg = clip[: max(0, n - at)]
        out[at:at + len(seg)] += seg
    return np.clip(out, -32768, 32767).astype(np.int16)


def join(out, dest):
    out = Path(out)
    meta = json.loads((out / "scenes.json").read_text(encoding="utf-8"))
    scenes = [meta[k] for k in sorted(meta, key=int)]
    (out / "list.txt").write_text("".join(f"file 'scene-{s['slide']:03d}.mp4'\n" for s in scenes), encoding="utf-8")
    audio = np.concatenate([np.load(out / f"scene-{s['slide']:03d}.npy") for s in scenes])
    with wave.open(str(out / "audio.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(audio.tobytes())
    tmp = Path(dest).with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(out / "list.txt"),
                    "-i", str(out / "audio.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", str(tmp)], check=True)
    os.replace(tmp, dest)
    return sum(s["dur"] for s in scenes)


def main(argv=None):
    ap = argparse.ArgumentParser(description="덱을 넘기며 강의하는 영상을 만듭니다.")
    ap.add_argument("--deck")
    ap.add_argument("--script")
    ap.add_argument("--voice")
    ap.add_argument("--cues")
    ap.add_argument("--slides", type=mv.parse_ranges)
    ap.add_argument("--out", required=True)
    ap.add_argument("--join", help="장면들을 이어 이 파일로 저장")
    ap.add_argument("--times", action="store_true", help="문장 시각만 출력")
    ap.add_argument("--check", action="store_true", help="녹화하지 않고 동작표의 말(on)과 대상이 맞는지만 확인")
    ap.add_argument("--cursor", help="커서 그림 폴더 (cursor.json + PNG)")
    ap.add_argument("--rules", nargs="*", help="읽는 규칙 JSON (make_voice.py와 같은 것)")
    args = ap.parse_args(argv)
    out = Path(args.out)

    if args.deck or args.times or args.check:
        episode, slides = mv.parse_script(Path(args.script).read_text(encoding="utf-8"))
        cues = json.loads(Path(args.cues).read_text(encoding="utf-8")) if args.cues else {}
        extra = mv.load_rules(args.script, args.rules)
        todo = [(n, title, mv.pronounce(mv.speakable(p), extra), mv.speakable(p)) for n, title, p in slides if not args.slides or n in args.slides]
        rec = None if args.times else Recorder(args.deck, out, cursor=args.cursor)
        meta_path = out / "scenes.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        try:
            for n, title, text, raw_text in todo:
                if args.check:
                    conf = cues.get(str(n), {})
                    sents = [{"t": 0.0, "end": 1.0, "text": t, "raw": r} for t, r in zip(mv._sentences(text), mv._sentences(raw_text))]
                    for c in conf.get("cues", []):
                        for q in [c, *c.get("then", []), *([c["until"]] if "until" in c else [])]:
                            if q.get("s", 0) >= len(sents) or (q.get("on") and q["on"] not in sents[q.get("s", 0)]["text"] + sents[q.get("s", 0)]["raw"]):
                                print(f"[{n}] 말 없음: s{q.get('s')} 「{q.get('on')}」")
                    try:
                        rec.resolve(n, conf.get("cues", []))
                    except LookupError as e:
                        print(e)
                    continue
                wav_path = Path(args.voice) / f"{episode}-{n:03d}.wav"
                if not text or not wav_path.exists():
                    print(f"[{n}] 음성이 없어 건너뜁니다")
                    continue
                x, sr = read_wav(wav_path)
                assert sr == SR, f"샘플레이트 {sr}"
                sents, dur = align(x, sr, text)
                for st, r in zip(sents, mv._sentences(raw_text)):
                    st["raw"] = r
                if args.times:
                    print(f"\n[{n}] {title}  {dur:.1f}s")
                    for i, s in enumerate(sents):
                        print(f"  s{i} {s['t']:6.2f} ~ {s['end']:6.2f}  {s['text']}")
                    continue
                info = rec.record(n, cues.get(str(n), {}), sents, dur)
                np.save(out / f"scene-{n:03d}.npy", scene_audio(x, info["pre"], info["frames"], *rec.sound))
                meta[str(n)] = info
                meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
                print(f"[{n}] {title}: {info['dur']:.1f}s, {info['frames']}프레임 중 {info['shots']}장 촬영")
        finally:
            if rec:
                rec.close()
    if args.join:
        total = join(out, args.join)
        print(f"→ {args.join}  ({mv.fmt_time(total)})")


if __name__ == "__main__":
    main()
