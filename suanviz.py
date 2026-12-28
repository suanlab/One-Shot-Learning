"""suanviz: 한번에 끝내기 · One-Shot Learning 2027 공용 모션 그래픽 모듈

Colab과 Jupyter 셀 안에서 바로 재생되는 SVG·JavaScript 애니메이션을 만듭니다.
외부 라이브러리와 웹 글꼴을 쓰지 않으므로 오프라인에서도 동작합니다.

    import suanviz as sv
    sv.config(scale=1.2, autoplay=False)    # 녹화 모드: 크게, 멈춘 채 시작 (선택)

    sv.title_card(ep, title, stage, chapters)   # 편 표지
    sv.logo()                                   # SuanLab 로고
    sv.timeline(events)                         # 연표
    sv.loop(nodes, edges, steps)                # 순환 구조
    sv.pipeline(stages)                         # 왼쪽에서 오른쪽으로 흐르는 단계
    sv.stack(layers)                            # 위에서 아래로 내려가는 계층
    sv.sequence(boxes, links, flows)            # 구성 요소 사이의 메시지 흐름
    sv.bars(items)                              # 자라나는 막대 비교
    sv.cards(items)                             # 정보 카드
    sv.hash_compare(texts)                      # 해시 비교
    sv.agent_loop(), sv.mcp_a2a()               # 미리 만든 에이전트 그림

    sv.trace(code_or_func, *args)               # 코드를 한 줄씩 실행하며 변수·출력 보기
    sv.array(frames), sv.sort_demo(data), sv.search_demo(data, x)   # 배열·정렬·탐색
    sv.matmul(A, B), sv.heatmap(M)              # 행렬 곱셈, 값의 크기를 색으로
    sv.graph(nodes, edges, steps), sv.bfs(...), sv.dfs(...)          # 그래프·트리·탐색
    sv.network([4, 6, 3])                       # 신경망 순전파·역전파
    sv.tokens(pieces, ids), sv.attention(tokens, weights)            # 토큰화, 어텐션
    sv.quiz(questions), sv.compare(rows)        # 눌러서 푸는 퀴즈, 두 대상 비교
    sv.save_html(그림, "파일.html")             # 그림 하나를 웹 페이지 파일로 저장

항목의 키 이름은 모든 부품에서 같습니다.
    title(이름) · sub(짧은 부제) · desc(설명) · value(값) · value_text(값 표시) · note(작은 글씨)
예전 이름(t, s, p, h, k, v, n, vt)도 그대로 받습니다.

조작: 단계가 있는 그림은 ◀ ▶ 버튼, 멈춤·자동 진행, 처음부터, 단계 클릭으로 움직입니다.
그림을 한 번 클릭한 뒤에는 → 또는 스페이스(다음), ←(이전), Home(처음부터) 키도 씁니다.

Copyright © 2027 이수안 (Suan Lee), SuanLab. All rights reserved.
"""
from __future__ import annotations

import hashlib
import html
import json
import functools
import re
import uuid

from IPython.display import HTML

__version__ = "2027.19.2"

__all__ = ["BRAND", "config", "logo", "title_card", "timeline", "loop", "pipeline", "stack", "sequence",
           "bars", "cards", "hash_compare", "agent_loop", "mcp_a2a",
           "trace", "array", "sort_demo", "search_demo", "matmul", "heatmap", "graph", "bfs", "dfs",
           "network", "tokens", "attention", "quiz", "compare", "slides", "slide", "block", "chapter", "slide_css", "slide_html",
           "play", "terminal", "memory", "gitgraph", "cmem", "hashtable", "linked", "dptable", "gantt", "cpu", "encap", "btree", "testrun", "save_html"]

# 이수안컴퓨터연구소 채널 아트에서 뽑은 브랜드 색
BRAND = dict(sky="#427EF0", navy="#003096", purple="#6D319E", violet="#A842EA", yellow="#FCC000",
             gray="#A2A2A2", ink="#1A1F36", tint="#EEF4FE", line="#CFDDFB")
PALETTE = [BRAND["sky"], BRAND["navy"], BRAND["purple"], BRAND["violet"], BRAND["yellow"], "#7F8796"]

# 글꼴은 Noto Sans KR 하나로 통일합니다(구글 폰트에서 불러옴). 슬라이드 덱·Colab·검토본 어디서나 같은 모양으로 보이게.
FONT = "'Noto Sans KR','Apple SD Gothic Neo','Malgun Gothic','Noto Sans CJK KR',sans-serif"
FONT_CSS = "https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800;900&display=swap"
MONO = "ui-monospace,'SFMono-Regular',Menlo,Consolas,'D2Coding',monospace"

# ---------------------------------------------------------------- 설정

_CONFIG = dict(scale=1.0, autoplay=True, repeat=True)



def _josa(word, pair: str) -> str:
    """받침에 맞는 조사를 붙입니다. pair는 "을를" · "이가" · "은는" · "과와" (앞이 받침 있을 때)."""
    w = str(word).rstrip(")」』\"' ")
    c = w[-1:] or " "
    if c.isdigit():
        z = len(w) - len(w.rstrip("0"))
        has = z > 0 or c in "13678"
    elif "가" <= c <= "힣":
        has = (ord(c) - 0xAC00) % 28 != 0
    else:
        has = False
    return f"{word}{pair[0] if has else pair[1]}"

def config(*, scale: float | None = None, autoplay: bool | None = None, repeat: bool | None = None) -> dict:
    """노트북 전체의 기본값을 바꿉니다. 아무 인자 없이 부르면 지금 설정을 돌려줍니다.

    scale: 모든 그림의 크기 배율 (녹화할 때 1.2 ~ 1.4)
    autoplay: False면 그림이 멈춘 채 시작하고, ▶ 버튼이나 → 키로 직접 넘깁니다
    repeat: False면 마지막 단계에서 멈춥니다
    """
    for k, v in dict(scale=scale, autoplay=autoplay, repeat=repeat).items():
        if v is not None:
            _CONFIG[k] = v
    return dict(_CONFIG)


def _opt(value, key):
    return _CONFIG[key] if value is None else value


# ---------------------------------------------------------------- 공통 바탕

BASE_CSS = """
#{id}{--surface:#fff;--ink:#1A1F36;--ink2:#555d70;--ink3:#8a91a3;--rule:#d6dcea;--accent:#427EF0;--navy:#003096;
  --purple:#6D319E;--yellow:#FCC000;--tint:#EEF4FE;--ring:#CFDDFB;
  font-family:FONT;color:var(--ink);background:#F4F7FD;border-radius:12px;padding:14px;line-height:1.6;color-scheme:light;
  word-break:keep-all;max-width:1100px;outline:none}
#{id}:focus-visible{box-shadow:0 0 0 3px var(--ring)}
#{id} *{box-sizing:border-box}
#{id} .title{font-size:18px;font-weight:800;margin:2px 4px 10px;color:var(--navy)}
#{id} .panel{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:10px}
#{id} svg{width:100%;height:auto;display:block}
#{id} svg text{font-family:FONT;fill:var(--ink)}
#{id} .t2{fill:var(--ink2)} #{id} .t3{fill:var(--ink3)}
#{id} .btn{border:1px solid var(--navy);background:var(--navy);color:var(--surface);border-radius:6px;
  padding:5px 13px;font:700 13px FONT;cursor:pointer;min-height:32px}
#{id} .btn.ghost{background:#fff;color:var(--navy);border-color:var(--ring)}
#{id} .btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#{id} .bar{display:flex;gap:8px;flex-wrap:wrap;padding:4px 6px 6px;align-items:center}
#{id} .bar .hint{font-size:12px;color:var(--ink3);margin-left:4px}
#{id} .pulse{fill:var(--yellow);stroke:var(--navy);stroke-width:2.5;r:8px;filter:drop-shadow(0 0 5px rgba(252,192,0,.95))}
@keyframes svpop{0%{opacity:0;transform:scale(.72)}60%{opacity:1;transform:scale(1.05)}100%{opacity:1;transform:scale(1)}}
@keyframes svrise{0%{opacity:0;transform:translateY(16px) scale(.94)}60%{opacity:1;transform:translateY(-3px) scale(1.02)}100%{opacity:1;transform:none}}
#{id} .caption{min-height:3em;margin:4px 10px 6px;font-size:15px;font-weight:700}
#{id} .caption small{display:block;font-size:13.5px;font-weight:500;color:var(--ink2)}
#{id} .fb{margin:6px 4px;padding-left:22px;font-size:14px;color:var(--ink)}
#{id} .fb li{margin:3px 0}
#{id} .fb small{color:var(--ink2)}
#{id} .fb code{font-family:MONO;font-size:13px}
#{id}.js .fb{display:none}
#{id}:not(.js) .needjs{display:none}
""".replace("FONT", FONT).replace("MONO", MONO)

# 모든 부품의 스크립트 앞에 붙는 도구들.
# - 그림이 화면에서 사라지면(셀 재실행, 출력 지우기) 타이머를 모두 멈춥니다.
# - 「동작 줄이기」 설정이 켜져 있으면 움직임 없이 바로 보여 줍니다.
BASE_JS = """
root.classList.add('js');
// 글자를 끌어서 고른 뒤 손을 떼는 것은 「누르기」로 치지 않습니다 (고르기만 했는데 그 단계로 건너뛰던 문제)
let _dn=null;root.addEventListener('pointerdown',e=>{_dn=[e.clientX,e.clientY];},true);
root.addEventListener('click',e=>{if(_dn&&Math.hypot(e.clientX-_dn[0],e.clientY-_dn[1])>6)e.stopPropagation();},true);
const NS='http://www.w3.org/2000/svg';
const RM=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function S(tag,attrs,parent,text){const e=document.createElementNS(NS,tag);
  for(const k in attrs)e.setAttribute(k,attrs[k]);if(text!=null)e.textContent=text;if(parent)parent.appendChild(e);return e;}
function H(tag,attrs,parent,html){const e=document.createElement(tag);
  for(const k in attrs)e.setAttribute(k,attrs[k]);if(html!=null)e.innerHTML=html;if(parent)parent.appendChild(e);return e;}
const _T=new Set(),_I=new Set();
function alive(){if(root.isConnected)return true;_T.forEach(clearTimeout);_I.forEach(clearInterval);_T.clear();_I.clear();return false;}
function later(f,ms){const t=setTimeout(()=>{_T.delete(t);if(alive())f();},ms);_T.add(t);return t;}
function cancel(t){clearTimeout(t);_T.delete(t);}
function every(f,ms){const t=setInterval(()=>{if(alive())f();},ms);_I.add(t);return t;}
function stopEvery(t){clearInterval(t);_I.delete(t);}
function animate(ms,fn,done){if(RM||ms<=0){fn(1);if(done)done();return()=>{};}
  const t0=performance.now();let stop=false,t=null;
  (function f(){if(stop||!alive())return;const k=Math.min(1,(performance.now()-t0)/ms);fn(k);
    if(k<1)t=later(f,16);else if(done)done();})();return()=>{stop=true;if(t)cancel(t);};}
const AUTO=D.autoplay&&!RM;
// 단계가 있는 그림의 공통 조작: ◀ ▶, 멈춤·자동 진행, 처음부터, 키보드
function stepper(count,go,o){o=o||{};let cur=-1,timer=null;const tog=$('.toggle');
  const n=()=>typeof count==='function'?count():count;
  function show(i,how){cur=i;go(i,how||'jump');}
  function stop(){if(timer)stopEvery(timer);timer=null;if(tog)tog.textContent='자동 진행';}
  function next(){if(cur+1>=n()){if(D.repeat)show(o.wrap||0,'wrap');else stop();}else show(cur+1,'next');}
  function prev(){if(cur>0)show(cur-1,'jump');}
  function play(){stop();if(cur+1>=n()&&!D.repeat)show(0,'start');timer=every(next,D.interval);if(tog)tog.textContent='멈춤';}
  function restart(){stop();show(0,'start');if(AUTO)play();}
  if(tog)tog.addEventListener('click',()=>timer?stop():play());
  const b=(s,f)=>{const e=$(s);if(e)e.addEventListener('click',f);};
  b('.prev',()=>{stop();prev();});b('.next',()=>{stop();next();});b('.restart',restart);
  root.tabIndex=0;
  // 그림을 누른 뒤(초점이 그림에 있을 때) 키를 누르면 여기서 한 단계만 넘기고 슬라이드로는 전달하지 않습니다 (두 단계씩 넘어가던 문제).
  // 더 넘길 단계가 없으면 그대로 두어 슬라이드가 다음 장으로 넘어갑니다.
  root.addEventListener('keydown',e=>{if(e.target.tagName==='BUTTON'&&(e.key===' '||e.key==='Enter'))return;
    if((e.key==='ArrowRight'||e.key===' ')&&(cur+1<n()||D.repeat)){e.preventDefault();e.stopPropagation();stop();next();}
    else if(e.key==='ArrowLeft'&&cur>0){e.preventDefault();e.stopPropagation();stop();prev();}
    else if(e.key==='Home'){e.preventDefault();e.stopPropagation();restart();}});
  const api={show,stop,play,restart,next,prev,get cur(){return cur;},get n(){return n();}};root._svStep=api;
  later(()=>{show(0,'start');if(AUTO)play();else stop();},0);
  return api;}
// 한 번에 나타나는 그림(막대·카드·해시)의 공통 조작
function revealer(play,final){const btn=$('.restart');
  if(btn)btn.addEventListener('click',play);
  root.tabIndex=0;root.addEventListener('keydown',e=>{if(e.key===' '||e.key==='ArrowRight'){e.preventDefault();play();}});
  if(AUTO)later(play,0);else{final();if(btn)btn.textContent='재생';}}
// 폭이 바뀌면 다시 그립니다 (실제 픽셀 크기로 그려 글자가 작아지지 않게)
function onResize(el,f){let w=0;const ro=new ResizeObserver(()=>{if(!alive()){ro.disconnect();return;}
  const nw=Math.round(el.clientWidth);if(nw&&Math.abs(nw-w)>4){w=nw;f(nw);}});ro.observe(el);}
function fitText(t,maxw,fs,minfs){t.setAttribute('font-size',fs);let w=t.getComputedTextLength();
  if(w>maxw){const nf=Math.max(minfs,fs*maxw/w);t.setAttribute('font-size',nf.toFixed(1));w=t.getComputedTextLength();}
  return w;}
// 쇼츠와 같은 움직임에 쓰는 도구: 채널 색 · 가속 곡선 · 구간 보간 · 프레임 반복
const FX={C:{white:'#FFFFFF',navy:'#003096',ink:'#1A1F36',sky:'#427EF0',skyL:'#BFD3FB',purple:'#6D319E',yellow:'#FCC000',gray:'#A2A2A2',tint:'#EEF4FE',line:'#CFDDFB',soft:'#8a91a3'},
  E:{lin:x=>x,io:x=>x<.5?4*x*x*x:1-Math.pow(-2*x+2,3)/2,out:x=>1-Math.pow(1-x,3),in:x=>x*x*x,pop:x=>x<1?1-Math.pow(1-x,3)*Math.cos(x*7.5):1},
  clamp:(x,a=0,b=1)=>Math.max(a,Math.min(b,x)),lerp:(a,b,k)=>a+(b-a)*k,
  seg(t,a,b,e){return (e||FX.E.io)(FX.clamp((t-a)/(b-a)));},
  // 글자색은 style로 넣습니다 (바탕 CSS의 svg text{fill}이 속성보다 앞서기 때문)
  set(el,at){for(const k in at){if(k==='fill'&&el.tagName==='text')el.style.fill=at[k];else el.setAttribute(k,at[k]);}},
  text(at,parent,str){const e=S('text',at,parent,str);if(at.fill)e.style.fill=at.fill;return e;},
  // frame()이 true를 돌려주는 동안만 다시 그립니다 (멈춘 그림은 그리지 않음). kick()으로 다시 시작
  loop(frame){let raf=0;const f=()=>{raf=0;if(!root.isConnected)return;if(frame())raf=requestAnimationFrame(f);};
    return ()=>{if(!raf)raf=requestAnimationFrame(f);};},
  // 글을 폭에 맞게 줄바꿈: sizes 가운데 maxLines 안에 들어가는 가장 큰 글자 크기를 고릅니다
  wrap(t,str,maxw,sizes,maxLines,x,lh){let lines=[str],fs=sizes[0];
    for(const s of sizes){fs=s;t.setAttribute('font-size',s);lines=[];let cur='';
      for(const w of String(str).split(' ')){const test=cur?cur+' '+w:w;t.textContent=test;
        if(cur&&t.getComputedTextLength()>maxw){lines.push(cur);cur=w;}else cur=test;}
      lines.push(cur);if(lines.length<=maxLines)break;}
    t.textContent='';lines.slice(0,maxLines).forEach((l,i)=>S('tspan',{x,dy:i?fs*(lh||1.3):0},t,l));return {lines:Math.min(lines.length,maxLines),fs,fit:lines.length<=maxLines};}};
"""


def _e(s) -> str:
    return html.escape("" if s is None else str(s))


def _json(data) -> str:
    # 스크립트 안에 넣어도 HTML이 깨지지 않도록 < > & 를 유니코드 이스케이프로 바꿉니다
    s = json.dumps(data, ensure_ascii=False)
    return (s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _render(kind: str, css: str, body: str, js: str, data: dict, *, fallback: str = "",
            autoplay=None, repeat=None) -> HTML:
    uid = f"sv-{kind}-{uuid.uuid4().hex[:8]}"
    style = (BASE_CSS + css).replace("{id}", uid)
    data = dict(data, autoplay=bool(_opt(autoplay, "autoplay")), repeat=bool(_opt(repeat, "repeat")))
    scale = _CONFIG["scale"]
    zoom = f' style="zoom:{scale}"' if scale != 1 else ""
    script = (
        "(function(){\n"
        + f"const root=document.getElementById('{uid}');if(!root)return;\n"
        + f"const D={_json(data)};\n"
        + "const $=s=>root.querySelector(s), $$=s=>[...root.querySelectorAll(s)];\n"
        + BASE_JS + js + "\n})();"
    )
    fb = f'<ol class="fb">{fallback}</ol>' if fallback else ""
    font = f'<link rel="stylesheet" href="{FONT_CSS}">'
    # 글꼴 링크는 맨 뒤에: 슬라이드가 그림을 맞출 때 첫 요소(그림)를 기준으로 삼습니다
    return HTML(f'<div id="{uid}" class="sv"{zoom}>{body}{fb}</div><style>{style}</style><script>{script}</script>{font}')


def _title(title) -> str:
    return f'<div class="title">{_e(title)}</div>' if title else ""


def _controls(stepper: bool = True) -> str:
    if not stepper:
        return '<div class="bar needjs"><button class="btn ghost restart" type="button">다시 재생</button></div>'
    return ('<div class="bar needjs">'
            '<button class="btn ghost prev" type="button" aria-label="이전 단계">◀</button>'
            '<button class="btn ghost next" type="button" aria-label="다음 단계">▶</button>'
            '<button class="btn ghost toggle" type="button">멈춤</button>'
            '<button class="btn ghost restart" type="button">처음부터</button>'
            '<span class="hint">← → 키로도 넘깁니다</span></div>')


# 예전 키 이름 → 새 키 이름
_ALIAS = dict(t="title", s="sub", p="desc", h="title", k="title", v="value", n="desc", vt="value_text")


def _norm(d: dict, *, keep: tuple = ()) -> dict:
    """항목 dict의 키를 새 이름으로 맞춥니다. keep에 든 키는 바꾸지 않습니다 (예: 노드의 h는 높이)."""
    out = {}
    for k, v in d.items():
        out[k if k in keep else _ALIAS.get(k, k)] = v
    return out


# ---------------------------------------------------------------- 아이콘 (icon)
# 24 × 24 격자에 선(stroke)으로 그린 단순한 아이콘입니다. 이 파일에서 직접 그렸습니다.
# 그림의 단계 · 카드 · 상자에 icon="이름"으로 붙입니다. 이름 목록은 sv.ICONS.keys()

def _f(extra=""):  # 문서 모양 바탕
    return '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>' + extra


def _u(x=12, extra=""):  # 사람 모양 바탕
    return (f'<circle cx="{x}" cy="8" r="4"/><path d="M{x - 8} 21c0-4 3.6-7 8-7s8 3 8 7"/>' + extra)


ICONS = {
    "search": '<circle cx="11" cy="11" r="7"/><path d="M16.5 16.5 21 21"/>',
    "login": '<path d="M14 4h4a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-4"/><path d="M3 12h11"/><path d="m10 8 4 4-4 4"/>',
    "key": '<circle cx="7.5" cy="15.5" r="4.5"/><path d="M10.7 12.3 20 3"/><path d="m15.5 7.5 3 3"/><path d="m18 5 2 2"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "eraser": '<path d="M3.5 15.5 13 6l5 5-7.5 7.5H6z"/><path d="m8.5 10.5 5 5"/><path d="M12 21h9"/>',
    "eye": '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "eye-off": '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/><path d="M3 3l18 18"/>',
    "file": _f(),
    "file-check": _f('<path d="m9 15 2 2 4-4"/>'),
    "file-text": _f('<path d="M9 9h2"/><path d="M9 13h6"/><path d="M9 17h6"/>'),
    "file-lock": _f('<rect x="8.5" y="14" width="7" height="5" rx="1"/><path d="M10 14v-1.5a2 2 0 0 1 4 0V14"/>'),
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "layers": '<path d="M12 3 2 8l10 5 10-5z"/><path d="m2 12.5 10 5 10-5"/><path d="m2 17 10 5 10-5"/>',
    "ban": '<circle cx="12" cy="12" r="9"/><path d="m5.6 5.6 12.8 12.8"/>',
    "door": '<path d="M5 21V4a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v17"/><path d="M3 21h18"/><path d="M15 12h.01"/>',
    "ruler": '<path d="M3 17 17 3l4 4L7 21z"/><path d="m7.5 12.5 2 2"/><path d="m10.5 9.5 2 2"/><path d="m13.5 6.5 2 2"/>',
    "list-check": '<path d="M11 6h10"/><path d="M11 12h10"/><path d="M11 18h10"/><path d="m3 6 1.5 1.5L7 5"/>'
                  '<path d="m3 12 1.5 1.5L7 11"/><path d="m3 18 1.5 1.5L7 17"/>',
    "safe": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="12" cy="12" r="4"/><path d="M12 8v1.5"/>'
            '<path d="M12 14.5V16"/><path d="M8 12h1.5"/><path d="M14.5 12H16"/>',
    "phone": '<rect x="7" y="2" width="10" height="20" rx="2"/><path d="M11 18h2"/>',
    "server": '<rect x="3" y="3" width="18" height="7" rx="2"/><rect x="3" y="14" width="18" height="7" rx="2"/>'
              '<path d="M7 6.5h.01"/><path d="M7 17.5h.01"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
                '<path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "hash": '<path d="M4 9h16"/><path d="M4 15h16"/><path d="M10 3 8 21"/><path d="m16 3-2 18"/>',
    "timer": '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 2.5"/><path d="M10 2h4"/>',
    "trash": '<path d="M3 6h18"/><path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/>'
             '<path d="m5 6 1 14a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2l1-14"/><path d="M10 11v6"/><path d="M14 11v6"/>',
    "wrench": '<path d="M15 3a5 5 0 0 0-4.6 6.9L3 17.3V21h3.7l7.4-7.4A5 5 0 0 0 21 9l-3 3-3-1-1-3z"/>',
    "user": _u(),
    "user-check": _u(9, '<path d="m16 11 2 2 4-4"/>').replace("M1 21", "M1 21"),
    "user-x": _u(9, '<path d="m17 8 4 4"/><path d="m21 8-4 4"/>'),
    "landmark": '<path d="M3 21h18"/><path d="M5 18v-7"/><path d="M9.5 18v-7"/><path d="M14.5 18v-7"/><path d="M19 18v-7"/>'
                '<path d="M3 9 12 3l9 6z"/>',
    "building": '<rect x="5" y="3" width="14" height="18" rx="1"/><path d="M9 7h1"/><path d="M14 7h1"/><path d="M9 11h1"/>'
                '<path d="M14 11h1"/><path d="M9 15h1"/><path d="M14 15h1"/><path d="M10 21v-3h4v3"/>',
    "certificate": '<path d="M12 16H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v6"/><path d="M7 7h10"/><path d="M7 11h5"/>'
                   '<circle cx="17" cy="15" r="3"/><path d="m15.5 17.6-.5 4.4 2-1 2 1-.5-4.4"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "unlock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 7.8-1.2"/>',
    "type": '<path d="M4 7V5h16v2"/><path d="M12 5v14"/><path d="M9 19h6"/>',
    "gear": '<circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2.5"/><path d="M12 2v4"/><path d="M12 18v4"/>'
            '<path d="M2 12h4"/><path d="M18 12h4"/><path d="m4.9 4.9 2.8 2.8"/><path d="m16.3 16.3 2.8 2.8"/>'
            '<path d="m4.9 19.1 2.8-2.8"/><path d="m16.3 7.7 2.8-2.8"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "clipboard": '<rect x="5" y="4" width="14" height="18" rx="2"/><rect x="9" y="2" width="6" height="4" rx="1"/>'
                 '<path d="M9 12h6"/><path d="M9 16h4"/>',
    "bell": '<path d="M6 16v-5a6 6 0 0 1 12 0v5l2 2H4z"/><path d="M10 21h4"/>',
    "shield": '<path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/>',
    "shield-check": '<path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "restore": '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "browser": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18"/><path d="M6.5 6.5h.01"/><path d="M9.5 6.5h.01"/>',
    "app": '<rect x="3" y="3" width="7.5" height="7.5" rx="1.5"/><rect x="13.5" y="3" width="7.5" height="7.5" rx="1.5"/>'
           '<rect x="3" y="13.5" width="7.5" height="7.5" rx="1.5"/><rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1.5"/>',
    "id-card": '<rect x="2" y="5" width="20" height="14" rx="2"/><circle cx="8" cy="11" r="2"/>'
               '<path d="M5 16c.5-1.4 1.6-2 3-2s2.5.6 3 2"/><path d="M14 10h5"/><path d="M14 14h4"/>',
    "skull": '<path d="M12 3a8 8 0 0 0-8 8c0 2.6 1.2 4.3 3 5.5V20h10v-3.5c1.8-1.2 3-2.9 3-5.5a8 8 0 0 0-8-8z"/>'
             '<circle cx="9" cy="11" r="1.5"/><circle cx="15" cy="11" r="1.5"/><path d="M10 20v-2"/><path d="M14 20v-2"/>',
    "gift": '<rect x="3" y="8" width="18" height="4" rx="1"/><path d="M5 12v8a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-8"/>'
            '<path d="M12 8v13"/><path d="M12 8c-1.5-3-5-4-5.5-1.5S9 8 12 8c3 0 5.5.5 5-1.5S13.5 5 12 8"/>',
    "bot": '<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 8V4"/><path d="M12 4h.01"/><path d="M9 13v1.5"/>'
           '<path d="M15 13v1.5"/><path d="M2 13v3"/><path d="M22 13v3"/>',
    "mail": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m3 7 9 6 9-6"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><path d="M12 3a14 14 0 0 1 0 18a14 14 0 0 1 0-18"/>',
}


ICONS.update({
    # 하드웨어
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="1.5"/><rect x="9.5" y="9.5" width="5" height="5"/>'
           '<path d="M9 2v4"/><path d="M15 2v4"/><path d="M9 18v4"/><path d="M15 18v4"/><path d="M2 9h4"/><path d="M2 15h4"/>'
           '<path d="M18 9h4"/><path d="M18 15h4"/>',
    "memory": '<rect x="2" y="7" width="20" height="9" rx="1"/><path d="M6 10.5v2"/><path d="M10 10.5v2"/><path d="M14 10.5v2"/>'
              '<path d="M18 10.5v2"/><path d="M5 16v3"/><path d="M9 16v3"/><path d="M15 16v3"/><path d="M19 16v3"/>',
    "hdd": '<rect x="3" y="13" width="18" height="7" rx="2"/><path d="M5.5 13 8 5h8l2.5 8"/><path d="M7 16.5h.01"/><path d="M11 16.5h6"/>',
    "gpu": '<rect x="2" y="6" width="20" height="11" rx="1.5"/><circle cx="8" cy="11.5" r="3"/><circle cx="16" cy="11.5" r="3"/>'
           '<path d="M5 17v3"/><path d="M9 17v3"/><path d="M13 17v3"/>',
    "board": '<rect x="3" y="3" width="18" height="18" rx="2"/><rect x="6.5" y="6.5" width="6" height="6" rx="1"/>'
             '<path d="M15.5 7h2"/><path d="M15.5 10h2"/><path d="M7 16h10"/><path d="M7 18.5h6"/>',
    "monitor": '<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8"/><path d="M12 17v4"/>',
    "laptop": '<rect x="4" y="4" width="16" height="11" rx="1.5"/><path d="M2 19h20l-2-4H4z"/>',
    "keyboard": '<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h.01"/><path d="M10 10h.01"/><path d="M14 10h.01"/>'
                '<path d="M18 10h.01"/><path d="M8 14h8"/>',
    "pointer": '<path d="M5 3l14 7-6 2-2 6z"/><path d="m13 12 6 6"/>',
    "mic": '<rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v4"/>',
    "plug": '<path d="M9 2v6"/><path d="M15 2v6"/><path d="M6 8h12v4a6 6 0 0 1-12 0z"/><path d="M12 18v4"/>',
    "router": '<rect x="2" y="13" width="20" height="8" rx="2"/><path d="M6 17h.01"/><path d="M10 17h.01"/><path d="M12 13V9"/>'
              '<path d="M8.5 6.5a5 5 0 0 1 7 0"/><path d="M6 4a8.5 8.5 0 0 1 12 0"/>',
    "wifi": '<path d="M2 8.5a15 15 0 0 1 20 0"/><path d="M5 12a10.5 10.5 0 0 1 14 0"/><path d="M8.5 15.5a5 5 0 0 1 7 0"/><path d="M12 19h.01"/>',
    "switch": '<rect x="2" y="7" width="20" height="10" rx="2"/><path d="M6 12h.01"/><path d="M9.5 12h.01"/><path d="M13 12h.01"/>'
              '<path d="M16.5 12h.01"/><path d="M6 7V4"/><path d="M18 7V4"/>',
    "circuit": '<rect x="8" y="8" width="8" height="8" rx="1"/><path d="M3 6h3a2 2 0 0 1 2 2"/><path d="M3 18h3a2 2 0 0 0 2-2"/>'
               '<path d="M16 12h5"/><circle cx="3" cy="6" r=".8"/><circle cx="3" cy="18" r=".8"/>',
    "save": '<path d="M5 3h11l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7 3v5h8V3"/><rect x="7" y="13" width="10" height="8"/>',
    # 파일 · 코드
    "folder": '<path d="M3 6a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "folder-plus": '<path d="M3 6a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
                   '<path d="M12 10.5v6"/><path d="M9 13.5h6"/>',
    "file-code": _f('<path d="m10 12-2 2.5 2 2.5"/><path d="m14 12 2 2.5-2 2.5"/>'),
    "copy": '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/>',
    "code": '<path d="m8 6-6 6 6 6"/><path d="m16 6 6 6-6 6"/>',
    "braces": '<path d="M8 3H7a2 2 0 0 0-2 2v4a2 2 0 0 1-2 2v1a2 2 0 0 1 2 2v5a2 2 0 0 0 2 2h1"/>'
              '<path d="M16 3h1a2 2 0 0 1 2 2v4a2 2 0 0 0 2 2v1a2 2 0 0 0-2 2v5a2 2 0 0 1-2 2h-1"/>',
    "terminal": '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="m6 9 3 3-3 3"/><path d="M12 15h5"/>',
    "list": '<path d="M9 6h12"/><path d="M9 12h12"/><path d="M9 18h12"/><path d="M4 6h.01"/><path d="M4 12h.01"/><path d="M4 18h.01"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18"/><path d="M3 15h18"/><path d="M9 4v16"/>',
    "columns": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/><path d="M15 4v16"/>',
    "book": '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/><path d="M8 7h8"/>',
    "pen": '<path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/><path d="m14.5 5.5 3 3"/>',
    "brush": '<path d="M18 2 9.5 10.5"/><path d="m21 5-8.5 8.5"/><path d="M9 11c-3 0-4 2-4 4 0 1.5-1 2.5-3 3 4 3 10 2 10-3z"/>',
    "palette": '<path d="M12 3a9 9 0 0 0 0 18c1.1 0 1.7-.9 1.4-1.8-.4-1.3.4-2.7 1.8-2.7H17a4 4 0 0 0 4-4c0-5-4-9.5-9-9.5z"/>'
               '<circle cx="7.5" cy="11" r="1"/><circle cx="10" cy="7" r="1"/><circle cx="15" cy="7.5" r="1"/>',
    "layout": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M9 9v12"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>',
    "type-cursor": '<path d="M4 7V5h12v2"/><path d="M10 5v14"/><path d="M7 19h6"/><path d="M19 9v10"/>',
    # 흐름 · 동작
    "play": '<circle cx="12" cy="12" r="9"/><path d="m10 8.5 5.5 3.5-5.5 3.5z"/>',
    "download": '<path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>',
    "upload": '<path d="M12 15V3"/><path d="m7 8 5-5 5 5"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>',
    "send": '<path d="M22 2 11 13"/><path d="M22 2 15 22l-4-9-9-4z"/>',
    "refresh": '<path d="M21 12a9 9 0 0 1-15.5 6.2L3 16"/><path d="M3 12a9 9 0 0 1 15.5-6.2L21 8"/><path d="M21 3v5h-5"/><path d="M3 21v-5h5"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-4"/>',
    "arrow-left": '<path d="M19 12H5"/><path d="m11 18-6-6 6-6"/>',
    "move": '<path d="M5 12h14"/><path d="m15 8 4 4-4 4"/><path d="M5 6v12"/>',
    "shuffle": '<path d="M2 6h4c4 0 8 12 12 12h4"/><path d="M2 18h4c4 0 8-12 12-12h4"/><path d="m19 3 3 3-3 3"/><path d="m19 15 3 3-3 3"/>',
    "split": '<path d="M4 12h6"/><path d="M10 12c3 0 4-6 8-6h3"/><path d="M10 12c3 0 4 6 8 6h3"/><path d="m18 3 3 3-3 3"/><path d="m18 15 3 3-3 3"/>',
    "filter": '<path d="M3 4h18l-7 8.5V19l-4 2v-8.5z"/>',
    "sort": '<path d="M3 6h11"/><path d="M3 12h8"/><path d="M3 18h5"/><path d="M18 5v14"/><path d="m15 16 3 3 3-3"/>',
    "scissors": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M8.1 8.1 20 20"/><path d="M8.1 15.9 20 4"/>',
    "link": '<path d="M10 14a4 4 0 0 0 5.7 0l3.6-3.6a4 4 0 0 0-5.7-5.7L12 6.3"/><path d="M14 10a4 4 0 0 0-5.7 0l-3.6 3.6a4 4 0 0 0 5.7 5.7l1.6-1.6"/>',
    "plus": '<circle cx="12" cy="12" r="9"/><path d="M12 8v8"/><path d="M8 12h8"/>',
    "more": '<circle cx="5" cy="12" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="19" cy="12" r="1.5"/>',
    "zap": '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
    "sparkles": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
    "rocket": '<path d="M5 15c-1.5 1.3-2 5-2 5s3.7-.5 5-2c.7-.8.7-2.1-.1-2.9a2.2 2.2 0 0 0-2.9-.1z"/>'
              '<path d="M12 15 9 12a22 22 0 0 1 2-4A13 13 0 0 1 22 2c0 2.7-.8 7.5-6 11a22 22 0 0 1-4 2z"/><path d="M9 12H4s.6-3 2-4c1.6-1 5 0 5 0"/>'
              '<path d="M12 15v5s3-.6 4-2c1-1.6 0-5 0-5"/>',
    "gauge": '<path d="M4 18a9 9 0 1 1 16 0"/><path d="m12 14 4-5"/><circle cx="12" cy="14" r="1.2"/>',
    "trending-up": '<path d="m3 17 6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M8 17v-5"/><path d="M13 17V8"/><path d="M18 17v-9"/>',
    "pie": '<path d="M21 12A9 9 0 1 1 12 3v9z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15z"/>',
    # 개발 · git
    "git-branch": '<circle cx="6" cy="5" r="2.5"/><circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="7" r="2.5"/>'
                  '<path d="M6 7.5v9"/><path d="M18 9.5c0 4-6 3-11 6.5"/>',
    "git-commit": '<circle cx="12" cy="12" r="3.5"/><path d="M2 12h6.5"/><path d="M15.5 12H22"/>',
    "git-merge": '<circle cx="6" cy="5" r="2.5"/><circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="15" r="2.5"/>'
                 '<path d="M6 7.5v9"/><path d="M6.5 8c1 4 5 7 9 7"/>',
    "git-pr": '<circle cx="6" cy="5" r="2.5"/><circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="19" r="2.5"/>'
              '<path d="M6 7.5v9"/><path d="M18 16.5V9a3 3 0 0 0-3-3h-4"/><path d="m13 3-3 3 3 3"/>',
    "issue": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="2"/>',
    "package": '<path d="M12 2 3 7v10l9 5 9-5V7z"/><path d="m3 7 9 5 9-5"/><path d="M12 12v10"/>',
    "archive": '<rect x="2" y="3" width="20" height="5" rx="1"/><path d="M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8"/><path d="M10 12h4"/>',
    "tag": '<path d="M3 12V4a1 1 0 0 1 1-1h8l9 9-9 9z"/><circle cx="7.5" cy="7.5" r="1.5"/>',
    "bug": '<rect x="7" y="7" width="10" height="14" rx="5"/><path d="M9 7V5a3 3 0 0 1 6 0v2"/><path d="M3 11h4"/><path d="M17 11h4"/>'
           '<path d="M3 17h4"/><path d="M17 17h4"/><path d="M12 11v10"/>',
    # 사람 · 세상
    "users": '<circle cx="9" cy="8" r="4"/><path d="M2 21c0-4 3-7 7-7s7 3 7 7"/><path d="M16 4a4 4 0 0 1 0 8"/><path d="M18.5 14c2 .8 3.5 3.5 3.5 7"/>',
    "cloud": '<path d="M7 19a5 5 0 0 1-.7-9.9A7 7 0 0 1 19.5 10 4.5 4.5 0 0 1 18 19z"/>',
    "map": '<path d="M9 4 3 6.5v14L9 18l6 2.5 6-2.5V4l-6 2.5z"/><path d="M9 4v14"/><path d="M15 6.5v14"/>',
    "map-pin": '<path d="M12 22s7-6.5 7-12a7 7 0 0 0-14 0c0 5.5 7 12 7 12z"/><circle cx="12" cy="10" r="2.5"/>',
    "calendar": '<rect x="3" y="4" width="18" height="17" rx="2"/><path d="M3 9h18"/><path d="M8 2v4"/><path d="M16 2v4"/>'
                '<path d="M7.5 13h.01"/><path d="M12 13h.01"/><path d="M16.5 13h.01"/><path d="M7.5 17h.01"/><path d="M12 17h.01"/>',
    "star": '<path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1 6.2L12 17.3 6.5 20.2l1-6.2L3 9.6l6.2-.9z"/>',
    "flag": '<path d="M5 21V4"/><path d="M5 4h11l-2 4 2 4H5"/>',
    "trophy": '<path d="M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M7 6H4a3 3 0 0 0 3 4"/><path d="M17 6h3a3 3 0 0 1-3 4"/>'
              '<path d="M12 14v4"/><path d="M8 21h8"/><path d="M9.5 18h5"/>',
    "briefcase": '<rect x="2" y="7" width="20" height="14" rx="2"/><path d="M8 7V5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M2 13h20"/>',
    "lightbulb": '<path d="M9 18h6"/><path d="M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.3 1 2.1h5c0-.8.4-1.6 1-2.1A6 6 0 0 0 12 3z"/>',
    "calculator": '<rect x="5" y="2" width="14" height="20" rx="2"/><rect x="8" y="5" width="8" height="4" rx=".5"/>'
                  '<path d="M8.5 13h.01"/><path d="M12 13h.01"/><path d="M15.5 13h.01"/><path d="M8.5 17h.01"/><path d="M12 17h.01"/><path d="M15.5 17h.01"/>',
    "dice": '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M8 8h.01"/><path d="M16 8h.01"/><path d="M12 12h.01"/>'
            '<path d="M8 16h.01"/><path d="M16 16h.01"/>',
    "gamepad": '<path d="M6 8h12a4 4 0 0 1 4 4v2a3 3 0 0 1-5.4 1.8L15 14H9l-1.6 1.8A3 3 0 0 1 2 14v-2a4 4 0 0 1 4-4z"/>'
               '<path d="M7 11v2.5"/><path d="M5.75 12.25h2.5"/><path d="M16 11.5h.01"/><path d="M18 13h.01"/>',
    "music": '<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>',
    "cart": '<path d="M2 3h3l2.5 12h11L21 7H6"/><circle cx="9" cy="20" r="1.5"/><circle cx="17" cy="20" r="1.5"/>',
    "flask": '<path d="M9 3h6"/><path d="M10 3v6L4.5 18.5A2 2 0 0 0 6.3 21.5h11.4a2 2 0 0 0 1.8-3L14 9V3"/><path d="M7 15h10"/>',
    "dna": '<path d="M7 3c0 6 10 6 10 12v6"/><path d="M17 3c0 6-10 6-10 12v6"/><path d="M8.5 7h7"/><path d="M8.5 17h7"/>',
    "waves": '<path d="M2 7c2-1.5 3-1.5 5 0s3 1.5 5 0 3-1.5 5 0 3 1.5 5 0"/><path d="M2 12c2-1.5 3-1.5 5 0s3 1.5 5 0 3-1.5 5 0 3 1.5 5 0"/>'
             '<path d="M2 17c2-1.5 3-1.5 5 0s3 1.5 5 0 3-1.5 5 0 3 1.5 5 0"/>',
    "warehouse": '<path d="M2 21V9l10-6 10 6v12"/><path d="M6 21v-9h12v9"/><path d="M6 15h12"/><path d="M6 18h12"/>',
    "alert": '<path d="M10.3 4 2.5 18a2 2 0 0 0 1.7 3h15.6a2 2 0 0 0 1.7-3L13.7 4a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "box": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M10 13h4"/>',
    # 자료 구조
    "array": '<rect x="2" y="8" width="20" height="8" rx="1"/><path d="M7 8v8"/><path d="M12 8v8"/><path d="M17 8v8"/>',
    "tree": '<rect x="9" y="2" width="6" height="5" rx="1"/><rect x="2" y="17" width="6" height="5" rx="1"/><rect x="16" y="17" width="6" height="5" rx="1"/>'
            '<path d="M12 7v5"/><path d="M5 17v-2.5a2.5 2.5 0 0 1 2.5-2.5h9a2.5 2.5 0 0 1 2.5 2.5V17"/>',
    "network": '<circle cx="5" cy="6" r="2.5"/><circle cx="19" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><circle cx="19" cy="17" r="2"/>'
               '<path d="M7.5 6h9"/><path d="m6.3 8.2 4.4 7.6"/><path d="m17.7 8.2-4.4 7.6"/><path d="M19 8.5V15"/>',
    "pyramid": '<path d="M12 3 2 20h20z"/><path d="M6 13h12"/><path d="M9.5 7.5h5"/>',
})

def _icon(name) -> str:
    """아이콘 이름 → 그림 안에 넣을 SVG 조각 (24 × 24 격자). 이름이 없으면 빈 글자."""
    if not name:
        return ""
    if name not in ICONS:
        raise ValueError(f"아이콘 '{name}'이 없습니다. 쓸 수 있는 이름: {', '.join(sorted(ICONS))}")
    return ICONS[name]


def _icon_html(name, size: int = 22, cls: str = "svi") -> str:
    """HTML 안에 넣는 아이콘 (글자색을 따라갑니다)."""
    if not name:
        return ""
    return (f'<svg class="{cls}" viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_icon(name)}</svg>')


def icon(name: str, size: int = 32) -> HTML:
    """아이콘 하나를 그려 봅니다. sv.icon("lock")"""
    return HTML(_icon_html(name, size))


def _li(title, desc="", extra="") -> str:
    return f"<li><b>{_e(title)}</b>{extra}" + (f" <small>{_e(desc)}</small>" if desc else "") + "</li>"


# ---------------------------------------------------------------- 로고와 편 표지

def _logo_svg(size: int = 160, cls: str = "lg") -> str:
    """육각형 위를 지나는 S 모양의 SuanLab 로고를 SVG 문자열로 돌려줍니다."""
    c, R = 100, 76
    h = R * 0.8660
    P = dict(R=(c + R, c), TR=(c + R / 2, c - h), TL=(c - R / 2, c - h), L=(c - R, c),
             BL=(c - R / 2, c + h), BR=(c + R / 2, c + h), C=(c, c))
    f = lambda k: f"{P[k][0]:.1f},{P[k][1]:.1f}"
    dashed = ["TR R", "TL L", "L BL", "C TR", "C L", "C BL", "C BR"]
    d = "".join(f'<line class="dz" x1="{P[a][0]:.1f}" y1="{P[a][1]:.1f}" x2="{P[b][0]:.1f}" y2="{P[b][1]:.1f}"/>'
                for a, b in (x.split() for x in dashed))
    path = f'<path class="sp" d="M{f("TR")} L{f("TL")} L{f("C")} L{f("R")} L{f("BR")} L{f("BL")}"/>'
    nodes = "".join(f'<circle class="nd" cx="{P[k][0]:.1f}" cy="{P[k][1]:.1f}" r="11"/>'
                    for k in ["TR", "TL", "C", "R", "BR", "BL"])
    gray = f'<circle class="ng" cx="{P["L"][0]:.1f}" cy="{P["L"][1]:.1f}" r="11"/>'
    return (f'<svg class="{cls}" viewBox="0 0 200 200" style="width:{size}px;height:{size}px" '
            f'role="img" aria-label="SuanLab 로고"><g class="dzg">{d}</g>{gray}{path}{nodes}</svg>')


LOGO_CSS = """
#{id} .lg .dz{stroke:#A2A2A2;stroke-width:6;stroke-dasharray:7 7;stroke-linecap:round}
#{id} .lg .sp{fill:none;stroke:#003096;stroke-width:13;stroke-linejoin:round;stroke-linecap:round}
#{id} .lg .nd{fill:#fff;stroke:#003096;stroke-width:7}
#{id} .lg .ng{fill:#fff;stroke:#A2A2A2;stroke-width:6}
"""


def logo(size: int = 160) -> HTML:
    """SuanLab 로고를 그립니다."""
    return _render("logo", LOGO_CSS + "#{id}{background:transparent;padding:0}", _logo_svg(size), "", {})


TITLE_CSS = LOGO_CSS + """
#{id}{background:#fff;padding:0;overflow:hidden;position:relative;border:1px solid #E3E9F6;border-radius:16px}
#{id} .bg{position:absolute;inset:0;width:100%;height:100%}
#{id} .bg text{font:700 14px MONO;fill:#EDF1F9}
#{id} .bg text.k1{fill:#BFD3FB}#{id} .bg text.k2{fill:#D9C6EC}#{id} .bg text.k3{fill:#FFE38A}
#{id} .fade{position:absolute;inset:0;background:radial-gradient(ellipse 70% 90% at 42% 50%,rgba(255,255,255,.96) 45%,rgba(255,255,255,.55) 80%,rgba(255,255,255,0))}
#{id} .inner{position:relative;display:grid;grid-template-columns:auto 1fr;gap:30px;align-items:center;padding:30px 34px 34px}
@media (max-width:640px){#{id} .inner{grid-template-columns:1fr;gap:12px;padding:22px 20px 28px}
  #{id} .lgbox svg{width:90px!important;height:90px!important}#{id} .ttl{font-size:28px}#{id} .ep{font-size:24px}}
#{id} .brand{font-size:16.5px;font-weight:800;letter-spacing:.01em}
#{id} .brand a{text-decoration:none}
#{id} .brand .sl{color:#003096}#{id} .brand .dot{color:#A2A2A2;margin:0 6px}
#{id} .k-sky{color:#427EF0}#{id} .k-navy{color:#003096}#{id} .k-purple{color:#6D319E}
#{id} .row{display:flex;align-items:center;gap:14px;margin-top:14px;flex-wrap:wrap}
#{id} .ep{background:#003096;color:#fff;font-size:30px;font-weight:900;border-radius:12px;padding:4px 16px 6px;line-height:1.2;
  box-shadow:5px 5px 0 #FCC000}
#{id} .ttl{font-size:38px;font-weight:900;line-height:1.2;color:#003096;letter-spacing:-.01em}
#{id} .sub{font-size:15.5px;color:#555d70;margin-top:10px}
#{id} .sub b{color:#6D319E}
#{id} .chips{display:flex;flex-wrap:wrap;gap:7px;margin-top:16px}
#{id} .chip{border:1px solid #CFDDFB;border-radius:999px;padding:3px 12px;font-size:12.5px;font-weight:700;color:#003096;background:#EEF4FE}
#{id} .stripe{position:absolute;left:0;right:0;bottom:0;height:7px;display:grid;grid-template-columns:1fr 1fr 1fr}
#{id} .stripe i{display:block}
#{id} .bar{position:absolute;right:16px;top:14px;padding:0}
#{id}.js .rise{opacity:0;transform:translateY(12px);transition:opacity .6s,transform .6s}
#{id}.js .rise.in{opacity:1;transform:none}
#{id} .lg .nd,#{id} .lg .ng{transform-box:fill-box;transform-origin:center;transition:transform .35s cubic-bezier(.3,1.6,.6,1)}
#{id} .lg .dzg{transition:opacity .8s}#{id}.js .lg.pre .dzg{opacity:0}
""".replace("MONO", MONO)

TITLE_JS = """
const lg=$('.lg'),sp=lg.querySelector('.sp'),L=sp.getTotalLength(),dots=[...lg.querySelectorAll('.ng,.nd')];
let flip=null,timers=[],stopA=()=>{},cellsT=[];
if(!RM){const bg=S('svg',{class:'bg',viewBox:'0 0 1100 340',preserveAspectRatio:'xMidYMid slice','aria-hidden':'true'});
  root.insertBefore(bg,root.firstChild);root.insertBefore(H('div',{class:'fade'}),bg.nextSibling);
  for(let r=0;r<14;r++)for(let c=0;c<48;c++)cellsT.push(S('text',{x:8+c*23,y:20+r*24},bg,Math.random()<.5?'0':'1'));}
function tick(){for(let k=0;k<16;k++){const t=cellsT[Math.floor(Math.random()*cellsT.length)];
  t.textContent=t.textContent==='0'?'1':'0';const q=Math.random();t.setAttribute('class',q<.12?'k1':q<.2?'k2':q<.25?'k3':'');}}
function final(){$$('.rise').forEach(e=>e.classList.add('in'));lg.classList.remove('pre');
  sp.style.strokeDashoffset=0;dots.forEach(n=>n.style.transform='scale(1)');}
function play(){timers.forEach(cancel);timers=[];stopA();
  if(RM){final();return;}
  $$('.rise').forEach(e=>e.classList.remove('in'));lg.classList.add('pre');
  sp.style.strokeDasharray=L;sp.style.strokeDashoffset=L;dots.forEach(n=>n.style.transform='scale(0)');
  if(!flip)flip=every(tick,150);
  timers.push(later(()=>lg.classList.remove('pre'),150));
  timers.push(later(()=>{stopA=animate(1300,k=>{sp.style.strokeDashoffset=L*(1-(1-Math.pow(1-k,3)));});},350));
  dots.forEach((n,i)=>timers.push(later(()=>{n.style.transform='scale(1)';},400+i*190)));
  $$('.rise').forEach((e,i)=>timers.push(later(()=>e.classList.add('in'),700+i*170)));}
$('.restart').addEventListener('click',play);
if(AUTO)play();else{final();if(!RM&&!flip)flip=every(tick,150);}
"""


def title_card(ep: str, title: str, stage: str = "", subtitle: str = "One-Shot Learning 2027",
               chapters=(), *, autoplay: bool | None = None) -> HTML:
    """편 첫머리에 두는 움직이는 표지입니다. 로고가 그려지고 글자가 차례로 떠오르며, 배경의 0과 1이 깜빡입니다."""
    chips = "".join(f'<span class="chip">{_e(c)}</span>' for c in chapters)
    body = ('<div class="inner"><div class="lgbox">' + _logo_svg(150) + '</div><div>'
            '<div class="brand rise"><a class="sl" href="https://suanlab.com" target="_blank">SuanLab</a>'
            '<span class="dot">·</span><a href="https://www.youtube.com/@suanlab" target="_blank">'
            '<span class="k-sky">이수안</span> <span class="k-navy">컴퓨터</span> <span class="k-purple">연구소</span></a></div>'
            f'<div class="row rise"><span class="ep">#{_e(ep)}</span><span class="ttl">{_e(title)}</span></div>'
            f'<div class="sub rise"><b>{_e(subtitle)}</b>{" · " + _e(stage) if stage else ""}</div>'
            + (f'<div class="chips rise">{chips}</div>' if chips else "")
            + '</div></div><div class="stripe"><i style="background:#427EF0"></i><i style="background:#003096"></i>'
              '<i style="background:#6D319E"></i></div>'
              '<div class="bar needjs"><button class="btn ghost restart" type="button">다시 재생</button></div>')
    _CTX.clear()
    _CTX.update(ep=ep, stage=stage, chapters=[c for c in chapters if c != "정리"])
    h = _render("title", TITLE_CSS, body, TITLE_JS, {}, autoplay=autoplay)
    if _stage_no(stage) and chapters:      # 표지 바로 아래: 9층 가운데 이 편의 자리와 챕터 목록
        h = HTML(h.data + block(dict(kind="journey", ep=ep, stage=stage, chapters=_CTX["chapters"])).data)
    return h


# ---------------------------------------------------------------- 연표 (timeline)

TL_CSS = """
#{id} .axis{stroke:var(--rule);stroke-width:3;stroke-linecap:round}
#{id} .prog{stroke:var(--navy);stroke-width:5;stroke-linecap:round}
#{id} .ev circle{fill:var(--surface);stroke:var(--rule);stroke-width:2.5;cursor:pointer;transition:fill .3s,stroke .3s}
#{id} .ev.seen circle{stroke:var(--navy)}
#{id} .ev.on circle{fill:var(--yellow);stroke:var(--navy);stroke-width:3.5;filter:drop-shadow(0 0 6px rgba(252,192,0,.95))}
#{id} .ev text{text-anchor:middle;opacity:.35;transition:opacity .3s;cursor:pointer}
#{id} .ev.seen text,#{id} .ev.on text{opacity:1}
#{id} .ev .when{font-weight:800;fill:var(--accent)}
#{id} .ev .lab{font-weight:800}
#{id} .ev .stem{stroke:var(--rule);stroke-width:1}
"""

TL_JS = """
const st=$('.stage'),n=D.events.length,VH=230,y=118;let X=()=>0,prog,evs=[],last=-1,stopA=()=>{};
function draw(W){st.innerHTML='';const svg=S('svg',{viewBox:`0 0 ${W} ${VH}`,role:'img','aria-label':D.title||'연표'},st);
  S('line',{x1:12,y1:y,x2:W-12,y2:y,class:'axis'},svg);prog=S('line',{x1:12,y1:y,x2:12,y2:y,class:'prog'},svg);
  evs=D.events.map((e,i)=>{const up=i%2===0,g=S('g',{class:'ev'},svg);
    const stem=S('line',{y1:y,y2:up?y-34:y+34,class:'stem'},g);
    const w=S('text',{y:up?y-62:y+56,class:'when','font-size':12},g,e.when);
    const l=S('text',{y:up?y-44:y+74,class:'lab','font-size':13},g,e.title);
    const c=S('circle',{cy:y,r:8},g);g.addEventListener('click',()=>{ctl.stop();ctl.show(i);});return{g,stem,w,l,c};});
  // 같은 쪽 이웃 라벨과 겹치지 않게 글자 크기를 줄이고, 양 끝 라벨이 잘리지 않게 여백을 잡습니다
  let wid=evs.map(o=>Math.max(o.w.getComputedTextLength(),o.l.getComputedTextLength()));
  const roughStep=(W-60)/Math.max(n-1,1),room=n>2?2*roughStep-10:W;
  const k=Math.min(1,room/Math.max(...wid,1)),fs=Math.max(9.5,13*k);
  if(k<1){evs.forEach(o=>{o.l.setAttribute('font-size',fs.toFixed(1));o.w.setAttribute('font-size',Math.max(9,12*k).toFixed(1));});
    wid=evs.map(o=>Math.max(o.w.getComputedTextLength(),o.l.getComputedTextLength()));}
  const x0=Math.max(30,wid[0]/2+8),x1=W-Math.max(30,wid[n-1]/2+8);
  X=i=>n===1?W/2:x0+(x1-x0)*i/(n-1);
  evs.forEach((o,i)=>{const x=X(i);o.stem.setAttribute('x1',x);o.stem.setAttribute('x2',x);
    o.w.setAttribute('x',x);o.l.setAttribute('x',x);o.c.setAttribute('cx',x);});
  if(ctl&&ctl.cur>=0)go(ctl.cur,'jump');}
function go(i,how){evs.forEach((o,j)=>{o.g.classList.toggle('on',j===i);o.g.classList.toggle('seen',j<i);
    o.c.setAttribute('r',j===i?11:8);});
  const e=D.events[i];$('.caption').innerHTML=`${esc(e.when)} · ${esc(e.title)}<small>${esc(e.desc)}</small>`;
  stopA();const from=how==='next'&&last>=0?X(last):(i===0?12:X(i)),to=X(i);last=i;
  stopA=animate(how==='next'||i===0?500:0,k=>prog.setAttribute('x2',from+(to-from)*k));}
let ctl=null;
draw(Math.max(320,st.clientWidth||1000));
ctl=stepper(n,go);
onResize(st,w=>draw(Math.max(320,w)));
"""


def timeline(events, *, title: str | None = None, interval: float = 2.2, autoplay: bool | None = None,
             repeat: bool | None = None) -> HTML:
    """연표를 왼쪽부터 차례로 밝힙니다. events: [(시기, 이름, 설명), ...] 또는 [{"when","title","desc"}].
    점이나 라벨을 누르면 그 시점으로 갑니다."""
    evs = []
    for e in events:
        if isinstance(e, dict):
            e = _norm(e)
            evs.append(dict(when=str(e.get("when", "")), title=e.get("title", ""), desc=e.get("desc", "")))
        else:
            e = list(e) + ["", "", ""]
            evs.append(dict(when=str(e[0]), title=e[1], desc=e[2]))
    body = _title(title) + '<div class="panel needjs"><div class="stage"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = "".join(_li(f'{e["when"]} · {e["title"]}', e["desc"]) for e in evs)
    return _render("tl", TL_CSS, body, TL_JS, dict(events=evs, title=title, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 순환 구조 (loop)

LOOP_CSS = """
#{id} .grid{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:22px;align-items:start}
@media (max-width:720px){#{id} .grid{grid-template-columns:1fr}}
#{id} .node rect{fill:var(--surface);stroke:var(--rule);stroke-width:1.5;transition:stroke .25s,fill .25s}
#{id} .node text{font-size:13px;font-weight:700;text-anchor:middle}
#{id} .node .sub{font-size:11px;font-weight:500;fill:var(--ink2)}
#{id} .node.on{filter:drop-shadow(4px 4px 0 var(--yellow))}
#{id} .node.on rect{stroke:var(--navy);stroke-width:3;fill:var(--tint)}
#{id} .ledge{stroke:var(--rule);stroke-width:2;fill:none;transition:stroke .25s}
#{id} .ledge.on{stroke:var(--navy);stroke-width:3.5}
#{id} .steps{list-style:none;margin:0;padding:0;counter-reset:s}
#{id} .steps li{counter-increment:s;border-top:1px solid var(--rule);padding:10px 0 10px 40px;position:relative;
  cursor:pointer;color:var(--ink2)}
#{id} .steps li::before{content:counter(s);position:absolute;left:4px;top:10px;width:24px;height:24px;border-radius:50%;
  border:1.5px solid var(--rule);display:grid;place-items:center;font-size:12.5px;font-weight:800;color:var(--ink2)}
#{id} .steps li.on{color:var(--ink)}
#{id} .steps li.on::before{background:var(--navy);border-color:var(--navy);color:#fff;box-shadow:3px 3px 0 var(--yellow)}
#{id} .steps b{display:block;font-size:15.5px;color:var(--ink);font-weight:800}
#{id} .steps p{font-size:14px;margin:4px 0 0;display:none}
#{id} .steps li.on p{display:block}
"""

LOOP_JS = """
const [vw,vh]=D.viewbox;
const svg=S('svg',{viewBox:`0 0 ${vw} ${vh}`,role:'img','aria-label':D.title||'순환 구조'},$('.stage'));
S('defs',{},svg).innerHTML='<marker id="'+root.id+'-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>';
const paths={},nodes={};
for(const k in D.edges)paths[k]=S('path',{d:D.edges[k],class:'ledge','marker-end':`url(#${root.id}-ah)`},svg);
for(const k in D.nodes){const n=D.nodes[k],g=S('g',{class:'node',transform:`translate(${n.x},${n.y})`},svg);
  S('rect',{x:-n.w/2,y:-n.h/2,width:n.w,height:n.h,rx:n.pill?n.h/2:8},g);
  S('text',{y:n.sub?-2:5},g,n.title);if(n.sub)S('text',{y:14,class:'sub'},g,n.sub);nodes[k]=g;}
if(D.footnote)S('text',{x:D.footnote_xy[0],y:D.footnote_xy[1],class:'t2','font-size':12},svg,D.footnote);
const pulse=S('circle',{r:6,class:'pulse',visibility:'hidden'},svg);
const ol=$('.steps');
D.steps.forEach((s,i)=>H('li',{'data-i':i},ol,`<b>${esc(s.title)}</b><p>${esc(s.desc)}</p>`));
let stopAnim=()=>{};
function go(i,how){const s=D.steps[i];
  $$('.steps li').forEach((li,j)=>li.classList.toggle('on',j===i));
  for(const k in nodes)nodes[k].classList.toggle('on',k===s.node);
  const ek=how==='wrap'?D.back_edge:s.edge;
  for(const k in paths)paths[k].classList.toggle('on',k===ek);
  stopAnim();
  if(ek&&paths[ek]&&(how==='next'||how==='wrap')){const p=paths[ek],L=p.getTotalLength();pulse.setAttribute('visibility','visible');
    stopAnim=animate(700,k=>{const pt=p.getPointAtLength(L*k);pulse.setAttribute('cx',pt.x);pulse.setAttribute('cy',pt.y);},
      ()=>pulse.setAttribute('visibility','hidden'));}
  else pulse.setAttribute('visibility','hidden');}
const ctl=stepper(D.steps.length,go,{wrap:D.back_to});
ol.addEventListener('click',e=>{const li=e.target.closest('li');if(!li)return;ctl.stop();ctl.show(+li.dataset.i);});
"""


def loop(nodes: dict, edges: dict, steps: list, *, back_edge: str | None = None, back_to: int = 1,
         title: str | None = None, footnote: str = "", footnote_xy=(20, 390), viewbox=(560, 400),
         interval: float = 3.2, autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """순환 구조를 단계별로 재생합니다.

    nodes: {키: {"x","y","w","h"(높이),"title","sub"(선택),"pill"(둥근 모양, 선택)}}
    edges: {키: SVG path 문자열}
    steps: [{"node": 노드 키, "edge": 이 단계로 들어오는 엣지 키 또는 None, "title", "desc"}]
    back_edge: 마지막 단계 뒤 다시 돌아갈 때 쓰는 엣지, back_to: 돌아갈 단계 번호(0부터)
    """
    nodes = {k: _norm(v, keep=("h",)) for k, v in nodes.items()}
    steps = [_norm(s) for s in steps]
    body = (_title(title) + '<div class="grid needjs"><div class="panel"><div class="stage"></div>'
            + _controls() + '</div><ol class="steps"></ol></div>')
    fb = "".join(_li(s.get("title", ""), s.get("desc", "")) for s in steps)
    data = dict(nodes=nodes, edges=edges, steps=steps, back_edge=back_edge, back_to=back_to, title=title,
                footnote=footnote, footnote_xy=list(footnote_xy), viewbox=list(viewbox),
                interval=int(interval * 1000))
    return _render("loop", LOOP_CSS, body, LOOP_JS, data, fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 단계 흐름 (pipeline)

PIPE_CSS = """
/* 설명은 그림 안에 그리고, 이 문단은 화면 낭독기용으로만 남깁니다 */
#{id} .caption{position:absolute;width:1px;height:1px;min-height:0;margin:-1px;padding:0;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0}
#{id} .chip{cursor:pointer}
"""

PIPE_JS = """
/* 정거장 여행: 단계마다 카메라가 다음 정거장으로 옮겨 가고, 신호가 전선을 따라 흐릅니다 (쇼츠와 같은 움직임) */
const st=$('.stage'),N=D.stages.length,{C,E,seg,lerp,clamp,set}=FX,SP=900,hasDesc=D.stages.some(s=>s.desc);
let ctl=null,G=null,cur=-1,how='jump',t0=0,capI=-1;
function size(){const host=root.closest('.s-fh,.fig-host'),hw=host&&host.clientWidth,hh=host&&host.clientHeight;
  const asp=clamp(hw&&hh?hw/hh:(st.clientWidth||1000)<640?1.25:2.2,1.05,2.6),W=Math.round(clamp(1040*asp,1150,2600));return [W,Math.round(W/asp)];}
function build(){const [W,H]=size(),wide=W>=1800,m=wide?150:40,ID=root.id;st.innerHTML='';
  const capH=hasDesc?(wide?176:216):0,TOP=N>1?124:24,BOT=H-(capH?capH+30:24),z=clamp((BOT-TOP)/690,.55,1.2),CY=(TOP+BOT)/2+6*z;
  const svg=S('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':D.title||'단계 흐름'},st);
  S('defs',{},svg).innerHTML=`<radialGradient id="${ID}-halo"><stop offset="0" stop-color="${C.sky}" stop-opacity=".30"/><stop offset=".6" stop-color="${C.sky}" stop-opacity=".12"/><stop offset="1" stop-color="${C.sky}" stop-opacity="0"/></radialGradient>`
    +`<radialGradient id="${ID}-glow"><stop offset="0" stop-color="${C.yellow}"/><stop offset=".45" stop-color="${C.yellow}" stop-opacity=".75"/><stop offset="1" stop-color="${C.yellow}" stop-opacity="0"/></radialGradient>`
    +`<clipPath id="${ID}-clip"><rect x="0" y="${TOP}" width="${W}" height="${BOT-TOP}"/></clipPath>`
    +`<linearGradient id="${ID}-edge" x1="0" x2="1"><stop offset="0" stop-color="#fff"/><stop offset=".06" stop-color="#fff" stop-opacity="0"/><stop offset=".94" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff"/></linearGradient>`;
  const cam=S('g',{},S('g',{'clip-path':`url(#${ID}-clip)`},svg));
  S('rect',{x:0,y:TOP,width:W,height:BOT-TOP,fill:`url(#${ID}-edge)`,'pointer-events':'none'},svg);
  /* 전선 */
  const wires=[];for(let k=0;k<N-1;k++){const a=k*SP+250,b=(k+1)*SP-250;
    S('line',{x1:a,y1:-70,x2:b,y2:-70,stroke:C.gray,'stroke-width':9,'stroke-linecap':'round','stroke-dasharray':'10 22'},cam);
    wires.push({a,b,el:S('line',{x1:a,y1:-70,x2:a,y2:-70,stroke:C.navy,'stroke-width':16,'stroke-linecap':'round',opacity:0},cam)});}
  /* 정거장: 흰 카드(남색 선 + 노란 그림자)에 아이콘이 선으로 그려집니다 */
  const sts=D.stages.map((s,k)=>{const g=S('g',{transform:`translate(${k*SP} 0)`,style:'cursor:pointer'},cam);
    const halo=S('circle',{cy:-70,r:460,fill:`url(#${ID}-halo)`,opacity:0},g),card=S('g',{},g);
    const sh=S('rect',{x:-194,y:-264,width:420,height:420,rx:64,fill:C.yellow,opacity:0},card);
    S('rect',{x:-210,y:-280,width:420,height:420,rx:64,fill:C.white,stroke:C.navy,'stroke-width':10},card);
    let els=[];
    if(s.ic){const ic=S('g',{transform:'translate(-126 -196) scale(10.5)',fill:'none',stroke:C.navy,'stroke-width':1.5,'stroke-linecap':'round','stroke-linejoin':'round'},card);
      ic.innerHTML=s.ic;els=[...ic.children];els.forEach(e=>set(e,{pathLength:1,'stroke-dasharray':1,'stroke-dashoffset':1}));}
    else els=[FX.text({x:0,y:-62,'text-anchor':'middle','dominant-baseline':'central','font-size':230,'font-weight':900,fill:C.sky,opacity:0},card,String(k+1))];
    const lab=S('g',{},g);
    if(D.numbered&&N>1){S('rect',{x:-250,y:-320,width:92,height:92,rx:22,fill:C.yellow},lab);S('rect',{x:-258,y:-328,width:92,height:92,rx:22,fill:C.navy},lab);
      FX.text({x:-212,y:-281,'text-anchor':'middle','dominant-baseline':'central','font-size':60,'font-weight':900,fill:C.white},lab,String(k+1));}
    const tn=FX.text({x:0,y:250,'text-anchor':'middle','font-weight':900,fill:C.navy,'letter-spacing':-2},lab,s.title||'');fitText(tn,SP-70,78,40);
    if(s.sub){const ts=FX.text({x:0,y:318,'text-anchor':'middle','font-weight':800,fill:C.purple},lab,s.sub);fitText(ts,SP-70,44,26);}
    g.addEventListener('click',()=>{if(ctl){ctl.stop();ctl.show(k);}});
    return {g,halo,card,sh,els,lab,txt:!s.ic};});
  const dot=S('g',{opacity:0},cam);S('circle',{r:64,fill:`url(#${ID}-glow)`},dot);S('circle',{r:21,fill:C.white,stroke:C.navy,'stroke-width':10},dot);
  /* 위: 단계 지도 */
  const chips=[],XC=D.stages.map((s,i)=>W*(i+.5)/N);let rail=null,prog=null;
  if(N>1){const strip=S('g',{},svg);
    rail=S('line',{x1:XC[0],y1:104,x2:XC[N-1],y2:104,stroke:C.line,'stroke-width':8,'stroke-linecap':'round'},strip);
    prog=S('line',{x1:XC[0],y1:104,x2:XC[0],y2:104,stroke:C.navy,'stroke-width':8,'stroke-linecap':'round',opacity:0},strip);
    D.stages.forEach((s,i)=>{const g=S('g',{class:'chip',transform:`translate(${XC[i]} 48)`},strip);
      const sh=S('rect',{x:0,y:-26,width:60,height:60,rx:15,fill:C.yellow,opacity:0},g),sq=S('rect',{x:0,y:-32,width:60,height:60,rx:15,fill:C.tint},g);
      const nt=FX.text({x:0,y:0,'text-anchor':'middle','dominant-baseline':'central','font-size':38,'font-weight':900,fill:C.soft},g,D.numbered?String(i+1):'');
      const tx=FX.text({x:0,y:0,'dominant-baseline':'central','font-size':42,'font-weight':800,fill:C.soft},g,s.title||'');
      const pin=S('circle',{cx:XC[i],cy:104,r:11,fill:C.white,stroke:C.line,'stroke-width':6},strip);
      g.addEventListener('click',()=>{if(ctl){ctl.stop();ctl.show(i);}});chips.push({g,sh,sq,nt,tx,pin,w:60});});}
  /* 아래: 지금 단계의 설명 */
  let capT=null,capD=null;
  if(capH){const cap=S('g',{},svg),y=BOT+30;S('rect',{x:m,y,width:W-2*m,height:capH-6,rx:30,fill:C.tint},cap);S('rect',{x:m,y,width:16,height:capH-6,rx:8,fill:C.sky},cap);
    capT=FX.text({x:m+64,y:y+48,'dominant-baseline':'central','font-size':50,'font-weight':900,fill:C.navy,'letter-spacing':-1},cap);
    capD=FX.text({x:m+64,y:y+106,'dominant-baseline':'central','font-weight':500,fill:C.ink},cap);}
  G={W,H,wide,m,z,CY,cam,wires,sts,dot,chips,XC,rail,prog,capT,capD,laid:false,key:W+'x'+H};capI=-1;}
/* 지도의 이름표를 고르게 놓습니다 (이름이 길어 넘치면 글자를 줄이고, 그래도 넘치면 번호만) */
function layout(){const g=G;if(!g.chips.length||!(g.chips[0].tx.getComputedTextLength()>0||!D.stages[0].title))return false;
  const m=g.wide?170:60;let sum=0,fs=42,names=true;
  for(const f of [42,36,30,0]){fs=f;sum=0;g.chips.forEach(c=>{if(f){c.tx.setAttribute('font-size',f);c.w=60+16+c.tx.getComputedTextLength();}else c.w=60;sum+=c.w;});
    if(sum+(N-1)*40<=g.W-2*m)break;}
  names=fs>0;const gap=N>1?(g.W-2*m-sum)/(N-1):0;let x=m;
  g.chips.forEach((c,i)=>{g.XC[i]=x+c.w/2;x+=c.w+gap;c.pin.setAttribute('cx',g.XC[i]);c.tx.setAttribute('display',names?'':'none');
    set(c.sh,{x:-c.w/2+6});set(c.sq,{x:-c.w/2});set(c.nt,{x:-c.w/2+30,y:-1});set(c.tx,{x:-c.w/2+76,y:0});});
  set(g.rail,{x1:g.XC[0],x2:g.XC[N-1]});g.prog.setAttribute('x1',g.XC[0]);return true;}
function caption(i){const g=G,s=D.stages[i];if(!g.capT)return;g.capT.textContent=(D.numbered&&N>1?(i+1)+'. ':'')+(s.title||'');
  fitText(g.capT,g.W-2*g.m-110,50,30);const mw=g.W-2*g.m-110,y0=+g.capT.getAttribute('y');
  const one=FX.wrap(g.capD,s.desc||'',mw,[40,37],1,g.m+64).fit;if(!one)FX.wrap(g.capD,s.desc||'',mw,[34,31,28,25],g.wide?2:3,g.m+64);g.capD.setAttribute('y',y0+(one?58:50));}   // 한 줄이면 크게, 넘치면 작게 두세 줄
function camX(k){const g=G,half=g.W/g.z/2,lo=half-400,hi=(N-1)*SP-half+400;return lo>hi?(N-1)*SP/2:clamp(k*SP,lo,hi);}
function frame(){const g=G;if(cur<0)return false;
  if(!g.laid&&(!g.chips.length||layout())){g.laid=true;capI=-1;}
  let el=(performance.now()-t0)/1000;const mv=how!=='jump'&&!RM,trav=mv&&how==='next'&&cur>0,a0=trav?.8:0;
  if(mv&&getComputedStyle(root).visibility==='hidden'){t0=performance.now();el=0;}      // 슬라이드가 자리를 맞추는 동안은 시작하지 않음
  const e=trav?seg(el,0,.9):1,cx=trav?lerp(camX(cur-1),camX(cur),e):camX(cur),zz=g.z*(trav?1-.1*Math.sin(e*Math.PI):1)*(mv?1+.04*(1-seg(el,a0,a0+.5,E.out)):1);
  g.cam.setAttribute('transform',`translate(${g.W/2-cx*zz} ${g.CY}) scale(${zz})`);
  g.wires.forEach((w,i)=>{const f=cur>i+1?1:cur===i+1?(trav?seg(el,.05,.85):1):0;set(w.el,{x2:lerp(w.a,w.b,f),opacity:f>0?1:0});
    if(cur===i+1)g.dot.setAttribute('transform',`translate(${lerp(w.a,w.b,f)} -70) scale(${1+.18*Math.sin(el*9)})`);});
  g.dot.setAttribute('opacity',trav?seg(el,0,.12,E.lin)*(1-seg(el,.8,1.1)):0);
  g.sts.forEach((s,k)=>{const here=k===cur,on=k<cur?.42:here?(mv?seg(el,a0-.25,a0+.15,E.out):1):0,u=el-a0;
    s.g.setAttribute('opacity',lerp(.34,1,on));s.halo.setAttribute('opacity',here?on*.95:0);
    const lo=here?on:k===cur-1&&trav?1-seg(el,0,.35,E.lin):0;s.lab.setAttribute('opacity',lo);s.lab.style.visibility=lo>.01?'visible':'hidden';   // 이름은 지금 정거장만
    const p=here&&mv?E.pop(clamp((u+.05)/.45)):1;s.card.setAttribute('transform',`translate(0 -70) scale(${here?lerp(.9,1,p):1}) translate(0 70)`);
    s.sh.setAttribute('opacity',here?(mv?clamp(u/.2):1):0);
    s.els.forEach((x,i)=>{const d=k<cur?1:here?(mv?seg(u,.15+i*.14,.85+i*.14,E.io):1):0;if(s.txt)x.setAttribute('opacity',d);else set(x,{'stroke-dashoffset':1-d,opacity:d>0?1:0});});});
  if(g.prog){const pf=trav?seg(el,0,.9):1;set(g.prog,{x2:cur>0?lerp(g.XC[cur-1],g.XC[cur],pf):g.XC[0],opacity:cur>0?1:0});
    g.chips.forEach((c,i)=>{const act=i===cur,done=i<cur,a=act?(mv?E.pop(clamp((el-a0+.25)/.4)):1):0;
      set(c.sq,{fill:act?C.navy:done?C.sky:C.tint});set(c.sh,{opacity:act?a:0});set(c.nt,{fill:act||done?C.white:C.soft});
      set(c.tx,{fill:act||done?C.navy:C.soft,'font-weight':act?900:800});set(c.pin,{fill:act?C.yellow:done?C.navy:C.white,stroke:act||done?C.navy:C.line,r:act?14:11});
      c.g.setAttribute('transform',`translate(${g.XC[i]} 48) scale(${act?lerp(.9,1.06,a):1})`);});}
  if(g.capT){if(capI!==cur){capI=cur;caption(cur);}const ck=mv?seg(el,a0-.2,a0+.15,E.out):1;
    [g.capT,g.capD].forEach(t=>{t.setAttribute('opacity',ck);t.setAttribute('transform',`translate(0 ${lerp(22,0,ck)})`);});}
  return mv&&el<a0+1.2+s_len()||(!g.laid&&el<12);}
function s_len(){const s=G.sts[cur];return s?.9+s.els.length*.14:0;}
const kick=FX.loop(frame);
function go(i,h){how=h==='jump'?'jump':h==='next'&&i===cur+1?'next':h==='next'?'jump':'start';cur=i;t0=performance.now();
  const s=D.stages[i],c=$('.caption');if(c)c.innerHTML=`${i+1}. ${esc(s.title)}<small>${esc(s.desc)}</small>`;kick();}
build();
ctl=stepper(N,go);
if(document.fonts&&document.fonts.ready)document.fonts.ready.then(()=>{if(root.isConnected){G.laid=false;kick();}});
onResize(st,()=>{const [W,H]=size();if(W+'x'+H!==G.key){build();if(cur>=0){how='jump';kick();}}});
"""


def pipeline(stages, *, title: str | None = None, per_row: int = 6, numbered: bool = True,
             interval: float = 2.6, autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """단계가 차례로 이어지는 흐름을 점이 따라가며 보여 줍니다.

    stages: [{"title": 이름, "sub": 짧은 부제(선택), "desc": 아래에 보일 설명, "icon": 아이콘 이름(선택, sv.ICONS)}]
    한 줄에 per_row개(최대 5개)까지 놓고, 넘치면 줄마다 개수를 고르게 나누며, 화면이 좁으면 알아서 줄을 바꿉니다. 긴 이름은 글자를 줄이거나 두 줄로 씁니다.
    """
    stages = [_norm(s) for s in stages]
    per_row = min(int(per_row), 5)                      # 한 줄에 최대 5개: 넘으면 줄을 고르게 나눔 (6 → 3 + 3, 7 → 4 + 3)
    if len(stages) > per_row:
        rows = -(-len(stages) // per_row)
        per_row = -(-len(stages) // rows)
    for s in stages:   # icon="이름" → 그림 조각
        if s.get("icon"):
            s["ic"] = _icon(s.pop("icon"))
    body = _title(title) + '<div class="panel needjs"><div class="stage"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = "".join(_li(s.get("title", ""), s.get("desc", "")) for s in stages)
    return _render("pipe", PIPE_CSS, body, PIPE_JS,
                   dict(stages=stages, title=title, per_row=per_row, numbered=numbered, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 계층 (stack)

STACK_CSS = """
#{id} .layers{display:flex;flex-direction:column;gap:0;padding:6px}
#{id} .layer{display:grid;grid-template-columns:200px minmax(0,1fr);gap:16px;align-items:center;border:1.5px solid var(--rule);
  border-radius:10px;padding:12px 16px;background:var(--surface);transition:opacity .35s,border-color .35s,background .35s,box-shadow .25s,transform .4s cubic-bezier(.2,1.6,.4,1);opacity:.45;cursor:pointer}
@media (max-width:640px){#{id} .layer{grid-template-columns:1fr;gap:6px}}
#{id} .layer.seen{opacity:1;border-color:var(--navy)}
#{id} .layer.on{opacity:1;border-color:var(--navy);background:var(--tint);box-shadow:0 0 0 1.5px var(--navy),5px 5px 0 var(--yellow);transform:scale(1.025);position:relative;z-index:1}
#{id} .layer b{display:block;font-size:15.5px}
#{id} .layer span{font-size:12.5px;color:var(--ink2)}
#{id} .layer code{font:600 14px MONO;white-space:pre;color:var(--ink);overflow-x:auto;display:block}
#{id} .down{text-align:center;font-size:12.5px;font-weight:700;color:var(--ink3);height:26px;line-height:26px;transition:color .3s}
#{id} .down.on{color:var(--navy)}
#{id} .caption{min-height:1.6em;font-size:14px;font-weight:500;color:var(--ink2)}
#{id} .axis{display:flex;align-items:center;gap:10px;margin:2px 8px 10px;font-size:12px;font-weight:700;color:var(--ink3)}
#{id} .axis i{flex:1;height:2px;background:linear-gradient(90deg,var(--sky),var(--navy),var(--purple));position:relative}
#{id} .axis i:after{content:"";position:absolute;right:-2px;top:-4px;border:5px solid transparent;border-left:8px solid var(--purple);border-right:0}
#{id} .layers.stairs{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:12px;align-items:start;padding:4px 6px 8px}
#{id} .layers.stairs .layer{grid-template-columns:1fr;gap:6px;margin-top:calc(var(--i) * 34px);align-content:start;padding:10px 12px;min-height:150px}
#{id} .layers.stairs .layer code{font-size:12.5px;white-space:pre;overflow:hidden;background:#fff;border:1px solid var(--rule);
  border-radius:6px;padding:6px 8px;line-height:1.45}
#{id} .layers.stairs .via{font-size:11px;font-weight:800;color:var(--ink3);letter-spacing:-.01em}
#{id} .layers.stairs .layer.on .via{color:var(--navy)}
#{id} .layers.stairs .layer b{font-size:15px}
@media (max-width:720px){#{id} .layers.stairs{grid-template-columns:1fr}#{id} .layers.stairs .layer{margin-top:0;min-height:0}#{id} .axis{display:none}}
""".replace("MONO", MONO)

STACK_JS = """
const box=$('.layers'),L=D.layers,downs=[],ls=[],ST=D.layout==='stairs';let ctl=null;
if(ST){box.classList.add('stairs');box.style.setProperty('--n',L.length);
  const ax=document.createElement('div');ax.className='axis';ax.innerHTML=`<span>${esc(D.axis[0])}</span><i></i><span>${esc(D.axis[1])}</span>`;box.before(ax);}
L.forEach((l,i)=>{if(i>0&&!ST)downs.push(H('div',{class:'down'},box,'▼ '+esc(l.via||'번역')));
  const via=ST?`<div class="via">${i>0?'↘ '+esc(l.via||'번역'):'&nbsp;'}</div>`:'';
  const d=H('div',{class:'layer'},box,`${via}<div><b>${esc(l.title)}</b><span>${esc(l.sub)}</span></div><code></code>`);
  if(ST)d.style.setProperty('--i',i);
  if(l.code)d.querySelector('code').textContent=l.code;else d.querySelector('code').remove();  // 예시가 없으면 빈 칸을 그리지 않음
  ls.push(d);d.addEventListener('click',()=>{ctl.stop();ctl.show(i);});});
function go(i){ls.forEach((d,j)=>{d.classList.toggle('on',j===i);d.classList.toggle('seen',j<i);});
  downs.forEach((d,j)=>d.classList.toggle('on',j===i-1));$('.caption').textContent=L[i].desc||'';}
ctl=stepper(L.length,go);
"""


def stack(layers, *, title: str | None = None, interval: float = 2.4, autoplay: bool | None = None,
          repeat: bool | None = None, layout: str = "column",
          axis: tuple[str, str] = ("사람에게 가까운 말", "기계에 가까운 말")) -> HTML:
    """한 칸씩 내려가며 계층을 보여 줍니다.

    layers: [{"title", "sub", "code": 예시, "via": 앞 칸에서 넘어오는 방법, "desc": 설명}]
    layout="column": 위에서 아래로 쌓기(세로). layout="stairs": 왼쪽 위에서 오른쪽 아래로 내려가는 계단(가로) —
    16:9 슬라이드에 맞고, 칸이 많아도 높이가 낮습니다. axis는 계단 위에 보일 양 끝 이름입니다.
    """
    layers = [_norm(l) for l in layers]
    body = _title(title) + '<div class="panel needjs"><div class="layers"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = "".join(_li(l.get("title", ""), l.get("desc", ""),
                     f' <code>{_e(l.get("code", ""))}</code>' if l.get("code") else "") for l in layers)
    return _render("stack", STACK_CSS, body, STACK_JS, dict(layers=layers, interval=int(interval * 1000),
                                                         layout=layout, axis=list(axis)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 메시지 흐름 (sequence)

SEQ_CSS = """
#{id} .sl{stroke:var(--rule);stroke-width:2;transition:stroke .25s,stroke-width .25s}
#{id} .sl.on{stroke:var(--navy);stroke-width:4.5}
#{id} .sb>rect{fill:var(--surface);stroke:var(--navy);stroke-width:1.5}
#{id} .sb.soft>rect{stroke:var(--rule)}
#{id} .sb{transition:filter .25s}
#{id} .sb.on{filter:drop-shadow(4px 4px 0 var(--yellow))}
#{id} .sb.on>rect{stroke:var(--navy);stroke-width:3;fill:var(--tint)}
#{id} .sb .ic{fill:none;stroke:var(--navy);stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
#{id} .sb.soft .ic{stroke:var(--ink3)}#{id} .sb.on .ic{stroke:var(--navy)}
#{id} .sb .icb{fill:#fff;stroke:var(--navy);stroke-width:1.5}#{id} .sb.soft .icb{stroke:var(--rule)}#{id} .sb.on .icb{stroke:var(--navy)}
#{id} .sb text{font-size:13px;font-weight:700;text-anchor:middle}
#{id} .sb .sub{font-size:11px;font-weight:500;fill:var(--ink2)}
#{id} .tag rect{fill:#F1F3F6;stroke:var(--rule);stroke-width:1}
#{id} .tag text{font-size:11px;font-weight:700}
#{id} .grp{font-size:12px;font-weight:800;fill:var(--ink2)}
"""

SEQ_JS = """
const [vw,vh]=D.viewbox;
const svg=S('svg',{viewBox:`0 0 ${vw} ${vh}`,role:'img','aria-label':D.title||'메시지 흐름'},$('.stage'));
svg.style.cssText=`display:block;margin:0 auto;max-width:${vw*1.15}px`;  // 너무 크게 키우지 않아야 설명 글자가 함께 커집니다
const B=D.boxes;
function edge(a,b){const A=B[a],C=B[b];
  if(Math.abs(A.x-C.x)<1)return A.y<C.y?[A.x,A.y+A.h/2,C.x,C.y-C.h/2]:[A.x,A.y-A.h/2,C.x,C.y+C.h/2];
  const left=C.x<A.x,m=Math.max(0,A.h/2-6),dy=Math.max(-m,Math.min(m,(C.y-A.y)*.35));  // 시작점이 상자 밖으로 나가지 않게
  return[A.x+(left?-1:1)*A.w/2,A.y+dy,C.x+(left?1:-1)*C.w/2,C.y];}
const lines={};
for(const k in D.links){const [a,b,how]=D.links[k];let d;
  if(how==='below'||how==='above'){const A=B[a],C=B[b],s=how==='below'?1:-1,
      ya=A.y+s*A.h/2,yc=C.y+s*C.h/2,ym=(s>0?Math.max(ya,yc):Math.min(ya,yc))+s*90;   // 사이의 상자를 피해 아래(위)로 돌아갑니다
    d=`M${A.x},${ya} C${A.x},${ym} ${C.x},${ym} ${C.x},${yc}`;}
  else{const [x1,y1,x2,y2]=edge(a,b);d=`M${x1},${y1} L${x2},${y2}`;}
  lines[k]={el:S('path',{d,class:'sl',fill:'none'},svg)};}
D.groups.forEach(g=>S('text',{x:g[0],y:g[1],class:'grp','text-anchor':'middle'},svg,g[2]));
const boxes={};
for(const k in B){const b=B[k],g=S('g',{class:'sb'+(b.soft?' soft':''),transform:`translate(${b.x},${b.y})`},svg);
  S('rect',{x:-b.w/2,y:-b.h/2,width:b.w,height:b.h,rx:b.pill?b.h/2:8},g);
  const tags=b.tags||[],dy=tags.length?-12:0;
  const fk=b.fs||D.fontScale||1;
  let tx=0;
  if(b.ic){// 아이콘: 자리가 있으면 이름 왼쪽에, 좁으면 상자 위쪽 테두리에 배지로
    const est=(t,f)=>[...String(t||'')].reduce((w,ch)=>w+(/[\u1100-\uD7FF]/.test(ch)?f:f*.6),0);
    const tw=Math.max(est(b.title,13*fk),b.sub?est(b.sub,11*fk):0),isz=20*fk,gapI=7*fk;
    const iA=24*fk,bH=iA+6*fk+12*fk+(b.sub?15*fk:0);
    if(!tags.length&&b.h>=bH+22*fk){// 높이가 넉넉하면 이름 위에
      const top=-bH/2;S('g',{class:'ic',transform:`translate(${-iA/2},${top}) scale(${iA/24})`},g).innerHTML=b.ic;
      const ty=top+iA+6*fk+11*fk;S('text',{y:ty,style:`font-size:${13*fk}px`},g,b.title);
      if(b.sub)S('text',{y:ty+15*fk,class:'sub',style:`font-size:${11*fk}px`},g,b.sub);boxes[k]=g;continue;}
    if(isz+gapI+tw<=b.w-18){const left=-(isz+gapI+tw)/2;tx=left+isz+gapI+tw/2;
      S('g',{class:'ic',transform:`translate(${left},${dy+(b.sub?4*fk:0)-isz/2}) scale(${isz/24})`},g).innerHTML=b.ic;}
    else{const r=13*fk,bg=S('g',{transform:`translate(0,${-b.h/2})`},g);S('circle',{r,class:'icb'},bg);
      S('g',{class:'ic',transform:`translate(${-8*fk},${-8*fk}) scale(${16*fk/24})`},bg).innerHTML=b.ic;}}
  S('text',{x:tx,y:(b.sub?-2*fk:5*fk)+dy,style:`font-size:${13*fk}px`},g,b.title);if(b.sub)S('text',{x:tx,y:13*fk+dy,class:'sub',style:`font-size:${11*fk}px`},g,b.sub);
  const tw=Math.min(100,(b.w-20-6*(tags.length-1))/Math.max(1,tags.length));  // 꼬리표가 상자 밖으로 나가지 않게
  tags.forEach((lab,i)=>{const dx=(i-(tags.length-1)/2)*(tw+6),tg=S('g',{class:'tag',transform:`translate(${dx},${b.h/2-18})`},g);
    S('rect',{x:-tw/2,y:-11,width:tw,height:22,rx:4},tg);const t=S('text',{y:4},tg,lab);
    if(t.getComputedTextLength&&t.getComputedTextLength()>tw-8)t.setAttribute('textLength',tw-8),t.setAttribute('lengthAdjust','spacingAndGlyphs');});
  boxes[k]=g;}
D.notes.forEach(n=>S('text',{x:n[0],y:n[1],class:n[3]||'t2','font-size':11.5,'text-anchor':'middle'},svg,n[2]));
const dot=S('circle',{r:6,class:'pulse',visibility:'hidden'},svg);
let mode=Object.keys(D.flows)[0],stopAnim=()=>{},ctl=null;
const modes=$('.modes');if(Object.keys(D.flows).length<2)modes.style.display='none';  // 흐름이 하나면 버튼이 필요 없습니다
for(const m in D.flows){const b=H('button',{class:'btn'+(m===mode?'':' ghost'),type:'button'},modes);b.textContent=D.flows[m].label;
  b.addEventListener('click',()=>{mode=m;$$('.modes .btn').forEach(x=>x.classList.toggle('ghost',x!==b));ctl.restart();});}
function go(i,how){const st=D.flows[mode].steps[i];
  for(const k in lines)lines[k].el.classList.toggle('on',k===st.link);
  const [a,b]=D.links[st.link];for(const k in boxes)boxes[k].classList.toggle('on',k===(st.dir>0?b:a));
  $('.caption').innerHTML=`${i+1}. ${esc(st.title)}<small>${esc(st.desc)}</small>`;
  stopAnim();const P=lines[st.link].el,L=P.getTotalLength();dot.setAttribute('visibility','visible');
  stopAnim=animate(800,k=>{const q=P.getPointAtLength(L*(st.dir>0?k:1-k));dot.setAttribute('cx',q.x);dot.setAttribute('cy',q.y);});}
ctl=stepper(()=>D.flows[mode].steps.length,go);
"""


def sequence(boxes: dict, links: dict, flows: dict, *, groups=(), notes=(), title: str | None = None,
             viewbox=(760, 372), font_scale: float = 1.0, interval: float = 2.6, autoplay: bool | None = None,
             repeat: bool | None = None) -> HTML:
    """구성 요소 사이를 오가는 메시지를 단계별로 재생합니다.

    font_scale: 상자 안 글씨(이름 · 설명)의 배율. 상자가 크고 개수가 적으면 1.3 ~ 1.5로 키웁니다. 상자마다 "fs"로 따로 줄 수도 있습니다.

    boxes: {키: {"x","y","w","h","title","sub"(선택),"soft"(옅은 테두리),"pill","tags"(상자 안 꼬리표 목록),"icon"(아이콘 이름)}}
    links: {키: [출발 상자, 도착 상자]} — 세 번째 값으로 "below"/"above"를 주면 사이의 상자를 피해 아래/위로 돌아가는 곡선
    flows: {모드: {"label": 버튼 이름, "steps": [[링크 키, 방향(1 또는 -1), 설명, 보충 설명], ...]}}
           단계는 {"link","dir","title","desc"} dict로 써도 됩니다.
    groups: [(x, y, 묶음 이름)], notes: [(x, y, 문장, 클래스)]
    """
    boxes = {k: _norm(v, keep=("h",)) for k, v in boxes.items()}
    for b in boxes.values():   # icon="이름" → 그림 조각
        if b.get("icon"):
            b["ic"] = _icon(b.pop("icon"))
    flows2 = {}
    for m, f in flows.items():
        steps = []
        for s in f["steps"]:
            if isinstance(s, dict):
                s = _norm(s)
                steps.append(dict(link=s["link"], dir=s.get("dir", 1), title=s.get("title", ""), desc=s.get("desc", "")))
            else:
                s = list(s) + ["", ""]
                steps.append(dict(link=s[0], dir=s[1], title=s[2], desc=s[3]))
        flows2[m] = dict(label=f.get("label", m), steps=steps)
    body = (_title(title) + '<div class="panel needjs"><div class="bar modes"></div><div class="stage"></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(f'<li><b>{_e(f["label"])}</b><ol>' + "".join(_li(s["title"], s["desc"]) for s in f["steps"])
                 + "</ol></li>" for f in flows2.values())
    data = dict(boxes=boxes, links=links, flows=flows2, groups=[list(g) for g in groups],
                notes=[list(n) for n in notes], title=title, interval=int(interval * 1000), viewbox=list(viewbox),
                fontScale=font_scale)
    return _render("seq", SEQ_CSS, body, SEQ_JS, data, fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 막대 비교 (bars)

BARS_CSS = """
#{id} .rows{padding:8px 6px 2px}
#{id} .row{display:grid;grid-template-columns:150px minmax(0,1fr) 230px;gap:14px;align-items:center;margin:9px 0}
@media (max-width:640px){#{id} .row{grid-template-columns:1fr 1fr;row-gap:4px}#{id} .track{grid-column:1/-1;grid-row:2}}
#{id} .lab b{display:block;font-size:14.5px}
#{id} .lab span{font-size:12px;color:var(--ink2)}
#{id} .track{height:26px;background:var(--tint);border-radius:13px;box-shadow:inset 0 0 0 1.5px var(--ring)}
#{id} .fill{height:100%;width:0;border-radius:13px;background:var(--c,#427EF0);position:relative;box-shadow:inset 0 0 0 2px var(--navy)}
#{id} .fill::after{content:"";position:absolute;right:-8px;top:50%;width:18px;height:18px;margin-top:-9px;border-radius:50%;background:var(--yellow);border:2.5px solid var(--navy);box-shadow:0 0 10px rgba(252,192,0,.95);opacity:var(--tip,0)}
#{id} .val{font-size:13.5px;font-weight:800;color:var(--navy);transform-origin:left center}
#{id} .val.in{animation:svpop .45s cubic-bezier(.2,.9,.3,1) both}
#{id} .val small{display:block;font-weight:500;color:var(--ink2);font-size:12px}
#{id} .note{font-size:12.5px;color:var(--ink2);margin:6px 10px 4px}
"""

BARS_JS = """
const rows=$('.rows'),vals=D.items.map(it=>it.value);
const lo=Math.min(...vals),hi=Math.max(...vals);
const pct=v=>D.log?8+92*(Math.log10(v)-Math.log10(lo))/((Math.log10(hi)-Math.log10(lo))||1):100*v/hi;
const els=D.items.map((it,i)=>{const r=H('div',{class:'row'},rows,
  `<div class="lab"><b>${esc(it.title)}</b><span>${esc(it.sub)}</span></div><div class="track"><div class="fill"></div></div>`+
  `<div class="val">${esc(it.value_text==null?it.value:it.value_text)}<small>${esc(it.note)}</small></div>`);
  const f=r.querySelector('.fill');f.style.setProperty('--c',D.colors[i%D.colors.length]);return[f,r.querySelector('.val')];});
let stops=[];
function reset(){stops.forEach(s=>s());stops=[];els.forEach(([f,v])=>{f.style.width='0%';f.style.setProperty('--tip',0);v.style.opacity=0;v.classList.remove('in');});}
function play(){reset();$('.restart').textContent='다시 재생';
  els.forEach(([f,v],i)=>{const t=later(()=>{stops.push(animate(900,k=>{const e=1-Math.pow(1-k,3);
    f.style.width=pct(D.items[i].value)*e+'%';f.style.setProperty('--tip',k>.02&&k<1?1:0);if(k>=1){v.style.opacity='';v.classList.add('in');}}));},i*D.stagger);stops.push(()=>cancel(t));});}
revealer(play,reset);
"""


def bars(items, *, title: str | None = None, log: bool = False, note: str = "", stagger: float = 0.45,
         colors=None, autoplay: bool | None = None) -> HTML:
    """막대가 차례로 자라나며 크기를 비교합니다. 차이가 수백만 배면 log=True로 둡니다.

    items: [{"title": 이름, "sub": 부제, "value": 값(숫자), "value_text": 값 표시 문자열, "note": 값 아래 작은 글씨}]
    """
    items = [_norm(i) for i in items]
    for i in items:
        if log and i["value"] <= 0:
            raise ValueError("log=True에서는 값이 0보다 커야 합니다")
    body = (_title(title) + '<div class="panel"><div class="rows needjs"></div>'
            + (f'<p class="note">{_e(note)}</p>' if note else "") + _controls(False) + '</div>')
    fb = "".join(_li(i.get("title", ""), i.get("note", ""), f' {_e(i.get("value_text", i["value"]))}') for i in items)
    return _render("bars", BARS_CSS, body, BARS_JS,
                   dict(items=items, log=log, stagger=int(stagger * 1000), colors=list(colors or PALETTE)),
                   fallback=fb, autoplay=autoplay)


# ---------------------------------------------------------------- 정보 카드 (cards)

CARDS_CSS = """
#{id} .grid{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:16px;padding:2px 8px 8px 2px}   /* 4개까지 한 줄 */
@media (max-width:640px){#{id} .grid{grid-template-columns:1fr 1fr}}
#{id} .card{background:var(--surface);border:2.5px solid var(--navy);border-radius:14px;padding:12px 14px;box-shadow:5px 5px 0 var(--yellow)}
#{id}.js .card{opacity:0}
#{id}.js .card.in{animation:svpop .5s cubic-bezier(.2,.9,.3,1) both}
#{id} .card .k{font-size:12.5px;font-weight:800;color:var(--c);display:flex;align-items:center;gap:6px}#{id} .card .ci{color:var(--c);flex:none;width:20px!important;height:20px!important;max-width:none!important}
#{id} .card .v{font-size:21px;font-weight:900;margin:4px 0 2px;word-break:break-all;color:var(--navy)}
#{id} .card .n{font-size:12.5px;color:var(--ink2)}
"""

CARDS_JS = """
const cs=$$('.card');let ts=[];
function reset(){ts.forEach(cancel);ts=[];cs.forEach(c=>c.classList.remove('in'));}
function play(){reset();$('.restart').textContent='다시 재생';cs.forEach((c,i)=>ts.push(later(()=>c.classList.add('in'),RM?0:150+i*220)));}
revealer(play,reset);
"""


def cards(items, *, title: str | None = None, colors=None, autoplay: bool | None = None) -> HTML:
    """정보를 카드로 하나씩 띄웁니다. items: [{"title": 항목, "value": 값, "desc": 설명, "icon": 아이콘 이름(선택)}]"""
    items = [_norm(i) for i in items]
    colors = list(colors or PALETTE)
    grid = "".join(f'<div class="card" style="--c:{colors[i % len(colors)]}"><div class="k">{_icon_html(it.get("icon"), 18, "ci")}{_e(it.get("title"))}</div>'
                   f'<div class="v">{_e(it.get("value"))}</div><div class="n">{_e(it.get("desc", ""))}</div></div>'
                   for i, it in enumerate(items))
    body = _title(title) + f'<div class="grid" style="--n:{min(len(items), 4)}">{grid}</div>' + _controls(False)
    return _render("cards", CARDS_CSS, body, CARDS_JS, {}, autoplay=autoplay)


# ---------------------------------------------------------------- 해시 비교 (hash_compare)

HASH_CSS = """
#{id} .hrow{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:10px 14px;margin:8px 0}
#{id} .src{font-size:14px;font-weight:800}
#{id} .src code{font:700 14px MONO;background:#f1f3f6;padding:1px 6px;border-radius:4px}
#{id} .src .tag{font-size:12px;font-weight:700;color:var(--ink2);margin-left:8px}
#{id} .hx{font:600 14.5px MONO;letter-spacing:.04em;margin-top:6px;word-break:break-all;line-height:1.7}
#{id}.js .hx span{opacity:0;transition:opacity .15s}
#{id}.js .hx span.in{opacity:1}
#{id} .hx span.diff{background:#FFE58A;border-radius:2px}
#{id} .hx span.same{color:var(--ink3)}
""".replace("MONO", MONO)

HASH_JS = """
const spans=$$('.hx span');let ts=[];
function reset(){ts.forEach(cancel);ts=[];spans.forEach(s=>s.classList.remove('in'));}
function play(){reset();$('.restart').textContent='다시 재생';
  spans.forEach(s=>ts.push(later(()=>s.classList.add('in'),RM?0:(+s.dataset.r)*500+(+s.dataset.i)*18)));}
revealer(play,reset);
"""


def hash_compare(texts, *, algo: str = "sha256", title: str | None = None, autoplay: bool | None = None) -> HTML:
    """입력이 한 글자만 달라도 해시 전체가 바뀌는 것을 보여 줍니다. 첫 줄과 다른 글자를 노랗게 칠합니다."""
    rows = [(t, hashlib.new(algo, t.encode()).hexdigest()) for t in texts]
    base = rows[0][1]
    out = []
    for r, (t, h) in enumerate(rows):
        nd = sum(a != b for a, b in zip(h, base))
        tag = "기준" if r == 0 else ("같은 입력 → 해시도 같음" if t == rows[0][0] else f"{nd}/{len(h)}자 다름")
        spans = "".join(f'<span data-r="{r}" data-i="{i}"' + ("" if r == 0 else f' class="{"diff" if c != base[i] else "same"}"')
                        + f'>{c}</span>' for i, c in enumerate(h))
        out.append(f'<div class="hrow"><div class="src"><code>{_e(t)}</code><span class="tag">{tag}</span></div>'
                   f'<div class="hx" aria-label="{algo} 해시 {h}">{spans}</div></div>')
    body = _title(title) + "".join(out) + _controls(False)
    return _render("hash", HASH_CSS, body, HASH_JS, {}, autoplay=autoplay)


# ---------------------------------------------------------------- 미리 만든 그림

def agent_loop(title: str | None = "에이전트는 한 바퀴를 이렇게 돕니다", **kw) -> HTML:
    """에이전트 실행 루프: 목표 → 추론·계획 → 행동 → 환경 실행 → 관찰 → 기억 → 다시 추론."""
    nodes = {
        "goal": dict(x=76, y=96, w=112, h=50, title="목표·지시", sub="사용자, 지침 파일", pill=True),
        "model": dict(x=280, y=96, w=150, h=60, title="추론·계획", sub="모델이 다음 걸음을 정함"),
        "act": dict(x=478, y=200, w=124, h=54, title="행동", sub="도구 호출·코드·화면 조작"),
        "env": dict(x=372, y=336, w=132, h=54, title="환경 실행", sub="샌드박스·브라우저·터미널"),
        "obs": dict(x=172, y=336, w=120, h=54, title="관찰", sub="결과 읽기·성공 판단"),
        "mem": dict(x=250, y=218, w=132, h=50, title="기억", sub="메모리·컨텍스트 관리"),
    }
    edges = {
        "goal>model": "M132,96 L205,96", "model>act": "M355,104 Q440,112 470,173",
        "act>env": "M470,227 Q452,300 438,322", "env>obs": "M306,336 L232,336",
        "obs>mem": "M184,309 Q200,262 224,243", "mem>model": "M262,193 L272,126",
    }
    steps = [
        dict(node="goal", edge=None, title="목표를 받는다",
             desc="사용자가 목표와 제약을 줍니다. 프로젝트 지침과 쓸 수 있는 스킬·도구 목록이 함께 컨텍스트에 들어갑니다."),
        dict(node="model", edge="goal>model", title="생각하고 계획한다",
             desc="모델이 지금 상태에서 다음 한 걸음을 정합니다. 길게 추론하거나 여러 갈래를 탐색하기도 합니다."),
        dict(node="act", edge="model>act", title="행동한다",
             desc="도구를 호출하거나 코드를 실행하거나 화면을 조작합니다. 호출 형식은 공통 규격으로 수렴했습니다."),
        dict(node="env", edge="act>env", title="환경에서 실행된다",
             desc="격리된 실행 공간, 브라우저, 터미널이 행동을 실제로 수행합니다. 권한 확인과 보안 통제가 걸리는 지점입니다."),
        dict(node="obs", edge="env>obs", title="결과를 본다",
             desc="출력과 오류를 읽고 성공했는지 판단합니다. 실패했다면 무엇이 틀렸는지 스스로 정리합니다."),
        dict(node="mem", edge="obs>mem", title="남길 것을 기억한다",
             desc="다음에 쓸 사실과 절차를 메모리에 적고 컨텍스트를 줄입니다. 그리고 다시 생각 단계로 돌아갑니다."),
    ]
    return loop(nodes, edges, steps, back_edge="mem>model", back_to=1, title=title,
                footnote="끝났다고 판단할 때까지 2 ~ 6을 반복합니다", footnote_xy=(86, 388), **kw)


def mcp_a2a(title: str | None = "도구와 에이전트를 잇는 공통 규격", **kw) -> HTML:
    """MCP(에이전트 ↔ 도구)와 A2A(에이전트 ↔ 에이전트)의 메시지 흐름."""
    boxes = {
        "user": dict(x=380, y=40, w=190, h=46, title="사용자·애플리케이션", pill=True),
        "host": dict(x=380, y=190, w=240, h=96, title="호스트 에이전트", sub="모델 + 하니스",
                     tags=["AGENTS.md", "Agent Skills"]),
        "m1": dict(x=110, y=110, w=160, h=44, title="파일·데이터베이스", sub="MCP 서버", soft=True),
        "m2": dict(x=110, y=190, w=160, h=44, title="사내 API", sub="MCP 서버", soft=True),
        "m3": dict(x=110, y=270, w=160, h=44, title="SaaS 도구", sub="MCP 서버", soft=True),
        "a1": dict(x=650, y=150, w=170, h=48, title="원격 에이전트", sub="다른 팀·다른 프레임워크", soft=True),
        "a2": dict(x=650, y=240, w=170, h=48, title="원격 에이전트", sub="외부 조직", soft=True),
    }
    links = {"user-host": ["user", "host"], "host-m1": ["host", "m1"], "host-m2": ["host", "m2"],
             "host-m3": ["host", "m3"], "host-a1": ["host", "a1"], "host-a2": ["host", "a2"]}
    flows = {
        "mcp": dict(label="도구 호출 (MCP)", steps=[
            ["user-host", 1, "사용자가 목표를 줍니다", "“지난 분기 매출 보고서를 정리해 줘”"],
            ["host-m2", 1, "서버가 제공하는 도구 목록을 확인합니다", "tools/list. 목록은 캐시할 수 있습니다"],
            ["host-m2", 1, "필요한 도구를 호출합니다", "tools/call. 요청마다 필요한 정보를 모두 싣는 무상태 방식"],
            ["host-m2", -1, "결과가 컨텍스트로 돌아옵니다", "에이전트는 이 결과를 읽고 다음 행동을 정합니다"],
            ["host-m1", 1, "다른 서버에도 같은 방식으로 요청합니다", "서버가 달라도 규격은 하나입니다"],
            ["host-m1", -1, "필요한 자료가 모였습니다", ""],
            ["user-host", -1, "정리한 결과를 돌려줍니다", ""]]),
        "a2a": dict(label="다른 에이전트에 위임 (A2A)", steps=[
            ["user-host", 1, "사용자가 목표를 줍니다", "“출장 일정에 맞춰 항공과 숙소를 잡아 줘”"],
            ["host-a1", -1, "에이전트 카드에서 상대의 능력을 확인합니다", "v1.0부터 서명된 카드로 신원을 검증합니다"],
            ["host-a1", 1, "작업(Task)을 보냅니다", "상대의 내부 구조나 도구는 몰라도 됩니다"],
            ["host-a1", -1, "진행 상황을 받습니다", "오래 걸리는 작업은 상태를 갱신하며 이어집니다"],
            ["host-a1", 1, "추가 입력이 필요하면 답합니다", ""],
            ["host-a1", -1, "산출물(Artifact)을 받습니다", ""],
            ["user-host", -1, "결과를 사용자에게 전합니다", ""]]),
    }
    groups = [(110, 72, "MCP: 에이전트와 도구 사이"), (650, 104, "A2A: 에이전트와 에이전트 사이")]
    notes = [(380, 334, "격리 실행은 OpenSandbox, 모델 연결은 Open Responses, 학습·평가는 OpenEnv", "t2"),
             (380, 356, "모두 Agentic AI Foundation(리눅스 재단) 소속 프로젝트", "t3")]
    return sequence(boxes, links, flows, groups=groups, notes=notes, title=title, **kw)


# ================================================================ 2027.2.0에서 더한 부품
# 코드 추적 · 배열과 정렬 · 행렬 곱셈과 히트맵 · 그래프와 탐색 · 신경망 · 토큰과 어텐션 · 퀴즈 · 비교

def _num(v) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.3g}"
    return str(v)


# ---------------------------------------------------------------- 코드 추적 (trace)

TRACE_CSS = """
#{id} .tw{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:12px}
@media (max-width:720px){#{id} .tw{grid-template-columns:1fr}}
#{id} .code{font:500 14px/1.65 MONO;color:var(--ink);background:#fff;border:1px solid var(--rule);border-radius:10px;padding:8px 0;max-height:420px;overflow:auto}
#{id} .ln{display:grid;grid-template-columns:38px 1fr;white-space:pre;padding:0 10px 0 0;border-left:4px solid transparent}
#{id} .ln i{font-style:normal;color:var(--ink3);text-align:right;padding-right:10px;user-select:none}
#{id} .ln.prev{background:var(--tint)}
#{id} .ln.cur{background:#FFF4C2;border-left-color:var(--yellow)}
#{id} .side{display:flex;flex-direction:column;gap:10px}
#{id} .box{background:#fff;border:1px solid var(--rule);border-radius:10px;padding:8px 10px}
#{id} .box h4{margin:0 0 6px;font-size:13px;color:var(--navy)}
#{id} table{border-collapse:collapse;width:100%;font:500 13.5px MONO}
#{id} td{border-top:1px solid #eef1f5;padding:3px 6px;vertical-align:top;word-break:break-all}
#{id} td:first-child{color:var(--purple);font-weight:700;width:34%}
#{id} tr.chg td{background:#FFF4C2}
#{id} pre.out{margin:0;font:500 13px/1.5 MONO;white-space:pre-wrap;min-height:2.6em;max-height:140px;overflow:auto}
""".replace("MONO", MONO)

TRACE_JS = """
const code=$('.code'),tb=$('tbody'),out=$('.out');
const lines=D.lines.map((s,i)=>{const d=H('div',{class:'ln'},code);H('i',{},d).textContent=i+1;H('span',{},d).textContent=s||' ';return d;});
function go(i){const s=D.steps[i],p=D.steps[i-1];
  lines.forEach((d,j)=>{d.classList.toggle('cur',j===s.l-1);d.classList.toggle('prev',!!p&&j===p.l-1&&p.l!==s.l);});
  const c=lines[s.l-1];if(c){const top=c.offsetTop-code.offsetTop;if(top<code.scrollTop||top>code.scrollTop+code.clientHeight-30)code.scrollTop=top-60;}
  tb.innerHTML='';s.vars.forEach(([k,v,ch])=>{const r=H('tr',{class:ch?'chg':''},tb);H('td',{},r).textContent=k;H('td',{},r).textContent=v;});
  if(!s.vars.length)H('tr',{},tb,'<td colspan=2>(아직 없음)</td>');
  out.textContent=s.out;
  const ev=s.ev==='return'?` · 반환값 ${s.ret}`:s.ev==='exception'?` · 오류 ${s.ret}`:'';
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} 단계 · ${esc(s.fn)} · ${s.l}번째 줄${esc(ev)}<small>${esc(s.note||'')}</small>`;}
stepper(D.steps.length,go);
"""


class _TraceLimit(Exception):
    pass


def _short(v, n=60) -> str:
    try:
        r = repr(v)
    except Exception:
        r = f"<{type(v).__name__}>"
    return r if len(r) <= n else r[: n - 1] + "…"


def _run_trace(src: str, call=None, max_steps: int = 200):
    import contextlib
    import io
    import sys
    import types

    fname = "<suanviz-trace>"
    code = compile(src, fname, "exec")
    ns = dict(call[2]) if call else {}
    ns.setdefault("__name__", "__suanviz__")
    steps, buf, last = [], io.StringIO(), {}

    def snapshot(frame):
        items = []
        for k, v in frame.f_locals.items():
            if k.startswith("__") or isinstance(v, (types.ModuleType, types.FunctionType, type)):
                continue
            items.append((k, _short(v)))
        return items

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != fname:
            return None
        if event in ("line", "return", "exception"):
            if len(steps) >= max_steps:
                raise _TraceLimit
            fn = frame.f_code.co_name
            fn = "전체 코드" if fn == "<module>" else f"{fn}()"
            vs = snapshot(frame)
            prev = last.get(fn, {})
            row = [[k, v, k not in prev or prev[k] != v] for k, v in vs]
            last[fn] = dict(vs)
            step = dict(l=frame.f_lineno, fn=fn, vars=row, out=buf.getvalue()[-1500:], ev=event, ret="")
            if event == "return":
                step["ret"] = _short(arg)
            if event == "exception":
                step["ret"] = f"{arg[0].__name__}: {arg[1]}"
            if steps and steps[-1]["ev"] == "line" and event == "return" and steps[-1]["l"] == step["l"]:
                steps[-1] = step
            else:
                steps.append(step)
        return tracer

    old = sys.gettrace()
    note = ""
    try:
        with contextlib.redirect_stdout(buf):
            sys.settrace(tracer)
            try:
                if call:
                    exec(code, ns)                       # 함수 정의만 (추적하지 않을 줄은 아래에서 지움)
                    steps.clear()
                    last.clear()
                    ns[call[0]](*call[1])
                else:
                    exec(code, ns)
            finally:
                sys.settrace(old)
    except _TraceLimit:
        note = f"단계가 많아 처음 {max_steps}단계만 보여 줍니다"
    except Exception as e:  # 코드의 오류도 추적 결과로 보여 줍니다
        note = f"{type(e).__name__}: {e}"
    if steps:
        steps[-1]["out"] = buf.getvalue()[-1500:]
        if note.startswith("단계가 많아"):
            steps[-1]["note"] = note
        elif note:
            while len(steps) > 1 and steps[-1]["ev"] == "return" and steps[-2]["ev"] in ("exception", "line"):
                steps.pop()                    # 오류 뒤에 따라오는 「반환」 단계는 지웁니다
            steps[-1].update(ev="exception", ret=note, out=buf.getvalue()[-1500:])
    return steps


def trace(code, *args, title: str | None = None, max_steps: int = 200, interval: float = 1.2,
          autoplay: bool | None = None, repeat: bool | None = False) -> HTML:
    """코드를 한 줄씩 실행하며 지금 줄, 변수 값의 변화, 출력을 함께 보여 줍니다.

    code: 실행할 코드 문자열, 또는 함수 (함수면 args를 넣어 호출합니다)
        sv.trace('''total = 0\\nfor i in range(4):\\n    total += i\\nprint(total)''')
        sv.trace(binary_search, [1, 3, 5, 7, 9], 7)
    """
    import inspect
    import textwrap

    if callable(code):
        try:
            src = textwrap.dedent(inspect.getsource(code))
        except (OSError, TypeError):
            raise ValueError("함수의 소스 코드를 찾을 수 없습니다. 노트북 셀이나 .py 파일에 정의한 함수를 넘기거나, 코드를 문자열로 넘기세요") from None
        steps = _run_trace(src, call=(code.__name__, args, getattr(code, "__globals__", {})), max_steps=max_steps)
    else:
        src = textwrap.dedent(str(code)).strip("\n")
        steps = _run_trace(src, max_steps=max_steps)
    lines = src.split("\n")
    if not steps:
        steps = [dict(l=1, fn="전체 코드", vars=[], out="", ev="line", ret="")]
    body = (_title(title) + '<div class="panel needjs"><div class="tw"><div class="code"></div><div class="side">'
            '<div class="box"><h4>변수</h4><table><tbody></tbody></table></div>'
            '<div class="box"><h4>출력</h4><pre class="out"></pre></div></div></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(f"<li><code>{_e(s)}</code></li>" for s in lines)
    return _render("trace", TRACE_CSS, body, TRACE_JS, dict(lines=lines, steps=steps, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 배열과 정렬 (array, sort_demo, search_demo)

ARR_CSS = """
#{id} .arr{display:flex;align-items:flex-end;gap:6px;height:230px;padding:10px 8px 0}
#{id} .arr.cells{height:auto;align-items:stretch}
#{id} .it{flex:1 1 0;min-width:0;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%}
#{id} .bx{width:100%;background:#DCE6FB;border:1.5px solid #9DB8F5;border-radius:6px 6px 2px 2px;transition:height .35s,background .25s,border-color .25s;
  display:flex;align-items:flex-start;justify-content:center;font:800 13px FONT;color:var(--navy);padding-top:3px;overflow:hidden}
#{id} .cells .bx{height:54px!important;border-radius:8px;align-items:center;font-size:18px;padding:0}
#{id} .it.hi .bx{background:#FFE58A;border-color:var(--yellow)}
#{id} .it.sw .bx{background:#E5D6F3;border-color:var(--purple)}
#{id} .it.ok .bx{background:var(--navy);border-color:var(--navy);color:#fff}
#{id} .it.dim .bx{opacity:.35}
#{id} .idx{font:600 11px MONO;color:var(--ink3);margin-top:3px}
#{id} .ptr{font:800 12px FONT;color:var(--purple);min-height:18px}
""".replace("FONT", FONT).replace("MONO", MONO)

ARR_JS = """
const box=$('.arr');if(D.cells)box.classList.add('cells');
const n=Math.max(...D.frames.map(f=>f.values.length));
const items=[...Array(n)].map((_,i)=>{const it=H('div',{class:'it'},box);const b=H('div',{class:'bx'},it);
  H('div',{class:'idx'},it).textContent=i;const p=H('div',{class:'ptr'},it);return{it,b,p};});
const hi=Math.max(1,...D.frames.flatMap(f=>f.values.map(v=>Math.abs(+v)||0)));
function go(i){const f=D.frames[i],S=k=>new Set(f[k]||[]);const h=S('hi'),w=S('sw'),o=S('ok'),dm=S('dim');
  items.forEach((e,j)=>{const v=f.values[j];e.it.style.visibility=v===undefined?'hidden':'visible';
    e.b.textContent=v===undefined?'':v;if(!D.cells)e.b.style.height=Math.max(8,92*Math.abs(+v||0)/hi)+'%';
    e.it.className='it'+(h.has(j)?' hi':'')+(w.has(j)?' sw':'')+(o.has(j)?' ok':'')+(dm.has(j)?' dim':'');
    e.p.textContent=Object.entries(f.ptr||{}).filter(([k,x])=>x===j).map(([k])=>k).join(' ');});
  $('.caption').innerHTML=`${i+1} / ${D.frames.length} · ${esc(f.title||'')}<small>${esc(f.desc||'')}</small>`;}
stepper(D.frames.length,go);
"""


def array(frames, *, title: str | None = None, cells: bool = False, interval: float = 0.9,
          autoplay: bool | None = None, repeat: bool | None = False) -> HTML:
    """배열이 단계마다 어떻게 바뀌는지 보여 줍니다. 정렬·탐색·스택·큐에 씁니다.

    frames: [{"values": [...], "hi": 비교 중인 칸, "sw": 바뀐 칸, "ok": 확정된 칸, "dim": 흐리게 할 칸,
              "ptr": {"i": 2, "j": 3}, "title": 짧은 제목, "desc": 설명}]
    cells=True면 막대 대신 숫자 칸으로 그립니다 (탐색, 스택·큐에 알맞음).
    """
    frames = [_norm(dict(f)) for f in frames]
    body = _title(title) + '<div class="panel needjs"><div class="arr"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = _li("처음", ", ".join(map(str, frames[0]["values"]))) + _li("끝", ", ".join(map(str, frames[-1]["values"])))
    return _render("arr", ARR_CSS, body, ARR_JS, dict(frames=frames, cells=cells, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


def _sort_frames(data, algo: str, limit: int = 400):
    a = list(data)
    n = len(a)
    F = [dict(values=list(a), title="시작", desc=f"{n}개의 수를 {dict(bubble='버블', selection='선택', insertion='삽입', merge='병합', quick='퀵').get(algo, algo)} 정렬합니다")]
    add = lambda **k: F.append(dict(values=list(a), **k)) if len(F) < limit else None
    done = []
    if algo == "bubble":
        for i in range(n - 1):
            swapped = False
            for j in range(n - 1 - i):
                add(hi=[j, j + 1], ok=list(done), title="비교", desc=f"{a[j]}와 {a[j + 1]}를 비교합니다")
                if a[j] > a[j + 1]:
                    a[j], a[j + 1] = a[j + 1], a[j]
                    swapped = True
                    add(sw=[j, j + 1], ok=list(done), title="교환", desc="앞이 더 크므로 자리를 바꿉니다")
            done.insert(0, n - 1 - i)
            add(ok=list(done), title=f"{i + 1}회전 끝", desc=f"가장 큰 수 {a[n - 1 - i]}가 맨 뒤로 갔습니다")
            if not swapped:
                done = list(range(n))
                add(ok=done, title="일찍 끝", desc="한 번도 바꾸지 않았으니 이미 정렬되어 있습니다")
                break
    elif algo == "selection":
        for i in range(n - 1):
            m = i
            for j in range(i + 1, n):
                add(hi=[m, j], ok=list(done), ptr=dict(최소=m, j=j), title="최솟값 찾기", desc=f"지금까지 최솟값 {a[m]}와 {a[j]}를 비교합니다")
                if a[j] < a[m]:
                    m = j
            a[i], a[m] = a[m], a[i]
            done.append(i)
            add(sw=[i, m] if i != m else [i], ok=list(done), title="자리 확정", desc=f"최솟값 {a[i]}를 {i}번 칸에 놓습니다")
    elif algo == "insertion":
        done = [0]
        for i in range(1, n):
            j = i
            add(hi=[i], ok=list(range(i)), title="꺼내기", desc=f"{a[i]}를 앞쪽 정렬된 부분에 끼워 넣습니다")
            while j > 0 and a[j - 1] > a[j]:
                a[j - 1], a[j] = a[j], a[j - 1]
                j -= 1
                add(sw=[j, j + 1], ok=list(range(i + 1)), title="한 칸 앞으로", desc="앞의 수가 더 크므로 바꿉니다")
    elif algo == "merge":
        def outside(lo, hi):
            return [k for k in range(n) if k < lo or k >= hi]

        def ms(lo, hi):
            if hi - lo <= 1:
                return
            mid = (lo + hi) // 2
            add(dim=outside(lo, hi), hi=list(range(lo, hi)), ptr=dict(mid=mid), title="나누기",
                desc=f"{lo} ~ {hi - 1}번 칸을 반으로 나눕니다 ({lo} ~ {mid - 1} | {mid} ~ {hi - 1})")
            ms(lo, mid)
            ms(mid, hi)
            left, right = a[lo:mid], a[mid:hi]
            i = j = 0
            for k in range(lo, hi):
                if j >= len(right) or (i < len(left) and left[i] <= right[j]):
                    a[k] = left[i]
                    i += 1
                    side = "왼쪽"
                else:
                    a[k] = right[j]
                    j += 1
                    side = "오른쪽"
                add(dim=outside(lo, hi), sw=[k], ok=list(range(lo, k)), title="합치기",
                    desc=f"두 묶음의 맨 앞 중 더 작은 {a[k]}({side})를 {k}번 칸에 놓습니다")
            add(dim=outside(lo, hi), ok=list(range(lo, hi)), title="합치기 끝", desc=f"{lo} ~ {hi - 1}번 칸이 정렬되었습니다")
        ms(0, n)
    elif algo == "quick":
        fixed = []

        def qs(lo, hi):
            if lo > hi:
                return
            if lo == hi:
                fixed.append(lo)
                return
            pv = a[hi]
            i = lo
            add(hi=[hi], ok=list(fixed), dim=[k for k in range(n) if k < lo or k > hi], ptr=dict(pivot=hi, i=i), title="기준값 고르기",
                desc=f"{lo} ~ {hi}번 칸에서 맨 끝 {_josa(pv, "을를")} 기준값(pivot)으로 삼습니다")
            for j in range(lo, hi):
                add(hi=[j, hi], ok=list(fixed), dim=[k for k in range(n) if k < lo or k > hi], ptr=dict(pivot=hi, i=i, j=j), title="기준값과 비교",
                    desc=f"{a[j]} {'<' if a[j] < pv else '≥'} {pv}" + (" → 작으니 앞쪽(i)으로 보냅니다" if a[j] < pv else " → 그대로 둡니다"))
                if a[j] < pv:
                    a[i], a[j] = a[j], a[i]
                    if i != j:
                        add(sw=[i, j], ok=list(fixed), dim=[k for k in range(n) if k < lo or k > hi], ptr=dict(pivot=hi, i=i, j=j), title="앞으로 보내기",
                            desc=f"{a[i]}를 {i}번 칸으로 옮깁니다")
                    i += 1
            a[i], a[hi] = a[hi], a[i]
            fixed.append(i)
            add(sw=[i, hi] if i != hi else [i], ok=list(fixed), dim=[k for k in range(n) if k < lo or k > hi], title="기준값 자리 확정",
                desc=f"기준값 {_josa(pv, "을를")} {i}번 칸에 놓습니다. 왼쪽은 모두 작고 오른쪽은 모두 크거나 같습니다")
            qs(lo, i - 1)
            qs(i + 1, hi)
        qs(0, n - 1)
    else:
        raise ValueError("algo는 bubble, selection, insertion, merge, quick 중 하나입니다")
    F.append(dict(values=list(a), ok=list(range(n)), title="정렬 완료", desc=f"비교·교환 단계 {len(F) - 1}번"))
    return F


def sort_demo(data, algo: str = "bubble", *, title: str | None = None, **kw) -> HTML:
    """정렬 과정을 막대로 보여 줍니다. algo: "bubble", "selection", "insertion", "merge"(병합), "quick"(퀵)."""
    name = dict(bubble="버블 정렬", selection="선택 정렬", insertion="삽입 정렬", merge="병합 정렬", quick="퀵 정렬")[algo]
    return array(_sort_frames(data, algo), title=title or name, **kw)


def search_demo(data, target, *, binary: bool = True, title: str | None = None, **kw) -> HTML:
    """탐색 과정을 칸으로 보여 줍니다. binary=True면 이진 탐색(정렬된 배열), False면 순차 탐색."""
    a = list(data)
    F = []
    if binary:
        lo, hi = 0, len(a) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            dim = [k for k in range(len(a)) if k < lo or k > hi]
            F.append(dict(values=a, hi=[mid], dim=dim, ptr=dict(lo=lo, mid=mid, hi=hi), title="가운데 확인",
                          desc=f"가운데 값 {_josa(a[mid], '과와')} 찾는 값 {_josa(target, '을를')} 비교합니다"))
            if a[mid] == target:
                F.append(dict(values=a, ok=[mid], dim=dim, title="찾음", desc=f"{mid}번 칸에서 찾았습니다. 비교 {sum(f['title'] == '가운데 확인' for f in F)}번"))
                break
            if a[mid] < target:
                lo = mid + 1
                F.append(dict(values=a, dim=[k for k in range(len(a)) if k < lo or k > hi], title="오른쪽 절반",
                              desc=f"{a[mid]} < {target}이므로 왼쪽 절반은 버립니다"))
            else:
                hi = mid - 1
                F.append(dict(values=a, dim=[k for k in range(len(a)) if k < lo or k > hi], title="왼쪽 절반",
                              desc=f"{a[mid]} > {target}이므로 오른쪽 절반은 버립니다"))
        else:
            F.append(dict(values=a, dim=list(range(len(a))), title="없음", desc=f"{target}은 배열에 없습니다"))
    else:
        for i, v in enumerate(a):
            F.append(dict(values=a, hi=[i], dim=list(range(i)), ptr=dict(i=i), title="하나씩 확인", desc=f"{v} == {target} ?"))
            if v == target:
                F.append(dict(values=a, ok=[i], title="찾음", desc=f"{i + 1}번 비교해서 찾았습니다"))
                break
        else:
            F.append(dict(values=a, dim=list(range(len(a))), title="없음", desc=f"{len(a)}번 모두 비교했지만 없습니다"))
    return array(F, title=title or ("이진 탐색" if binary else "순차 탐색"), cells=True, **kw)


# ---------------------------------------------------------------- 행렬 곱셈과 히트맵 (matmul, heatmap)

MAT_CSS = """
#{id} .mw{display:flex;align-items:center;justify-content:center;gap:14px;flex-wrap:wrap;padding:8px}
#{id} .op{font:800 22px FONT;color:var(--ink3)}
#{id} .mt{display:flex;flex-direction:column;align-items:center;gap:4px}
#{id} .mt b{font-size:13px;color:var(--navy)}
#{id} table.m{border-collapse:separate;border-spacing:3px}
#{id} table.m td{min-width:40px;height:36px;text-align:center;font:700 14px MONO;background:#fff;border:1.5px solid var(--rule);border-radius:6px;padding:0 6px;transition:background .25s,border-color .25s}
#{id} table.m td.r{background:#E7EFFD;border-color:var(--accent)}
#{id} table.m td.c{background:#EFE5F8;border-color:var(--purple)}
#{id} table.m td.now{background:#FFE58A;border-color:var(--yellow)}
#{id} table.m td.done{background:var(--tint);color:var(--navy)}
#{id} table.m td.empty{color:transparent}
""".replace("FONT", FONT).replace("MONO", MONO)

MAT_JS = """
const w=$('.mw');
function tbl(name,M){const d=H('div',{class:'mt'},w);H('b',{},d).textContent=name;const t=H('table',{class:'m'},d);
  return M.map(r=>{const tr=H('tr',{},t);return r.map(v=>{const td=H('td',{},tr);td.textContent=v;return td;});});}
const A=tbl(D.names[0],D.A);H('span',{class:'op'},w,'×');const B=tbl(D.names[1],D.B);H('span',{class:'op'},w,'=');const C=tbl(D.names[2],D.C);
function go(k){const s=D.steps[k];
  A.forEach((r,i)=>r.forEach(td=>td.className=i===s.i?'r':''));
  B.forEach(r=>r.forEach((td,j)=>td.className=j===s.j?'c':''));
  C.forEach((r,i)=>r.forEach((td,j)=>{const idx=i*D.C[0].length+j,me=s.i*D.C[0].length+s.j;
    td.className=idx===me?'now':idx<me?'done':'empty';}));
  $('.caption').innerHTML=`${esc(D.names[2])}[${s.i}, ${s.j}] = ${esc(s.expr)}<small>${esc(D.names[0])}의 ${s.i}번 행과 ${esc(D.names[1])}의 ${s.j}번 열을 짝지어 곱하고 모두 더합니다</small>`;}
stepper(D.steps.length,go);
"""


def matmul(A, B, *, names=("A", "B", "C"), title: str | None = "행렬 곱셈", interval: float = 1.6,
           autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """행렬 곱셈 C = A × B를 칸 하나씩 계산하며 보여 줍니다. (행렬은 6×6 이하를 권장)"""
    A = [list(r) for r in A]
    B = [list(r) for r in B]
    if len(A[0]) != len(B):
        raise ValueError(f"A의 열 수({len(A[0])})와 B의 행 수({len(B)})가 같아야 합니다")
    m, k, n = len(A), len(B), len(B[0])
    C, steps = [[0] * n for _ in range(m)], []
    for i in range(m):
        for j in range(n):
            terms = [(A[i][t], B[t][j]) for t in range(k)]
            C[i][j] = sum(a * b for a, b in terms)
            steps.append(dict(i=i, j=j, expr=" + ".join(f"{_num(a)}×{_num(b)}" for a, b in terms) + f" = {_num(C[i][j])}"))
    fmt = lambda M: [[_num(v) for v in r] for r in M]
    body = _title(title) + '<div class="panel needjs"><div class="mw"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = _li(f"{names[2]} = {names[0]} × {names[1]}", "; ".join(" ".join(r) for r in fmt(C)))
    return _render("mat", MAT_CSS, body, MAT_JS,
                   dict(A=fmt(A), B=fmt(B), C=fmt(C), steps=steps, names=list(names), interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


HEAT_CSS = """
#{id} .hw{overflow-x:auto;padding:6px}
#{id} table.h{border-collapse:separate;border-spacing:2px;margin:0 auto}
#{id} table.h th{font:700 12.5px FONT;color:var(--ink2);padding:2px 6px;white-space:nowrap}
#{id} table.h th.rl{text-align:right}
#{id} table.h td{min-width:42px;height:34px;text-align:center;font:700 12.5px MONO;border-radius:4px;padding:0 4px}
#{id}.js table.h td{opacity:0;transition:opacity .35s}
#{id}.js table.h td.in{opacity:1}
#{id} .legend{display:flex;align-items:center;gap:8px;justify-content:center;font-size:12px;color:var(--ink2);margin:6px}
#{id} .legend i{display:inline-block;width:160px;height:10px;border-radius:5px;background:linear-gradient(90deg,#F4F7FD,#427EF0,#003096)}
""".replace("FONT", FONT).replace("MONO", MONO)

HEAT_JS = """
const tds=$$('table.h td');let ts=[];
function reset(){ts.forEach(cancel);ts=[];tds.forEach(t=>t.classList.remove('in'));}
function play(){reset();$('.restart').textContent='다시 재생';tds.forEach(t=>ts.push(later(()=>t.classList.add('in'),RM?0:(+t.dataset.r)*120+(+t.dataset.c)*25)));}
revealer(play,reset);
"""


def _heat_color(t: float) -> tuple[str, str]:
    stops = [(0, (244, 247, 253)), (0.6, (66, 126, 240)), (1, (0, 48, 150))]
    t = max(0.0, min(1.0, t))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            u = (t - a) / (b - a)
            c = tuple(round(x + (y - x) * u) for x, y in zip(ca, cb))
            return "#%02x%02x%02x" % c, ("#fff" if t > 0.55 else "#1A1F36")
    return "#003096", "#fff"


def heatmap(M, *, rows=None, cols=None, title: str | None = None, fmt: str = "{:.2f}", vmin=None, vmax=None,
            row_title: str = "", col_title: str = "", autoplay: bool | None = None) -> HTML:
    """값의 크기를 색으로 보여 줍니다. 어텐션 가중치, 혼동 행렬, 상관계수, 거리표에 씁니다."""
    M = [list(map(float, r)) for r in M]
    flat = [v for r in M for v in r]
    lo = min(flat) if vmin is None else vmin
    hi = max(flat) if vmax is None else vmax
    rows = rows or [str(i) for i in range(len(M))]
    cols = cols or [str(j) for j in range(len(M[0]))]
    head = f'<tr><th class="rl">{_e(row_title)}</th>' + "".join(f"<th>{_e(c)}</th>" for c in cols) + "</tr>"
    trs = []
    for i, r in enumerate(M):
        tds = []
        for j, v in enumerate(r):
            bg, fg = _heat_color((v - lo) / (hi - lo) if hi > lo else 0.5)
            tds.append(f'<td data-r="{i}" data-c="{j}" style="background:{bg};color:{fg}">{_e(fmt.format(v))}</td>')
        trs.append(f'<tr><th class="rl">{_e(rows[i])}</th>{"".join(tds)}</tr>')
    body = (_title(title) + f'<div class="panel"><div class="hw"><table class="h">{head}{"".join(trs)}</table></div>'
            f'<div class="legend">{_e(fmt.format(lo))}<i></i>{_e(fmt.format(hi))}'
            + (f" · 세로: {_e(row_title)}" if row_title else "") + (f" · 가로: {_e(col_title)}" if col_title else "")
            + "</div>" + _controls(False) + "</div>")
    return _render("heat", HEAT_CSS, body, HEAT_JS, {}, autoplay=autoplay)


# ---------------------------------------------------------------- 그래프와 탐색 (graph, bfs, dfs)

GRAPH_CSS = """
#{id} .gl{stroke:#C9D3E6;stroke-width:2.2;transition:stroke .25s,stroke-width .25s}
#{id} .gl.on{stroke:var(--navy);stroke-width:5}
#{id} .gl.used{stroke:var(--navy);stroke-width:3}
#{id} .gw{font:700 11.5px FONT;fill:var(--ink2);paint-order:stroke;stroke:#fff;stroke-width:4}
#{id} .gn circle{fill:#fff;stroke:var(--navy);stroke-width:2.2;transition:fill .25s}
#{id} .gn text{font:800 14px FONT;text-anchor:middle;dominant-baseline:central;fill:var(--navy)}
#{id} .gn.visited circle{fill:var(--navy)}#{id} .gn.visited text{fill:#fff}
#{id} .gn.front circle{fill:#E5D6F3;stroke:var(--purple)}
#{id} .gn.on circle{fill:var(--yellow);stroke:var(--navy);stroke-width:3.5;filter:drop-shadow(0 0 7px rgba(252,192,0,.95))}#{id} .gn.on text{fill:var(--navy)}
#{id} .side{font:700 13.5px FONT;color:var(--purple);margin:0 10px}
""".replace("FONT", FONT)

GRAPH_JS = """
const st=$('.stage');let G={},E=[],ctl=null;
function draw(W){st.innerHTML='';const Hh=D.height,pad=34;
  const svg=S('svg',{viewBox:`0 0 ${W} ${Hh}`,role:'img','aria-label':D.title||'그래프'},st);
  if(D.directed)S('defs',{},svg).innerHTML='<marker id="'+root.id+'-ga" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>';
  const P=id=>{const n=D.pos[id];return[pad+n[0]*(W-2*pad),pad+n[1]*(Hh-2*pad)];};
  E=D.edges.map(e=>{let [x1,y1]=P(e[0]),[x2,y2]=P(e[1]);if(D.directed){const dx=x2-x1,dy=y2-y1,L=Math.hypot(dx,dy)||1;x2-=dx/L*21;y2-=dy/L*21;}
    const l=S('line',{x1,y1,x2,y2,class:'gl'},svg);if(D.directed)l.setAttribute('marker-end',`url(#${root.id}-ga)`);
    if(e[2]!=null&&e[2]!=='')S('text',{x:(x1+x2)/2,y:(y1+y2)/2-4,class:'gw','text-anchor':'middle'},svg,e[2]);return{e,l};});
  G={};D.nodes.forEach(n=>{const [x,y]=P(n.id),g=S('g',{class:'gn',transform:`translate(${x},${y})`},svg);
    S('circle',{r:19},g);const t=S('text',{},g,n.label);fitText(t,32,14,9);g._t=t;G[n.id]=g;});
  if(ctl&&ctl.cur>=0)go(ctl.cur);}
const key=(a,b)=>D.directed?a+'>'+b:[a,b].sort().join('|');
function go(i){const s=D.steps[i]||{},on=new Set(s.on||[]),vis=new Set(s.visited||[]),fr=new Set(s.front||[]);
  const eo=new Set((s.edges||[]).map(e=>key(e[0],e[1]))),eu=new Set((s.used||[]).map(e=>key(e[0],e[1])));
  const hd=new Set(s.hide||[]),lb=s.labels||{};
  for(const id in G){G[id].setAttribute('class','gn'+(vis.has(id)?' visited':'')+(fr.has(id)?' front':'')+(on.has(id)?' on':''));
    G[id].style.display=hd.has(id)?'none':'';const n=D.nodes.find(x=>x.id===id);const L=lb[id]!=null?lb[id]:n.label;
    if(G[id]._t.textContent!==String(L)){G[id]._t.textContent=L;fitText(G[id]._t,32,14,9);}}
  E.forEach(({e,l})=>{const k=key(e[0],e[1]);l.setAttribute('class','gl'+(eu.has(k)?' used':'')+(eo.has(k)?' on':''));
    l.style.display=(hd.has(e[0])||hd.has(e[1]))?'none':'';});
  $('.caption').innerHTML=`${D.steps.length>1?(i+1)+'. ':''}${esc(s.title||'')}<small>${esc(s.desc||'')}</small>`;
  $('.side').textContent=s.side||'';}
draw(Math.max(320,st.clientWidth||900));
ctl=stepper(Math.max(1,D.steps.length),go);
onResize(st,w=>draw(Math.max(320,w)));
"""


def _layout(ids, edges, layout, root):
    import math
    import random

    n = len(ids)
    if layout == "circle" or n <= 2:
        return {v: (0.5 + 0.48 * math.cos(2 * math.pi * k / n - math.pi / 2),
                    0.5 + 0.48 * math.sin(2 * math.pi * k / n - math.pi / 2)) for k, v in enumerate(ids)}
    adj = {v: [] for v in ids}
    for a, b, *_ in edges:
        adj[a].append(b)
        adj[b].append(a)
    if layout == "tree":
        r = root if root is not None else ids[0]
        level, order, q = {r: 0}, [r], [r]
        while q:
            u = q.pop(0)
            for w in adj[u]:
                if w not in level:
                    level[w] = level[u] + 1
                    order.append(w)
                    q.append(w)
        for v in ids:
            level.setdefault(v, max(level.values()) + 1)
        depth = max(level.values()) or 1
        pos = {}
        for d in range(depth + 1):
            row = [v for v in order + [x for x in ids if x not in order] if level[v] == d]
            for k, v in enumerate(row):
                pos[v] = ((k + 1) / (len(row) + 1), d / depth)
        return pos
    # 힘 기반 배치 (항상 같은 모양이 나오도록 시드 고정)
    rnd = random.Random(2027)
    pos = {v: [rnd.random(), rnd.random()] for v in ids}
    kk = math.sqrt(1.0 / n)
    t = 0.12
    for _ in range(300):
        disp = {v: [0.0, 0.0] for v in ids}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
                d = math.hypot(dx, dy) or 1e-3
                f = kk * kk / d
                disp[a][0] += dx / d * f; disp[a][1] += dy / d * f
                disp[b][0] -= dx / d * f; disp[b][1] -= dy / d * f
        for a, b, *_ in edges:
            dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
            d = math.hypot(dx, dy) or 1e-3
            f = d * d / kk
            disp[a][0] -= dx / d * f; disp[a][1] -= dy / d * f
            disp[b][0] += dx / d * f; disp[b][1] += dy / d * f
        for v in ids:
            dx, dy = disp[v]
            d = math.hypot(dx, dy) or 1e-3
            pos[v][0] += dx / d * min(d, t)
            pos[v][1] += dy / d * min(d, t)
        t *= 0.985
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    sx = (max(xs) - min(xs)) or 1
    sy = (max(ys) - min(ys)) or 1
    return {v: ((p[0] - min(xs)) / sx, (p[1] - min(ys)) / sy) for v, p in pos.items()}


def graph(nodes, edges, steps=(), *, directed: bool = False, layout: str = "auto", root=None,
          title: str | None = None, height: int = 360, interval: float = 1.6, autoplay: bool | None = None,
          repeat: bool | None = False) -> HTML:
    """그래프(노드와 간선)를 그리고, 단계마다 노드·간선을 밝힙니다. 트리, 네트워크, 상태 전이, 탐색에 씁니다.

    nodes: ["A", "B", ...] 또는 [{"id", "title"(표시 이름), "x", "y"(0 ~ 1, 선택)}]
    edges: [("A", "B"), ("A", "C", 가중치), ...]
    steps: [{"on": [지금 노드], "visited": [방문한 노드], "front": [대기 중인 노드],
             "edges": [지금 간선], "used": [쓴 간선], "title", "desc", "side": 오른쪽 아래 문구,
             "hide": [아직 없는 노드 — 노드와 이어진 간선을 감춤], "labels": {노드: 이 단계에 보일 값}}]
    트리가 자라는 과정(BST 삽입)은 hide로, 값이 자리를 바꾸는 과정(힙)은 labels로 보여 줍니다.
    layout: "auto"(힘 기반), "tree"(root부터 층층이), "circle"
    """
    ns = []
    for n in nodes:
        n = _norm(n) if isinstance(n, dict) else dict(id=n)
        n["id"] = str(n["id"])
        n["label"] = str(n.get("title", n["id"]))
        ns.append(n)
    es = [[str(e[0]), str(e[1]), _num(e[2]) if len(e) > 2 else ""] for e in edges]
    ids = [n["id"] for n in ns]
    if all("x" in n and "y" in n for n in ns):
        pos = {n["id"]: (n["x"], n["y"]) for n in ns}
    else:
        pos = _layout(ids, es, layout, None if root is None else str(root))
    steps = [_norm(dict(s)) for s in steps] or [dict(title=title or "", desc="")]
    for s in steps:
        for k in ("on", "visited", "front"):
            s[k] = [str(x) for x in s.get(k, [])]
        for k in ("edges", "used"):
            s[k] = [[str(a), str(b)] for a, b, *_ in s.get(k, [])]
        s["hide"] = [str(x) for x in s.get("hide", [])]
        s["labels"] = {str(k): str(v) for k, v in s.get("labels", {}).items()}
    body = (_title(title) + '<div class="panel needjs"><div class="stage"></div><p class="side"></p>'
            '<p class="caption" aria-live="polite"></p>' + (_controls() if len(steps) > 1 else "") + '</div>')
    fb = _li("노드", ", ".join(ids)) + _li("간선", ", ".join(f"{a}-{b}" for a, b, _ in es))
    return _render("graph", GRAPH_CSS, body, GRAPH_JS,
                   dict(nodes=ns, edges=es, pos={k: list(v) for k, v in pos.items()}, steps=steps, directed=directed,
                        title=title, height=height, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay if len(steps) > 1 else False, repeat=repeat)


def _search(nodes, edges, start, how, directed):
    adj = {}
    for n in nodes:
        adj[str(n if not isinstance(n, dict) else n["id"])] = []
    for a, b, *_ in edges:
        adj[str(a)].append(str(b))
        if not directed:
            adj[str(b)].append(str(a))
    for v in adj:
        adj[v].sort()
    start = str(start)
    steps, visited, used = [], [], []
    name = "큐" if how == "bfs" else "스택"
    box = [start]
    parent = {start: None}
    steps.append(dict(front=[start], title="시작", desc=f"시작 노드 {start}를 {name}에 넣습니다", side=f"{name}: {start}"))
    while box:
        u = box.pop(0) if how == "bfs" else box.pop()
        if u in visited:
            continue
        visited.append(u)
        if parent[u] is not None:
            used.append([parent[u], u])
        new = [w for w in adj[u] if w not in visited and w not in box]
        for w in (new if how == "bfs" else reversed(new)):
            box.append(w)
            parent.setdefault(w, u)
            if how == "dfs":
                parent[w] = u
        steps.append(dict(on=[u], visited=list(visited), front=list(box), edges=[[u, w] for w in new], used=list(used),
                          title=f"{u} 방문", desc=(f"이웃 {', '.join(new)}를 {name}에 넣습니다" if new else "새로 넣을 이웃이 없습니다"),
                          side=f"{name}: {', '.join(box) if box else '(비었음)'} · 방문 순서: {' → '.join(visited)}"))
    steps.append(dict(visited=list(visited), used=list(used), title="탐색 끝",
                      desc=f"방문 순서: {' → '.join(visited)}", side=f"{_josa(name, "이가")} 비었습니다"))
    return steps


def bfs(nodes, edges, start, *, directed: bool = False, title: str | None = "너비 우선 탐색 (BFS)", **kw) -> HTML:
    """너비 우선 탐색을 큐와 함께 보여 줍니다. 가까운 노드부터 방문합니다."""
    return graph(nodes, edges, _search(nodes, edges, start, "bfs", directed), directed=directed, title=title, **kw)


def dfs(nodes, edges, start, *, directed: bool = False, title: str | None = "깊이 우선 탐색 (DFS)", **kw) -> HTML:
    """깊이 우선 탐색을 스택과 함께 보여 줍니다. 한 방향으로 끝까지 간 뒤 돌아옵니다."""
    return graph(nodes, edges, _search(nodes, edges, start, "dfs", directed), directed=directed, title=title, **kw)


# ---------------------------------------------------------------- 신경망 (network)

NET_CSS = """
#{id} .ne{stroke:#D5DDEC;stroke-width:1.2}
#{id} .ne.f{stroke:var(--accent);stroke-width:2;stroke-dasharray:6 6;animation:sv-flow .8s linear infinite}
#{id} .ne.b{stroke:var(--purple);stroke-width:2;stroke-dasharray:6 6;animation:sv-flow .8s linear infinite reverse}
@keyframes sv-flow{to{stroke-dashoffset:-12}}
@media (prefers-reduced-motion:reduce){#{id} .ne.f,#{id} .ne.b{animation:none}}
#{id} .nn{fill:#fff;stroke:var(--navy);stroke-width:2;transition:fill .3s}
#{id} .nn.f{fill:var(--accent)}#{id} .nn.b{fill:var(--purple)}#{id} .nn.done{fill:#DCE6FB}
#{id} .nl{font:800 13px FONT;text-anchor:middle;fill:var(--navy)}
#{id} .nm{font:600 11.5px FONT;text-anchor:middle;fill:var(--ink3)}
""".replace("FONT", FONT)

NET_JS = """
const st=$('.stage');let N=[],Ed=[],ctl=null;
function draw(W){st.innerHTML='';const L=D.layers,Hh=D.height,top=34,bot=34;
  const svg=S('svg',{viewBox:`0 0 ${W} ${Hh}`,role:'img','aria-label':'신경망'},st);
  const xs=L.map((_,i)=>L.length===1?W/2:60+(W-120)*i/(L.length-1));
  const P=(i,k)=>{const n=Math.min(L[i],D.maxn),sp=Math.min(46,(Hh-top-bot)/Math.max(n,1));return[xs[i],top+(Hh-top-bot)/2+(k-(n-1)/2)*sp];};
  Ed=[];for(let i=0;i<L.length-1;i++){const g=[];for(let a=0;a<Math.min(L[i],D.maxn);a++)for(let b=0;b<Math.min(L[i+1],D.maxn);b++){
    const [x1,y1]=P(i,a),[x2,y2]=P(i+1,b);g.push(S('line',{x1,y1,x2,y2,class:'ne'},svg));}Ed.push(g);}
  N=L.map((c,i)=>{const g=[];const n=Math.min(c,D.maxn);for(let k=0;k<n;k++){const [x,y]=P(i,k);g.push(S('circle',{cx:x,cy:y,r:13,class:'nn'},svg));}
    S('text',{x:xs[i],y:16,class:'nl'},svg,D.names[i]);S('text',{x:xs[i],y:Hh-10,class:'nm'},svg,c>D.maxn?`${c}개 중 ${D.maxn}개`:`${c}개`);return g;});
  if(ctl&&ctl.cur>=0)go(ctl.cur);}
function go(i){const s=D.steps[i];
  N.forEach((g,l)=>g.forEach(c=>c.setAttribute('class','nn'+(l===s.node?' '+s.dir:'')+(s.done.includes(l)?' done':''))));
  Ed.forEach((g,l)=>g.forEach(e=>e.setAttribute('class','ne'+(l===s.edge?' '+s.dir:''))));
  $('.caption').innerHTML=`${i+1}. ${esc(s.title)}<small>${esc(s.desc)}</small>`;}
draw(Math.max(320,st.clientWidth||900));
ctl=stepper(D.steps.length,go);
onResize(st,w=>draw(Math.max(320,w)));
"""


def network(layers, *, names=None, backward: bool = True, title: str | None = "신경망의 순전파와 역전파",
            height: int = 340, max_nodes: int = 8, interval: float = 1.8, autoplay: bool | None = None,
            repeat: bool | None = None) -> HTML:
    """층별 노드 수(예: [4, 6, 6, 3])로 신경망을 그리고, 순전파(하늘색)와 역전파(보라색)를 차례로 보여 줍니다."""
    L = list(layers)
    names = list(names) if names else (["입력층"] + [f"은닉층 {i}" for i in range(1, len(L) - 1)] + ["출력층"])
    steps = [dict(node=0, edge=-1, dir="f", done=[], title=f"{names[0]}에 값이 들어옵니다",
                  desc="입력 하나하나가 노드 하나입니다. 예: 이미지의 픽셀, 표의 열")]
    for i in range(len(L) - 1):
        steps.append(dict(node=-1, edge=i, dir="f", done=list(range(i + 1)), title=f"{names[i]} → {names[i + 1]}",
                          desc="값마다 가중치를 곱해 더하고 편향을 더합니다 (행렬 곱셈 한 번)"))
        last = i + 1 == len(L) - 1
        steps.append(dict(node=i + 1, edge=-1, dir="f", done=list(range(i + 1)), title=f"{names[i + 1]} 계산",
                          desc="출력값과 정답을 비교해 손실을 구합니다" if last else "활성화 함수(예: ReLU)를 거쳐 다음 층으로 보냅니다"))
    if backward:
        for i in range(len(L) - 2, -1, -1):
            steps.append(dict(node=-1, edge=i, dir="b", done=[], title=f"역전파: {names[i + 1]} → {names[i]}",
                              desc="손실을 줄이려면 이 층의 가중치를 어느 쪽으로 얼마나 바꿔야 하는지(기울기) 거꾸로 계산합니다"))
        steps.append(dict(node=-1, edge=-1, dir="b", done=list(range(len(L))), title="가중치 갱신",
                          desc="모든 가중치를 기울기 반대 방향으로 조금씩 옮깁니다. 이것이 학습 한 번입니다"))
    body = _title(title) + '<div class="panel needjs"><div class="stage"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = "".join(_li(s["title"], s["desc"]) for s in steps)
    return _render("net", NET_CSS, body, NET_JS,
                   dict(layers=L, names=names, steps=steps, height=height, maxn=max_nodes, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 토큰과 어텐션 (tokens, attention)

TOK_CSS = """
#{id} .src{font:600 16px FONT;margin:4px 8px 10px;color:var(--ink2)}
#{id} .toks{display:flex;flex-wrap:wrap;gap:8px;padding:4px 8px 10px}
#{id} .tk{border-radius:8px;padding:6px 10px 4px;border:1.5px solid;display:flex;flex-direction:column;align-items:center;min-width:44px}
#{id}.js .tk{opacity:0;transform:translateY(8px) scale(.9);transition:opacity .35s,transform .35s}
#{id}.js .tk.in{opacity:1;transform:none}
#{id} .tk b{font:700 16px MONO;white-space:pre}
#{id} .tk small{font:600 11px MONO;color:var(--ink2)}
#{id} .meta{font-size:13px;color:var(--ink2);margin:0 8px}
""".replace("FONT", FONT).replace("MONO", MONO)

TOK_JS = """
const ts=$$('.tk');let T=[];
function reset(){T.forEach(cancel);T=[];ts.forEach(t=>t.classList.remove('in'));}
function play(){reset();$('.restart').textContent='다시 재생';ts.forEach((t,i)=>T.push(later(()=>t.classList.add('in'),RM?0:150+i*170)));}
revealer(play,reset);
"""

_TOK_COLORS = [("#E7EFFD", "#427EF0"), ("#EFE5F8", "#6D319E"), ("#FFF4C2", "#FCC000"), ("#E3E9F6", "#003096"),
               ("#F5E8FD", "#A842EA")]


def tokens(pieces, ids=None, *, text: str | None = None, title: str | None = "문장이 토큰으로 나뉩니다",
           autoplay: bool | None = None) -> HTML:
    """토큰화 결과를 색깔 조각과 번호로 보여 줍니다. 공백은 ␣로 표시합니다.

    pieces: ["안녕", "하세요", "!"] (tokenizer의 결과), ids: 토큰 번호 목록 (선택)
    """
    chips = []
    for i, p in enumerate(pieces):
        bg, bd = _TOK_COLORS[i % len(_TOK_COLORS)]
        shown = str(p).replace(" ", "␣") or "∅"
        tid = f"<small>{_e(ids[i])}</small>" if ids is not None else ""
        chips.append(f'<span class="tk" style="background:{bg};border-color:{bd}"><b>{_e(shown)}</b>{tid}</span>')
    src = f'<div class="src">「{_e(text)}」</div>' if text else ""
    meta = f'<p class="meta">토큰 {len(pieces)}개' + (f" · 글자 {len(text)}자" if text else "") + "</p>"
    body = _title(title) + f'<div class="panel">{src}<div class="toks">{"".join(chips)}</div>{meta}' + _controls(False) + "</div>"
    return _render("tok", TOK_CSS, body, TOK_JS, {}, autoplay=autoplay)


ATT_CSS = """
#{id} .ak rect{fill:#fff;stroke:var(--rule);stroke-width:1.5;transition:fill .25s,stroke .25s}
#{id} .ak text{font:700 14px MONO;text-anchor:middle;dominant-baseline:central}
#{id} .ak.q rect{fill:#FFE58A;stroke:var(--yellow);stroke-width:2.5}
#{id} .ak.k rect{stroke:var(--accent)}
#{id} .aw{fill:none;stroke:var(--accent);stroke-linecap:round}
#{id} .lab{font:700 12px FONT;fill:var(--ink3)}
#{id} .pct{font:700 11px FONT;text-anchor:middle;fill:var(--navy)}
""".replace("FONT", FONT).replace("MONO", MONO)

ATT_JS = """
const st=$('.stage'),n=D.tokens.length;let ctl=null,Q=[],K=[],arcs=null,pcts=null,X=()=>0,Wd=0;
function draw(W){st.innerHTML='';Wd=W;const Hh=230,y1=46,y2=190,pad=52;
  const svg=S('svg',{viewBox:`0 0 ${W} ${Hh}`,role:'img','aria-label':'어텐션'},st);
  S('text',{x:8,y:y1+4,class:'lab'},svg,'질문');S('text',{x:8,y:y2+4,class:'lab'},svg,'참고');
  const bw=Math.max(30,Math.min(90,(W-pad-12)/n-8));X=i=>n===1?(pad+W)/2:pad+bw/2+(W-pad-bw-12)*i/(n-1);
  arcs=S('g',{},svg);pcts=S('g',{},svg);
  const mk=(i,y,cls)=>{const g=S('g',{class:'ak '+cls,transform:`translate(${X(i)},${y})`},svg);S('rect',{x:-bw/2,y:-16,width:bw,height:32,rx:7},g);
    const t=S('text',{},g,D.tokens[i]);fitText(t,bw-8,14,9);g.style.cursor='pointer';g.addEventListener('click',()=>{ctl.stop();ctl.show(i);});return g;};
  Q=D.tokens.map((_,i)=>mk(i,y1,''));K=D.tokens.map((_,i)=>mk(i,y2,''));
  if(ctl&&ctl.cur>=0)go(ctl.cur);}
function go(i){const w=D.weights[i];Q.forEach((g,j)=>g.setAttribute('class','ak'+(j===i?' q':'')));
  const mx=Math.max(...w);K.forEach((g,j)=>{g.setAttribute('class','ak'+(w[j]>=mx*0.5?' k':''));
    g.querySelector('rect').style.fill=`rgba(66,126,240,${(0.08+0.6*w[j]/mx).toFixed(2)})`;});
  arcs.innerHTML='';pcts.innerHTML='';
  w.forEach((v,j)=>{if(v<0.02)return;const x1=X(i),x2=X(j);
    const p=S('path',{d:`M${x1},62 C${x1},120 ${x2},110 ${x2},174`,class:'aw','stroke-width':(1+14*v/mx).toFixed(1),opacity:(0.25+0.75*v/mx).toFixed(2)},arcs);
    S('text',{x:x2,y:222,class:'pct'},pcts,Math.round(v*100)+'%');});
  const top=w.map((v,j)=>[v,j]).sort((a,b)=>b[0]-a[0]).slice(0,3).map(([v,j])=>`${D.tokens[j]} ${Math.round(v*100)}%`);
  $('.caption').innerHTML=`「${esc(D.tokens[i])}」가 주목하는 토큰<small>${esc(top.join(' · '))}</small>`;}
draw(Math.max(320,st.clientWidth||900));
ctl=stepper(n,go);
onResize(st,w=>draw(Math.max(320,w)));
"""


def attention(tokens_, weights, *, title: str | None = "어텐션: 각 토큰이 어디를 보는가", interval: float = 2.0,
              autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """토큰마다 다른 토큰에 주는 어텐션 가중치를 선의 굵기로 보여 줍니다.

    tokens_: 토큰 목록, weights: n×n 행렬 (i행 = i번 토큰이 각 토큰에 주는 가중치, 행의 합은 1)
    위 줄의 토큰을 누르면 그 토큰 기준으로 바뀝니다.
    """
    toks = [str(t) for t in tokens_]
    W = [list(map(float, r)) for r in weights]
    if len(W) != len(toks) or any(len(r) != len(toks) for r in W):
        raise ValueError("weights는 토큰 수 × 토큰 수 행렬이어야 합니다")
    body = _title(title) + '<div class="panel needjs"><div class="stage"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = "".join(_li(t, " · ".join(f"{toks[j]} {W[i][j]:.0%}" for j in range(len(toks)))) for i, t in enumerate(toks))
    return _render("att", ATT_CSS, body, ATT_JS, dict(tokens=toks, weights=W, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 퀴즈 (quiz)

QUIZ_CSS = """
#{id} .qz{display:flex;flex-direction:column;gap:12px}
#{id} .q{background:#fff;border:1px solid var(--rule);border-radius:10px;padding:12px 14px}
#{id} .q h4{margin:0 0 8px;font-size:15.5px}
#{id} .q h4 em{font-style:normal;color:var(--accent);margin-right:6px}
#{id} .ch{display:flex;flex-direction:column;gap:6px}
#{id} .ch button{text-align:left;font:600 14px FONT;border:1.5px solid var(--rule);background:#fff;border-radius:8px;padding:8px 12px;cursor:pointer;color:var(--ink)}
#{id} .ch button:hover{border-color:var(--accent)}
#{id} .ch button.right{background:#E7EFFD;border-color:var(--navy);color:var(--navy)}
#{id} .ch button.wrong{background:#F7E9EC;border-color:#C2405A;color:#8C1D33}
#{id} .ch button:disabled{cursor:default}
#{id} .ex{display:none;margin-top:8px;font-size:14px;color:var(--ink2);border-left:3px solid var(--yellow);padding-left:10px}
#{id} .q.answered .ex{display:block}
#{id} .score{font-weight:800;color:var(--navy);margin:6px 4px}
#{id} details{margin-top:6px;font-size:14px}
#{id}.js details{display:none}
""".replace("FONT", FONT)

QUIZ_JS = """
const qs=$$('.q');let right=0,done=0;const sc=$('.score');
function upd(){sc.textContent=`${qs.length}문제 중 ${done}문제 풂 · 정답 ${right}개`;}
qs.forEach((q,qi)=>{const ans=+q.dataset.a,bs=[...q.querySelectorAll('.ch button')];
  bs.forEach((b,bi)=>b.addEventListener('click',()=>{if(q.classList.contains('answered'))return;
    q.classList.add('answered');done++;if(bi===ans)right++;
    bs.forEach((x,xi)=>{x.disabled=true;if(xi===ans)x.classList.add('right');else if(xi===bi)x.classList.add('wrong');});
    const ex=q.querySelector('.ex');ex.textContent=(bi===ans?'정답입니다. ':'아쉽습니다. 정답은 '+(ans+1)+'번입니다. ')+(ex.dataset.t||'');upd();}));});
$('.restart').addEventListener('click',()=>{right=0;done=0;qs.forEach(q=>{q.classList.remove('answered');
  q.querySelectorAll('.ch button').forEach(b=>{b.disabled=false;b.className='';});});upd();});
upd();
"""


def quiz(questions, *, title: str | None = "퀴즈") -> HTML:
    """눌러서 바로 채점되는 객관식 퀴즈입니다.

    questions: [{"q": 질문, "choices": [보기, ...], "answer": 정답 번호(0부터), "explain": 해설}]
    """
    out = []
    for i, q in enumerate(questions):
        ch = "".join(f'<button type="button">{k + 1}. {_e(c)}</button>' for k, c in enumerate(q["choices"]))
        ans = int(q["answer"])
        out.append(f'<div class="q" data-a="{ans}"><h4><em>Q{i + 1}</em>{_e(q["q"])}</h4><div class="ch">{ch}</div>'
                   f'<p class="ex" data-t="{_e(q.get("explain", ""))}"></p>'
                   f'<details><summary>정답 보기</summary>{ans + 1}번. {_e(q.get("explain", ""))}</details></div>')
    body = (_title(title) + f'<div class="qz">{"".join(out)}</div><p class="score needjs"></p>'
            '<div class="bar needjs"><button class="btn ghost restart" type="button">다시 풀기</button></div>')
    return _render("quiz", QUIZ_CSS, body, QUIZ_JS, {})


# ---------------------------------------------------------------- 비교 (compare)

CMP_CSS = """
#{id} .cg{display:grid;grid-template-columns:minmax(90px,.7fr) minmax(0,1fr) minmax(0,1fr);gap:7px 9px;padding:2px 8px 8px 2px}
#{id} .hd{font-weight:900;font-size:16px;color:#fff;border-radius:10px;padding:8px 12px;text-align:center;border:2.5px solid var(--navy);box-shadow:4px 4px 0 var(--yellow)}
#{id} .ck{position:static;font-weight:800;font-size:13.5px;color:var(--navy);display:flex;align-items:center;padding:8px 6px}
#{id} .cl{background:#fff;border:1.5px solid var(--ring);border-radius:10px;padding:8px 12px;font-size:14.5px}
#{id} .cl.l{border-left:6px solid var(--accent)}#{id} .cl.r{border-left:6px solid var(--purple)}
#{id} .rw{display:contents}
#{id}.js .rw>*{opacity:0}
#{id}.js .rw>.in{animation:svrise .45s cubic-bezier(.2,.9,.3,1) both}
@media (max-width:560px){#{id} .cg{grid-template-columns:1fr 1fr}#{id} .ck,#{id} .cg>.sp{grid-column:1/-1;padding:6px 2px 0}}
"""

CMP_JS = """
const rs=$$('.rw .ck, .rw .cl');let T=[];
function reset(){T.forEach(cancel);T=[];rs.forEach(e=>e.classList.remove('in'));}
function play(){reset();$('.restart').textContent='다시 재생';
  rs.forEach(e=>T.push(later(()=>e.classList.add('in'),RM?0:200+(+e.dataset.r)*380+(e.classList.contains('r')?180:e.classList.contains('l')?90:0))));}
revealer(play,reset);
"""


def compare(rows, *, left: str = "A", right: str = "B", title: str | None = None, autoplay: bool | None = None) -> HTML:
    """두 대상을 항목별로 나란히 비교합니다. rows: [(항목, 왼쪽 값, 오른쪽 값), ...]

    예: sv.compare([("계산 방식", "몇 개를 빠르게", "수천 개를 동시에")], left="CPU", right="GPU")
    """
    cells = ['<span class="sp"></span>', f'<div class="hd" style="background:{BRAND["sky"]}">{_md(left)}</div>',
             f'<div class="hd" style="background:{BRAND["purple"]}">{_md(right)}</div>']
    for i, (k, a, b) in enumerate(rows):
        cells.append(f'<div class="rw"><div class="ck" data-r="{i}">{_md(k)}</div><div class="cl l" data-r="{i}">{_md(a)}</div>'
                     f'<div class="cl r" data-r="{i}">{_md(b)}</div></div>')
    body = _title(title) + f'<div class="panel"><div class="cg">{"".join(cells)}</div>' + _controls(False) + "</div>"
    return _render("cmp", CMP_CSS, body, CMP_JS, {}, autoplay=autoplay)


# ---------------------------------------------------------------- 셀 안 슬라이드 (slides · chapter)

# ---------------------------------------------------------------- 수식 (LaTeX)
# 글 속의 $...$를 LaTeX 수식으로 그립니다. matplotlib의 mathtext(Computer Modern 글꼴)로 글자 모양을 선으로 따서
# SVG로 넣으므로 외부 CDN · 글꼴 · 패키지 없이 Colab · 검토본 · 슬라이드 어디서나 같게 보입니다.
# 지원: 분수 \frac, 제곱근 \sqrt, 첨자 _ ^, \sum \int \lim, 그리스 문자, \mathbf, \left( \right), 화살표 · 부등호 등.
# 지원하지 않음: \begin{...} 환경(행렬은 [[a, b], [c, d]]처럼 글자로), 수식 안의 한글(한글은 $ 밖에 둡니다).

TEX_RE = re.compile(r"\$(?!\s)([^$\n]+?)(?<!\s)\$")
TEX_ERRORS: list = []        # 그리지 못한 수식 (검사용)


def _tex_prep(src: str) -> str:
    src = re.sub(r"(?<=[A-Za-z0-9}\)])\s*\\(log|ln|exp|sin|cos|tan|det|max|min|lim|arg)\b", r"\\,\\\1", src)   # n\log n의 띄어쓰기
    src = re.sub(r"\\frac(?=\s*\{)", r"\\dfrac", src)   # 글줄 속 분수도 분자 · 분모를 본문 크기로
    return src


@functools.lru_cache(maxsize=8192)
def _tex(src: str) -> str:
    """LaTeX 수식 하나 → 글자 크기(em)를 따라가는 인라인 SVG. 색은 둘레 글자색(currentColor)을 따릅니다."""
    try:
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        from matplotlib.path import Path as _MPath
        size = 10.0
        tp = TextPath((0, 0), f"${_tex_prep(src)}$", size=size, prop=FontProperties(math_fontfamily="cm"))
    except Exception as err:          # 문법 오류 · matplotlib 없음 → 수식 글자 그대로
        TEX_ERRORS.append((src, str(err).splitlines()[0][:160]))
        return f'<code class="sv-tex-raw">{_e(src)}</code>'
    f = lambda x, y: f"{x:.2f} {-y:.2f}"        # noqa: E731  (SVG는 y가 아래로)
    d = []
    for v, code in tp.iter_segments(curves=True, simplify=False):
        pts = [f(v[i], v[i + 1]) for i in range(0, len(v), 2)]
        if code == _MPath.MOVETO:
            d.append("M" + pts[0])
        elif code == _MPath.LINETO:
            d.append("L" + pts[0])
        elif code == _MPath.CURVE3:
            d.append("Q" + " ".join(pts))
        elif code == _MPath.CURVE4:
            d.append("C" + " ".join(pts))
        elif code == _MPath.CLOSEPOLY:
            d.append("Z")
    ex = tp.get_extents()
    pad = 0.5
    x0, x1 = ex.x0 - pad, ex.x1 + pad
    top, bot = max(ex.y1, 7.2) + pad, min(ex.y0, -2.2) - pad      # 글자 높이만큼은 늘 확보 (줄 높이가 출렁이지 않게)
    w, h = x1 - x0, top - bot
    return (f'<svg class="sv-tex" role="img" aria-label="{_e(src)}" viewBox="{x0:.2f} {-top:.2f} {w:.2f} {h:.2f}" '
            f'style="display:inline-block;width:{w / size:.3f}em;height:{h / size:.3f}em;vertical-align:{bot / size:.3f}em;overflow:visible">'
            f'<title>{_e(src)}</title><path fill="currentColor" d="{"".join(d)}"/></svg>')


def tex(src: str, size: int = 28) -> HTML:
    """수식 하나를 셀 출력으로 그립니다. sv.tex(r"\frac{a}{b}")"""
    return HTML(f'<div style="font-size:{int(size)}px;color:#1A1F36;padding:6px 0">{_tex(src)}</div>')


def _md(s) -> str:
    """한 줄 마크다운(**굵게**, `코드`, $수식$, 줄바꿈)을 HTML로 바꿉니다."""
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\$(?!\s)[^$\n]+?(?<!\s)\$)", "" if s is None else str(s)):
        if TEX_RE.fullmatch(part or ""):
            out.append(_tex(part[1:-1]))
        elif part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(f"<b>{_md(part[2:-2])}</b>")
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append(f"<code>{_e(part[1:-1])}</code>")
        else:
            out.append(_e(part).replace("\n", "<br>"))
    return "".join(out)


def chapter(n, title: str, sub: str = "", *, note: str = "") -> dict:
    """챕터 표지 슬라이드. sv.slides([sv.chapter(2, "정보의 표현", "핵심 문장"), ...])처럼 씁니다."""
    if isinstance(n, str) and n.strip().isdigit():     # '10'처럼 글자로 준 번호도 숫자로 다룹니다
        n = int(n)
    return dict(kind="chapter", n=n, title=title, sub=sub, note=note)


# ---------------------------------------------------------------- 이번 편의 자리 (9층 지도 · 챕터 위치)

STAGES = [("컴퓨터·프로그래밍 기초", 1, 5), ("컴퓨터 과학 핵심", 6, 12), ("웹·DB·클라우드·데이터 엔지니어링", 13, 17),
          ("AI 수학·데이터 과학", 18, 25), ("머신러닝", 26, 26), ("딥러닝", 27, 27), ("AI 응용 분야", 28, 37),
          ("LLM과 에이전트", 38, 44), ("최신 연구", 45, 54)]
STAGE_COLORS = ["#7DB0FF", "#5B93F5", "#427EF0", "#2E66E0", "#3B4BC8", "#5B3FB8", "#6D319E", "#8B3AC6", "#A842EA"]
_CTX: dict = {}   # 표지 셀(sv.title_card)이 이 편의 단계와 챕터를 적어 두면 챕터 표지가 위치 띠를 그립니다


def _stage_no(stage) -> int:
    import re as _re
    m = _re.search(r"(\d+)\s*단계", str(stage or ""))
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 9 else 0


def _glyph(k: int, c: str) -> str:
    """층마다의 모양(키캡 → 칩 → 서버 랙 → 다이 탑 → Perceptron → 겹 구 → 분야 구 → 토큰 고리 → 수정 결정)."""
    s = f'stroke="{c}" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"'
    f = f'fill="{c}"'
    g = [
        f'<path d="M6 30 L9 9 H31 L34 30 Z" {s}/><rect x="12" y="12" width="16" height="12" rx="2" {s}/>',
        f'<rect x="10" y="10" width="20" height="20" rx="2" {s}/>' + "".join(
            f'<path d="M{x} 6 V10 M{x} 30 V34 M6 {x} H10 M30 {x} H34" {s}/>' for x in (15, 20, 25)),
        f'<rect x="11" y="4" width="18" height="32" rx="2" {s}/>' + "".join(
            f'<path d="M14 {y} H26" {s}/><circle cx="15" cy="{y + 3}" r="1.4" {f}/>' for y in (10, 18, 26)),
        "".join(f'<rect x="{6 + i * 2}" y="{30 - i * 7}" width="{28 - i * 4}" height="5" rx="1" {s}/>' for i in range(4)),
        f'<circle cx="20" cy="12" r="6" {s}/>' + "".join(f'<path d="M{x} 34 L20 18" {s}/>' for x in (6, 13, 20, 27, 34)),
        f'<circle cx="20" cy="20" r="5" {f}/><circle cx="20" cy="20" r="10" {s} stroke-dasharray="3 3"/>'
        f'<circle cx="20" cy="20" r="15" {s} stroke-dasharray="3 4"/>',
        f'<circle cx="20" cy="20" r="13" {s}/><circle cx="20" cy="20" r="7" {s}/><circle cx="20" cy="20" r="2.5" {f}/>',
        f'<circle cx="20" cy="20" r="7" {s}/><ellipse cx="20" cy="20" rx="16" ry="6" {s} transform="rotate(-18 20 20)"/>'
        f'<rect x="3" y="20" width="5" height="4" {f}/><rect x="32" y="13" width="5" height="4" {f}/>',
        f'<path d="M20 3 L31 18 L20 37 L9 18 Z M9 18 H31 M20 3 L16 18 L20 37 L24 18 Z" {s}/>',
    ][k]
    return f'<svg viewBox="0 0 40 40" class="g">{g}</svg>'


def _journey_html(s: dict) -> str:
    """덱 첫머리: 9층 가운데 이 편의 층이 켜지고, 챕터 목록이 차례로 펼쳐집니다 (3초 안팎)."""
    st = _stage_no(s.get("stage"))
    ep = str(s.get("ep", "")).lstrip("#")
    chs = [c for c in s.get("chapters", ())]
    rows = []
    for k in range(8, -1, -1):
        name, a, b = STAGES[k]
        rng = f"#{a:02d}" + (f" ~ #{b:02d}" if b != a else "")
        here = k + 1 == st
        rows.append(f'<div class="jr{" here" if here else ""}" style="--c:{STAGE_COLORS[k]};--d:{(8 - k) * 55}ms">'
                    f'{_glyph(k, STAGE_COLORS[k] if here else "#9AA6C8")}<b>{k + 1}층</b><span>{_e(name)}</span><em>{rng}</em>'
                    + (f'<i class="pin">#{_e(ep)} 여기</i>' if here else "") + '</div>')
    nums = list(s.get("nums") or range(1, len(chs) + 1))
    num = lambda x: isinstance(x, int) and x > 0          # 0 · 「오프닝」 · 「정리」는 번호 없는 표지
    lab = lambda x: f"{x:02d}" if num(x) else "·"
    items = "".join(f'<li style="--d:{900 + i * 45}ms"><em>{lab(nums[i] if i < len(nums) else i + 1)}</em><span>{_e(c)}</span></li>'
                    for i, c in enumerate(chs))
    nch = sum(map(num, nums)) or len(chs)
    head = (f'<h2 class="s-h an">이번 편의 자리</h2><div class="s-sub an">9층 가운데 <b>{st}층 {_e(STAGES[st - 1][0])}</b>'
            f' · 챕터 {nch}개</div>') if st else '<h2 class="s-h an">이번 편의 자리</h2>'
    return (head + '<div class="jy"><div class="jstack">' + "".join(rows) + '</div>'
            f'<ol class="jch{" long" if len(chs) > 12 else ""}">{items}</ol></div>' + _wm_html())


def _chapter_strip(s: dict) -> str:
    """챕터 표지 아래: 지금 층과, 이 편 챕터 가운데 몇 번째인지를 1초 안에 채워 보여 줍니다."""
    ctx = s.get("ctx") or _CTX
    st, chs = _stage_no(ctx.get("stage")), list(ctx.get("chapters") or ())
    if not st or not chs:
        return ""
    idx = ctx.get("idx")
    if idx is None:
        t = str(s.get("title") or "")
        idx = next((i for i, c in enumerate(chs) if c == t or t.endswith(c) or c.endswith(t)), None)
        if idx is None and isinstance(s.get("n"), int) and 0 < s["n"] <= len(chs):
            idx = s["n"] - 1
    if idx is None:
        return ""
    n, num, nums = len(chs), s.get("n"), ctx.get("nums")
    total = sum(isinstance(x, int) and x > 0 for x in nums) if nums else n
    label = (f'챕터 <b>{num}</b> / {total}' if isinstance(num, int) and num > 0 else f'<b>오프닝</b>' if num == 0 else f'<b>{_e(num)}</b>' if num
             else f'챕터 <b>{idx + 1}</b> / {total}')
    segs = "".join(f'<i class="{"done" if i < idx else "now" if i == idx else ""}" style="--d:{120 + i * min(40, 700 // n)}ms"></i>'
                   for i in range(n))
    col = STAGE_COLORS[st - 1]
    return (f'<div class="s-jt an" style="--c:{col}"><div class="jl">{_glyph(st - 1, col)}<b>{st}층</b>'
            f'<span>{_e(STAGES[st - 1][0])}</span></div><div class="jt"><div class="js">{segs}</div>'
            f'<div class="jn">{label}</div></div></div>')


JOURNEY_CSS = """
SC .ss .jy{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:34px;margin-top:14px}
SC .ss .jstack{display:flex;flex-direction:column;gap:5px;justify-content:center}
SC .ss .jr{position:relative;display:grid;grid-template-columns:34px 46px minmax(0,1fr) auto;align-items:center;gap:8px;
  padding:4px 12px;border-radius:9px;font-size:17px;color:#7a839c;background:#F6F8FD}
SC .ss .jr .g{width:30px;height:30px}
SC .ss .jr b{font-weight:800;color:#9AA6C8}SC .ss .jr span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
SC .ss .jr em{font-style:normal;font-size:14px;color:#A2A2A2}
SC .ss .jr.here{background:var(--c);color:#fff;box-shadow:0 4px 14px rgba(0,48,150,.22)}
SC .ss .jr.here b,SC .ss .jr.here em{color:#fff}
SC .ss .jr.here .g{background:#fff;border-radius:7px;padding:2px}
SC .ss .jr .pin{position:absolute;right:-12px;top:50%;transform:translate(100%,-50%);font-style:normal;font-weight:900;font-size:16px;
  background:#FCC000;color:#1A1F36;border-radius:999px;padding:3px 12px;white-space:nowrap}
SC .ss .jch{list-style:none;margin:0;padding:0 0 0 70px;display:grid;grid-auto-rows:min-content;gap:6px;align-content:center}
SC .ss .jch.long{grid-template-columns:1fr 1fr;column-gap:16px}
SC .ss .jch li{display:flex;gap:10px;align-items:baseline;font-size:19px;line-height:1.3;padding:5px 0;border-bottom:1px solid #E3E9F6}
SC .ss .jch.long li{font-size:16px;padding:3px 0}
SC .ss .jch li em{font-style:normal;font-weight:800;color:#427EF0;font-size:.85em}
SC .ss .s-jt{display:flex;align-items:center;gap:22px;margin-top:34px;max-width:900px}
SC .ss .s-jt .jl{display:flex;align-items:center;gap:8px;font-size:17px;color:#555d70;white-space:nowrap}
SC .ss .s-jt .jl .g{width:34px;height:34px}SC .ss .s-jt .jl b{color:var(--c);font-weight:900}
SC .ss .s-jt .jt{flex:1;min-width:0;display:flex;align-items:center;gap:14px}
SC .ss .s-jt .js{flex:1;display:flex;gap:3px;height:12px}
SC .ss .s-jt .js i{flex:1;border-radius:3px;background:#E3E9F6}
SC .ss .s-jt .js i.done{background:var(--c);opacity:.55}SC .ss .s-jt .js i.now{background:#FCC000}
SC .ss .s-jt .jn{font-size:16px;color:#555d70;white-space:nowrap}SC .ss .s-jt .jn b{color:#003096;font-weight:900}
SC .ss.on .jr{animation:jin .38s cubic-bezier(.2,.7,.2,1) both;animation-delay:var(--d)}
SC .ss.on .jr.here{animation:jin .38s cubic-bezier(.2,.7,.2,1) both,jlit .5s .62s both;animation-delay:var(--d),.62s}
SC .ss.on .jr .pin{animation:jpin .45s .85s cubic-bezier(.3,1.5,.6,1) both}
SC .ss.on .jch li{animation:jin .32s ease-out both;animation-delay:var(--d)}
SC .ss.on .s-jt .js i.done,SC .ss.on .s-jt .js i.now{animation:jfill .25s ease-out both;animation-delay:var(--d)}
SC .ss.on .s-jt .js i.now{animation:jfill .25s ease-out both,jblink 1s 1.2s ease-in-out 2;animation-delay:var(--d),1.2s}
@keyframes jin{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@keyframes jlit{from{background:#F6F8FD;color:#7a839c}}
@keyframes jpin{from{opacity:0;transform:translate(130%,-50%) scale(.6)}to{opacity:1;transform:translate(100%,-50%)}}
@keyframes jfill{from{transform:scaleX(0);opacity:0}to{transform:none}}
@keyframes jblink{50%{opacity:.35}}
@media (prefers-reduced-motion:reduce){SC .ss.on .jr,SC .ss.on .jr .pin,SC .ss.on .jch li,SC .ss.on .s-jt .js i{animation:none}}
"""


# 슬라이드 내용 CSS. 노트북에서는 #{id} 아래에, HTML 덱에서는 덱의 선택자 아래에 붙습니다.
SLIDE_BODY_CSS = ("""
SC .ss{position:absolute;inset:0;display:none;flex-direction:column;padding:46px 64px 54px;background:#fff;color:#1A1F36;
  font-family:FONT;line-height:1.5;word-break:keep-all;overflow:hidden}
SC .ss.on{display:flex}
SC .ss .s-lb{position:absolute;left:0;top:0;bottom:0;width:8px;background:linear-gradient(#427EF0,#003096 60%,#6D319E)}
SC .ss .s-wm{position:absolute;top:24px;right:30px;display:flex;align-items:center;gap:6px;font:800 14px FONT;color:#003096;opacity:.9;z-index:2}
SC .ss .s-wm svg{width:24px;height:24px;flex:none}
SC .ss .s-wm .lg .dz{stroke:#A2A2A2;stroke-width:6;stroke-dasharray:7 7;stroke-linecap:round}
SC .ss .s-wm .lg .sp{fill:none;stroke:#003096;stroke-width:13;stroke-linejoin:round;stroke-linecap:round}
SC .ss .s-wm .lg .nd{fill:#fff;stroke:#003096;stroke-width:7}SC .ss .s-wm .lg .ng{fill:#fff;stroke:#A2A2A2;stroke-width:6}
SC .ss .s-h{margin:0 0 6px;padding-right:120px;font-size:36px;line-height:1.22;font-weight:800;color:#003096;letter-spacing:-.5px}
SC .ss .s-sub{font-size:19px;color:#555d70;margin-bottom:6px}
SC .ss .s-bd{flex:1;min-height:0;display:flex;flex-direction:column;gap:18px;margin-top:18px}
SC .ss .s-split{flex:1;min-height:0;display:grid;grid-template-columns:1fr 1.15fr;gap:32px;align-items:stretch}
SC .ss .s-split>*{min-width:0;min-height:0;display:flex;flex-direction:column;gap:16px}
SC .ss b:not(.s-fig *){font-weight:800;color:#003096}
SC .ss code:not(.s-fig *){font-family:MONO;font-size:.88em;background:#EEF4FE;color:#6D319E;border-radius:5px;padding:1px 6px}
SC .ss .s-pts{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:9px}
SC .ss .s-pts li{position:relative;padding:11px 16px 11px 38px;font-size:24px;line-height:1.5;border-radius:10px}
SC .ss .s-pts li:nth-child(odd){background:#F4F7FD}
SC .ss .s-pts li::before{content:"";position:absolute;left:15px;top:25px;width:10px;height:10px;border-radius:50%;background:#427EF0}
SC .ss .s-pts li .s2{display:block;font-size:19px;color:#555d70;margin-top:2px}
SC .ss .s-split .s-pts li{font-size:21px;padding:9px 14px 9px 34px}SC .ss .s-split .s-pts li::before{top:21px;left:13px}
SC .ss .s-tbl{width:100%;border-collapse:collapse;font-size:20px}
SC .ss .s-tbl th{background:#003096;color:#fff;text-align:left;padding:11px 15px;font-weight:700;font-size:17px}
SC .ss .s-tbl th:first-child{border-radius:9px 0 0 0}SC .ss .s-tbl th:last-child{border-radius:0 9px 0 0}
SC .ss .s-tbl th,SC .ss .s-tbl td{text-align:left!important}SC .ss .s-tbl td{padding:11px 15px;border-bottom:1px solid #E3E9F6;vertical-align:top}
SC .ss .s-tbl tr:nth-child(even) td{background:#EEF4FE}SC .ss .s-tbl td:first-child{font-weight:700;color:#003096}
SC .ss .s-cds{display:grid;gap:18px;grid-template-columns:repeat(var(--n),minmax(0,1fr))}
SC .ss .s-cd{border:1px solid #CFDDFB;border-top:5px solid var(--c);border-radius:12px;padding:16px 18px;background:#fff}
SC .ss .s-cd .s-k{font-size:15px;font-weight:800;color:var(--c);letter-spacing:.02em;display:flex;align-items:center;gap:8px}
SC .ss .s-cd .s-ic{flex:none;width:34px;height:34px;padding:6px;border-radius:9px;background:color-mix(in srgb,var(--c) 13%,#fff)}
SC .ss .s-cd .s-v{font-size:27px;font-weight:900;color:#1A1F36;margin:4px 0 6px;line-height:1.25}
SC .ss .s-cd .s-n{font-size:17px;color:#555d70;line-height:1.5}
SC .ss .s-cols{display:grid;gap:22px;grid-template-columns:repeat(var(--n),minmax(0,1fr));align-items:start}
SC .ss .s-col{border:1px solid #CFDDFB;border-radius:14px;overflow:hidden;display:flex;flex-direction:column}
SC .ss .s-col .s-ch{background:var(--c);color:#fff;font-weight:800;font-size:21px;padding:12px 20px}
SC .ss .s-col .s-pts{padding:12px}SC .ss .s-col .s-pts li{font-size:20px;padding:7px 12px 7px 32px;background:none}
SC .ss .s-col .s-pts li::before{top:19px;left:12px;background:var(--c)}
SC .ss .s-big{display:flex;flex-direction:column;align-items:center;justify-content:center;flex:1;text-align:center}
SC .ss .s-big .s-num{font-size:104px;font-weight:900;color:#003096;line-height:1;letter-spacing:-3px}
SC .ss .s-big .s-num small{font-size:.45em;margin-left:6px}
SC .ss .s-big .s-cap{font-size:22px;font-weight:700;margin-top:16px}SC .ss .s-big .s-cap2{font-size:17px;color:#555d70;margin-top:6px}
SC .ss .s-qt{flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center}
SC .ss .s-qt .s-q{font-size:46px;font-weight:800;color:#003096;line-height:1.35;letter-spacing:-1px}
SC .ss .s-qt .s-q::before{content:"“";display:block;font-size:110px;line-height:.6;color:#427EF0;height:50px}
SC .ss .s-qt .s-by{font-size:19px;color:#555d70;margin-top:22px}
SC .ss .s-call{border-left:5px solid #FCC000;background:#FFF8DC;border-radius:0 12px 12px 0;padding:13px 18px;font-size:20px;line-height:1.5}
SC .ss .s-call .s-cl{font-size:13px;font-weight:800;letter-spacing:1px;color:#9A6B00;margin-bottom:2px}
SC .ss pre.s-code{margin:0;background:#0B1A3F;color:#E6ECFA;border-radius:14px;padding:20px 24px;font:400 20px/1.6 MONO;white-space:pre-wrap;border-left:5px solid #FCC000}
SC .ss .s-gal{display:grid;gap:16px;grid-template-columns:repeat(var(--n),minmax(0,1fr));flex:1;min-height:0;grid-auto-rows:minmax(0,1fr)}
SC .ss .s-ph{margin:0;display:flex;flex-direction:column;gap:6px;min-width:0;min-height:0}
SC .ss .s-ph .im{flex:1;min-height:0;border-radius:10px;overflow:hidden;background:#F4F7FD;border:1px solid #E3E9F6}
SC .ss .s-ph img{width:100%;height:100%;object-fit:cover;display:block}
SC .ss .s-ph.contain img{object-fit:contain;background:#fff}
SC .ss .s-ph figcaption{display:flex;flex-direction:column;gap:1px;line-height:1.35}
SC .ss .s-ph figcaption b{font-size:17px;color:#1A1F36;font-weight:800}
SC .ss .s-ph figcaption .s-dsc{font-size:14px;color:#555d70}
SC .ss .s-ph figcaption .s-cr{font-size:11px;color:#8a91a3}SC .ss .s-ph figcaption .s-cr a{color:inherit;text-decoration:none}
SC .ss .s-col .s-ph{padding:10px 12px 0}SC .ss .s-col .s-ph .im{flex:none;height:150px}
SC .ss .s-fig{flex:1;min-height:0;position:relative}
SC .ss .s-fh{position:absolute;inset:0;display:flex;justify-content:center;align-items:flex-start;overflow:hidden}
SC .ss .s-fh>*{transform-origin:top center;width:100%;flex:none;margin:0!important}
SC .ss .s-fh .sv>.title{display:none}SC .ss .s-fh img{max-width:100%;height:auto}
SC .ss.s-chap{background:#fff;justify-content:center;padding:56px 76px 64px}
SC .ss.s-chap>*{position:relative;z-index:1}
SC .ss.s-chap .s-dg{position:absolute;inset:0;width:100%;height:100%;z-index:0}
SC .ss.s-chap .s-dg text{font:700 15px MONO;fill:#EDF1F9}
SC .ss.s-chap .s-dg text.k1{fill:#BFD3FB}SC .ss.s-chap .s-dg text.k2{fill:#D9C6EC}SC .ss.s-chap .s-dg text.k3{fill:#FFE38A}
SC .ss.s-chap .s-fade{position:absolute;inset:0;z-index:0;background:radial-gradient(ellipse 62% 95% at 30% 52%,#fff 52%,rgba(255,255,255,.82) 72%,rgba(255,255,255,0))}
SC .ss.s-chap>.s-wm{position:absolute;z-index:2;top:21px;right:24px;padding:3px 6px;border-radius:5px;background:rgba(255,255,255,.92)}
SC .ss.s-chap .s-brand{position:absolute;top:38px;left:76px;display:flex;align-items:center;gap:12px;font:800 18px FONT}
SC .ss.s-chap .s-brand svg{width:44px;height:44px}
SC .ss.s-chap .s-brand .sl{color:#003096}SC .ss.s-chap .s-brand i{color:#A2A2A2;font-style:normal;margin:0 2px}
SC .ss.s-chap .k1{color:#427EF0}SC .ss.s-chap .k2{color:#003096}SC .ss.s-chap .k3{color:#6D319E}
SC .ss.s-chap .s-badge{align-self:flex-start;display:inline-flex;align-items:baseline;gap:10px;background:#003096;color:#fff;
  font:900 44px/1.15 FONT;border-radius:14px;padding:6px 22px 9px;box-shadow:7px 7px 0 #FCC000;margin-bottom:30px;letter-spacing:-.5px}
SC .ss.s-chap .s-badge small{font-size:17px;font-weight:700;color:#BFD3FB;letter-spacing:0}
SC .ss.s-chap .s-ct{margin:0;font:900 64px/1.16 FONT;letter-spacing:-1.6px;max-width:900px}
SC .ss.s-chap .s-ct.long{font-size:48px;letter-spacing:-1.1px}SC .ss.s-chap .s-ct .t1{display:block;color:#003096}SC .ss.s-chap .s-ct .t2{display:block;color:#6D319E}
SC .ss.s-chap .s-acc{width:84px;height:6px;background:#FCC000;border-radius:3px;margin:26px 0 22px}
SC .ss.s-chap .s-cs{font-size:24px;color:#555d70;max-width:780px;line-height:1.55}
SC .ss.s-chap .s-cs b{color:#6D319E;font-weight:800}SC .ss.s-chap .s-cs code{background:#EEF4FE;color:#6D319E}
SC .ss.s-chap .s-chips{display:flex;flex-wrap:wrap;gap:8px;max-width:820px;margin-top:22px}
SC .ss.s-chap .s-chips span{border:1px solid #CFDDFB;border-radius:999px;padding:4px 13px;font-size:14px;font-weight:700;color:#003096;background:#EEF4FE}
SC .ss.s-chap .s-foot{position:absolute;left:76px;bottom:32px;font-size:15px;color:#8a91a3}
SC .ss.s-chap .s-stripe{position:absolute;left:0;right:0;bottom:0;height:9px;display:grid;grid-template-columns:1fr 1fr 1fr;z-index:1}
SC .ss.s-chap .s-stripe i:nth-child(1){background:#427EF0}SC .ss.s-chap .s-stripe i:nth-child(2){background:#003096}SC .ss.s-chap .s-stripe i:nth-child(3){background:#6D319E}
SC .ss.s-chap .lg .dz{stroke:#A2A2A2;stroke-width:6;stroke-dasharray:7 7;stroke-linecap:round}
SC .ss.s-chap .lg .sp{fill:none;stroke:#003096;stroke-width:13;stroke-linejoin:round;stroke-linecap:round}
SC .ss.s-chap .lg .nd{fill:#fff;stroke:#003096;stroke-width:7}SC .ss.s-chap .lg .ng{fill:#fff;stroke:#A2A2A2;stroke-width:6}
SC .ss.s-chap.on .lg .sp{stroke-dasharray:1;animation:svdraw 1.1s .15s cubic-bezier(.4,0,.2,1) both}
SC .ss.s-chap.on .s-badge{animation:svpop .5s .25s cubic-bezier(.3,1.5,.6,1) both}
@keyframes svdraw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
@keyframes svpop{from{opacity:0;transform:scale(.6)}to{opacity:1;transform:none}}
SC .ss .s-fh .bar:not(.modes),SC .ss .s-fh .hint{display:none!important}
SC .ss .s-fh .sv{background:transparent!important;padding:0!important;max-width:none!important;border-radius:0!important}
SC .ss .s-fh .sv .panel{background:transparent!important;border:0!important;padding:0!important;box-shadow:none!important}
SC .ss.on .an{animation:ssup .55s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--i)*70ms + 60ms)}
@keyframes ssup{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){SC .ss.on .an,SC .ss.s-chap.on .lg .sp,SC .ss.s-chap.on .s-badge{animation:none}}
""" + JOURNEY_CSS).replace("FONT", FONT).replace("MONO", MONO)


def slide_css(scope: str) -> str:
    """슬라이드 내용 CSS를 scope 선택자 아래로 돌려줍니다. (HTML 덱 생성기가 씁니다)"""
    return SLIDE_BODY_CSS.replace("SC ", scope + " ")


SLIDES_CSS = """
#{id}{padding:10px;max-width:1280px}
#{id} .s-stage{position:relative;width:100%;aspect-ratio:16/9;border-radius:10px;overflow:hidden;background:#fff;
  box-shadow:0 6px 24px rgba(0,48,150,.12);border:1px solid #E3E9F6}
#{id} .s-frame{position:absolute;left:0;top:0;width:1280px;height:720px;transform-origin:0 0}
#{id} .s-prog{position:absolute;left:0;right:0;bottom:0;height:4px;background:rgba(207,221,251,.5);z-index:5}
#{id} .s-stage .ss.s-chap .s-stripe{bottom:4px}
#{id}.single .s-stage{cursor:default}#{id}.single.stepfig .s-stage{cursor:pointer}
#{id}.single{padding:4px 0}
#{id} .s-prog i{display:block;height:100%;width:0;background:linear-gradient(90deg,#427EF0,#003096);transition:width .25s}
#{id} .bar .cnt{font:700 13px FONT;color:var(--ink2);font-variant-numeric:tabular-nums;margin:0 6px}
#{id} .bar .sp{flex:1}
#{id} .s-notes{display:none;margin:4px 6px 2px;padding:10px 14px;border-left:4px solid #FCC000;background:#FFF8DC;border-radius:0 8px 8px 0;
  font-size:14px;white-space:pre-wrap;color:var(--ink)}
#{id}.shownote .s-notes{display:block}
#{id}:fullscreen{background:#0B1A3F;padding:0;max-width:none;display:flex;flex-direction:column;justify-content:center}
#{id}:fullscreen .s-stage{width:min(100vw,calc((100vh - 52px) * 16 / 9));margin:0 auto;border-radius:0}
#{id}:fullscreen .bar{justify-content:center}#{id}:fullscreen .bar .cnt{color:#BFD3FB}
#{id}.svbig{position:fixed;inset:0;z-index:9999;max-width:none;background:#0B1A3F;border-radius:0;display:flex;flex-direction:column;justify-content:center}
#{id}.svbig .s-stage{width:min(100%,calc((100vh - 52px) * 16 / 9));margin:0 auto}
#{id}:not(.js) .s-stage{aspect-ratio:auto;overflow:visible;box-shadow:none;border:0}
#{id}:not(.js) .s-frame{position:static;width:auto;height:auto;transform:none}
#{id}:not(.js) .ss{display:flex;position:relative;inset:auto;min-height:420px;margin-bottom:14px;border:1px solid #E3E9F6;border-radius:10px}
""".replace("FONT", FONT) + SLIDE_BODY_CSS.replace("SC ", "#{id} ")

SLIDES_JS = """
const sl=$$('.ss'),n=sl.length,frame=$('.s-frame'),stage=$('.s-stage'),notes=$('.s-notes');let cur=-1;
function scale(w){frame.style.transform='scale('+((w||stage.clientWidth)/1280)+')';}
scale();onResize(stage,scale);
function mount(s){const f=s.querySelector('.s-fig');if(!f)return;const host=f.querySelector('.s-fh');if(host.childElementCount)return;
  host.innerHTML=f.querySelector('template').innerHTML;
  host.querySelectorAll('script').forEach(o=>{const x=document.createElement('script');for(const a of o.attributes)x.setAttribute(a.name,a.value);
    x.text=o.text;o.replaceWith(x);});
  const el=host.firstElementChild;if(!el)return;
  /* 그림을 자리에 꼭 맞게: 배율 k로 그릴 때 폭을 w/k로 주어 글자도 함께 커지게 하고, 맞는 가장 큰 k를 찾습니다 */
  function fit(){const h=host.clientHeight,w=host.clientWidth;if(!h||!w||!el.isConnected)return;let lo=.4,hi=1.6,i=0;
    const set=k=>{el.style.width=(w/k)+'px';el.style.transform='scale('+k.toFixed(4)+')';},ok=k=>(el.scrollHeight||1)*k<=h+1;
    set(hi);(function loop(){requestAnimationFrame(()=>requestAnimationFrame(()=>{if(!el.isConnected)return;
      if(i===0&&ok(hi))return;const k=(lo+hi)/2;if(i>0){if(ok(k))lo=k;else hi=k;}
      if(++i<8){set((lo+hi)/2);loop();return;}set(lo);}));})();}
  [60,900].forEach(t=>later(fit,t));}
function unmount(s){s.querySelectorAll('.s-fh').forEach(h=>h.innerHTML='');}
function step(){const r=cur>=0&&sl[cur].querySelector('.s-fh .sv');return r&&r._svStep||null;}
let flick=null;
function flicker(s){if(flick){stopEvery(flick);flick=null;}const T=s.querySelectorAll('.s-dg text');if(!T.length||RM)return;
  flick=every(()=>{for(let k=0;k<14;k++){const t=T[Math.floor(Math.random()*T.length)];t.textContent=t.textContent==='0'?'1':'0';
    const q=Math.random();t.setAttribute('class',q<.07?'k1':q<.11?'k2':q<.135?'k3':'');}},150);}
function show(i){i=Math.max(0,Math.min(n-1,i));if(i===cur)return;if(cur>=0){sl[cur].classList.remove('on');unmount(sl[cur]);}
  cur=i;sl[i].classList.add('on');mount(sl[i]);flicker(sl[i]);if($('.cnt'))$('.cnt').textContent=(i+1)+' / '+n;
  if($('.s-prog i'))$('.s-prog i').style.width=((i+1)/n*100)+'%';if(notes)notes.textContent=D.notes[i]||'(노트 없음)';}
function fwd(){const a=step();if(a&&a.cur+1<a.n){a.stop();a.show(a.cur+1,'next');return;}show(cur+1);}
function back(){const a=step();if(a&&a.cur>0){a.stop();a.show(a.cur-1,'jump');return;}show(cur-1);}
const on=(q,f)=>{const e=$(q);if(e)e.addEventListener('click',f);};
on('.sprev',back);on('.snext',fwd);on('.snote',()=>root.classList.toggle('shownote'));
/* 한 장짜리(sv.slide): 슬라이드를 누르면 그림의 다음 단계, 끝나면 처음 단계로 */
if(D.single)stage.addEventListener('click',e=>{if(e.target.closest('a,button,input,select,textarea'))return;
  const a=step();if(!a)return;const c0=a.cur;
  setTimeout(()=>{if(a.cur===c0){a.stop();a.show(a.cur+1<a.n?a.cur+1:0,'next');}},0);});
on('.sbig',()=>{const done=()=>later(()=>scale(),120);
  if(document.fullscreenElement){document.exitFullscreen().then(done,done);return;}
  if(root.classList.contains('svbig')){root.classList.remove('svbig');done();return;}
  try{root.requestFullscreen().then(done,()=>{root.classList.add('svbig');done();});}catch(e){root.classList.add('svbig');done();}});
document.addEventListener('fullscreenchange',()=>{if(alive())later(()=>scale(),120);});
root.tabIndex=0;
root.addEventListener('keydown',e=>{if(e.metaKey||e.ctrlKey||e.altKey)return;const t=e.target,k=e.key;
  if(t.closest&&t.closest('input,textarea,select'))return;if((k===' '||k==='Enter')&&t.tagName==='BUTTON')return;
  let hit=true;if(k==='ArrowRight'||k===' '||k==='PageDown')fwd();else if(k==='ArrowLeft'||k==='PageUp')back();
  else if(k==='Home')show(0);else if(k==='End')show(n-1);else if(k==='Escape'&&root.classList.contains('svbig')){root.classList.remove('svbig');later(()=>scale(),60);}
  else hit=false;if(hit){e.preventDefault();e.stopPropagation();}},true);
sl.forEach(s=>{let i=0;s.querySelectorAll('.an').forEach(e=>e.style.setProperty('--i',i++));});
show(0);
"""


def _pts(items) -> str:
    li = []
    for it in items:
        if isinstance(it, (list, tuple)):
            main, *rest = it
            li.append(f'<li class="an">{_md(main)}' + "".join(f'<span class="s2">{_md(r)}</span>' for r in rest) + "</li>")
        else:
            li.append(f'<li class="an">{_md(it)}</li>')
    return '<ul class="s-pts">' + "".join(li) + "</ul>"


def _photo(p, cls: str = "") -> str:
    """사진 한 장: (주소, 제목, 출처, 출처 링크[, 설명]) 또는 dict(src, caption, credit, link, desc, fit="contain"|"cover").
    출처(credit)는 사진 아래에 작게 붙습니다. 라이선스가 요구하는 저작자 · 라이선스를 꼭 적습니다."""
    if not isinstance(p, dict):
        p = dict(zip(("src", "caption", "credit", "link", "desc"), p))
    cls = " ".join(x for x in (cls, "contain" if p.get("fit") == "contain" else "", "wide" if p.get("wide") else "") if x)
    credit = _e(p.get("credit", ""))
    if p.get("link"):
        credit = f'<a href="{_e(p["link"])}" target="_blank" rel="noopener">{credit}</a>'
    return (f'<figure class="s-ph {cls}"><div class="im"><img src="{_e(p["src"])}" alt="{_e(p.get("caption", ""))}" '
            f'loading="lazy" referrerpolicy="no-referrer"></div><figcaption>'
            + (f'<b>{_md(p.get("caption"))}</b>' if p.get("caption") else "")
            + (f'<span class="s-dsc">{_md(p["desc"])}</span>' if p.get("desc") else "")
            + (f'<span class="s-cr">사진: {credit}</span>' if p.get("credit") else "") + "</figcaption></figure>")


def _slide_body(s: dict) -> str:
    """슬라이드 하나의 본문 HTML (챕터 표지가 아닌 것)."""
    parts = []
    if s.get("points"):
        parts.append(_pts(s["points"]))
    if s.get("table"):
        rows = s["table"]
        parts.append('<table class="s-tbl an"><thead><tr>' + "".join(f"<th>{_md(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{_md(c)}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</tbody></table>")
    if s.get("cards"):
        cs = [_norm(c) if isinstance(c, dict) else dict(zip(("title", "value", "desc", "icon"), c)) for c in s["cards"]]
        parts.append(f'<div class="s-cds" style="--n:{min(len(cs), int(s.get("per_row", 4)))}">' + "".join(
            f'<div class="s-cd an" style="--c:{PALETTE[i % len(PALETTE)]}"><div class="s-k">'
            f'{_icon_html(c.get("icon"), 22, "s-ic")}{_md(c.get("title"))}</div>'
            f'<div class="s-v">{_md(c.get("value"))}</div><div class="s-n">{_md(c.get("desc", ""))}</div></div>'
            for i, c in enumerate(cs)) + "</div>")
    if s.get("gallery"):
        g = s["gallery"]
        parts.append(f'<div class="s-gal an" style="--n:{int(s.get("per_row", min(len(g), 3)))}">' + "".join(_photo(p) for p in g) + "</div>")
    if s.get("columns"):
        cols = s["columns"]
        parts.append(f'<div class="s-cols" style="--n:{len(cols)}">' + "".join(
            f'<div class="s-col an" style="--c:{PALETTE[(i * 2) % len(PALETTE)] if i < 2 else PALETTE[i % len(PALETTE)]}">'
            f'<div class="s-ch">{_md(c[0])}</div>' + (_photo(c[2]) if len(c) > 2 and c[2] else "") + f'{_pts(c[1])}</div>'
            for i, c in enumerate(cols)) + "</div>")
    if s.get("code"):
        parts.append(f'<pre class="s-code an">{_e(s["code"])}</pre>')
    if s.get("callout"):
        c = s["callout"]
        label, text = (c if isinstance(c, (list, tuple)) else ("핵심", c))
        parts.append(f'<div class="s-call an"><div class="s-cl">{_md(label)}</div>{_md(text)}</div>')
    side = ""
    if s.get("figure") is not None:
        f = s["figure"]
        fig = f.data if hasattr(f, "data") else str(f)
        if 'class="btn ghost toggle"' in fig:      # 단계 그림은 발표자가 → 로 넘깁니다
            fig = fig.replace('"autoplay": true', '"autoplay": false').replace('"repeat": true', '"repeat": false')
        side = f'<div class="s-fig an"><template>{fig}</template><div class="s-fh"></div></div>'
    elif s.get("image"):
        side = _photo(s["image"], "an s-img")
    elif s.get("big"):
        b = s["big"]
        b = b if isinstance(b, (list, tuple)) else (b,)
        num, cap, cap2 = (list(b) + ["", "", ""])[:3]
        side = (f'<div class="s-big an"><div class="s-num">{_md(num)}</div>'
                + (f'<div class="s-cap">{_md(cap)}</div>' if cap else "") + (f'<div class="s-cap2">{_md(cap2)}</div>' if cap2 else "") + "</div>")
    if s.get("quote"):
        return f'<div class="s-qt"><div class="s-q an">{_md(s["quote"])}</div>' + (f'<div class="s-by an">— {_md(s.get("by", ""))}</div>' if s.get("by") else "") + "</div>"
    main = "".join(parts)
    if side and any(s.get(k) for k in ("points", "table", "cards", "columns", "code", "gallery")):
        return f'<div class="s-split"><div>{main}</div><div>{side}</div></div>'
    return side + main          # 그림 + 강조 문장만 있으면 그림 아래에 강조 문장


def _digits(seed: int, cols: int = 30, rows: int = 27) -> str:
    """표지 배경의 0과 1 (title_card와 같은 무늬). 오른쪽으로 갈수록 또렷해집니다."""
    import random
    r = random.Random(seed)
    t = []
    for y in range(rows):
        for x in range(cols):
            q = r.random()
            cls = ' class="k1"' if q < .07 else ' class="k2"' if q < .11 else ' class="k3"' if q < .135 else ""
            t.append(f'<text x="{12 + x * 43}" y="{22 + y * 27}"{cls}>{r.choice("01")}</text>')
    return ('<svg class="s-dg" viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">'
            + "".join(t) + '</svg><div class="s-fade"></div>')


def _two_tone(title: str) -> str:
    """제목을 두 색으로: 「한번에 끝내기」나 콜론 뒤는 보라, 앞은 남색."""
    t = str(title or "")
    if "한번에 끝내기" in t and not t.startswith("한번에"):
        head, tail = t.split("한번에 끝내기", 1)
        return f'<span class="t1">{_md(head.strip())}</span><span class="t2">한번에 끝내기{_md(tail)}</span>'
    if ":" in t:
        head, tail = t.split(":", 1)
        return f'<span class="t1">{_md(head.strip())}</span><span class="t2">{_md(tail.strip())}</span>'
    return f'<span class="t1">{_md(t)}</span>'


def _wm_html() -> str:
    """오른쪽 위 로고: SuanLab 로고 그림 + 「SuanLab」 글자. 모든 슬라이드에 같은 모양으로 붙습니다."""
    return ('<div class="s-wm" aria-hidden="true">'
            + _logo_svg(24, "lg").replace('style="width:24px;height:24px" ', "") + "SuanLab</div>")


def _cover_html(s: dict) -> str:
    """챕터 표지(kind=chapter)와 편 표지·끝(kind=cover)의 안쪽 HTML. 채널 표지와 같은 디자인입니다."""
    n = s.get("n", "")
    if s.get("kind") == "cover":
        badge = _e(s.get("badge", ""))
    elif isinstance(n, int):
        badge = f"<small>챕터</small>{n:02d}"
    else:
        badge = _e(n)
    title = str(s.get("title") or "")
    if not isinstance(n, int) and n and title.startswith(f"{n}:"):     # 「오프닝: …」 → 배지가 이미 「오프닝」
        title = title[len(str(n)) + 1:].strip()
    s = dict(s, title=title)
    logo = _logo_svg(44).replace('<path class="sp"', '<path pathLength="1" class="sp"')
    chips = "".join(f"<span>{_e(c)}</span>" for c in s.get("chips", ()))
    import zlib
    return (_digits(zlib.crc32(str(s.get("title")).encode()) % 10007)
            + f'<div class="s-brand an">{logo}<span class="sl">SuanLab</span><i>·</i>'
            '<span><span class="k1">이수안</span> <span class="k2">컴퓨터</span> <span class="k3">연구소</span></span></div>'
            + f'<div class="s-badge">{badge}</div><h2 class="s-ct an{" long" if len(str(s.get("title") or "")) > 28 else ""}">{_two_tone(s.get("title"))}</h2>'
            + '<div class="s-acc an"></div>'
            + (f'<div class="s-cs an">{_md(s["sub"])}</div>' if s.get("sub") else "")
            + (f'<div class="s-chips an">{chips}</div>' if chips else "")
            + (_chapter_strip(s) if s.get("kind") == "chapter" else "")
            + (f'<div class="s-foot an">{_md(s["foot"])}</div>' if s.get("foot") else "")
            + '<div class="s-stripe"><i></i><i></i><i></i></div>' + _wm_html())


def slide_html(s: dict, *, chrome: bool = True) -> tuple[str, str]:
    """슬라이드 하나를 (class, 안쪽 HTML)로 돌려줍니다. chrome=False면 왼쪽 띠와 로고 글자를 빼고 만듭니다."""
    if s.get("kind") in ("chapter", "cover"):
        return "s-chap", _cover_html(s)
    if s.get("kind") == "journey":
        return "s-jy", _journey_html(s)
    head = (f'<h2 class="s-h an">{_md(s.get("title", ""))}</h2>' if s.get("title") else "") + \
           (f'<div class="s-sub an">{_md(s["sub"])}</div>' if s.get("sub") else "")
    deco = '<div class="s-lb"></div>' + _wm_html() if chrome else ""
    return "", deco + head + f'<div class="s-bd">{_slide_body(s)}</div>'


BLOCK_CSS = """
#{id}{container-type:inline-size;padding:6px 0;max-width:1600px}
#{id} .ss.blk{position:relative;inset:auto;display:flex;padding:clamp(18px,2.6cqw,34px) clamp(20px,3.2cqw,44px);
  border:1px solid #E3E9F6;border-radius:14px;overflow:hidden;min-height:0}
#{id} .ss.blk .s-h{padding-right:0;font-size:clamp(22px,3.1cqw,40px)}
#{id} .ss.blk .s-sub{font-size:clamp(14px,1.6cqw,20px)}
#{id} .ss.blk .s-bd{margin-top:clamp(10px,1.4cqw,18px);gap:clamp(10px,1.4cqw,18px)}
#{id} .ss.blk .s-pts li{font-size:clamp(15px,1.95cqw,25px);padding:.42em .7em .42em 1.6em}
#{id} .ss.blk .s-pts li::before{left:.62em;top:1.02em;width:.4em;height:.4em}
#{id} .ss.blk .s-pts li .s2{font-size:.8em}
#{id} .ss.blk .s-tbl{font-size:clamp(14px,1.7cqw,21px)}#{id} .ss.blk .s-tbl th{font-size:.86em}
#{id} .ss.blk .s-cd .s-v{font-size:clamp(18px,2.2cqw,28px)}#{id} .ss.blk .s-cd .s-n{font-size:clamp(13px,1.45cqw,17px)}
#{id} .ss.blk .s-col .s-ch{font-size:clamp(15px,1.75cqw,21px)}#{id} .ss.blk .s-col .s-pts li{font-size:clamp(14px,1.65cqw,20px)}
#{id} .ss.blk .s-big{padding:10px 0}#{id} .ss.blk .s-big .s-num{font-size:clamp(54px,8cqw,104px)}
#{id} .ss.blk .s-big .s-cap{font-size:clamp(15px,1.8cqw,22px)}
#{id} .ss.blk .s-qt{padding:clamp(18px,3cqw,40px) 0}#{id} .ss.blk .s-qt .s-q{font-size:clamp(24px,3.7cqw,46px)}
#{id} .ss.blk .s-call{font-size:clamp(14px,1.65cqw,20px)}#{id} .ss.blk pre.s-code{font-size:clamp(13px,1.6cqw,20px)}
#{id} .ss.blk .s-fig{flex:none}#{id} .ss.blk .s-fh{position:static;display:block}
#{id} .ss.blk .s-fh>*{width:100%}
@container (max-width:720px){#{id} .ss.blk .s-split{grid-template-columns:1fr}#{id} .ss.blk .s-cds{grid-template-columns:1fr 1fr}}
#{id} .ss.blk.s-chap{min-height:clamp(260px,38cqw,560px);padding:clamp(78px,9.5cqw,124px) clamp(22px,5cqw,76px) clamp(34px,4.5cqw,60px)}
#{id} .ss.blk.s-chap .s-brand{top:clamp(16px,2.6cqw,38px);left:clamp(22px,5cqw,76px);font-size:clamp(13px,1.45cqw,18px)}
#{id} .ss.blk.s-chap .s-brand svg{width:clamp(28px,3.5cqw,44px);height:clamp(28px,3.5cqw,44px)}
#{id} .ss.blk.s-chap .s-badge{font-size:clamp(24px,3.4cqw,44px);margin-bottom:clamp(14px,2.2cqw,30px)}
#{id} .ss.blk.s-chap .s-badge small{font-size:.4em}
#{id} .ss.blk.s-chap .s-ct{font-size:clamp(30px,5cqw,64px)}
#{id} .ss.blk.s-chap .s-acc{margin:clamp(14px,2cqw,26px) 0 clamp(12px,1.7cqw,22px)}
#{id} .ss.blk.s-chap .s-cs{font-size:clamp(15px,1.9cqw,24px)}
#{id}.stepfig .s-fig{cursor:pointer}
#{id} .ss.blk .s-gal{grid-auto-rows:auto}#{id} .ss.blk .s-ph .im{flex:none;aspect-ratio:4/3}
#{id} .ss.blk .s-ph.wide .im{aspect-ratio:16/9}#{id} .ss.blk .s-col .s-ph .im{aspect-ratio:16/9;height:auto}
#{id} .ss.blk .s-ph figcaption b{font-size:clamp(13px,1.45cqw,18px)}#{id} .ss.blk .s-ph figcaption .s-dsc{font-size:clamp(12px,1.25cqw,15px)}
#{id} .ss.blk .s-ph figcaption .s-cr{font-size:clamp(10px,.95cqw,12px)}
@container (max-width:720px){#{id} .ss.blk .s-gal{grid-template-columns:1fr 1fr}}
""" + SLIDE_BODY_CSS.replace("SC ", "#{id} ")

BLOCK_JS = """
const f=$('.s-fig');
if(f){const host=f.querySelector('.s-fh');host.innerHTML=f.querySelector('template').innerHTML;
  host.querySelectorAll('script').forEach(o=>{const x=document.createElement('script');for(const a of o.attributes)x.setAttribute(a.name,a.value);
    x.text=o.text;o.replaceWith(x);});
  /* 단계 그림: 누르면 다음 단계, 마지막 다음은 처음 */
  f.addEventListener('click',e=>{if(e.target.closest('a,button,input,select,textarea'))return;
    const r=host.querySelector('.sv'),a=r&&r._svStep;if(!a)return;const c0=a.cur;
    /* 그림이 스스로 처리한 클릭(단계 카드 누르기 등)이면 그대로 두고, 아니면 다음 단계 */
    setTimeout(()=>{if(a.cur===c0){a.stop();a.show(a.cur+1<a.n?a.cur+1:0,'next');}},0);});}
const T=$$('.s-dg text');
if(T.length&&!RM)every(()=>{for(let k=0;k<14;k++){const t=T[Math.floor(Math.random()*T.length)];t.textContent=t.textContent==='0'?'1':'0';
  const q=Math.random();t.setAttribute('class',q<.07?'k1':q<.11?'k2':q<.135?'k3':'');}},150);
$$('.an').forEach((e,i)=>e.style.setProperty('--i',i));
"""


def block(item: dict | None = None, **kw) -> HTML:
    """필요한 내용만 셀 출력으로 보여 줍니다. 슬라이드처럼 16:9 틀을 지키지 않고 내용만큼의 높이로 그립니다.

    키는 sv.slide와 같습니다 (title, sub, points, table, cards, columns, figure, big, quote, callout, code, note).
    챕터 표지는 sv.block(sv.chapter(3, "제목", "핵심")). 글자 크기는 출력 폭을 따라가므로
    노트북에서는 보통 크기로, Colab 슬라이드쇼와 전체 화면에서는 크게 보입니다.
    단계 그림은 누르면 다음 단계로 갑니다. HTML 덱에서는 같은 내용이 16:9 슬라이드 한 장이 됩니다.
    """
    spec = dict(item or {}, **kw)
    cls, inner = slide_html(spec, chrome=False)
    deck_cls, deck_inner = slide_html(spec)
    body = (f'<div class="ss on blk {cls}">{inner}</div>'
            f'<script type="application/json" class="sv-slides-spec">'
            + _json([dict(kind=spec.get("kind", "slide"), n=spec.get("n"), title=spec.get("title", ""), sub=spec.get("sub", ""),
                          note=spec.get("note", ""), cls=deck_cls, html=deck_inner)]) + "</script>")
    h = _render("block", BLOCK_CSS, body, BLOCK_JS, {}, autoplay=False)
    if 'class="btn ghost toggle"' in inner:
        h = HTML(h.data.replace('class="sv"', 'class="sv stepfig"', 1))
    return h


def slide(item: dict | None = None, **kw) -> HTML:
    """슬라이드 한 장을 셀 출력으로 그립니다. Colab 슬라이드쇼처럼 「셀 하나 = 한 장」으로 강의할 때 씁니다.

    키는 sv.slides 한 장과 같습니다 (title, points, table, cards, columns, figure, big, quote, callout, code, note).
    챕터 표지는 sv.slide(sv.chapter(3, "제목", "핵심")). 조작 버튼은 없고, 단계 그림은 슬라이드를 누르면 다음 단계로 갑니다.
    """
    return slides([dict(item or {}, **kw)], _single=True)


def slides(items, *, title: str | None = None, _single: bool = False) -> HTML:
    """이론 설명을 셀 안의 슬라이드로 보여 줍니다. ◀ ▶ 또는 ← → 로 넘기고, 「크게 보기」로 전체 화면이 됩니다.

    items의 각 dict (한 장):
      title, sub          제목과 부제
      points              글머리표 목록. 항목을 ("본문", "보충 설명")처럼 주면 둘째 줄이 작게 붙습니다
      table               [[머리글...], [행...], ...]
      cards               [{"title", "value", "desc", "icon"}] 또는 (title, value, desc[, icon]) 튜플. per_row로 한 줄 개수
      columns             [("왼쪽 제목", [글머리표...]), ("오른쪽 제목", [...])]  비교할 때
      figure              다른 suanviz 그림 (예: sv.loop(...)). 단계 그림은 → 키로 단계부터 넘어갑니다
      big                 ("8비트", "= 1바이트", "보충")  큰 숫자 하나
      quote, by           한 문장 강조
      callout             "강조 문장" 또는 ("라벨", "문장")
      code                짧은 의사 코드 (실행할 코드는 슬라이드가 아니라 코드 셀에 둡니다)
      note                발표자 노트 (「노트」 버튼, HTML 덱의 N 키)
    챕터 표지는 sv.chapter(번호, 제목, 핵심 문장)으로 만듭니다.
    """
    items = [dict(i) for i in items]
    secs, spec = [], []
    for s in items:
        cls, inner = slide_html(s)
        secs.append(f'<section class="ss {cls}">{inner}</section>')
        spec.append(dict(kind=s.get("kind", "slide"), n=s.get("n"), title=s.get("title", ""), sub=s.get("sub", ""),
                         note=s.get("note", ""), cls=cls, html=slide_html(s, chrome=False)[1]))
    stage = _title(title) + '<div class="s-stage"><div class="s-frame">' + "".join(secs) + "</div>"
    spec_js = f'<script type="application/json" class="sv-slides-spec">{_json(spec)}</script>'
    if _single:
        body = stage + "</div>" + spec_js
    else:
        body = (stage + '<div class="s-prog"><i></i></div></div>'
                '<div class="bar needjs"><button class="btn ghost sprev" type="button" aria-label="이전 슬라이드">◀</button>'
                '<button class="btn ghost snext" type="button" aria-label="다음 슬라이드">▶</button><span class="cnt"></span>'
                '<span class="hint">← → 키로 넘깁니다</span><span class="sp"></span>'
                '<button class="btn ghost snote" type="button">노트</button><button class="btn ghost sbig" type="button">크게 보기</button></div>'
                '<div class="s-notes" aria-live="polite"></div>' + spec_js)
    h = _render("slides", SLIDES_CSS, body, SLIDES_JS, dict(notes=[s.get("note", "") for s in items], single=_single), autoplay=False)
    if _single:
        cls = "single" + (" stepfig" if 'class="btn ghost toggle"' in body else "")
        h = HTML(h.data.replace('class="sv"', f'class="sv {cls}"', 1))
    return h


# ---------------------------------------------------------------- 내보내기




# ---------------------------------------------------------------- 이름표와 객체 (memory)

MEM_CSS = """
#{id} .mgrid{display:grid;grid-template-columns:minmax(min-content,auto) minmax(0,1fr);gap:18px;align-items:stretch}
@media (max-width:720px){#{id} .mgrid{grid-template-columns:1fr}}
#{id} .mcode{background:#0F1630;border-radius:12px;padding:12px 0;font:14px/1.75 MONO;color:#C9D2EA;overflow:hidden}
#{id} .ml{white-space:pre;padding:0 14px;display:flex;gap:12px;transition:background .25s}
#{id} .ml .no{color:#5C6A93;min-width:1.2em;text-align:right}
#{id} .ml.done{color:#E6EAF5}#{id} .ml.now{background:rgba(190,242,60,.18);color:#fff;box-shadow:inset 3px 0 0 #BEF23C}
#{id} .ml.todo{opacity:.45}
#{id} .mspace{position:relative;background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:12px 14px 14px;
  display:grid;grid-template-columns:minmax(0,.8fr) minmax(0,1.4fr);column-gap:64px;align-content:start;min-height:200px}
#{id} .mh{font:800 12px FONT;color:var(--ink3);margin-bottom:8px;letter-spacing:.02em}
#{id} .mcol{display:flex;flex-direction:column;gap:12px}
#{id} .nm{align-self:flex-start;font:700 15px MONO;color:var(--navy);background:#fff;border:2px solid var(--navy);border-radius:999px;padding:4px 14px;
  position:relative;transition:box-shadow .3s}
#{id} .ob{align-self:flex-start;background:#fff;border:1.5px solid var(--rule);border-radius:10px;padding:6px 12px 7px;min-width:5em;transition:box-shadow .3s}
#{id} .ob .ty{display:block;font:800 11px FONT;color:var(--ink3)}#{id} .ob .vl{font:700 16px MONO;color:var(--ink);white-space:pre}
#{id} .new{animation:svmnew 1.4s ease-out}
@keyframes svmnew{0%{box-shadow:0 0 0 6px rgba(190,242,60,.95)}100%{box-shadow:0 0 0 0 rgba(190,242,60,0)}}
#{id} .ob.gone{opacity:.35;border-style:dashed}#{id} .ob.gone .ty::after{content:" · 쓰레기 (아무도 안 가리킴)"}
#{id} svg.arr{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible}
#{id} svg.arr path.ln{fill:none;stroke:var(--accent);stroke-width:2.2}#{id} svg.arr marker path{fill:var(--accent)}
""".replace("FONT", FONT).replace("MONO", MONO)

MEM_JS = """
const cbox=$('.mcode'),sp=$('.mspace'),nc=$('.ncol'),oc=$('.ocol'),ST=D.steps;
D.code.forEach((l,i)=>{const e=H('div',{class:'ml todo'},cbox,`<span class="no">${i+1}</span><span></span>`);e.lastChild.textContent=l;});
const lines=[...cbox.children];
const SVGNS='http://www.w3.org/2000/svg';const svg=document.createElementNS(SVGNS,'svg');svg.setAttribute('class','arr');sp.appendChild(svg);
svg.innerHTML='<defs><marker id="'+root.id+'-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>';
svg.style.color='var(--accent)';
function draw(i){const s=ST[i],p=i>0?ST[i-1]:{names:{},objects:{}};
  lines.forEach((e,k)=>{e.className='ml '+(k===s.line?'now':(k<s.line||(s.line==null)?'done':'todo'))});
  nc.innerHTML='';oc.innerHTML='';const pos={};
  const used=new Set(Object.values(s.names));
  Object.entries(s.objects).forEach(([id,o])=>{const e=H('div',{class:'ob'},oc,`<span class="ty">${esc(o.type||'')}</span><span class="vl"></span>`);
    e.querySelector('.vl').textContent=o.value;pos[id]=e;const po=p.objects[id];
    if(!po||po.value!==o.value)e.classList.add('new');if(!used.has(id)&&!(o.keep))e.classList.add('gone');});
  const ns={};Object.entries(s.names).forEach(([n,id])=>{const e=H('div',{class:'nm'},nc,'');e.textContent=n;ns[n]=e;
    if(p.names[n]!==id)e.classList.add('new');});
  requestAnimationFrame(()=>{const R=sp.getBoundingClientRect(),K=(R.width/sp.offsetWidth)||1;svg.querySelectorAll('path.ln').forEach(x=>x.remove());
    Object.entries(s.names).forEach(([n,id])=>{const a=ns[n],b=pos[id];if(!a||!b)return;const ra=a.getBoundingClientRect(),rb=b.getBoundingClientRect();
      const x1=(ra.right-R.left)/K+2,y1=(ra.top+ra.height/2-R.top)/K,x2=(rb.left-R.left)/K-3,y2=(rb.top-R.top)/K+Math.min(rb.height/K/2,18),dx=(x2-x1)*.5;
      const pa=document.createElementNS(SVGNS,'path');pa.setAttribute('class','ln');pa.setAttribute('d',`M${x1},${y1} C${x1+dx},${y1} ${x2-dx},${y2} ${x2},${y2}`);
      pa.setAttribute('marker-end',`url(#${root.id}-h)`);svg.appendChild(pa);});});
  $('.caption').innerHTML=(s.line!=null?`<b>${esc(D.code[s.line]||'')}</b>`:'')+`<small>${esc(s.desc||'')}</small>`;}
const ctl=stepper(ST.length,(i)=>draw(i));
new ResizeObserver(()=>{if(ctl&&ctl.cur>=0)draw(ctl.cur)}).observe(sp);
"""


def memory(code, steps, *, title: str | None = None, interval: float = 3.0, autoplay: bool | None = None,
           repeat: bool | None = None) -> HTML:
    """변수는 「이름표」이고 값(객체)은 따로 있다는 것을 화살표로 보여 줍니다. (파이썬 튜터처럼)

    code: 보여 줄 코드(여러 줄 문자열)
    steps: [{"line": 실행한 줄 번호(0부터), "names": {이름: 객체 id}, "objects": {id: {"type", "value"}}, "desc": 설명}]
      각 단계에는 그 순간의 전체 상태를 적습니다. 아무 이름도 가리키지 않는 객체는 흐리게 「쓰레기」로 보입니다.
    """
    lines = code.strip("\n").split("\n")
    st = []
    for s in steps:
        objs = {str(k): (dict(type=v[0], value=v[1]) if isinstance(v, (tuple, list)) else dict(v)) for k, v in s.get("objects", {}).items()}
        st.append(dict(line=s.get("line"), names={k: str(v) for k, v in s.get("names", {}).items()}, objects=objs,
                       desc=s.get("desc", "")))
    body = (_title(title) + '<div class="panel needjs"><div class="mgrid"><div class="mcode"></div><div class="mspace">'
            '<div><div class="mh">이름(변수)</div><div class="mcol ncol"></div></div>'
            '<div><div class="mh">객체(값)</div><div class="mcol ocol"></div></div></div></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + "</div>")
    fb = "".join(_li(lines[s["line"]] if s["line"] is not None and s["line"] < len(lines) else "", s["desc"]) for s in st)
    return _render("mem", MEM_CSS, body, MEM_JS, dict(code=lines, steps=st, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)

# ---------------------------------------------------------------- 해시 테이블: 버킷 · 체이닝 (hashtable)

HT_CSS = """
#{id} .hgrid{display:grid;grid-template-columns:minmax(220px,.8fr) minmax(0,1.6fr);gap:18px;padding:10px 12px 4px;align-items:start}
#{id} .calc{background:var(--tint);border:1px solid var(--ring);border-radius:10px;padding:12px 14px;font:600 15px FONT;color:var(--ink);min-height:120px}
#{id} .calc .hk{font:800 22px FONT;color:var(--navy);margin-bottom:8px}
#{id} .calc .hrow{display:flex;gap:8px;align-items:baseline;margin:5px 0;flex-wrap:wrap}
#{id} .calc .hlb{font:600 13px FONT;color:var(--ink3);min-width:58px}
#{id} .calc .hv{font:700 15px MONO;color:var(--ink)}
#{id} .calc .hv.big{font-size:20px;color:var(--purple)}
#{id} .calc .hop{font:800 13px FONT;color:#fff;background:var(--navy);border-radius:5px;padding:1px 8px;display:inline-block;margin-bottom:6px}
#{id} .calc .hop.find{background:var(--purple)}
#{id} .bk{display:flex;flex-direction:column;gap:5px}
#{id} .brow{display:flex;align-items:center;gap:0;min-height:40px;border-radius:8px;padding:2px 4px;transition:background .25s}
#{id} .brow.hi{background:#FFF4CC}
#{id} .bi{flex:none;width:44px;height:36px;border:1.5px solid var(--ring);border-radius:7px;background:#fff;display:flex;align-items:center;justify-content:center;
  font:800 15px MONO;color:var(--navy)}
#{id} .brow.hi .bi{border-color:var(--yellow);background:#FFE58A}
#{id} .ar{flex:none;width:22px;text-align:center;color:var(--ink3);font:700 15px FONT}
#{id} .it{flex:none;height:36px;border:1.5px solid #9DB8F5;background:#DCE6FB;border-radius:7px;padding:0 10px;display:flex;align-items:center;gap:6px;
  font:700 15px FONT;color:var(--ink);white-space:nowrap;transition:all .25s}
#{id} .it small{font:600 13px FONT;color:var(--ink2)}
#{id} .it.new{background:#FFE58A;border-color:var(--yellow);transform:scale(1.06)}
#{id} .it.cmp{background:#E5D6F3;border-color:var(--purple)}
#{id} .it.hit{background:var(--navy);border-color:var(--navy);color:#fff}
#{id} .it.hit small{color:#DCE6FB}
#{id} .it.no{opacity:.45}
#{id} .empty{font:500 13px FONT;color:var(--ink3);padding-left:8px}
#{id} .foot{font:600 13px FONT;color:var(--ink2);padding:2px 14px}
@media (max-width:640px){#{id} .hgrid{grid-template-columns:1fr}}
""".replace("FONT", FONT).replace("MONO", MONO)

HT_JS = """
const bk=$('.bk');const rows=[...Array(D.size)].map((_,i)=>{const r=H('div',{class:'brow'},bk);H('div',{class:'bi'},r).textContent=i;
  const c=H('div',{class:'ch',style:'display:flex;align-items:center'},r);return{r,c};});
function go(i){const s=D.steps[i];
  rows.forEach((e,j)=>{e.r.className='brow'+(s.bucket===j?' hi':'');e.c.innerHTML='';const ch=s.table[j]||[];
    if(!ch.length){H('span',{class:'empty'},e.c).textContent='비어 있음';return;}
    ch.forEach((kv,t)=>{H('span',{class:'ar'},e.c).textContent='→';
      let cl='it';if(s.bucket===j){if(t===s.new)cl+=' new';if(s.cmp&&s.cmp.includes(t))cl+=' cmp';if(t===s.hit)cl+=' hit';}
      const b=H('span',{class:cl},e.c);b.appendChild(document.createTextNode(kv[0]));
      if(kv[1]!==null&&kv[1]!==undefined&&kv[1]!=='')H('small',{},b).textContent=': '+kv[1];});});
  const c=$('.calc');c.innerHTML='';
  if(s.key!==undefined){H('div',{class:'hop'+(s.op==='find'?' find':'')},c).textContent=s.op==='find'?'찾기':'넣기';
    H('div',{class:'hk'},c).textContent=JSON.stringify(s.key).replace(/^"|"$/g,'"');
    const row=(lb,v,big)=>{const r=H('div',{class:'hrow'},c);H('span',{class:'hlb'},r).textContent=lb;H('span',{class:'hv'+(big?' big':'')},r).textContent=v;};
    row('해시값',s.hcalc);row('칸 번호',s.h+' % '+D.size+' = '+s.bucket,true);}
  else{H('div',{class:'hk'},c).textContent=s.title||'';}
  $('.foot').textContent=`칸 ${D.size}개 · 들어 있는 키 ${s.count}개 · 채움 비율 ${(s.count/D.size).toFixed(2)}`;
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title||'')}<small>${esc(s.desc||'')}</small>`;}
stepper(D.steps.length,go);
"""


def _hash_sum(key) -> tuple[int, str]:
    """수업용 해시 함수: 글자 코드(ord)를 모두 더합니다."""
    if isinstance(key, int):
        return key, str(key)
    codes = [ord(ch) for ch in str(key)]
    calc = " + ".join(map(str, codes)) + f" = {sum(codes)}" if len(codes) > 1 else str(codes[0])
    if len(codes) > 4:
        calc = f"글자 코드 {len(codes)}개의 합 = {sum(codes)}"
    return sum(codes), calc


def hashtable(items, size: int = 7, *, find=(), title: str | None = None, interval: float = 1.6,
              autoplay: bool | None = None, repeat: bool | None = False) -> HTML:
    """해시 테이블에 키를 넣고 찾는 과정을 보여 줍니다. 해시값 → 칸 번호 → 충돌하면 체이닝.

    items: ["사과", "배"] 또는 [("사과", 3000), ("배", 5000)] — 키(와 값)
    size: 칸(버킷) 개수
    find: 넣은 뒤 찾아볼 키들 (없는 키도 됩니다)
    해시 함수는 수업용으로 「글자 코드의 합」을 씁니다 (정수 키는 그대로). 칸 번호 = 해시값 % size.
    """
    pairs = [tuple(it) if isinstance(it, (tuple, list)) else (it, None) for it in items]
    table = [[] for _ in range(size)]
    snap = lambda: [[[str(k), "" if v is None else str(v)] for k, v in ch] for ch in table]
    count = 0
    steps = [dict(table=snap(), count=0, title="빈 해시 테이블", desc=f"칸 {size}개짜리 배열을 준비합니다. 칸 번호 = 해시값 % {size}")]
    for k, v in pairs:
        h, calc = _hash_sum(k)
        b = h % size
        ch = table[b]
        same = next((t for t, (kk, _) in enumerate(ch) if kk == k), None)
        if same is not None:
            ch[same] = (k, v)
            steps.append(dict(op="put", key=str(k), h=h, hcalc=calc, bucket=b, new=same, table=snap(), count=count,
                              title=f"{k} 값 바꾸기", desc="같은 키가 이미 있으므로 값만 바꿉니다"))
            continue
        coll = len(ch) > 0
        ch.append((k, v))
        count += 1
        steps.append(dict(op="put", key=str(k), h=h, hcalc=calc, bucket=b, new=len(ch) - 1, table=snap(), count=count,
                          title=f"{k} 넣기" + (" · 충돌!" if coll else ""),
                          desc=(f"{b}번 칸에 이미 {', '.join(str(x) for x, _ in ch[:-1])}가 있어 뒤에 이어 붙입니다 (체이닝)" if coll
                                else f"{b}번 칸에 넣습니다")))
    for k in find:
        h, calc = _hash_sum(k)
        b = h % size
        ch = table[b]
        cmp = []
        hit = None
        for t, (kk, vv) in enumerate(ch):
            cmp.append(t)
            if kk == k:
                hit = t
                break
        found = hit is not None
        steps.append(dict(op="find", key=str(k), h=h, hcalc=calc, bucket=b, cmp=cmp, hit=hit, table=snap(), count=count,
                          title=f"{k} 찾기 · " + ("찾음" if found else "없음"),
                          desc=(f"{b}번 칸만 보면 됩니다. 비교 {len(cmp)}번 만에 찾았습니다" + (f" → 값 {ch[hit][1]}" if ch[hit][1] is not None else "")
                                if found else f"{b}번 칸에 " + ("아무것도 없으니" if not ch else f"{len(ch)}개를 비교했지만 없으니") + " 없는 키입니다")))
    body = (_title(title) + '<div class="panel needjs"><div class="hgrid"><div class="calc"></div><div class="bk"></div></div>'
            '<p class="foot"></p><p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(_li(f"{i}번 칸", " → ".join(str(k) for k, _ in ch) or "비어 있음") for i, ch in enumerate(table))
    return _render("htab", HT_CSS, body, HT_JS, dict(size=size, steps=steps, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 연결 리스트: 노드와 화살표 (linked)

LINK_CSS = """
#{id} .stage{padding:6px 4px 0}
#{id} svg{overflow:visible}
#{id} .ln rect{fill:#DCE6FB;stroke:#9DB8F5;stroke-width:1.6;rx:8}
#{id} .ln.hi rect{fill:#FFE58A;stroke:var(--yellow)}
#{id} .ln.new rect{fill:#E5D6F3;stroke:var(--purple)}
#{id} .ln.ok rect{fill:var(--navy);stroke:var(--navy)}
#{id} .ln.ok text.v{fill:#fff}
#{id} .ln.dim{opacity:.35}
#{id} .ln text.v{font:800 17px FONT;fill:var(--navy);text-anchor:middle;dominant-baseline:central}
#{id} .ln .nx{fill:#fff;stroke:#9DB8F5;stroke-width:1.2}
#{id} .ln.none text.v{font:700 15px MONO;fill:var(--ink3)}
#{id} .ptr{font:800 14px FONT;fill:var(--purple);text-anchor:middle}
#{id} .le{stroke:var(--ink2);stroke-width:2;fill:none}
#{id} .le.on{stroke:var(--purple);stroke-width:2.8}
#{id} .le.cut{stroke:#D9480F;stroke-dasharray:5 4}
""".replace("FONT", FONT).replace("MONO", MONO)

LINK_JS = """
const st=$('.stage');let W=900,prev=null,stopA=null,cur=-1;
const NW=66,NH=42,ROW=96,TOP=46;
const xs=D.steps.flatMap(s=>s.nodes.map(n=>n.x)),minX=Math.min(...xs),span=Math.max(1,Math.max(...xs)-minX);
const xy=(n)=>[24+NW/2+(n.x-minX)*Math.min(150,(W-48-NW)/span),TOP+NH/2+n.y*ROW];
function render(s,P){st.innerHTML='';const Hh=TOP+NH+(D.rows-1)*ROW+16;
  const svg=S('svg',{viewBox:`0 0 ${W} ${Hh}`,role:'img','aria-label':D.title||'연결 리스트'},st);
  S('defs',{},svg).innerHTML='<marker id="'+root.id+'-la" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>';
  const on=new Set((s.on||[]).map(e=>e.join('>'))),cut=new Set((s.cut||[]).map(e=>e.join('>')));
  s.edges.forEach(([a,b],k)=>{if(!P[a]||!P[b])return;let [x1,y1]=P[a],[x2,y2]=P[b];
    const off=D.doubly?(a<b?-7:7):0;const nb=s.nodes.find(n=>n.id===b);const half=nb&&nb.none?24:NW/2+3;
    const dx=x2-x1,dy=y2-y1,L=Math.hypot(dx,dy)||1;
    const sx=x1+dx/L*(NW/2-2),sy=y1+dy/L*(NH/2-2)+off,ex=x2-dx/L*half,ey=y2-dy/L*(nb&&nb.none?6:NH/2+3)+off;
    const cls='le'+(on.has(a+'>'+b)?' on':'')+(cut.has(a+'>'+b)?' cut':'');
    S('line',{x1:sx,y1:sy,x2:ex,y2:ey,class:cls,'marker-end':`url(#${root.id}-la)`},svg);});
  const hi=new Set(s.hi||[]),nw=new Set(s.new||[]),ok=new Set(s.ok||[]),dm=new Set(s.dim||[]);
  s.nodes.forEach(n=>{const [x,y]=P[n.id];const g=S('g',{class:'ln'+(n.none?' none':'')+(hi.has(n.id)?' hi':'')+(nw.has(n.id)?' new':'')+(ok.has(n.id)?' ok':'')+(dm.has(n.id)?' dim':''),
      transform:`translate(${x},${y})`,opacity:P._a&&P._a[n.id]!=null?P._a[n.id]:1},svg);
    if(!n.none){S('rect',{x:-NW/2,y:-NH/2,width:NW,height:NH,rx:8},g);}
    S('text',{class:'v',x:0,y:0},g,n.none?'None':n.label);
    const ps=Object.entries(s.ptr||{}).filter(([k,v])=>v===n.id).map(([k])=>k);
    if(ps.length)S('text',{class:'ptr',x:0,y:-NH/2-9},g,ps.join(' · '));});}
function pos(s){const P={};s.nodes.forEach(n=>P[n.id]=xy(n));return P;}
function go(i){const s=D.steps[i];if(stopA)stopA();const to=pos(s);
  const from=prev&&cur>=0&&Math.abs(i-cur)===1?pos(D.steps[cur]):null;cur=i;prev=s;
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title||'')}<small>${esc(s.desc||'')}</small>`;
  if(!from){render(s,to);return;}
  stopA=animate(420,k=>{const e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2;const P={_a:{}};
    for(const id in to){const f=from[id];P[id]=f?[f[0]+(to[id][0]-f[0])*e,f[1]+(to[id][1]-f[1])*e]:to[id];if(!f)P._a[id]=e;}
    render(s,P);});}
function draw(w){W=w;if(cur>=0)render(D.steps[cur],pos(D.steps[cur]));}
W=Math.max(360,st.clientWidth||900);
stepper(D.steps.length,go);
onResize(st,w=>draw(Math.max(360,w)));
"""


def _linked_steps(values, ops):
    """연결 리스트 연산을 단계(노드 위치 · 화살표)로 바꿉니다."""
    ids = {}
    chain = []
    for v in values:
        nid = f"n{len(ids)}"
        ids[nid] = str(v)
        chain.append(nid)
    steps = []

    def snap(extra=(), edges=None, title="", desc="", ptr=None, **kw):
        nodes = [dict(id=n, label=ids[n], x=i, y=0) for i, n in enumerate(chain)]
        nodes.append(dict(id="None", label="None", x=len(chain), y=0, none=True))
        nodes += [dict(n) for n in extra]
        if edges is None:
            edges = [[a, b] for a, b in zip(chain, chain[1:] + ["None"])]
        p = {"head": chain[0] if chain else "None"}
        p.update(ptr or {})
        steps.append(dict(nodes=nodes, edges=edges, ptr=p, title=title, desc=desc, **kw))

    def chain_edges():
        return [[a, b] for a, b in zip(chain, chain[1:] + ["None"])]

    def label(nid):
        return ids[nid]

    snap(title="연결 리스트", desc=" → ".join(ids[n] for n in chain) + " → None. 노드마다 값과 「다음 노드」를 가리키는 화살표가 있습니다")
    for op in ops:
        kind, *args = op
        if kind == "push_front":
            nid = f"n{len(ids)}"
            ids[nid] = str(args[0])
            first = chain[0] if chain else "None"
            snap(extra=[dict(id=nid, label=ids[nid], x=0, y=1)], edges=chain_edges() + [[nid, first]], new=[nid], on=[[nid, first]],
                 title=f"{args[0]}를 맨 앞에 넣기 ①", desc=f"새 노드 {args[0]}를 만들고, 다음 화살표가 지금의 맨 앞({ids.get(first, 'None')})을 가리키게 합니다")
            chain.insert(0, nid)
            snap(new=[nid], title=f"{args[0]}를 맨 앞에 넣기 ②", desc="head가 새 노드를 가리키게 바꾸면 끝. 다른 노드는 움직이지 않습니다 → O(1)")
        elif kind in ("find", "append", "insert_after", "remove"):
            target = None if kind == "append" else str(args[0])
            seen = 0
            found = None
            for i, n in enumerate(chain):
                seen += 1
                last = i == len(chain) - 1
                hit = (kind != "append" and ids[n] == target)
                if kind == "append" and not last:
                    snap(hi=[n], ptr={"cur": n}, title="맨 끝 찾기", desc=f"{ids[n]}의 다음이 None이 아니니 다음 노드로 갑니다")
                    continue
                if kind == "append":
                    snap(hi=[n], ptr={"cur": n}, title="맨 끝 찾기", desc=f"{ids[n]}의 다음이 None, 여기가 맨 끝입니다 (노드 {seen}개를 거침 → O(n))")
                    found = i
                    break
                snap(hi=[n], ptr={"cur": n}, title=f"{target} 찾기", desc=(f"{ids[n]} = {target}, 찾았습니다! (노드 {seen}개를 거침)" if hit
                                                                                else f"{ids[n]} ≠ {target}, 다음 노드로 갑니다"))
                if hit:
                    found = i
                    break
            if found is None and kind != "append":
                snap(ptr={"cur": "None"}, title=f"{target} 없음", desc="None에 닿았습니다. 끝까지 봐도 없습니다 → 찾기는 O(n)")
                continue
            if kind == "find":
                snap(ok=[chain[found]], ptr={"cur": chain[found]}, title=f"{target} 찾기 끝",
                     desc="배열처럼 a[i]로 바로 갈 수 없어서 앞에서부터 하나씩 따라가야 합니다")
            elif kind in ("append", "insert_after"):
                val = str(args[-1])
                nid = f"n{len(ids)}"
                ids[nid] = val
                a = chain[found]
                b = chain[found + 1] if found + 1 < len(chain) else "None"
                ex = [dict(id=nid, label=val, x=found + 0.5, y=1)]
                verb = "뒤에 붙이기" if kind == "append" else "끼워 넣기"
                snap(extra=ex, edges=chain_edges() + [[nid, b]], new=[nid], hi=[a], ptr={"cur": a}, on=[[nid, b]],
                     title=f"{val} {verb} ①", desc=f"새 노드 {val}의 다음 화살표가 {ids.get(b, 'None')}를 가리키게 합니다")
                e2 = [e for e in chain_edges() if e != [a, b]] + [[a, nid], [nid, b]]
                snap(extra=ex, edges=e2, new=[nid], hi=[a], ptr={"cur": a}, on=[[a, nid]],
                     title=f"{val} {verb} ②", desc=f"{ids[a]}의 다음 화살표를 {val}로 바꿉니다. 화살표 두 개만 바꾸면 끝 → O(1)")
                chain.insert(found + 1, nid)
                snap(new=[nid], title=f"{val} {verb} 끝", desc=("맨 끝을 찾는 데 O(n), 붙이는 건 O(1). tail 포인터를 따로 두면 O(1)이 됩니다" if kind == "append"
                                                          else "다른 노드는 한 칸도 옮기지 않았습니다. 배열이었다면 뒤의 값을 모두 한 칸씩 밀어야 합니다"))
            elif kind == "remove":
                r = chain[found]
                pv = chain[found - 1] if found > 0 else None
                nx = chain[found + 1] if found + 1 < len(chain) else "None"
                rest = [n for n in chain if n != r]
                nodes_x = {n: i for i, n in enumerate(chain)}
                ex_edges = [e for e in chain_edges() if e[0] != r and e[1] != r]
                if pv:
                    ex_edges.append([pv, nx])
                    desc = f"{ids[pv]}의 다음 화살표가 {ids[r]}를 건너뛰고 {ids.get(nx, 'None')}를 가리키게 합니다"
                else:
                    desc = f"head가 {ids.get(nx, 'None')}를 가리키게 합니다"
                snap(edges=ex_edges + [[r, nx]], hi=[pv] if pv else [], dim=[r], cut=[[r, nx]], on=[[pv, nx]] if pv else [],
                     ptr={"head": nx if not pv else chain[0]}, title=f"{target} 지우기 ①", desc=desc)
                chain.remove(r)
                snap(title=f"{target} 지우기 끝", desc=f"아무도 가리키지 않는 {target} 노드는 파이썬이 알아서 치웁니다. 화살표 하나만 바꿨습니다")
        elif kind == "reverse":
            # prev, cur, nxt 세 포인터로 화살표를 하나씩 뒤집습니다
            nodes0 = list(chain)
            nxt_of = {a: b for a, b in zip(chain, chain[1:] + ["None"])}
            extra = [dict(id="None0", label="None", x=-1, y=0, none=True)]
            prev_ = "None0"
            for c in nodes0:
                nx = nxt_of[c]
                e = [[a, b] for a, b in nxt_of.items()]
                snap(extra=extra, edges=e, hi=[c], ptr={"head": nodes0[0], "prev": prev_, "cur": c}, cut=[[c, nx]],
                     title=f"{ids[c]}의 화살표 뒤집기", desc=f"nxt = {_josa(ids.get(nx, 'None'), '을를') if nx in ids else 'None을'} 기억해 두고, {ids[c]}의 화살표를 앞({ids.get(prev_, 'None')})으로 돌립니다")
                nxt_of[c] = prev_
                prev_ = c
            e = [[a, b] for a, b in nxt_of.items()]
            snap(extra=extra, edges=e, ok=nodes0, ptr={"head": nodes0[-1], "prev": nodes0[-1]},
                 title="뒤집기 끝", desc=f"head = prev. 이제 {' → '.join(ids[n] for n in reversed(nodes0))} → None 순서입니다 (O(n), 추가 메모리 O(1))")
            chain[:] = list(reversed(nodes0))
            snap(title="뒤집은 연결 리스트", desc=" → ".join(ids[n] for n in chain) + " → None")
        else:
            raise ValueError(f"모르는 연산: {kind}")
    return steps


def linked(values, ops=(), *, doubly: bool = False, title: str | None = None, interval: float = 1.6,
           autoplay: bool | None = None, repeat: bool | None = False) -> HTML:
    """연결 리스트의 노드와 화살표를 그리고, 연산을 단계로 보여 줍니다. 노드는 자리를 옮길 때 움직입니다.

    values: 처음 값들, 예: ["A", "B", "C"]
    ops: [("push_front", "X"), ("append", "D"), ("insert_after", "A", "X"), ("remove", "B"), ("find", "C"), ("reverse",)]
    doubly=True면 화살표를 양방향(이중 연결 리스트)으로 그립니다 (연산 없이 모양만 보일 때).
    """
    steps = _linked_steps(values, ops)
    if doubly:
        for s in steps:
            s["edges"] = s["edges"] + [[b, a] for a, b in s["edges"] if b != "None"]
    rows = 2 if any(n["y"] for s in steps for n in s["nodes"]) else 1
    body = (_title(title) + '<div class="panel needjs"><div class="stage"></div><p class="caption" aria-live="polite"></p>'
            + (_controls() if len(steps) > 1 else "") + '</div>')
    fb = "".join(_li(s["title"], s["desc"]) for s in steps)
    return _render("link", LINK_CSS, body, LINK_JS, dict(steps=steps, doubly=doubly, rows=rows, title=title,
                                                        interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay if len(steps) > 1 else False, repeat=repeat)


# ---------------------------------------------------------------- 동적 계획법 표 (dptable)

DP_CSS = """
#{id} .dpw{overflow-x:auto;padding:8px 6px 2px}
#{id} table.dp{border-collapse:separate;border-spacing:4px;margin:0 auto}
#{id} .dp th{font:700 15px FONT;color:var(--ink2);padding:2px 6px;text-align:center;white-space:nowrap}
#{id} .dp th.rh{text-align:right}
#{id} .dp td{min-width:44px;height:40px;border:1.5px solid var(--ring);border-radius:7px;background:#fff;text-align:center;
  font:700 16px MONO;color:var(--navy);transition:background .25s,border-color .25s}
#{id} .dp td.f{background:#DCE6FB;border-color:#9DB8F5}
#{id} .dp td.cur{background:#FFE58A;border-color:var(--yellow);transform:scale(1.05)}
#{id} .dp td.src{background:#E5D6F3;border-color:var(--purple)}
#{id} .dp td.path{background:var(--navy);border-color:var(--navy);color:#fff}
#{id} .dp td.x{background:#F2F4F8;color:var(--ink3);border-style:dashed}
#{id} .fml{font:700 15px MONO;color:var(--purple);text-align:center;min-height:22px;margin:4px 0 0}
""".replace("FONT", FONT).replace("MONO", MONO)

DP_JS = """
const tb=H('table',{class:'dp'},$('.dpw'));const hr=H('tr',{},tb);H('th',{},hr).textContent=D.corner||'';
D.cols.forEach(c=>{H('th',{},hr).textContent=c;});
const T=D.rows.map((r,i)=>{const tr=H('tr',{},tb);H('th',{class:'rh'},tr).textContent=r;return D.cols.map(()=>H('td',{},tr));});
function go(i){const val={},fresh=new Set();
  D.init.forEach(([r,c,v])=>{val[r+','+c]=v;});
  for(let k=0;k<=i;k++){const s=D.steps[k];(s.cells||[]).forEach(([r,c,v])=>{val[r+','+c]=v;});if(s.cell)val[s.cell.join(',')]=s.value;}
  const s=D.steps[i],cur=s.cell?s.cell.join(','):'',src=new Set((s.from||[]).map(x=>x.join(','))),pa=new Set((s.path||[]).map(x=>x.join(','))),
    xs=new Set((D.blocked||[]).map(x=>x.join(',')));
  T.forEach((row,r)=>row.forEach((td,c)=>{const k=r+','+c;const has=k in val;td.textContent=has?val[k]:'';
    td.className=(xs.has(k)?'x':'')+(has?' f':'')+(src.has(k)?' src':'')+(k===cur?' cur':'')+(pa.has(k)?' path':'');}));
  $('.fml').textContent=s.formula||'';
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title||'')}<small>${esc(s.desc||'')}</small>`;}
stepper(D.steps.length,go);
"""


def dptable(rows, cols, steps, *, init=(), corner: str = "", blocked=(), title: str | None = None, interval: float = 1.2,
            autoplay: bool | None = None, repeat: bool | None = False) -> HTML:
    """동적 계획법의 표가 한 칸씩 채워지는 과정을 보여 줍니다. 지금 칸(노랑)과 참고한 칸(보라)이 함께 보입니다.

    rows, cols: 줄 · 칸 이름 목록 (1차원이면 rows=[""] 하나)
    steps: [{"cell": (r, c), "value": 값, "from": [(r, c), ...], "formula": "f(4) = f(3) + f(2) = 3 + 2",
             "title", "desc", "cells": [(r, c, 값), ...] 한꺼번에 채울 칸, "path": [(r, c), ...] 답을 따라가는 길}]
    init: 처음부터 채워 둘 칸 [(r, c, 값)] · blocked: 쓰지 않는 칸 [(r, c)] (점선)
    """
    def cell(x):
        return [int(x[0]), int(x[1])]

    st = []
    for s in steps:
        s = dict(s)
        if "cell" in s:
            s["cell"] = cell(s["cell"])
            s["value"] = str(s.get("value", ""))
        s["from"] = [cell(x) for x in s.get("from", [])]
        s["path"] = [cell(x) for x in s.get("path", [])]
        s["cells"] = [[int(r), int(c), str(v)] for r, c, v in s.get("cells", [])]
        st.append(s)
    body = (_title(title) + '<div class="panel needjs"><div class="dpw"></div><p class="fml"></p>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(_li(s.get("title", ""), s.get("desc", "")) for s in st[:12])
    return _render("dp", DP_CSS, body, DP_JS, dict(rows=[str(r) for r in rows], cols=[str(c) for c in cols], steps=st,
                                                  init=[[int(r), int(c), str(v)] for r, c, v in init], corner=corner,
                                                  blocked=[cell(x) for x in blocked], interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- CPU 스케줄링 간트 차트 (gantt)

GANTT_CSS = """
#{id} .gw{padding:8px 10px 0;overflow:visible}
#{id} .gg{display:grid;align-items:center;row-gap:6px;column-gap:0;position:relative}
#{id} .gn{font:700 15px FONT;color:var(--navy);padding-right:10px;text-align:right;white-space:nowrap}
#{id} .gt{position:relative;height:34px;background:#F5F8FE;border-radius:6px}
#{id} .gs{position:absolute;top:3px;bottom:3px;border-radius:5px;display:flex;align-items:center;justify-content:center;
  font:700 14px MONO;color:#fff;overflow:hidden;transition:width .2s}
#{id} .ga{position:absolute;top:-3px;width:0;height:0;border-left:6px solid transparent;border-right:6px solid transparent;border-top:8px solid var(--ink3);transform:translateX(-6px)}
#{id} .gx{position:relative;height:20px;font:600 13.5px MONO;color:var(--ink3)}
#{id} .gx span{position:absolute;transform:translateX(-50%)}
#{id} .cur{position:absolute;top:0;bottom:0;width:2px;background:var(--purple);pointer-events:none;transition:left .2s}
#{id} .gq{display:flex;gap:18px;flex-wrap:wrap;align-items:center;padding:8px 12px 0;font:600 15px FONT;color:var(--ink2)}
#{id} .gq b{color:var(--navy)}
#{id} .chip{display:inline-block;padding:2px 9px;border-radius:12px;color:#fff;font:700 14px MONO;margin-left:4px}
#{id} table.st{border-collapse:collapse;margin:8px auto 0;font:600 14.5px FONT}
#{id} table.st td,#{id} table.st th{padding:3px 12px;text-align:center;border-bottom:1px solid var(--ring)}
#{id} table.st th{color:var(--ink2);font-weight:700}
#{id} table.st tr.avg td{color:var(--purple);font-weight:800}
""".replace("FONT", FONT).replace("MONO", MONO)

GANTT_JS = """
const P=D.procs,T=D.T,gw=$('.gw');const gg=H('div',{class:'gg'},gw);gg.style.gridTemplateColumns='max-content 1fr';
const pal=['#427EF0','#6D319E','#003096','#A842EA','#F08C00','#2F9E44','#C2255C','#1098AD'];
const col={};P.forEach((p,i)=>col[p.name]=pal[i%pal.length]);
const tracks={};P.forEach(p=>{H('div',{class:'gn'},gg).textContent=p.name;const t=H('div',{class:'gt'},gg);tracks[p.name]=t;
  const a=H('div',{class:'ga'},t);a.style.left=(100*p.arrival/T)+'%';a.title='도착 '+p.arrival;});
H('div',{},gg);const ax=H('div',{class:'gx'},gg);const step=T>24?(T>48?5:2):1;
for(let t=0;t<=T;t+=step){const s=H('span',{},ax);s.textContent=t;s.style.left=(100*t/T)+'%';}
const cur=H('div',{class:'cur'},gg);
const segs=D.timeline.map(([n,a,b])=>{if(!tracks[n])return null;const d=H('div',{class:'gs'},tracks[n]);d.style.left=(100*a/T)+'%';d.style.background=col[n];
  return{d,a,b,n};}).filter(Boolean);
function go(i){const s=D.steps[i],t=s.t;
  segs.forEach(g=>{const w=Math.max(0,Math.min(t,g.b)-g.a);g.d.style.width=(100*w/T)+'%';g.d.textContent=w/T*tracks[g.n].clientWidth>=30?g.n:'';});
  const r=gg.getBoundingClientRect(),tr=tracks[P[0].name].getBoundingClientRect();
  cur.style.left=(tr.left-r.left+tr.width*t/T)+'px';cur.style.top='0';cur.style.height=(r.height-20)+'px';
  const q=$('.gq');q.innerHTML='';const it=(lb,arr)=>{const sp=H('span',{},q);H('b',{},sp).textContent=lb+' ';
    if(!arr.length){sp.appendChild(document.createTextNode('없음'));return;}arr.forEach(n=>{const c=H('span',{class:'chip'},sp);c.textContent=n;c.style.background=col[n];});};
  H('span',{},q).textContent='시각 '+t;it('CPU',s.run?[s.run]:[]);it('대기 큐',s.ready);it('끝남',s.done);
  const tb=$('.stw');tb.innerHTML='';if(s.final){const tab=H('table',{class:'st'},tb);const h=H('tr',{},tab);
    ['프로세스','도착','실행 시간','끝난 시각','반환 시간','대기 시간'].forEach(x=>H('th',{},h).textContent=x);
    D.stats.forEach(r=>{const tr=H('tr',{},tab);[r.name,r.arrival,r.burst,r.finish,r.turnaround,r.waiting].forEach(x=>H('td',{},tr).textContent=x);});
    const av=H('tr',{class:'avg'},tab);['평균','','','',D.avg_t,D.avg_w].forEach(x=>H('td',{},av).textContent=x);}
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title||'')}<small>${esc(s.desc||'')}</small>`;}
stepper(D.steps.length,go);
"""


def gantt(procs, timeline, *, title: str | None = None, notes=None, interval: float = 0.8,
          autoplay: bool | None = None, repeat: bool | None = False) -> HTML:
    """CPU 스케줄링을 간트 차트로 보여 줍니다. 시각이 흐르며 막대가 자라고, CPU · 대기 큐 · 끝난 프로세스가 보입니다.

    procs: [("P1", 도착 시각, 실행 시간), ...] 또는 dict(name, arrival, burst)
    timeline: [("P1", 시작, 끝), ...] — CPU를 쓴 구간 (쉬는 구간은 이름 None)
    notes: {시각: "설명"} — 그 시각 단계의 설명 (예: {4: "P2가 도착해 더 짧으니 빼앗음"})
    마지막 단계에는 반환 시간(끝난 시각 - 도착)과 대기 시간(반환 - 실행)의 표와 평균이 나옵니다.
    """
    ps = [dict(name=str(p[0]), arrival=p[1], burst=p[2]) if isinstance(p, (tuple, list)) else dict(p) for p in procs]
    tl = [(None if n is None else str(n), a, b) for n, a, b in timeline]
    T = max(b for _, _, b in tl)
    finish = {}
    for n, a, b in tl:
        if n is not None:
            finish[n] = max(finish.get(n, 0), b)
    stats = []
    for p in ps:
        f = finish.get(p["name"], T)
        stats.append(dict(name=p["name"], arrival=p["arrival"], burst=p["burst"], finish=f,
                          turnaround=f - p["arrival"], waiting=f - p["arrival"] - p["burst"]))
    notes = {int(k): v for k, v in (notes or {}).items()}
    marks = sorted({0, T} | {int(a) for _, a, _ in tl} | {int(b) for _, _, b in tl} | {int(p["arrival"]) for p in ps if p["arrival"] <= T} | set(notes))
    steps = []
    for t in marks:
        run = next((n for n, a, b in tl if n is not None and a <= t < b), None)
        done = [p["name"] for p in ps if finish.get(p["name"], T + 1) <= t]
        ready = [p["name"] for p in sorted(ps, key=lambda p: p["arrival"]) if p["arrival"] <= t and p["name"] != run and p["name"] not in done]
        arrived = [p["name"] for p in ps if p["arrival"] == t]
        desc = notes.get(t) or ((", ".join(arrived) + " 도착. ") if arrived else "") + (f"{run}가 CPU를 씁니다" if run else ("모두 끝났습니다" if len(done) == len(ps) else "CPU가 쉽니다"))
        steps.append(dict(t=t, run=run, ready=ready, done=done, title=f"시각 {t}", desc=desc))
    avg_t = round(sum(s["turnaround"] for s in stats) / len(stats), 2)
    avg_w = round(sum(s["waiting"] for s in stats) / len(stats), 2)
    steps.append(dict(t=T, run=None, ready=[], done=[p["name"] for p in ps], final=True, title="결과",
                      desc=f"평균 반환 시간 {avg_t} · 평균 대기 시간 {avg_w}"))
    body = (_title(title) + '<div class="panel needjs"><div class="gw"></div><div class="gq"></div><div class="stw"></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(_li(f"{n or '쉼'}", f"{a} ~ {b}") for n, a, b in tl)
    return _render("gantt", GANTT_CSS, body, GANTT_JS, dict(procs=ps, timeline=tl, T=T, steps=steps, stats=stats, avg_t=avg_t, avg_w=avg_w,
                                                          interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- CPU: 인출 · 해석 · 실행 (cpu)

CPU_CSS = """
#{id} .cph{display:flex;gap:8px;justify-content:center;margin:2px 0 10px}
#{id} .cph span{font:800 14px FONT;padding:5px 16px;border-radius:16px;background:#EEF2FB;color:var(--ink3);transition:all .25s}
#{id} .cph span.on{background:var(--navy);color:#fff;box-shadow:0 0 0 3px rgba(66,126,240,.25)}
#{id} .cgr{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr) minmax(0,1fr);gap:14px;align-items:start}
#{id} .cgr.wide{grid-template-columns:minmax(0,1.8fr) minmax(0,1fr) minmax(0,1fr)}
#{id} .bx{background:#fff;border:1.5px solid var(--ring);border-radius:12px;padding:8px 10px}
#{id} .bh{font:800 12px FONT;color:var(--ink3);margin:0 0 6px 2px;letter-spacing:.02em}
#{id} .cpl{display:grid;grid-template-columns:auto auto 1fr;column-gap:10px;align-items:center;font:600 14px MONO;color:var(--ink2);
  padding:2px 6px;border-radius:6px;transition:background .25s}
#{id} .cpl .a{color:var(--ink3);font-size:12.5px;text-align:right;min-width:1.4em}
#{id} .cpl .b{font-size:11.5px;color:var(--ink3);white-space:nowrap}
#{id} .cpl .t{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--ink)}
#{id} .cpl.on{background:rgba(190,242,60,.35);box-shadow:inset 3px 0 0 #7BB300}
#{id} .cpl.on .t{font-weight:800}
#{id} .rg{display:grid;grid-template-columns:auto 1fr;gap:5px 10px;align-items:center}
#{id} .rn{font:800 14px MONO;color:var(--navy);text-align:right}
#{id} .rv{font:700 15px MONO;color:var(--ink);background:var(--surface);border:1.5px solid var(--rule);border-radius:7px;padding:2px 9px;
  min-height:1.5em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;transition:background .3s}
#{id} .rv.ir{font-size:11px;letter-spacing:-.02em}
#{id} .hl{background:rgba(190,242,60,.6)!important;border-color:#7BB300!important}
#{id} .mg{display:grid;grid-template-columns:repeat(4,1fr);gap:5px}
#{id} .mc{border:1.5px solid var(--rule);border-radius:7px;text-align:center;padding:2px 0 3px;background:#fff;transition:background .3s}
#{id} .mc i{display:block;font:600 10.5px MONO;color:var(--ink3);font-style:normal}
#{id} .mc b{font:700 15px MONO;color:var(--ink)}
#{id} .ot{margin-top:8px;font:700 14px MONO;color:var(--purple);min-height:1.4em;word-break:break-all}
#{id} .ot small{font:800 12px FONT;color:var(--ink3);margin-right:6px}
""".replace("FONT", FONT).replace("MONO", MONO)

CPU_JS = """
const PH=[['fetch','① 인출'],['decode','② 해석'],['execute','③ 실행']];
const usePh=D.steps.some(s=>s.phase);const ph=$('.cph');
const phs={};if(usePh)PH.forEach(([k,lb])=>{phs[k]=H('span',{},ph);phs[k].textContent=lb;});else ph.style.display='none';
if(D.showBits)$('.cgr').classList.add('wide');
const pb=$('.cpg'),rows=D.program.map(p=>{const r=H('div',{class:'cpl'},pb);
  H('span',{class:'a'},r).textContent=p[0];const b=H('span',{class:'b'},r);b.textContent=p[2]||'';if(!D.showBits)b.style.display='none';
  H('span',{class:'t'},r).textContent=p[1];return r;});
const rg=$('.rg'),cells={};
function reg(k,cls){H('span',{class:'rn'},rg).textContent=k;cells[k]=H('span',{class:'rv'+(cls?' '+cls:'')},rg);}
reg('PC');reg('IR','ir');D.regs.forEach(k=>reg(k));reg('Z');
const mg=$('.mg');for(let i=0;i<D.memSize;i++){const c=H('div',{class:'mc'},mg);H('i',{},c).textContent=i;cells['M'+i]=H('b',{},c);cells['M'+i]._box=c;}
const ot=$('.ot');
function go(i){const s=D.steps[i];
  rows.forEach((r,k)=>r.classList.toggle('on',D.program[k][0]===s.pc));
  if(usePh)PH.forEach(([k])=>phs[k].classList.toggle('on',s.phase===k));
  cells.PC.textContent=s.next_pc==null?s.pc:s.next_pc;cells.IR.textContent=s.ir||'';
  D.regs.forEach((k,j)=>cells[k].textContent=s.reg[j]);cells.Z.textContent=s.flags?s.flags.Z:0;
  for(let j=0;j<D.memSize;j++)cells['M'+j].textContent=s.mem[j];
  Object.values(cells).forEach(c=>(c._box||c).classList.remove('hl'));
  (s.changed||[]).forEach(k=>{const c=cells[k];if(c)(c._box||c).classList.add('hl');});
  ot.innerHTML='<small>출력</small>'+esc((s.out||[]).join(', '));
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title||'')}<small>${esc(s.desc||'')}</small>`;}
stepper(D.steps.length,go);
"""


def cpu(program, steps, *, regs=("R0", "R1", "R2", "R3"), mem_size: int = 16, show_bits: bool = False,
        title: str | None = None, interval: float = 1.4, autoplay: bool | None = None, repeat: bool | None = False) -> HTML:
    """작은 CPU가 명령어를 하나씩 실행하는 모습: 프로그램(지금 명령 강조) · 레지스터 · 메모리 · 출력.

    program: [(주소, "ADD R0, R1", "0100 00 01 00000000"), ...] — 세 번째(기계어)는 show_bits=True일 때 보임
    steps: [dict(pc=지금 명령 주소, next_pc=다음 PC(없으면 pc), phase="fetch"|"decode"|"execute"(선택),
                 ir="명령 레지스터에 든 것", reg=[R0, R1, ...], mem=[...], flags={"Z": 0}, out=[...],
                 changed=["R0", "M15", "PC", "IR", "Z"], title, desc), ...]
    phase를 준 단계가 하나라도 있으면 위에 「① 인출 · ② 해석 · ③ 실행」 표시가 나타납니다.
    """
    prog = [(p[0], str(p[1]), str(p[2]) if len(p) > 2 else "") if isinstance(p, (tuple, list)) else (i, str(p), "")
            for i, p in enumerate(program)]
    st = []
    for s in steps:
        s = dict(s)
        s["reg"] = list(s.get("reg", [0] * len(regs)))
        s["mem"] = (list(s.get("mem", [])) + [0] * mem_size)[:mem_size]
        st.append(s)
    body = (_title(title) + '<div class="panel needjs"><div class="cph"></div><div class="cgr">'
            '<div class="bx"><div class="bh">프로그램 메모리</div><div class="cpg"></div></div>'
            '<div class="bx"><div class="bh">CPU 레지스터</div><div class="rg"></div></div>'
            '<div class="bx"><div class="bh">데이터 메모리</div><div class="mg"></div><div class="ot"></div></div>'
            '</div><p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(_li(s.get("title", ""), s.get("desc", "")) for s in st)
    return _render("cpu", CPU_CSS, body, CPU_JS, dict(program=prog, steps=st, regs=list(regs), memSize=mem_size,
                                                      showBits=show_bits, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)

# ---------------------------------------------------------------- 캡슐화: 계층마다 헤더 붙이기 · 떼기 (encap)

ENC_CSS = """
#{id} .eg{display:grid;grid-template-columns:minmax(108px,.6fr) minmax(0,3.2fr) minmax(108px,.6fr);gap:6px 10px;align-items:stretch}
#{id} .eh{font:800 13px FONT;color:var(--ink3);text-align:center;padding-bottom:2px}
#{id} .el{border:1.5px solid var(--rule);border-radius:10px;padding:6px 10px;background:#fff;transition:all .25s;display:flex;flex-direction:column;justify-content:center;min-height:52px}
#{id} .el b{font:800 14px FONT;color:var(--ink)}
#{id} .el small{font:600 12px FONT;color:var(--ink3)}
#{id} .el.cur{background:var(--navy);border-color:var(--navy)}
#{id} .el.cur b,#{id} .el.cur small{color:#fff}
#{id} .em{display:flex;align-items:center;min-height:52px}
#{id} .em.rt{justify-content:flex-end}
#{id} .pk{display:flex;align-items:stretch;max-width:100%;border-radius:8px;overflow:hidden;box-shadow:0 2px 10px rgba(0,48,150,.14);animation:pkin .35s ease}
#{id} .sg{padding:6px 7px;font:700 13px FONT;color:#fff;white-space:nowrap;display:flex;flex-direction:column;justify-content:center;line-height:1.15;min-width:0;flex:0 1 auto}
#{id} .sg i{font:600 11px MONO;font-style:normal;opacity:.9;overflow:hidden;text-overflow:ellipsis}
#{id} .sg.dt{flex:0 0 auto;background:#fff;color:var(--ink);border:2px solid var(--ink3);font-family:MONO;font-weight:700}
#{id} .wire{flex:1;height:34px;border-radius:17px;background:repeating-linear-gradient(90deg,#EEF2FB 0 18px,#DCE4F7 18px 36px);
  font:700 14px MONO;color:var(--navy);display:flex;align-items:center;overflow:hidden;white-space:nowrap;position:relative}
#{id} .wire span{position:absolute;left:0;animation:flow 2.4s linear infinite}
@keyframes pkin{from{opacity:0;transform:translateY(-6px)}to{opacity:1;transform:none}}
@keyframes flow{from{transform:translateX(-30%)}to{transform:translateX(60%)}}
""".replace("FONT", FONT).replace("MONO", MONO)

ENC_JS = """
const L=D.layers,n=L.length,g=$('.eg');
['보내는 컴퓨터','',(D.recvLabel||'받는 컴퓨터')].forEach(t=>{H('div',{class:'eh'},g).textContent=t;});
const snd=[],mid=[],rcv=[];
L.forEach((l,i)=>{
  const a=H('div',{class:'el'},g);a.innerHTML=`<b>${esc(l.name)}</b><small>${esc(l.proto||'')}</small>`;snd.push(a);
  mid.push(H('div',{class:'em'},g));
  const b=H('div',{class:'el'},g);b.innerHTML=a.innerHTML;rcv.push(b);});
function packet(depth){const p=document.createElement('div');p.className='pk';
  const hs=[];for(let k=depth;k>=1;k--)if(L[k].hdr)hs.push(k);
  hs.forEach(k=>{const s=H('div',{class:'sg'},p);s.style.background=L[k].color;s.innerHTML=`${esc(L[k].hdr)}<i>${esc(L[k].hdrSub||'')}</i>`;});
  const d=H('div',{class:'sg dt'},p);d.textContent=D.payload;
  for(let k=1;k<=depth;k++)if(L[k].trailer){const s=H('div',{class:'sg'},p);s.style.background=L[k].color;s.textContent=L[k].trailer;}
  return p;}
function go(i){const s=D.steps[i];
  snd.concat(rcv).forEach(e=>e.classList.remove('cur'));mid.forEach(m=>{m.innerHTML='';m.classList.remove('rt');});
  if(s.side==='wire'){snd[n-1].classList.add('cur');rcv[n-1].classList.add('cur');
    const w=H('div',{class:'wire'},mid[n-1]);H('span',{},w).textContent=D.bits;}
  else{(s.side==='send'?snd:rcv)[s.layer].classList.add('cur');const m=mid[s.layer];if(s.side==='recv')m.classList.add('rt');
    m.appendChild(packet(Math.min(s.layer,n-2)));}
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title)}<small>${esc(s.desc)}</small>`;}
stepper(D.steps.length,go);
"""

_ENC_COLORS = ["#2563EB", "#6D319E", "#D6336C", "#F08C00", "#2F9E44"]


def encap(layers, payload: str, *, bits: str = "0100 0101 0000 0000 0000 0001 1100 1101 0110 1010 1011 0001 ...",
          recv_label: str | None = None, title: str | None = None, interval: float = 2.0,
          autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """데이터가 계층을 내려가며 헤더를 붙이고(캡슐화), 전선을 지나, 받는 쪽에서 하나씩 떼는(역캡슐화) 모습.

    layers: 위(응용)에서 아래(물리) 순서로 [dict(name="전송 계층", proto="TCP", hdr="TCP 헤더", hdr_sub="포트 443",
            trailer=None, color=None, send="보내는 쪽에서 하는 일", recv="받는 쪽에서 하는 일"), ...]
            맨 위 계층은 데이터를 만들고, 맨 아래 계층은 비트로 바꿔 보냅니다(hdr 없음).
    payload: 맨 위 계층이 만든 데이터 (예: "GET / HTTP/1.1")
    """
    Ls = []
    for i, l in enumerate(layers):
        l = _norm(dict(l))
        Ls.append(dict(name=l.get("name", ""), proto=l.get("proto", ""), hdr=l.get("hdr"), hdrSub=l.get("hdr_sub", ""),
                       trailer=l.get("trailer"), color=l.get("color") or _ENC_COLORS[i % len(_ENC_COLORS)],
                       send=l.get("send", ""), recv=l.get("recv", "")))
    n = len(Ls)
    steps = []
    for i in range(n - 1):
        steps.append(dict(layer=i, side="send", title=f"보내는 쪽 {Ls[i]['name']}" + (f": {Ls[i]['hdr']} 붙이기" if Ls[i]["hdr"] else ""),
                          desc=Ls[i]["send"]))
    steps.append(dict(layer=n - 1, side="wire", title=f"{Ls[-1]['name']}: 비트로 바꿔 전송", desc=Ls[-1]["send"]))
    for i in range(n - 2, -1, -1):
        steps.append(dict(layer=i, side="recv", title=f"받는 쪽 {Ls[i]['name']}" + (f": {Ls[i]['hdr']} 확인하고 떼기" if Ls[i]["hdr"] else ""),
                          desc=Ls[i]["recv"]))
    body = (_title(title) + '<div class="panel needjs"><div class="eg"></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(_li(s["title"], s["desc"]) for s in steps)
    return _render("encap", ENC_CSS, body, ENC_JS, dict(layers=Ls, payload=payload, bits=bits, recvLabel=recv_label,
                                                        steps=steps, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)

# ---------------------------------------------------------------- B+ 트리 인덱스 찾기 (btree)

BT_CSS = """
#{id} .bw{position:relative;padding:6px 4px 2px}
#{id} .blv{flex-wrap:nowrap}
#{id} .bsv{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible}
#{id} .bsv line{stroke:var(--rule);stroke-width:1.6}
#{id} .bsv line.on{stroke:var(--navy);stroke-width:3}
#{id} .bsv path{fill:none;stroke:var(--ink3);stroke-width:1.2;stroke-dasharray:3 3}
#{id} .blv{display:flex;justify-content:space-around;gap:6px;margin:0 0 30px;position:relative;z-index:1}
#{id} .blv:last-child{margin-bottom:6px}
#{id} .bn{display:flex;border:1.8px solid var(--ring);border-radius:8px;background:#fff;overflow:hidden;transition:all .25s}
#{id} .bn span{font:700 15px MONO;color:var(--ink);padding:5px 8px;min-width:1.9em;text-align:center;border-left:1px solid var(--rule);transition:background .25s}
#{id} .bn span:first-child{border-left:0}
#{id} .bn.vis{border-color:var(--navy);background:#EEF2FB}
#{id} .bn.cur{border-color:var(--navy);box-shadow:0 0 0 3px rgba(66,126,240,.3)}
#{id} .bn span.cmp{background:rgba(250,176,5,.45)}
#{id} .bn span.hit{background:rgba(190,242,60,.8)}
#{id} .bn span.miss{background:rgba(214,51,108,.3)}
#{id} .blb{font:800 12px FONT;color:var(--ink3);margin:0 0 4px 2px}
""".replace("FONT", FONT).replace("MONO", MONO)

BT_JS = """
const w=$('.bw'),svg=S('svg',{class:'bsv'},w),nodes=[];
D.levels.forEach((lv,li)=>{const row=H('div',{class:'blv'},w);nodes.push(lv.map(n=>{const b=H('div',{class:'bn'},row);
  n.keys.forEach(k=>{H('span',{},b).textContent=k;});return b;}));});
let lines=[];
function box(e){let x=0,y=0,el=e;while(el&&el!==w){x+=el.offsetLeft;y+=el.offsetTop;el=el.offsetParent;}
  return {left:x,top:y,width:e.offsetWidth,height:e.offsetHeight,right:x+e.offsetWidth,bottom:y+e.offsetHeight};}
function draw(){svg.innerHTML='';lines=[];   // offset 값은 덱의 확대 · 축소(transform)에 영향을 받지 않음
  D.levels.forEach((lv,li)=>lv.forEach((n,ni)=>(n.children||[]).forEach(ci=>{
    const a=box(nodes[li][ni]),b=box(nodes[li+1][ci]);
    const l=S('line',{x1:a.left+a.width/2,y1:a.bottom,x2:b.left+b.width/2,y2:b.top},svg);
    l.dataset.k=li+':'+ni+':'+ci;lines.push(l);})));
  const lf=nodes[nodes.length-1];for(let i=0;i+1<lf.length;i++){const a=box(lf[i]),b=box(lf[i+1]);
    const y=a.bottom+5;S('path',{d:`M${a.right-6},${y} L${b.left+6},${y}`},svg);}}
new ResizeObserver(()=>{draw();if(cur>=0)go(cur);}).observe(w);
let cur=-1;
function go(i){cur=i;const s=D.steps[i];
  nodes.flat().forEach(b=>{b.classList.remove('vis','cur');[...b.children].forEach(c=>c.classList.remove('cmp','hit','miss'));});
  lines.forEach(l=>l.classList.remove('on'));
  (s.path||[]).forEach(([li,ni],j)=>{nodes[li][ni].classList.add('vis');
    if(j>0){const [pl,pn]=s.path[j-1];const l=lines.find(l=>l.dataset.k===pl+':'+pn+':'+ni);if(l)l.classList.add('on');}});
  if(s.at){const b=nodes[s.at[0]][s.at[1]];b.classList.add('cur');if(s.cell!=null&&b.children[s.cell])b.children[s.cell].classList.add(s.mark||'cmp');}
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title)}<small>${esc(s.desc)}</small>`;}
stepper(D.steps.length,go);
"""


def _bplus(keys, fanout):
    keys = sorted(set(keys))
    per = fanout - 1
    leaves = [dict(keys=keys[i:i + per], lo=keys[i]) for i in range(0, len(keys), per)]
    levels = [leaves]
    while len(levels[0]) > 1:
        below = levels[0]
        up = []
        g = -(-len(below) // fanout)                       # 노드 수, 자식을 고르게 나눔
        bounds = [round(k * len(below) / g) for k in range(g + 1)]
        for a, b in zip(bounds, bounds[1:]):
            group = list(range(a, b))
            up.append(dict(keys=[below[c]["lo"] for c in group[1:]], children=group, lo=below[group[0]]["lo"]))
        levels.insert(0, up)
    return [[dict(keys=n["keys"], children=n.get("children", [])) for n in lv] for lv in levels]


def btree(keys, search=(), *, fanout: int = 4, title: str | None = None, interval: float = 1.5,
          autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """B+ 트리 인덱스에서 값을 찾아 내려가는 모습. 루트에서 비교 → 자식으로 → 잎에서 찾음.

    keys: 인덱스에 넣을 값들 (정렬 · 중복 제거해서 씀)
    search: 차례로 찾을 값들. 없는 값도 됩니다.
    fanout: 노드 하나의 자식 수 (잎에는 fanout-1개씩). 실제 데이터베이스는 수백.
    """
    levels = _bplus(keys, fanout)
    n_keys = len(set(keys))
    steps = [dict(path=[], title=f"B+ 트리 인덱스: 값 {n_keys}개, 높이 {len(levels)}",
                  desc="위는 길 안내(나누는 값), 맨 아래 잎에 실제 값이 정렬되어 있고 옆으로 이어져 있습니다")]
    for q in search:
        path, ni = [], 0
        for li, lv in enumerate(levels):
            node = lv[ni]
            path.append([li, ni])
            if li < len(levels) - 1:
                j = sum(1 for k in node["keys"] if q >= k)
                cell = max(j - 1, 0) if node["keys"] else None
                why = ("자식이 하나뿐 → 그대로 아래로" if not node["keys"] else
                       f"{q} < {node['keys'][0]} → 왼쪽 첫 자식" if j == 0 else
                       f"{q} ≥ {node['keys'][j - 1]}" + (f", < {node['keys'][j]}" if j < len(node["keys"]) else "") + f" → {j + 1}번째 자식")
                steps.append(dict(path=list(path), at=[li, ni], cell=cell, mark="cmp",
                                  title=f"{q} 찾기 · {li + 1}층 노드에서 비교", desc=why))
                ni = node["children"][j]
            else:
                found = q in node["keys"]
                cell = node["keys"].index(q) if found else None
                steps.append(dict(path=list(path), at=[li, ni], cell=cell, mark="hit" if found else "miss",
                                  title=f"{q} 찾기 · 잎에서 " + ("찾음!" if found else "없음"),
                                  desc=(f"노드 {len(levels)}개만 읽었습니다. 처음부터 훑으면 최대 {n_keys}개를 봐야 합니다"
                                        if found else f"이 잎에 없으니 테이블 어디에도 없습니다. 노드 {len(levels)}개만 읽고 알았습니다")))
    body = (_title(title) + '<div class="panel needjs"><div class="bw"></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(_li(s["title"], s["desc"]) for s in steps)
    return _render("btree", BT_CSS, body, BT_JS, dict(levels=levels, steps=steps, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)

# ---------------------------------------------------------------- 테스트 실행 · TDD (testrun)

TR_CSS = """
#{id} .tph{display:flex;gap:8px;justify-content:center;margin:2px 0 10px}
#{id} .tph span{font:800 14px FONT;padding:5px 16px;border-radius:16px;background:#EEF2FB;color:var(--ink3);transition:all .25s}
#{id} .tph span.on.red{background:#D6336C;color:#fff}
#{id} .tph span.on.green{background:#2F9E44;color:#fff}
#{id} .tph span.on.refactor{background:var(--navy);color:#fff}
#{id} .tg{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:14px;align-items:start}
#{id} .tc{background:#0E1A3D;color:#E6ECFF;border-radius:12px;padding:12px 14px;font:500 13.5px/1.5 MONO;white-space:pre;overflow:hidden;margin:0;min-height:120px}
#{id} .tc b{color:#BEF23C;font-weight:700}
#{id} .tl{background:#fff;border:1.5px solid var(--ring);border-radius:12px;padding:8px 10px}
#{id} .tsum{font:800 14px FONT;margin:2px 2px 8px;display:flex;gap:10px}
#{id} .tsum .p{color:#2F9E44}#{id} .tsum .f{color:#D6336C}#{id} .tsum .n{color:var(--ink3)}
#{id} .tbar{height:8px;border-radius:4px;background:#EEF2FB;overflow:hidden;display:flex;margin:0 2px 8px}
#{id} .tbar i{display:block;height:100%;transition:width .3s}
#{id} .tr{display:flex;gap:8px;align-items:center;font:600 13.5px MONO;color:var(--ink2);padding:3px 4px;border-radius:6px;transition:background .25s}
#{id} .tr .ic{width:1.3em;text-align:center;font-weight:900}
#{id} .tr.pass .ic{color:#2F9E44}#{id} .tr.fail .ic{color:#D6336C}#{id} .tr.none .ic{color:var(--rule)}
#{id} .tr.fail{background:rgba(214,51,108,.08)}
#{id} .tr.chg{background:rgba(190,242,60,.35)}
""".replace("FONT", FONT).replace("MONO", MONO)

TR_JS = """
const PH=[['red','① Red: 실패하는 테스트'],['green','② Green: 통과시키기'],['refactor','③ Refactor: 다듬기']];
const usePh=D.steps.some(s=>s.phase),ph=$('.tph'),phs={};
if(usePh)PH.forEach(([k,lb])=>{phs[k]=H('span',{class:k},ph);phs[k].textContent=lb;});else ph.style.display='none';
const tl=$('.tl'),sum=H('div',{class:'tsum'},tl),bar=H('div',{class:'tbar'},tl),bp=H('i',{},bar),bf=H('i',{},bar);
bp.style.background='#2F9E44';bf.style.background='#D6336C';
const rows=D.tests.map(t=>{const r=H('div',{class:'tr none'},tl);H('span',{class:'ic'},r).textContent='·';H('span',{},r).textContent=t;return r;});
let prev={};
function go(i){const s=D.steps[i],st=s.status||{};
  if(usePh)PH.forEach(([k])=>phs[k].classList.toggle('on',s.phase===k));
  $('.tc').innerHTML=esc(s.code||'').replace(/⟦(.*?)⟧/g,'<b>$1</b>');
  let p=0,f=0;
  D.tests.forEach((t,j)=>{const v=st[t]||'none',r=rows[j];r.className='tr '+v+((i>0&&prev[t]!==st[t]&&v!=='none')?' chg':'');
    r.firstChild.textContent=v==='pass'?'✓':v==='fail'?'✗':'·';if(v==='pass')p++;if(v==='fail')f++;});
  const n=D.tests.length;bp.style.width=(100*p/n)+'%';bf.style.width=(100*f/n)+'%';
  sum.innerHTML=`<span class="p">${p} passed</span><span class="f">${f} failed</span><span class="n">${n-p-f} 아직</span>`;
  prev=st;
  $('.caption').innerHTML=`${i+1} / ${D.steps.length} · ${esc(s.title||'')}<small>${esc(s.desc||'')}</small>`;}
stepper(D.steps.length,go);
"""


def testrun(tests, steps, *, title: str | None = None, interval: float = 2.2,
            autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """코드가 바뀔 때마다 테스트 결과(✓ · ✗)가 어떻게 바뀌는지 보여 줍니다. TDD의 Red → Green → Refactor에 씁니다.

    tests: 테스트 이름 목록
    steps: [dict(code="그때의 코드 (⟦강조⟧)", status={"테스트 이름": "pass" | "fail"}, phase="red" | "green" | "refactor",
                 title, desc), ...]  status에 없는 테스트는 「아직」(·)으로 보입니다.
    """
    st = [dict(s) for s in steps]
    body = (_title(title) + '<div class="panel needjs"><div class="tph"></div><div class="tg">'
            '<pre class="tc"></pre><div class="tl"></div></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + '</div>')
    fb = "".join(_li(s.get("title", ""), s.get("desc", "")) for s in st)
    return _render("testrun", TR_CSS, body, TR_JS, dict(tests=list(tests), steps=st, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)

# ---------------------------------------------------------------- 웹 페이지: 코드와 미리 보기 (web)

WEB_CSS = """
#{id} .wg{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:14px;align-items:stretch}
#{id} .wg.nocode{grid-template-columns:1fr}#{id} .wg.nocode .wc{display:none}
#{id} .wg.stack{grid-template-columns:1fr}
#{id} .wc{display:flex;flex-direction:column;min-width:0}
#{id} .wt{display:flex;gap:4px;margin-bottom:-1px}
#{id} .wt button{font:700 12.5px MONO;border:1.5px solid var(--rule);border-bottom:0;background:#EEF2FB;color:var(--ink3);
  padding:5px 12px;border-radius:8px 8px 0 0;cursor:pointer}
#{id} .wt button.on{background:#0E1A3D;color:#fff;border-color:#0E1A3D}
#{id} .wcode{flex:1;background:#0E1A3D;color:#E6ECFF;border-radius:0 10px 10px 10px;padding:10px 12px;font:500 13px/1.5 MONO;
  white-space:pre-wrap;overflow-wrap:break-word;overflow:hidden;margin:0;min-height:var(--wh)}
#{id} .wcode b{color:#0E1A3D;background:#BEF23C;font-weight:700;border-radius:3px}
#{id} .wcode .cm{color:#8C9BC5}
#{id} .wp{display:flex;flex-direction:column;border:1.5px solid var(--ring);border-radius:10px;overflow:hidden;background:#fff;min-width:0}
#{id} .wbar{display:flex;align-items:center;gap:6px;padding:6px 10px;background:#F1F4FA;border-bottom:1px solid var(--rule)}
#{id} .wbar i{width:10px;height:10px;border-radius:50%;background:#D9DEE7;display:block}
#{id} .wbar i:nth-child(1){background:#FF6B6B}#{id} .wbar i:nth-child(2){background:#FCC000}#{id} .wbar i:nth-child(3){background:#2F9E44}
#{id} .wurl{flex:1;margin-left:8px;font:600 12px MONO;color:var(--ink3);background:#fff;border:1px solid var(--rule);border-radius:12px;padding:2px 10px;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#{id} .wf{width:100%;height:var(--wh);border:0;display:block;background:#fff}
#{id} .wlog{border-top:1px solid var(--rule);background:#FBFCFE;font:600 12.5px/1.5 MONO;color:var(--ink2);padding:6px 10px;
  height:var(--wlh);overflow:hidden;white-space:pre-wrap}
#{id} .wlog .h{font:800 11px FONT;color:var(--ink3);display:block;margin-bottom:2px}
#{id} .wlog .er{color:#D6336C}
""".replace("FONT", FONT).replace("MONO", MONO)

WEB_JS = """
const tabs=$('.wt'),code=$('.wcode'),frame=$('.wf'),log=$('.wlog'),url=$('.wurl');
const KEYS=['html','css','js'].filter(k=>D.src[k]||D.steps.some(s=>s[k])),LB={html:'HTML',css:'CSS',js:'JS'};
let tab=D.show||KEYS[0],cur=null;
const btn={};KEYS.forEach(k=>{btn[k]=H('button',{type:'button'},tabs);btn[k].textContent=LB[k];btn[k].onclick=()=>{tab=k;paint();};});
function mark(src,hl){let s=esc(src);
  s=s.replace(/(\\/\\*[\\s\\S]*?\\*\\/|&lt;!--[\\s\\S]*?--&gt;|(^|\\n)(\\s*)(\\/\\/[^\\n]*))/g,m=>'<span class="cm">'+m+'</span>');
  (hl||[]).forEach(h=>{if(!h)return;const e=esc(h);s=s.split(e).join('<b>'+e+'</b>');});return s;}
function paint(){KEYS.forEach(k=>btn[k].classList.toggle('on',k===tab));
  const st=cur!=null?D.steps[cur]:{};let src=D.src[tab]||'';
  if(st.html&&tab==='html')src=st.html;
  if(st[tab]&&tab!=='html')src=src+(src?'\\n':'')+st[tab];
  code.innerHTML=mark(src,[].concat(st.hl||[],st[tab]&&tab!=='html'?[st[tab]]:[]));}
const lines=[];
function addLog(t,cls){if(!log)return;lines.push([t,cls]);while(lines.length>D.loglines)lines.shift();
  log.innerHTML='<span class="h">콘솔</span>'+lines.map(([t,c])=>'<div'+(c?' class="'+c+'"':'')+'>'+esc(t)+'</div>').join('');}
window.addEventListener('message',e=>{if(!e.data||e.data.svweb!==D.key)return;
  if(e.data.log!==undefined)addLog(e.data.log,e.data.err?'er':'');});
const BOOT='<scr'+'ipt>(function(){const K='+JSON.stringify(D.key)+';const send=(m,er)=>parent.postMessage({svweb:K,log:m,err:er},"*");'
 +'const f=a=>a.map(x=>typeof x==="object"?JSON.stringify(x):String(x)).join(" ");'
 +'console.log=(...a)=>send(f(a));console.error=(...a)=>send(f(a),1);window.onerror=(m)=>send(String(m),1);'
 +'window.addEventListener("message",e=>{if(!e.data||e.data.svweb!==K)return;let s=document.getElementById("__sv");'
 +'if(!s){s=document.createElement("style");s.id="__sv";document.head.appendChild(s);}s.textContent=e.data.css||"";'
 +'if(e.data.html!=null)document.body.innerHTML=e.data.html;'
 +'if(e.data.js){try{(new Function(e.data.js))();}catch(x){send(String(x),1);}}});})();</scr'+'ipt>';
function doc(){const h=D.src.html||'';const css='<style>'+(D.hcss||'')+'</style><style>'+(D.src.css||'')+'</style>';
  const sj=s=>'<scr'+'ipt>'+s.replace(/<\\/script/gi,'<\\\\/script')+'</scr'+'ipt>';
  const js=(D.prelude?sj(D.prelude):'')+(D.src.js?sj(D.src.js):'');
  const base='<style>body{font-family:'+D.font+';margin:12px;color:#1A1F36}</style>';
  return /<html|<body/i.test(h)?h.replace(/<head>/i,'<head>'+base+BOOT+css).replace(/<\\/body>/i,js+'</body>')
    :'<!doctype html><html><head><meta charset="utf-8">'+base+BOOT+css+'</head><body>'+h+js+'</body></html>';}
let ready=false,pend=null;
frame.addEventListener('load',()=>{ready=true;if(pend)frame.contentWindow.postMessage(pend,'*');});
frame.srcdoc=doc();
function go(i){cur=i;const st=D.steps[i];
  if(st.tab&&KEYS.includes(st.tab))tab=st.tab;else if(st.css)tab='css';else if(st.js)tab=KEYS.includes('js')?'js':tab;else if(st.html)tab='html';
  paint();if(st.url&&url)url.textContent=st.url;
  if(st.clear&&log){lines.length=0;addLog('');lines.length=0;log.innerHTML='<span class="h">콘솔</span>';}
  const m={svweb:D.key,css:st.css||'',html:st.html==null?null:st.html,js:(st.js||'')+(st.do?';'+st.do:'')};
  if(st.reload){ready=false;pend=m;lines.length=0;if(log)log.innerHTML='<span class="h">콘솔</span>';frame.srcdoc=doc();return;}
  if(ready)frame.contentWindow.postMessage(m,'*');else pend=m;
  $('.caption').innerHTML=(D.steps.length>1?`${i+1} / ${D.steps.length} · `:'')+`${esc(st.title||'')}<small>${esc(st.desc||'')}</small>`;}
if(log)log.innerHTML='<span class="h">콘솔</span>';
if(D.steps.length)stepper(D.steps.length,go);else{paint();}
"""


def web(html: str = "", css: str = "", js: str = "", *, steps=None, title: str | None = None, show: str | None = None, prelude: str = "", hidden_css: str = "", code: bool = True,
        height: int = 300, console: bool = False, log_lines: int = 5, url: str = "내 페이지", layout: str = "side",
        interval: float = 2.6, autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """웹 페이지의 코드(HTML · CSS · JS 탭)와 브라우저 미리 보기를 나란히 보여 줍니다.

    steps를 주면 단계마다 CSS · JS를 더하거나 HTML을 바꾸며 화면이 어떻게 달라지는지 보여 줍니다.
        steps=[dict(css=".box{display:flex}", title="flex 켜기", desc="..."),
               dict(js="document.querySelector('h1').textContent='안녕'", hl=["h1"])]
        단계의 css · js는 그 단계에만 더해집니다(앞 단계에 쌓이지 않음). html은 body를 통째로 바꿉니다.
        hl: 코드에서 강조할 글자들, tab: 보여 줄 탭, url: 주소창 글자, reload=True: 페이지를 처음부터 다시 실행
        do: 코드 탭에 보이지 않게 실행할 스크립트 (버튼 누르기 · 입력하기 같은 시연용)
    code=False면 코드 없이 미리 보기만 크게 보여 줍니다.
    console=True면 미리 보기 아래에 console.log 출력을 보여 줍니다.
    prelude: 코드 탭에는 보이지 않고 js보다 먼저 실행할 스크립트 (예: 가짜 서버 역할을 하는 fetch)
    hidden_css: 코드 탭에는 보이지 않는 CSS (설명과 상관없는 글자 모양 등)
    """
    st = [dict(s) for s in (steps or [])]
    for s in st:
        if isinstance(s.get("hl"), str):
            s["hl"] = [s["hl"]]
    src = {"html": textwrap_dedent(html), "css": textwrap_dedent(css), "js": textwrap_dedent(js)}
    key = uuid.uuid4().hex[:10]
    body = (_title(title) + f'<div class="panel needjs" style="--wh:{int(height)}px;--wlh:{int(log_lines * 19 + 24)}px">'
            f'<div class="wg{" stack" if layout == "stack" else ""}{"" if code else " nocode"}"><div class="wc"><div class="wt"></div><pre class="wcode"></pre></div>'
            f'<div class="wp"><div class="wbar"><i></i><i></i><i></i><span class="wurl">{_e(url)}</span></div>'
            '<iframe class="wf" sandbox="allow-scripts allow-forms" title="미리 보기"></iframe>'
            + ('<div class="wlog"></div>' if console else '') + '</div></div>'
            + ('<p class="caption" aria-live="polite"></p>' + _controls() if st else '') + '</div>')
    fb = "".join(f"<li><code>{_e(k.upper())}</code><pre>{_e(v)}</pre></li>" for k, v in src.items() if v)
    return _render("web", WEB_CSS, body, WEB_JS,
                   dict(src=src, steps=st, show=show, key=key, prelude=prelude, hcss=hidden_css, font=FONT, loglines=log_lines, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


def textwrap_dedent(s: str) -> str:
    import textwrap
    return textwrap.dedent(s or "").strip("\\n")


# ---------------------------------------------------------------- C 메모리: 스택 · 힙 · 포인터 (cmem)

CMEM_CSS = """
#{id} .cgrid{display:grid;grid-template-columns:max-content minmax(max-content,1fr);gap:16px;align-items:stretch}  /* 메모리 칸이 내용보다 좁아져 잘리지 않게 */
#{id} .cgrid .mcode{font-size:13.5px}
@media (max-width:720px){#{id} .cgrid{grid-template-columns:1fr}}
#{id} .mcode{background:#0F1630;border-radius:12px;padding:12px 0;font:14px/1.75 MONO;color:#C9D2EA;overflow:hidden}
#{id} .ml{white-space:pre;padding:0 14px;display:flex;gap:12px;transition:background .25s}
#{id} .ml .no{color:#5C6A93;min-width:1.2em;text-align:right}
#{id} .ml.done{color:#E6EAF5}#{id} .ml.now{background:rgba(190,242,60,.18);color:#fff;box-shadow:inset 3px 0 0 #BEF23C}
#{id} .ml.todo{opacity:.45}
#{id} .cspace{position:relative;background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:12px 14px 14px;
  display:grid;grid-template-columns:max-content minmax(max-content,1fr);column-gap:48px;align-content:start;min-height:220px;min-width:340px}
#{id} .mh{font:800 12px FONT;color:var(--ink3);margin-bottom:8px;letter-spacing:.02em}
#{id} .mh small{font-weight:600;margin-left:6px}
#{id} .col{display:flex;flex-direction:column;gap:10px}
#{id} .fr{background:#fff;border:1.5px solid var(--navy);border-radius:10px;overflow:hidden}
#{id} .fr.new{animation:svcnew 1.4s ease-out}
#{id} .fh{background:var(--navy);color:#fff;font:700 12px MONO;padding:3px 10px}
#{id} .vr{display:grid;grid-template-columns:auto auto auto auto;justify-content:start;align-items:center;gap:8px;padding:5px 10px;border-top:1px solid var(--rule)}
#{id} .vr:first-of-type{border-top:0}
#{id} .vn{font:700 15px MONO;color:var(--navy)}#{id} .vt{font:700 11px FONT;color:var(--ink3)}
#{id} .va{font:11px MONO;color:var(--ink3)}
#{id} .vv{justify-self:start;font:700 15px MONO;color:var(--ink);background:var(--surface);border:1.5px solid var(--rule);border-radius:6px;padding:2px 9px;
  min-width:2.4em;white-space:pre;transition:box-shadow .3s}
#{id} .vv.ptr{color:var(--accent);border-color:var(--accent)}
#{id} .cells{display:flex;gap:0;flex-wrap:nowrap}#{id} .cells span{flex:none;font:700 14px MONO;border:1.5px solid var(--rule);margin-left:-1.5px;padding:2px 8px;background:#fff;min-width:1.6em;text-align:center}
#{id} .cells span:first-child{margin-left:0}#{id} .cells span.hit{background:rgba(190,242,60,.55)}
#{id} .hb{background:#fff;border:1.5px solid #8B5CF6;border-radius:10px;padding:6px 10px 8px;align-self:flex-start;min-width:7em}
#{id} .hb .ht{display:flex;gap:8px;align-items:baseline;margin-bottom:4px}#{id} .hb .ht b{font:800 11px FONT;color:#6D28D9}
#{id} .hb.freed{opacity:.45;border-style:dashed}#{id} .hb.freed .ht b::after{content:" · 해제됨 (free)"}
#{id} .new{animation:svcnew 1.4s ease-out}
@keyframes svcnew{0%{box-shadow:0 0 0 6px rgba(190,242,60,.95)}100%{box-shadow:0 0 0 0 rgba(190,242,60,0)}}
#{id} .empty{font:13px FONT;color:var(--ink3);padding:4px 2px}
#{id} svg.arr{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible}
#{id} svg.arr path.ln{fill:none;stroke:var(--accent);stroke-width:2.2}
#{id} svg.arr path.ln.bad{stroke:#E11D48;stroke-dasharray:6 5}
""".replace("FONT", FONT).replace("MONO", MONO)

CMEM_JS = """
const cbox=$('.mcode'),sp=$('.cspace'),sc=$('.scol'),hc=$('.hcol'),ST=D.steps;
D.code.forEach((l,i)=>{const e=H('div',{class:'ml todo'},cbox,`<span class="no">${i+1}</span><span></span>`);e.lastChild.textContent=l;});
const lines=[...cbox.children];
const SVGNS='http://www.w3.org/2000/svg';const svg=document.createElementNS(SVGNS,'svg');svg.setAttribute('class','arr');sp.appendChild(svg);
svg.innerHTML='<defs><marker id="'+root.id+'-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--accent)"/></marker>'+
  '<marker id="'+root.id+'-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#E11D48"/></marker></defs>';
function cellsHTML(v){return '<div class="cells">'+v.map(x=>`<span>${esc(String(x))}</span>`).join('')+'</div>';}
function prevVal(p,key){return p[key]}
function draw(i){const s=ST[i],old={};
  if(i>0){ST[i-1].stack.forEach(f=>f.vars.forEach(v=>old[f.fn+'.'+v.name]=JSON.stringify(v.cells||v.value)));
          ST[i-1].heap.forEach(h=>old['heap:'+h.id]=JSON.stringify(h.cells||h.value)+(h.freed?'x':''));}
  const oldFr=new Set(i>0?ST[i-1].stack.map(f=>f.fn):[]);
  lines.forEach((e,k)=>{e.className='ml '+(k===s.line?'now':(k<s.line||(s.line==null)?'done':'todo'))});
  sc.innerHTML='';hc.innerHTML='';const box={},bad={};
  if(!s.stack.length)H('div',{class:'empty'},sc,'비어 있음');
  s.stack.forEach(f=>{const fr=H('div',{class:'fr'+(oldFr.has(f.fn)?'':' new')},sc,`<div class="fh">${esc(f.fn)}()</div>`);
    f.vars.forEach(v=>{const key=f.fn+'.'+v.name,r=H('div',{class:'vr'},fr,`<span class="vn"></span><span class="vt"></span><span class="slot"></span><span class="va"></span>`);
      r.querySelector('.vn').textContent=v.name;r.querySelector('.vt').textContent=v.type||'';r.querySelector('.va').textContent=v.addr||'';
      const slot=r.querySelector('.slot');let vv;
      if(v.cells){slot.innerHTML=cellsHTML(v.cells);vv=slot.firstChild;}
      else{vv=H('span',{class:'vv'+(v.to?' ptr':'')},slot,'');vv.textContent=v.value==null?'?':String(v.value);}
      if(v.hit!=null&&v.cells)vv.children[v.hit]&&vv.children[v.hit].classList.add('hit');
      if(i>0&&old[key]!==JSON.stringify(v.cells||v.value))vv.classList.add('new');
      box[key]=v.cells?vv:vv;box[key+'@']=vv;v._el=vv;});});
  if(!s.heap.length)H('div',{class:'empty'},hc,'비어 있음');
  s.heap.forEach(h=>{const b=H('div',{class:'hb'+(h.freed?' freed':'')},hc,`<div class="ht"><b></b><span class="va"></span></div>`);
    b.querySelector('b').textContent=h.type||'';b.querySelector('.va').textContent=h.addr||'';
    if(h.cells){b.insertAdjacentHTML('beforeend',cellsHTML(h.cells));if(h.hit!=null)b.lastChild.children[h.hit].classList.add('hit');}
    else{const vv=H('span',{class:'vv'},b,'');vv.textContent=h.value==null?'?':String(h.value);}
    if(i>0&&old['heap:'+h.id]!==JSON.stringify(h.cells||h.value)+(h.freed?'x':''))b.classList.add('new');
    box['heap:'+h.id]=b;if(h.freed)bad['heap:'+h.id]=1;});
  requestAnimationFrame(()=>{const R=sp.getBoundingClientRect(),K=(R.width/sp.offsetWidth)||1;svg.querySelectorAll('path.ln').forEach(x=>x.remove());
    s.stack.forEach(f=>f.vars.forEach(v=>{if(!v.to)return;let t=v.to,idx=null;const m=/^(.*)\\[(\\d+)\\]$/.exec(t);if(m){t=m[1];idx=+m[2];}
      const key=box['heap:'+t]?'heap:'+t:(box[t]?t:(box[f.fn+'.'+t]?f.fn+'.'+t:null));if(!key)return;
      let tb=box[key];if(idx!=null){const cs=tb.querySelectorAll('.cells span');if(cs[idx])tb=cs[idx];}
      const a=v._el.getBoundingClientRect(),b=tb.getBoundingClientRect();
      const x1=(a.right-R.left)/K+2,y1=(a.top+a.height/2-R.top)/K;let d;
      if(b.left>a.right+20){const x2=(b.left-R.left)/K-3,y2=(b.top+Math.min(b.height/2,16)-R.top)/K,dx=(x2-x1)*.5;d=`M${x1},${y1} C${x1+dx},${y1} ${x2-dx},${y2} ${x2},${y2}`;}
      else{const x2=(b.right-R.left)/K+3,y2=(b.top+b.height/2-R.top)/K,bx=Math.max(x1,x2)+46;d=`M${x1},${y1} C${bx},${y1} ${bx},${y2} ${x2},${y2}`;}
      const pa=document.createElementNS(SVGNS,'path');pa.setAttribute('class','ln'+(bad[key]?' bad':''));pa.setAttribute('d',d);
      pa.setAttribute('marker-end',`url(#${root.id}-${bad[key]?'b':'h'})`);svg.appendChild(pa);}));});
  $('.caption').innerHTML=(s.line!=null?`<b>${esc(D.code[s.line]||'')}</b>`:'')+`<small>${esc(s.desc||'')}</small>`;}
const ctl=stepper(ST.length,(i)=>draw(i));
new ResizeObserver(()=>{if(ctl&&ctl.cur>=0)draw(ctl.cur)}).observe(sp);
"""


def cmem(code, steps, *, title: str | None = None, interval: float = 3.0, autoplay: bool | None = None,
         repeat: bool | None = None) -> HTML:
    """C 프로그램의 메모리를 스택(함수마다 칸)과 힙(malloc으로 받은 칸)으로 나눠 보여 주고, 포인터는 화살표로 그립니다.

    code: 보여 줄 C 코드(여러 줄 문자열)
    steps: [{"line": 실행한 줄 번호(0부터), "desc": 설명,
             "stack": [{"fn": "main", "vars": [{"name", "type", "value" 또는 "cells": [..], "addr", "to": 가리키는 곳, "hit": 강조할 칸}]}],
             "heap": [{"id", "type", "value" 또는 "cells", "addr", "freed": True면 해제된 칸, "hit"}]}]
      to는 "a"(같은 함수의 변수) · "main.a"(다른 함수의 변수) · "h1"(힙 블록) · "h1[2]"(힙 블록의 칸)처럼 씁니다.
      해제된 힙을 가리키는 포인터는 빨간 점선(매달린 포인터)으로 그립니다. 스택은 맨 아래가 main, 위로 갈수록 최근에 부른 함수입니다.
    """
    lines = code.strip("\n").split("\n")
    st = []
    for s in steps:
        stack = [dict(fn=f["fn"], vars=[dict(v) for v in f.get("vars", [])]) for f in s.get("stack", [])]
        st.append(dict(line=s.get("line"), desc=s.get("desc", ""), stack=list(reversed(stack)),
                       heap=[dict(h) for h in s.get("heap", [])]))
    body = (_title(title) + '<div class="panel needjs"><div class="cgrid"><div class="mcode"></div><div class="cspace">'
            '<div><div class="mh">스택<small>함수가 끝나면 사라짐</small></div><div class="col scol"></div></div>'
            '<div><div class="mh">힙<small>free할 때까지 남음</small></div><div class="col hcol"></div></div></div></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + "</div>")
    fb = "".join(_li(lines[s["line"]] if s["line"] is not None and s["line"] < len(lines) else "", s["desc"]) for s in st)
    return _render("cmem", CMEM_CSS, body, CMEM_JS, dict(code=lines, steps=st, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)

# ---------------------------------------------------------------- 터미널 + 폴더 트리 (terminal)

TERM_CSS = """
#{id} .tgrid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:18px;align-items:stretch}
@media (max-width:720px){#{id} .tgrid{grid-template-columns:1fr}}
#{id} .term{background:#0F1630;border-radius:12px;overflow:hidden;display:flex;flex-direction:column;min-height:260px;
  box-shadow:0 1px 0 rgba(0,0,0,.04)}
#{id} .tbar{display:flex;align-items:center;gap:7px;padding:9px 12px;background:#1B2446}
#{id} .tbar i{width:11px;height:11px;border-radius:50%;background:#FF5F57}#{id} .tbar i:nth-child(2){background:#FEBC2E}
#{id} .tbar i:nth-child(3){background:#28C840}#{id} .tbar span{margin-left:8px;font-size:12px;color:#9AA6C8;font-weight:700}
#{id} .tbody{padding:12px 14px 14px;font:13.5px/1.6 MONO;color:#E6EAF5;flex:1;overflow:hidden;display:flex;flex-direction:column;
  justify-content:flex-end}
#{id} .tl{white-space:pre-wrap;word-break:break-all}
#{id} .tl .pr{color:#7FD1FF}#{id} .tl .cm{color:#FFE27A;font-weight:700}#{id} .tl.tout{color:#AEB8D6}
#{id} .tl.old{opacity:.55}
#{id} .cur{display:inline-block;width:8px;height:1.05em;background:#E6EAF5;vertical-align:-2px;margin-left:1px;animation:svblink 1s steps(1) infinite}
@keyframes svblink{50%{opacity:0}}
#{id} .tree{background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:12px 14px;font:13.5px/1.75 MONO;
  overflow:hidden}
#{id} .tree .th{font:800 12px FONT;color:var(--ink3);letter-spacing:.02em;margin-bottom:4px}
#{id} .tn{white-space:pre;border-radius:6px;padding:0 6px;transition:background .3s,color .3s}
#{id} .tn .ic{display:inline-block;width:1.4em}
#{id} .tn.dir{font-weight:700;color:var(--navy)}#{id} .tn.file{color:var(--ink2)}
#{id} .tn.here{background:var(--tint);box-shadow:inset 3px 0 0 var(--accent)}
#{id} .tn.here::after{content:"  ← 지금 여기";font:800 11.5px FONT;color:var(--accent)}
#{id} .tn.new{animation:svnew 1.6s ease-out}
@keyframes svnew{0%{background:rgba(190,242,60,.95)}100%{background:transparent}}
#{id} .tn.gone{color:#c33;opacity:.75}#{id} .tn.gone .nm{text-decoration:line-through}#{id} .tn.gone::after{content:"  ← 지워짐";font:800 11.5px FONT;color:#c33}
""".replace("FONT", FONT).replace("MONO", MONO)

TERM_JS = """
const tb=$('.tbody'),tr=$('.treebox'),ST=D.steps;let timerT=null;
function norm(p){return p.replace(/\\/+$/,'')}
function addP(set,p,isDir){const q=norm(p),parts=q.split('/');for(let j=1;j<parts.length;j++){const a=parts.slice(0,j).join('/');if(!set.has(a))set.set(a,true);}set.set(q,isDir);}
function stateAt(i){const set=new Map();D.tree.forEach(p=>addP(set,p,p.endsWith('/')));let cwd=D.cwd,added=new Set(),gone=new Set();
  for(let k=0;k<=i;k++){const s=ST[k];added=new Set();gone=new Set();
    (s.add||[]).forEach(p=>{set.set(norm(p),p.endsWith('/'));added.add(norm(p));
      const parts=norm(p).split('/');for(let j=1;j<parts.length;j++){const q=parts.slice(0,j).join('/');if(!set.has(q))set.set(q,true);}});
    (s.remove||[]).forEach(p=>{const q=norm(p);[...set.keys()].forEach(x=>{if(x===q||x.startsWith(q+'/')){if(k===i)gone.add(x);else set.delete(x);}});});
    if(k<i)(s.remove||[]).forEach(p=>{});if(s.cwd!=null)cwd=s.cwd;}
  return{set,cwd:norm(cwd||''),added,gone};}
function drawTree(st){tr.innerHTML='';const keys=[...st.set.keys()].sort((a,b)=>{const A=a.split('/'),B=b.split('/');
    for(let j=0;j<Math.min(A.length,B.length);j++){if(A[j]!==B[j]){const da=j<A.length-1||st.set.get(A.slice(0,j+1).join('/')),
      db=j<B.length-1||st.set.get(B.slice(0,j+1).join('/'));if(da!==db)return da?-1:1;return A[j]<B[j]?-1:1;}}return A.length-B.length;});
  keys.forEach(k=>{const d=st.set.get(k),parts=k.split('/'),name=parts[parts.length-1];
    const e=H('div',{class:'tn '+(d?'dir':'file')},tr,'');
    e.innerHTML='  '.repeat(parts.length-1)+`<span class="ic">${d?'📁':'📄'}</span><span class="nm">${esc(name)}${d?'/':''}</span>`;
    if(d&&k===st.cwd)e.classList.add('here');if(st.added.has(k))e.classList.add('new');if(st.gone.has(k))e.classList.add('gone');});}
function prompt(cwd){return esc(D.prompt.replace('{cwd}',D.show_cwd(cwd)))}
D.show_cwd=c=>{c=norm(c||'');return (D.home&&c===D.home)?'~':(D.home&&c.startsWith(D.home+'/')?'~/'+c.slice(D.home.length+1):c)};
function lines(i,typing){if(timerT){stopEvery(timerT);timerT=null;}tb.innerHTML='';let cwd=D.cwd;
  const from=Math.max(0,i-D.keep+1);for(let k=0;k<from;k++)if(ST[k].cwd!=null)cwd=ST[k].cwd;
  for(let k=from;k<=i;k++){const s=ST[k],old=k<i?' old':'';const l=H('div',{class:'tl'+old},tb,`<span class="pr">${prompt(cwd)}</span>`);
    const cm=H('span',{class:'cm'},l,'');const outs=(s.out||'').split('\\n').filter(x=>x!=='');
    const os=outs.map(o=>{const e=H('div',{class:'tl tout'+old},tb,'');e.textContent=o;return e;});
    if(k===i&&typing&&!RM){os.forEach(e=>e.style.visibility='hidden');let c=0;const cur=H('span',{class:'cur'},l,'');
      timerT=every(()=>{c++;cm.textContent=s.cmd.slice(0,c);if(c>=s.cmd.length){stopEvery(timerT);timerT=null;cur.remove();
        later(()=>os.forEach(e=>e.style.visibility=''),180);}},Math.max(18,Math.min(60,900/Math.max(1,s.cmd.length))));}
    else cm.textContent=s.cmd;
    if(s.cwd!=null)cwd=s.cwd;}
  if(!typing||RM){H('div',{class:'tl'},tb,`<span class="pr">${prompt(cwd)}</span><span class="cur"></span>`);}}
function go(i,how){lines(i,how==='next'||how==='start'||how==='wrap');drawTree(stateAt(i));
  const s=ST[i];$('.caption').innerHTML=`<b>${esc(s.cmd)}</b><small>${esc(s.desc||'')}</small>`;}
const ctl=stepper(ST.length,go);
"""


def terminal(steps, *, tree=(), cwd: str = "", home: str = "", prompt: str = "{cwd} $ ", shell: str = "터미널",
             title: str | None = None, keep: int = 7, interval: float = 3.2, autoplay: bool | None = None,
             repeat: bool | None = None) -> HTML:
    """터미널에 명령을 하나씩 치면 오른쪽 폴더 트리가 그에 맞게 바뀌는 모습을 보여 줍니다.

    steps: [{"cmd": 명령, "out": 출력(여러 줄은 \\n), "desc": 아래 설명,
             "cwd": 명령 뒤의 현재 폴더, "add": [새로 생기는 경로], "remove": [지워지는 경로]}]
    tree: 처음 폴더 트리(경로 목록, 폴더는 끝에 "/"), cwd: 처음 현재 폴더, home: 「~」로 줄여 쓸 폴더,
    prompt: 프롬프트 모양("{cwd}" 자리에 현재 폴더), shell: 창 제목, keep: 터미널에 남겨 둘 명령 수.
    예: sv.terminal([dict(cmd="mkdir hello", add=["home/hello/"], desc="폴더를 만듭니다")], tree=["home/"], cwd="home", home="home")
    """
    st = []
    for s in steps:
        s = dict(s)
        st.append(dict(cmd=s.get("cmd", ""), out=s.get("out", ""), desc=s.get("desc", ""), cwd=s.get("cwd"),
                       add=list(s.get("add", [])), remove=list(s.get("remove", []))))
    body = (_title(title) + '<div class="panel needjs"><div class="tgrid"><div class="term"><div class="tbar"><i></i><i></i><i></i>'
            f'<span>{_e(shell)}</span></div><div class="tbody"></div></div><div class="tree"><div class="th">폴더 트리</div>'
            '<div class="treebox"></div></div></div><p class="caption" aria-live="polite"></p>' + _controls() + "</div>")
    fb = "".join(_li(s["cmd"], s["desc"]) for s in st)
    return _render("term", TERM_CSS, body, TERM_JS, dict(steps=st, tree=list(tree), cwd=cwd, home=home, prompt=prompt,
                                                        keep=int(keep), interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- Git 커밋 그래프 (gitgraph)

GIT_CSS = """
#{id} .gcmd{background:#0F1630;border-radius:10px;padding:9px 14px;font:600 14.5px/1.5 MONO;color:#E6EAF5;margin-bottom:10px;
  white-space:pre-wrap;word-break:break-all;min-height:1.5em}
#{id} .gcmd .pr{color:#7FD1FF}#{id} .gcmd .ok{color:#AEB8D6;font-weight:500}
#{id} .gbox{background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:8px 6px;overflow:hidden}
#{id} svg.gg{display:block;margin:0 auto;width:100%;height:auto}
#{id} .gg .edge{fill:none;stroke-width:3.2;stroke-linecap:round}
#{id} .gg .cm circle{stroke:#fff;stroke-width:3}
#{id} .gg .cm text.id{font:700 11px MONO;fill:var(--ink3)}
#{id} .gg .cm text.msg{font:700 13px FONT;fill:var(--ink)}
#{id} .gg .cm.ghost{opacity:.28}#{id} .gg .edge.ghost{opacity:.22;stroke-dasharray:5 5}
#{id} .gg .cm.new circle{animation:svgnew 1.3s ease-out}
@keyframes svgnew{0%{stroke:#BEF23C;stroke-width:12}100%{stroke:#fff;stroke-width:3}}
#{id} .gg .ref rect{rx:11;stroke-width:2}
#{id} .gg .ref text{font:800 12.5px FONT;dominant-baseline:central;text-anchor:middle}
#{id} .gg .ref.head rect{stroke:#7BB300;stroke-width:3}
#{id} .gg .ref.remote rect{fill:#fff;stroke:var(--ink3);stroke-dasharray:4 3}#{id} .gg .ref.remote text{fill:var(--ink2)}
#{id} .gg .ref.moved rect{animation:svgref 1.2s ease-out}
@keyframes svgref{0%{filter:drop-shadow(0 0 7px #BEF23C)}100%{filter:none}}
#{id} .gg .lane{font:800 12px FONT;opacity:.9}
#{id} .gbad{display:inline-block;background:#E03131;color:#fff;font:800 12px FONT;border-radius:6px;padding:2px 8px;margin-right:6px}
""".replace("FONT", FONT).replace("MONO", MONO)

GIT_JS = """
const ST=D.steps,C=D.commits,box=$('.gbox'),cmdEl=$('.gcmd'),COL=D.colors;
const XS=118,YS=104,X0=70,Y0=78,R=13;
const NC=Object.keys(C).length,W=X0+Math.max(1,NC-1)*XS+90,Hh=Y0+(D.lanes.length-1)*YS+52;
const svg=S('svg',{class:'gg',viewBox:`0 0 ${W} ${Hh}`},box);svg.style.maxWidth=Math.round(W*1.08)+'px';
const xy=id=>{const c=C[id];return[X0+c.x*XS,Y0+c.lane*YS];};
function draw(i){const s=ST[i],p=i>0?ST[i-1]:{refs:{},show:[]};svg.innerHTML='';
  const show=new Set(s.show),ghost=new Set(s.ghost),nw=new Set(s.show.filter(k=>!p.show.includes(k)));
  const ge=S('g',{},svg),gc=S('g',{},svg),gr=S('g',{},svg);
  s.show.forEach(id=>{const c=C[id];c.parents.forEach(pid=>{if(!show.has(pid))return;const[a,b]=xy(pid),[x,y]=xy(id);
    const d=b===y?`M${a},${b} L${x},${y}`:`M${a},${b} C${a+XS*.55},${b} ${x-XS*.55},${y} ${x},${y}`;
    S('path',{class:'edge'+(ghost.has(id)?' ghost':''),d,stroke:COL[c.lane%COL.length]},ge);});});
  s.show.forEach(id=>{const c=C[id],[x,y]=xy(id);const g=S('g',{class:'cm'+(ghost.has(id)?' ghost':'')+(nw.has(id)?' new':'')},gc);
    S('circle',{cx:x,cy:y,r:R,fill:COL[c.lane%COL.length]},g);
    const t=S('text',{class:'msg',x,y:y+R+19,'text-anchor':'middle'},g,c.msg);fitText(t,XS-12,13,9.5);
    S('text',{class:'id',x,y:y+R+35,'text-anchor':'middle'},g,id);});
  const at={};Object.entries(s.refs).forEach(([n,id])=>{if(id==null||!show.has(id))return;(at[id]=at[id]||[]).push(n);});
  Object.entries(at).forEach(([id,names])=>{const[x,y]=xy(id);
    names.sort((a,b)=>(a.includes('/')-b.includes('/'))||(b===s.head)-(a===s.head));
    names.forEach((n,k)=>{const rem=n.includes('/'),hd=n===s.head&&!s.detached;const lab=(hd?'HEAD → ':'')+n;
      const w=Math.max(54,lab.length*8.2+20),yy=y-R-17-k*27;const g=S('g',{class:'ref'+(rem?' remote':'')+(hd?' head':'')+(p.refs[n]!==id?' moved':'')},gr);
      const lane=(C[s.refs[n]]||{}).lane||0;const col=COL[(D.lanes.indexOf(n)>=0?D.lanes.indexOf(n):lane)%COL.length];
      S('rect',{x:x-w/2,y:yy-11,width:w,height:22,fill:rem?'#fff':col,stroke:rem?'':col},g);
      S('text',{x,y:yy,fill:rem?'':'#fff'},g,lab);});});
  if(s.detached&&show.has(s.head)){const[x,y]=xy(s.head);const g=S('g',{class:'ref head'},gr);
    S('rect',{x:x-34,y:y-R-28,width:68,height:22,fill:'#1A1F36',stroke:'#7BB300'},g);S('text',{x,y:y-R-17,fill:'#fff'},g,'HEAD');}
  cmdEl.innerHTML=s.cmd?`<span class="pr">$</span> ${esc(s.cmd)}`+(s.out?`\\n<span class="ok">${esc(s.out)}</span>`:''):'';
  $('.caption').innerHTML=(s.conflict?'<span class="gbad">충돌</span>':'')+`<small>${esc(s.desc||'')}</small>`;}
const ctl=stepper(ST.length,(i)=>draw(i));
"""


def _git_sim(ops):
    """git 명령 흐름을 흉내 내어 단계마다의 커밋 그래프 상태를 만듭니다."""
    import hashlib
    commits, order, refs, head, lanes, steps = {}, [], {"main": None}, "main", [], []
    detached, pending = False, None

    def cid(msg):
        return hashlib.sha1(f"{len(order)}:{msg}".encode()).hexdigest()[:7]

    def lane_of(branch):
        if branch not in lanes:
            lanes.append(branch)
        return lanes.index(branch)

    def new(msg, parents, branch):
        k = cid(msg)
        commits[k] = dict(msg=msg, parents=[p for p in parents if p], lane=lane_of(branch), x=len(order))
        order.append(k)
        return k

    def ancestors(k):
        seen, st = set(), [k]
        while st:
            c = st.pop()
            if c and c not in seen:
                seen.add(c)
                st += commits[c]["parents"]
        return seen

    def back(k, n):
        for _ in range(n):
            k = commits[k]["parents"][0]
        return k

    for op in ops:
        desc = out = None
        if isinstance(op, (tuple, list)):
            op, desc = op[0], op[1]
        verb, _, arg = op.strip().partition(" ")
        arg, conflict = arg.strip(), False
        cur = head if not detached else None
        if verb == "commit":
            tip = refs[head]
            if pending:
                k = new(arg, [tip, refs[pending]], head)
                auto = f"충돌을 고친 뒤 커밋하면 부모가 둘인 병합 커밋({k})이 생기고 병합이 끝납니다."
                pending = None
            else:
                k = new(arg, [tip], head)
                auto = f"{head} 브랜치에 새 커밋({k})이 생기고, {head} 이름표가 그 커밋으로 옮겨 갑니다."
            refs[head] = k
            cmd = f'git commit -m "{arg}"'
        elif verb == "branch":
            refs[arg] = refs[head]
            cmd, auto = f"git branch {arg}", f"지금 커밋에 {arg} 이름표가 하나 더 붙습니다. 커밋을 복사하지 않습니다."
        elif verb == "switch":
            make = arg.startswith("-c ")
            name = arg[3:].strip() if make else arg
            if make:
                refs[name] = refs[head]
            head, detached = name, False
            cmd = f"git switch {arg}"
            auto = (f"{name} 이름표를 만들고 HEAD를 그쪽으로 옮깁니다." if make else f"HEAD가 {name} 브랜치로 옮겨 갑니다.") + f" 이제 새 커밋은 {name} 브랜치에 쌓입니다."
        elif verb == "merge":
            parts = arg.split()
            other, conflict = parts[0], "conflict" in parts[1:2]
            cfile = parts[2] if len(parts) > 2 else "ledger.csv"
            a, b = refs[head], refs[other]
            cmd = f"git merge {other}"
            if conflict:
                pending = other
                auto = f"두 갈래가 같은 줄을 다르게 고쳐서 Git이 스스로 합치지 못합니다. 파일을 직접 고친 뒤 add · commit 합니다."
                out = f"CONFLICT (content): Merge conflict in {cfile}"
            elif a in ancestors(b):
                refs[head] = b
                auto = f"빨리 감기(fast-forward): {head} 브랜치가 {other} 브랜치의 바로 뒤에 있어서, {head} 이름표만 앞으로 옮깁니다."
                out = "Fast-forward"
            else:
                k = new(f"Merge {other}", [a, b], head)
                refs[head] = k
                auto = f"두 갈래를 합친 병합 커밋({k})이 생깁니다. 부모가 둘입니다."
        elif verb == "reset":
            n = int(arg.split("~")[1]) if "~" in arg else 1
            refs[head] = back(refs[head], n)
            cmd = f"git reset --hard HEAD~{n}"
            auto = f"{head} 이름표를 커밋 {n}개만큼 뒤로 옮깁니다. 앞에 있던 커밋은 어떤 이름표도 가리키지 않아 흐려집니다(기록이 사라진 것처럼 보임)."
        elif verb == "revert":
            target = refs[head] if arg in ("", "HEAD") else arg
            k = new(f"Revert {commits[target]['msg']}", [refs[head]], head)
            refs[head] = k
            cmd = f"git revert {'HEAD' if arg in ('', 'HEAD') else arg}"
            auto = f"「{commits[target]['msg']}」 커밋을 거꾸로 되돌리는 새 커밋({k})을 하나 더 쌓습니다. 기록은 그대로 남습니다."
        elif verb == "push":
            br = arg or head
            refs[f"origin/{br}"] = refs[br]
            cmd, auto = f"git push origin {br}", f"내 커밋을 GitHub로 보냅니다. GitHub 쪽 이름표(origin/{br})도 같은 커밋을 가리킵니다."
        elif verb == "checkout":
            head, detached = arg, True
            cmd, auto = f"git switch --detach {arg}", "특정 커밋을 구경하러 갑니다. 이름표 없이 HEAD만 그 커밋을 가리킵니다."
        else:
            raise ValueError(f"모르는 명령: {op}")
        reach = set()
        for v in refs.values():
            if v:
                reach |= ancestors(v)
        if detached:
            reach |= ancestors(head)
        show = list(order)
        steps.append(dict(cmd=cmd, out=out, desc=desc or auto, refs=dict(refs), head=head, detached=detached,
                          show=show, ghost=[k for k in show if k not in reach], conflict=conflict))
        _ = cur
    return commits, lanes or ["main"], steps


def gitgraph(ops, *, title: str | None = None, interval: float = 2.6, autoplay: bool | None = None,
             repeat: bool | None = None) -> HTML:
    """Git 명령을 차례로 실행하며 커밋 그래프가 어떻게 바뀌는지 보여 줍니다.

    ops: 명령 목록. 문자열 또는 (명령, 설명) 튜플. 설명을 생략하면 자동으로 씁니다.
      "commit 메시지" · "branch 이름" · "switch 이름" · "switch -c 이름" · "merge 이름" · "merge 이름 conflict [파일]"
      (충돌 뒤의 다음 "commit"이 병합 커밋이 됨) · "reset HEAD~1" · "revert" · "push [브랜치]" · "checkout 커밋id"
    커밋 id는 메시지로 만든 가짜 해시(7자리)입니다. 실제 git의 해시와는 다릅니다.
    """
    commits, lanes, steps = _git_sim(ops)
    colors = [BRAND["sky"], BRAND["purple"], "#E8590C", "#0CA678", BRAND["navy"]]
    body = (_title(title) + '<div class="panel needjs"><div class="gcmd"></div><div class="gbox"></div>'
            '<p class="caption" aria-live="polite"></p>' + _controls() + "</div>")
    fb = "".join(_li(s["cmd"], s["desc"]) for s in steps)
    return _render("git", GIT_CSS, body, GIT_JS, dict(commits=commits, lanes=lanes, steps=steps, colors=colors,
                                                    interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)

# ---------------------------------------------------------------- matplotlib 애니메이션 재생기

def play(anim, *, loop: bool = True, dpi: int = 110, alt: str = "") -> HTML:
    """matplotlib 애니메이션(FuncAnimation)을 버튼 · 슬라이더 없이 그림만 보이며 저절로 반복 재생합니다.

    `display(HTML(anim.to_jshtml()))` 대신 `sv.play(anim)`을 씁니다. 그림은 가운데에 놓이고,
    loop=False면 한 번만 재생하고 마지막 장면에서 멈춥니다. 프레임은 PNG로 미리 그려 HTML 안에 넣습니다.
    """
    import base64
    import io
    fig = anim._fig
    anim._init_draw()
    frames = []
    for f in anim.new_saved_frame_seq():
        anim._draw_next_frame(f, blit=False)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        frames.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    uid = "sv-play-" + uuid.uuid4().hex[:8]
    interval = int(getattr(anim, "_interval", 200))
    js = ("(function(){var F=" + json.dumps(frames) + f",L={'true' if loop else 'false'},I={interval};"
          f"var el=document.getElementById('{uid}');if(!el)return;var im=el.querySelector('img'),i=0;"
          "if(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches){im.src=F[F.length-1];return}"
          "var T=setInterval(function(){if(!im.isConnected){clearInterval(T);return}"
          "if(i+1>=F.length){if(!L){clearInterval(T);return}i=0}else i++;im.src=F[i]},I)})();")
    return HTML(f'<div id="{uid}" class="sv-play" style="display:flex;justify-content:center;align-items:center;width:100%">'
                f'<img alt="{_e(alt)}" src="{frames[0]}" style="max-width:100%;height:auto;display:block"></div>'
                f'<script>{js}</script>')

def save_html(obj, path: str, *, title: str = "suanviz", width: int = 1000) -> str:
    """그림 하나를 브라우저로 바로 열 수 있는 HTML 파일로 저장합니다. (슬라이드·쇼츠 녹화에 씁니다)"""
    from pathlib import Path

    html_ = obj.data if hasattr(obj, "data") else str(obj)
    page = (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{_e(title)}</title>'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"></head>'
            f'<body style="margin:0;padding:16px;background:#fff"><div style="max-width:{width}px;margin:0 auto">{html_}</div></body></html>')
    Path(path).write_text(page, encoding="utf-8")
    return str(path)
