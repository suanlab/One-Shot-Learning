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
import uuid

from IPython.display import HTML

__version__ = "2027.1.0"

__all__ = ["BRAND", "config", "logo", "title_card", "timeline", "loop", "pipeline", "stack", "sequence",
           "bars", "cards", "hash_compare", "agent_loop", "mcp_a2a"]

# 이수안컴퓨터연구소 채널 아트에서 뽑은 브랜드 색
BRAND = dict(sky="#427EF0", navy="#003096", purple="#6D319E", violet="#A842EA", yellow="#FCC000",
             gray="#A2A2A2", ink="#1A1F36", tint="#EEF4FE", line="#CFDDFB")
PALETTE = [BRAND["sky"], BRAND["navy"], BRAND["purple"], BRAND["violet"], BRAND["yellow"], "#7F8796"]

FONT = ("'Pretendard','Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR','Noto Sans CJK KR',"
        "'NanumGothic',sans-serif")
MONO = "ui-monospace,'SFMono-Regular',Menlo,Consolas,'D2Coding',monospace"

# ---------------------------------------------------------------- 설정

_CONFIG = dict(scale=1.0, autoplay=True, repeat=True)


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
  font-family:FONT;color:var(--ink);background:#F4F7FD;border-radius:12px;padding:14px;line-height:1.6;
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
#{id} .pulse{fill:var(--accent);stroke:var(--surface);stroke-width:2}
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
  root.addEventListener('keydown',e=>{if(e.target.tagName==='BUTTON'&&(e.key===' '||e.key==='Enter'))return;
    if(e.key==='ArrowRight'||e.key===' '){e.preventDefault();stop();next();}
    else if(e.key==='ArrowLeft'){e.preventDefault();stop();prev();}
    else if(e.key==='Home'){e.preventDefault();restart();}});
  const api={show,stop,play,restart,get cur(){return cur;}};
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
    return HTML(f'<div id="{uid}" class="sv"{zoom}>{body}{fb}</div><style>{style}</style><script>{script}</script>')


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
    return _render("title", TITLE_CSS, body, TITLE_JS, {}, autoplay=autoplay)


# ---------------------------------------------------------------- 연표 (timeline)

TL_CSS = """
#{id} .axis{stroke:var(--rule);stroke-width:3;stroke-linecap:round}
#{id} .prog{stroke:var(--accent);stroke-width:3;stroke-linecap:round}
#{id} .ev circle{fill:var(--surface);stroke:var(--rule);stroke-width:2.5;cursor:pointer;transition:fill .3s,stroke .3s}
#{id} .ev.seen circle{stroke:var(--navy)}
#{id} .ev.on circle{fill:var(--yellow);stroke:var(--navy)}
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
#{id} .node.on rect{stroke:var(--accent);stroke-width:2.5;fill:var(--tint)}
#{id} .ledge{stroke:var(--rule);stroke-width:2;fill:none;transition:stroke .25s}
#{id} .ledge.on{stroke:var(--accent)}
#{id} .steps{list-style:none;margin:0;padding:0;counter-reset:s}
#{id} .steps li{counter-increment:s;border-top:1px solid var(--rule);padding:10px 0 10px 40px;position:relative;
  cursor:pointer;color:var(--ink2)}
#{id} .steps li::before{content:counter(s);position:absolute;left:4px;top:10px;width:24px;height:24px;border-radius:50%;
  border:1.5px solid var(--rule);display:grid;place-items:center;font-size:12.5px;font-weight:800;color:var(--ink2)}
#{id} .steps li.on{color:var(--ink)}
#{id} .steps li.on::before{background:var(--navy);border-color:var(--navy);color:#fff}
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
#{id} .box rect{fill:var(--surface);stroke:var(--rule);stroke-width:1.5;transition:fill .3s,stroke .3s}
#{id} .box text{text-anchor:middle;font-weight:800}
#{id} .box .sub{font-weight:500;fill:var(--ink2)}
#{id} .box .num{font-weight:800;fill:var(--ink3)}
#{id} .box.done rect{stroke:var(--navy)}
#{id} .box.on rect{stroke:var(--accent);stroke-width:2.5;fill:var(--tint)}
#{id} .arr{stroke:var(--rule);stroke-width:2;fill:none}
#{id} .arr.on{stroke:var(--accent)}
"""

PIPE_JS = """
const st=$('.stage'),n=D.stages.length;let boxes=[],arrows=[],dot,stopA=()=>{},ctl=null;
function wrap2(t,txt,maxw,fs){// 너무 길면 두 줄로 나눕니다
  const words=String(txt).split(' ');if(words.length<2)return false;
  let best=1,bd=1e9;for(let k=1;k<words.length;k++){const a=words.slice(0,k).join(' ').length,b=words.slice(k).join(' ').length;
    if(Math.abs(a-b)<bd){bd=Math.abs(a-b);best=k;}}
  t.textContent='';const y=+t.getAttribute('y');
  [words.slice(0,best).join(' '),words.slice(best).join(' ')].forEach((s,j)=>S('tspan',{x:0,y:y-8+j*16},t,s));
  t.setAttribute('font-size',Math.min(fs,13));return true;}
function draw(W){st.innerHTML='';
  const gap=W<600?16:26,minBox=W<600?110:132;
  const perRow=Math.max(1,Math.min(D.per_row,n,Math.floor((W-24+gap)/(minBox+gap))));
  const rowsN=Math.ceil(n/perRow),bw=(W-24-gap*(perRow-1))/perRow,bh=78,rowH=bh+44,VH=rowsN*rowH-24;
  const svg=S('svg',{viewBox:`0 0 ${W} ${VH}`,role:'img','aria-label':D.title||'단계 흐름'},st);
  S('defs',{},svg).innerHTML='<marker id="'+root.id+'-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>';
  const pos=i=>{const r=Math.floor(i/perRow),c=i%perRow;return[12+c*(bw+gap)+bw/2,10+r*rowH+bh/2];};
  arrows=[];
  for(let i=0;i<n-1;i++){const [ax,ay]=pos(i),[bx,by]=pos(i+1);let d;
    if(ay===by)d=`M${ax+bw/2+2},${ay} L${bx-bw/2-4},${by}`;
    else d=`M${ax},${ay+bh/2+2} C${ax},${ay+bh/2+26} ${bx},${by-bh/2-26} ${bx},${by-bh/2-4}`;
    arrows.push(S('path',{d,class:'arr','marker-end':`url(#${root.id}-ah)`},svg));}
  boxes=D.stages.map((s,i)=>{const [x,y]=pos(i),g=S('g',{class:'box',transform:`translate(${x},${y})`},svg);
    S('rect',{x:-bw/2,y:-bh/2,width:bw,height:bh,rx:10},g);
    if(D.numbered)S('text',{y:-bh/2+16,class:'num','font-size':11},g,String(i+1).padStart(2,'0'));
    const t=S('text',{y:s.sub?4:9,'font-size':14.5},g,s.title);
    if(fitText(t,bw-14,14.5,11.5)>bw-14)wrap2(t,s.title,bw-14,11.5);
    if(s.sub){const u=S('text',{y:24,class:'sub','font-size':11.5},g,s.sub);fitText(u,bw-12,11.5,9.5);}
    g.style.cursor='pointer';g.addEventListener('click',()=>{ctl.stop();ctl.show(i);});return g;});
  dot=S('circle',{r:6,class:'pulse',visibility:'hidden'},svg);
  if(ctl&&ctl.cur>=0)go(ctl.cur,'jump');}
function go(i,how){
  boxes.forEach((b,j)=>{b.classList.toggle('on',j===i);b.classList.toggle('done',j<i);});
  arrows.forEach((a,j)=>a.classList.toggle('on',j===i-1));
  const s=D.stages[i];$('.caption').innerHTML=`${i+1}. ${esc(s.title)}<small>${esc(s.desc)}</small>`;
  stopA();if(how==='next'&&i>0){const p=arrows[i-1],L=p.getTotalLength();dot.setAttribute('visibility','visible');
    stopA=animate(650,k=>{const pt=p.getPointAtLength(L*k);dot.setAttribute('cx',pt.x);dot.setAttribute('cy',pt.y);},
      ()=>dot.setAttribute('visibility','hidden'));}else dot.setAttribute('visibility','hidden');}
draw(Math.max(300,st.clientWidth||1000));
ctl=stepper(n,go);
onResize(st,w=>draw(Math.max(300,w)));
"""


def pipeline(stages, *, title: str | None = None, per_row: int = 6, numbered: bool = True,
             interval: float = 2.6, autoplay: bool | None = None, repeat: bool | None = None) -> HTML:
    """단계가 차례로 이어지는 흐름을 점이 따라가며 보여 줍니다.

    stages: [{"title": 이름, "sub": 짧은 부제(선택), "desc": 아래에 보일 설명}]
    한 줄에 per_row개까지 놓고, 화면이 좁으면 알아서 줄을 바꿉니다. 긴 이름은 글자를 줄이거나 두 줄로 씁니다.
    """
    stages = [_norm(s) for s in stages]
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
  border-radius:10px;padding:12px 16px;background:var(--surface);transition:opacity .35s,border-color .35s,background .35s;opacity:.45;cursor:pointer}
@media (max-width:640px){#{id} .layer{grid-template-columns:1fr;gap:6px}}
#{id} .layer.seen{opacity:1}
#{id} .layer.on{opacity:1;border-color:var(--accent);background:var(--tint);box-shadow:0 0 0 3px var(--ring)}
#{id} .layer b{display:block;font-size:15.5px}
#{id} .layer span{font-size:12.5px;color:var(--ink2)}
#{id} .layer code{font:600 14px MONO;white-space:pre;color:var(--ink);overflow-x:auto;display:block}
#{id} .down{text-align:center;font-size:12.5px;font-weight:700;color:var(--ink3);height:26px;line-height:26px;transition:color .3s}
#{id} .down.on{color:var(--accent)}
#{id} .caption{min-height:1.6em;font-size:14px;font-weight:500;color:var(--ink2)}
""".replace("MONO", MONO)

STACK_JS = """
const box=$('.layers'),L=D.layers,downs=[],ls=[];let ctl=null;
L.forEach((l,i)=>{if(i>0)downs.push(H('div',{class:'down'},box,'▼ '+esc(l.via||'번역')));
  const d=H('div',{class:'layer'},box,`<div><b>${esc(l.title)}</b><span>${esc(l.sub)}</span></div><code></code>`);
  d.querySelector('code').textContent=l.code||'';ls.push(d);d.addEventListener('click',()=>{ctl.stop();ctl.show(i);});});
function go(i){ls.forEach((d,j)=>{d.classList.toggle('on',j===i);d.classList.toggle('seen',j<i);});
  downs.forEach((d,j)=>d.classList.toggle('on',j===i-1));$('.caption').textContent=L[i].desc||'';}
ctl=stepper(L.length,go);
"""


def stack(layers, *, title: str | None = None, interval: float = 2.4, autoplay: bool | None = None,
          repeat: bool | None = None) -> HTML:
    """위에서 아래로 한 칸씩 내려가며 계층을 보여 줍니다.

    layers: [{"title", "sub", "code": 오른쪽에 보일 예시, "via": 위 칸에서 넘어오는 방법, "desc": 설명}]
    """
    layers = [_norm(l) for l in layers]
    body = _title(title) + '<div class="panel needjs"><div class="layers"></div><p class="caption" aria-live="polite"></p>' \
        + _controls() + '</div>'
    fb = "".join(_li(l.get("title", ""), l.get("desc", ""),
                     f' <code>{_e(l.get("code", ""))}</code>' if l.get("code") else "") for l in layers)
    return _render("stack", STACK_CSS, body, STACK_JS, dict(layers=layers, interval=int(interval * 1000)),
                   fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 메시지 흐름 (sequence)

SEQ_CSS = """
#{id} .sl{stroke:var(--rule);stroke-width:2;transition:stroke .25s,stroke-width .25s}
#{id} .sl.on{stroke:var(--accent);stroke-width:3}
#{id} .sb rect{fill:var(--surface);stroke:var(--navy);stroke-width:1.5}
#{id} .sb.soft rect{stroke:var(--rule)}
#{id} .sb.on rect{stroke:var(--accent);stroke-width:2.5;fill:var(--tint)}
#{id} .sb text{font-size:13px;font-weight:700;text-anchor:middle}
#{id} .sb .sub{font-size:11px;font-weight:500;fill:var(--ink2)}
#{id} .tag rect{fill:#F1F3F6;stroke:var(--rule);stroke-width:1}
#{id} .tag text{font-size:11px;font-weight:700}
#{id} .grp{font-size:12px;font-weight:800;fill:var(--ink2)}
"""

SEQ_JS = """
const [vw,vh]=D.viewbox;
const svg=S('svg',{viewBox:`0 0 ${vw} ${vh}`,role:'img','aria-label':D.title||'메시지 흐름'},$('.stage'));
const B=D.boxes;
function edge(a,b){const A=B[a],C=B[b];
  if(Math.abs(A.x-C.x)<1)return A.y<C.y?[A.x,A.y+A.h/2,C.x,C.y-C.h/2]:[A.x,A.y-A.h/2,C.x,C.y+C.h/2];
  const left=C.x<A.x;return[A.x+(left?-1:1)*A.w/2,A.y+(C.y-A.y)*.35,C.x+(left?1:-1)*C.w/2,C.y];}
const lines={};
for(const k in D.links){const [x1,y1,x2,y2]=edge(...D.links[k]);lines[k]={el:S('line',{x1,y1,x2,y2,class:'sl'},svg),p:[x1,y1,x2,y2]};}
D.groups.forEach(g=>S('text',{x:g[0],y:g[1],class:'grp','text-anchor':'middle'},svg,g[2]));
const boxes={};
for(const k in B){const b=B[k],g=S('g',{class:'sb'+(b.soft?' soft':''),transform:`translate(${b.x},${b.y})`},svg);
  S('rect',{x:-b.w/2,y:-b.h/2,width:b.w,height:b.h,rx:b.pill?b.h/2:8},g);
  const tags=b.tags||[],dy=tags.length?-12:0;
  S('text',{y:(b.sub?-2:5)+dy},g,b.title);if(b.sub)S('text',{y:13+dy,class:'sub'},g,b.sub);
  tags.forEach((lab,i)=>{const dx=(i-(tags.length-1)/2)*110,tg=S('g',{class:'tag',transform:`translate(${dx},${b.h/2-18})`},g);
    S('rect',{x:-50,y:-11,width:100,height:22,rx:4},tg);S('text',{y:4},tg,lab);});
  boxes[k]=g;}
D.notes.forEach(n=>S('text',{x:n[0],y:n[1],class:n[3]||'t2','font-size':11.5,'text-anchor':'middle'},svg,n[2]));
const dot=S('circle',{r:6,class:'pulse',visibility:'hidden'},svg);
let mode=Object.keys(D.flows)[0],stopAnim=()=>{},ctl=null;
const modes=$('.modes');
for(const m in D.flows){const b=H('button',{class:'btn'+(m===mode?'':' ghost'),type:'button'},modes);b.textContent=D.flows[m].label;
  b.addEventListener('click',()=>{mode=m;$$('.modes .btn').forEach(x=>x.classList.toggle('ghost',x!==b));ctl.restart();});}
function go(i,how){const st=D.flows[mode].steps[i];
  for(const k in lines)lines[k].el.classList.toggle('on',k===st.link);
  const [a,b]=D.links[st.link];for(const k in boxes)boxes[k].classList.toggle('on',k===(st.dir>0?b:a));
  $('.caption').innerHTML=`${i+1}. ${esc(st.title)}<small>${esc(st.desc)}</small>`;
  stopAnim();const [x1,y1,x2,y2]=lines[st.link].p;dot.setAttribute('visibility','visible');
  stopAnim=animate(800,k=>{const e=st.dir>0?k:1-k;dot.setAttribute('cx',x1+(x2-x1)*e);dot.setAttribute('cy',y1+(y2-y1)*e);});}
ctl=stepper(()=>D.flows[mode].steps.length,go);
"""


def sequence(boxes: dict, links: dict, flows: dict, *, groups=(), notes=(), title: str | None = None,
             viewbox=(760, 372), interval: float = 2.6, autoplay: bool | None = None,
             repeat: bool | None = None) -> HTML:
    """구성 요소 사이를 오가는 메시지를 단계별로 재생합니다.

    boxes: {키: {"x","y","w","h","title","sub"(선택),"soft"(옅은 테두리),"pill","tags"(상자 안 꼬리표 목록)}}
    links: {키: [출발 상자, 도착 상자]}
    flows: {모드: {"label": 버튼 이름, "steps": [[링크 키, 방향(1 또는 -1), 설명, 보충 설명], ...]}}
           단계는 {"link","dir","title","desc"} dict로 써도 됩니다.
    groups: [(x, y, 묶음 이름)], notes: [(x, y, 문장, 클래스)]
    """
    boxes = {k: _norm(v, keep=("h",)) for k, v in boxes.items()}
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
                notes=[list(n) for n in notes], title=title, interval=int(interval * 1000), viewbox=list(viewbox))
    return _render("seq", SEQ_CSS, body, SEQ_JS, data, fallback=fb, autoplay=autoplay, repeat=repeat)


# ---------------------------------------------------------------- 막대 비교 (bars)

BARS_CSS = """
#{id} .rows{padding:8px 6px 2px}
#{id} .row{display:grid;grid-template-columns:150px minmax(0,1fr) 230px;gap:14px;align-items:center;margin:9px 0}
@media (max-width:640px){#{id} .row{grid-template-columns:1fr 1fr;row-gap:4px}#{id} .track{grid-column:1/-1;grid-row:2}}
#{id} .lab b{display:block;font-size:14.5px}
#{id} .lab span{font-size:12px;color:var(--ink2)}
#{id} .track{height:26px;background:#eef1f5;border-radius:6px;overflow:hidden}
#{id} .fill{height:100%;width:0;border-radius:6px;background:var(--c,#427EF0)}
#{id} .val{font-size:13.5px;font-weight:800}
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
function reset(){stops.forEach(s=>s());stops=[];els.forEach(([f,v])=>{f.style.width='0%';v.style.opacity=0;});}
function play(){reset();$('.restart').textContent='다시 재생';
  els.forEach(([f,v],i)=>{const t=later(()=>{stops.push(animate(900,k=>{const e=1-Math.pow(1-k,3);
    f.style.width=pct(D.items[i].value)*e+'%';v.style.opacity=k;}));},i*D.stagger);stops.push(()=>cancel(t));});}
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
#{id} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
#{id} .card{background:var(--surface);border:1px solid var(--rule);border-top:4px solid var(--c);border-radius:10px;padding:12px 14px}
#{id}.js .card{opacity:0;transform:translateY(10px);transition:opacity .5s,transform .5s}
#{id}.js .card.in{opacity:1;transform:none}
#{id} .card .k{font-size:12.5px;font-weight:800;color:var(--ink2)}
#{id} .card .v{font-size:21px;font-weight:900;margin:4px 0 2px;word-break:break-all}
#{id} .card .n{font-size:12.5px;color:var(--ink2)}
"""

CARDS_JS = """
const cs=$$('.card');let ts=[];
function reset(){ts.forEach(cancel);ts=[];cs.forEach(c=>c.classList.remove('in'));}
function play(){reset();$('.restart').textContent='다시 재생';cs.forEach((c,i)=>ts.push(later(()=>c.classList.add('in'),RM?0:120+i*160)));}
revealer(play,reset);
"""


def cards(items, *, title: str | None = None, colors=None, autoplay: bool | None = None) -> HTML:
    """정보를 카드로 하나씩 띄웁니다. items: [{"title": 항목, "value": 값, "desc": 설명}]"""
    items = [_norm(i) for i in items]
    colors = list(colors or PALETTE)
    grid = "".join(f'<div class="card" style="--c:{colors[i % len(colors)]}"><div class="k">{_e(it.get("title"))}</div>'
                   f'<div class="v">{_e(it.get("value"))}</div><div class="n">{_e(it.get("desc", ""))}</div></div>'
                   for i, it in enumerate(items))
    body = _title(title) + f'<div class="grid">{grid}</div>' + _controls(False)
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
