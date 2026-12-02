"""suanviz: 한번에 끝내기 · One-Shot Learning 2027 공용 모션 그래픽 모듈

Colab과 Jupyter 셀 안에서 바로 재생되는 SVG·JavaScript 애니메이션을 만듭니다.
외부 라이브러리와 웹 글꼴을 쓰지 않으므로 오프라인에서도 동작합니다.

    import suanviz as sv
    sv.agent_loop()          # 에이전트 실행 루프
    sv.mcp_a2a()             # MCP·A2A 메시지 흐름

    sv.loop(nodes, edges, steps)            # 나만의 순환 구조
    sv.sequence(boxes, links, flows)        # 나만의 메시지 흐름

Copyright © 2027 이수안 (Suan Lee), SuanLab. All rights reserved.
"""
from __future__ import annotations

import json
import uuid

from IPython.display import HTML

__all__ = ["loop", "sequence", "agent_loop", "mcp_a2a"]

FONT = ("'Pretendard','Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR','Noto Sans CJK KR',"
        "'NanumGothic',sans-serif")

# 모든 부품이 같이 쓰는 스타일. {id}는 부품마다 고유한 id로 바뀝니다.
BASE_CSS = """
#{id}{--surface:#fff;--ink:#191919;--ink2:#5b6066;--ink3:#8a9096;--rule:#d5dae0;--accent:#2E86DE;
  font-family:FONT;color:var(--ink);background:#f5f7fa;border-radius:12px;padding:14px;line-height:1.6;
  word-break:keep-all;max-width:1100px}
#{id} *{box-sizing:border-box}
#{id} .title{font-size:18px;font-weight:800;margin:2px 4px 10px}
#{id} .panel{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:10px}
#{id} svg{width:100%;height:auto;display:block}
#{id} svg text{font-family:FONT;fill:var(--ink)}
#{id} .t2{fill:var(--ink2)} #{id} .t3{fill:var(--ink3)}
#{id} .btn{border:1px solid var(--ink);background:var(--ink);color:var(--surface);border-radius:6px;
  padding:5px 13px;font:700 13px FONT;cursor:pointer}
#{id} .btn.ghost{background:transparent;color:var(--ink);border-color:var(--rule)}
#{id} .bar{display:flex;gap:8px;flex-wrap:wrap;padding:4px 6px 6px}
#{id} .pulse{fill:var(--accent);stroke:var(--surface);stroke-width:2}
""".replace("FONT", FONT)

BASE_JS = """
const NS='http://www.w3.org/2000/svg';
function S(tag,attrs,parent,text){const e=document.createElementNS(NS,tag);
  for(const k in attrs)e.setAttribute(k,attrs[k]);if(text!=null)e.textContent=text;if(parent)parent.appendChild(e);return e;}
function H(tag,attrs,parent,html){const e=document.createElement(tag);
  for(const k in attrs)e.setAttribute(k,attrs[k]);if(html!=null)e.innerHTML=html;if(parent)parent.appendChild(e);return e;}
// 백그라운드 탭과 녹화 환경에서도 멈추지 않도록 setTimeout 기반으로 움직입니다
function animate(ms,fn,done){const t0=performance.now();let stop=false;
  (function f(){if(stop)return;const k=Math.min(1,(performance.now()-t0)/ms);fn(k);
    if(k<1)setTimeout(f,16);else if(done)done();})();return()=>{stop=true};}
"""


def _render(kind: str, css: str, body: str, js: str, data: dict) -> HTML:
    uid = f"sv-{kind}-{uuid.uuid4().hex[:8]}"
    style = (BASE_CSS + css).replace("{id}", uid)
    script = (
        "(function(){\n" + BASE_JS
        + f"const root=document.getElementById('{uid}');\n"
        + f"const D={json.dumps(data, ensure_ascii=False)};\n"
        + "const $=s=>root.querySelector(s), $$=s=>[...root.querySelectorAll(s)];\n"
        + js + "\n})();"
    )
    return HTML(f'<div id="{uid}">{body}</div><style>{style}</style><script>{script}</script>')


# ---------------------------------------------------------------- 순환 구조 (loop)

LOOP_CSS = """
#{id} .grid{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:22px;align-items:start}
@media (max-width:720px){#{id} .grid{grid-template-columns:1fr}}
#{id} .node rect{fill:var(--surface);stroke:var(--rule);stroke-width:1.5;transition:stroke .25s,fill .25s}
#{id} .node text{font-size:13px;font-weight:700;text-anchor:middle}
#{id} .node .sub{font-size:11px;font-weight:500;fill:var(--ink2)}
#{id} .node.on rect{stroke:var(--accent);stroke-width:2.5;fill:#EEF5FD}
#{id} .ledge{stroke:var(--rule);stroke-width:2;fill:none;transition:stroke .25s}
#{id} .ledge.on{stroke:var(--accent)}
#{id} .steps{list-style:none;margin:0;padding:0;counter-reset:s}
#{id} .steps li{counter-increment:s;border-top:1px solid var(--rule);padding:10px 0 10px 40px;position:relative;
  cursor:pointer;color:var(--ink2)}
#{id} .steps li::before{content:counter(s);position:absolute;left:4px;top:10px;width:24px;height:24px;border-radius:50%;
  border:1.5px solid var(--rule);display:grid;place-items:center;font-size:12.5px;font-weight:800;color:var(--ink2)}
#{id} .steps li.on{color:var(--ink)}
#{id} .steps li.on::before{background:var(--accent);border-color:var(--accent);color:#fff}
#{id} .steps b{display:block;font-size:15.5px;color:var(--ink);font-weight:800}
#{id} .steps p{font-size:14px;margin:4px 0 0;display:none}
#{id} .steps li.on p{display:block}
"""

LOOP_JS = """
const [vw,vh]=D.viewbox;
const svg=S('svg',{viewBox:`0 0 ${vw} ${vh}`,role:'img','aria-label':D.title||'순환 구조'},$('.panel'));
S('defs',{},svg).innerHTML='<marker id="'+root.id+'-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>';
const paths={},nodes={};
for(const k in D.edges)paths[k]=S('path',{d:D.edges[k],class:'ledge','marker-end':`url(#${root.id}-ah)`},svg);
for(const k in D.nodes){const n=D.nodes[k],g=S('g',{class:'node',transform:`translate(${n.x},${n.y})`},svg);
  S('rect',{x:-n.w/2,y:-n.h/2,width:n.w,height:n.h,rx:n.pill?n.h/2:8},g);
  S('text',{y:n.s?-2:5},g,n.t);if(n.s)S('text',{y:14,class:'sub'},g,n.s);nodes[k]=g;}
if(D.footnote)S('text',{x:D.footnote_xy[0],y:D.footnote_xy[1],class:'t2','font-size':12},svg,D.footnote);
const pulse=S('circle',{r:6,class:'pulse',visibility:'hidden'},svg);
const ol=$('.steps');
D.steps.forEach((s,i)=>H('li',{'data-i':i},ol,`<b>${s.h}</b><p>${s.p||''}</p>`));
let cur=0,timer=null,running=true,stopAnim=()=>{};
function go(i,back){cur=i;const s=D.steps[i];
  $$('.steps li').forEach((li,j)=>li.classList.toggle('on',j===i));
  for(const k in nodes)nodes[k].classList.toggle('on',k===s.node);
  const ek=back?D.back_edge:s.edge;
  for(const k in paths)paths[k].classList.toggle('on',k===ek);
  stopAnim();
  if(ek){const p=paths[ek],L=p.getTotalLength();pulse.setAttribute('visibility','visible');
    stopAnim=animate(700,k=>{const pt=p.getPointAtLength(L*k);pulse.setAttribute('cx',pt.x);pulse.setAttribute('cy',pt.y);},
      ()=>pulse.setAttribute('visibility','hidden'));}
  else pulse.setAttribute('visibility','hidden');}
const next=()=>{cur===D.steps.length-1?go(D.back_to,true):go(cur+1);};
function setRun(on){clearInterval(timer);timer=on?setInterval(next,D.interval):null;}
const tog=$('.toggle');
ol.addEventListener('click',e=>{const li=e.target.closest('li');if(!li)return;running=false;tog.textContent='자동 진행';setRun(false);go(+li.dataset.i);});
tog.addEventListener('click',()=>{running=!running;tog.textContent=running?'멈춤':'자동 진행';setRun(running);});
$('.restart').addEventListener('click',()=>{running=true;tog.textContent='멈춤';go(0);setRun(true);});
go(0);setRun(true);
"""


def loop(nodes: dict, edges: dict, steps: list, *, back_edge: str | None = None, back_to: int = 1,
         title: str | None = None, footnote: str = "", footnote_xy=(20, 390),
         viewbox=(560, 400), interval: float = 3.2) -> HTML:
    """순환 구조를 단계별로 재생합니다.

    nodes: {키: {"x","y","w","h","t"(제목),"s"(부제, 선택),"pill"(둥근 모양, 선택)}}
    edges: {키: SVG path 문자열}
    steps: [{"node": 노드 키, "edge": 이 단계로 들어오는 엣지 키 또는 None, "h": 단계 제목, "p": 설명}]
    back_edge: 마지막 단계 뒤 다시 돌아갈 때 쓰는 엣지, back_to: 돌아갈 단계 번호(0부터)
    """
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="grid"><div class="panel"><div class="bar">'
              '<button class="btn ghost toggle" type="button">멈춤</button>'
              '<button class="btn ghost restart" type="button">처음부터</button></div></div>'
              '<ol class="steps"></ol></div>')
    data = dict(nodes=nodes, edges=edges, steps=steps, back_edge=back_edge, back_to=back_to, title=title,
                footnote=footnote, footnote_xy=list(footnote_xy), viewbox=list(viewbox),
                interval=int(interval * 1000))
    return _render("loop", LOOP_CSS, body, LOOP_JS, data)


# ---------------------------------------------------------------- 메시지 흐름 (sequence)

SEQ_CSS = """
#{id} .sl{stroke:var(--rule);stroke-width:2;transition:stroke .25s,stroke-width .25s}
#{id} .sl.on{stroke:var(--accent);stroke-width:3}
#{id} .sb rect{fill:var(--surface);stroke:var(--ink);stroke-width:1.5}
#{id} .sb.soft rect{stroke:var(--rule)}
#{id} .sb.on rect{stroke:var(--accent);stroke-width:2.5;fill:#EEF5FD}
#{id} .sb text{font-size:13px;font-weight:700;text-anchor:middle}
#{id} .sb .sub{font-size:11px;font-weight:500;fill:var(--ink2)}
#{id} .tag rect{fill:#F1F3F6;stroke:var(--rule);stroke-width:1}
#{id} .tag text{font-size:11px;font-weight:700}
#{id} .grp{font-size:12px;font-weight:800;fill:var(--ink2)}
#{id} .caption{min-height:3.2em;margin:6px 8px 4px;font-size:15px;font-weight:700}
#{id} .caption small{display:block;font-size:13px;font-weight:500;color:var(--ink2)}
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
(D.groups||[]).forEach(g=>S('text',{x:g[0],y:g[1],class:'grp','text-anchor':'middle'},svg,g[2]));
const boxes={};
for(const k in B){const b=B[k],g=S('g',{class:'sb'+(b.soft?' soft':''),transform:`translate(${b.x},${b.y})`},svg);
  S('rect',{x:-b.w/2,y:-b.h/2,width:b.w,height:b.h,rx:b.pill?b.h/2:8},g);
  const tags=b.tags||[],dy=tags.length?-12:0;
  S('text',{y:(b.s?-2:5)+dy},g,b.t);if(b.s)S('text',{y:13+dy,class:'sub'},g,b.s);
  tags.forEach((lab,i)=>{const dx=(i-(tags.length-1)/2)*110,tg=S('g',{class:'tag',transform:`translate(${dx},${b.h/2-18})`},g);
    S('rect',{x:-50,y:-11,width:100,height:22,rx:4},tg);S('text',{y:4},tg,lab);});
  boxes[k]=g;}
(D.notes||[]).forEach(n=>S('text',{x:n[0],y:n[1],class:n[3]||'t2','font-size':11.5,'text-anchor':'middle'},svg,n[2]));
const dot=S('circle',{r:6,class:'pulse',visibility:'hidden'},svg);
const cap=$('.caption');
let mode=Object.keys(D.flows)[0],i=0,timer=null,stopAnim=()=>{};
const modes=$('.modes');
for(const m in D.flows){const b=H('button',{class:'btn'+(m===mode?'':' ghost'),type:'button','data-mode':m},modes,D.flows[m].label);
  b.addEventListener('click',()=>{if(mode===m){step();return;}mode=m;i=0;
    $$('.modes .btn').forEach(x=>x.classList.toggle('ghost',x!==b));step();run();});}
function step(){const f=D.flows[mode].steps,[lk,dir,t,s]=f[i];
  for(const k in lines)lines[k].el.classList.toggle('on',k===lk);
  const [a,b]=D.links[lk];for(const k in boxes)boxes[k].classList.toggle('on',k===(dir>0?b:a));
  cap.innerHTML=`${i+1}. ${t}<small>${s||''}</small>`;
  stopAnim();const [x1,y1,x2,y2]=lines[lk].p;dot.setAttribute('visibility','visible');
  stopAnim=animate(800,k=>{const e=dir>0?k:1-k;dot.setAttribute('cx',x1+(x2-x1)*e);dot.setAttribute('cy',y1+(y2-y1)*e);});
  i=(i+1)%f.length;}
function run(){clearInterval(timer);timer=setInterval(step,D.interval);}
$('.restart').addEventListener('click',()=>{i=0;step();run();});
step();run();
"""


def sequence(boxes: dict, links: dict, flows: dict, *, groups=(), notes=(), title: str | None = None,
             viewbox=(760, 372), interval: float = 2.6) -> HTML:
    """구성 요소 사이를 오가는 메시지를 단계별로 재생합니다.

    boxes: {키: {"x","y","w","h","t","s"(선택),"soft"(옅은 테두리),"pill","tags"(상자 안 작은 꼬리표 목록)}}
    links: {키: [출발 상자, 도착 상자]}
    flows: {모드: {"label": 버튼 이름, "steps": [[링크 키, 방향(1 또는 -1), 설명, 보충 설명], ...]}}
    groups: [(x, y, 묶음 이름)], notes: [(x, y, 문장, 클래스)]
    """
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="panel"><div class="bar modes"></div><div class="stage"></div>'
              '<p class="caption" aria-live="polite"></p>'
              '<div class="bar"><button class="btn ghost restart" type="button">처음부터</button></div></div>')
    data = dict(boxes=boxes, links=links, flows=flows, groups=[list(g) for g in groups],
                notes=[list(n) for n in notes], title=title, viewbox=list(viewbox), interval=int(interval * 1000))
    return _render("seq", SEQ_CSS, body, SEQ_JS, data)


# ---------------------------------------------------------------- 미리 만든 그림

def agent_loop(title: str | None = "에이전트는 한 바퀴를 이렇게 돕니다") -> HTML:
    """에이전트 실행 루프: 목표 → 추론·계획 → 행동 → 환경 실행 → 관찰 → 기억 → 다시 추론."""
    nodes = {
        "goal": dict(x=76, y=96, w=112, h=50, t="목표·지시", s="사용자, 지침 파일", pill=True),
        "model": dict(x=280, y=96, w=150, h=60, t="추론·계획", s="모델이 다음 걸음을 정함"),
        "act": dict(x=478, y=200, w=124, h=54, t="행동", s="도구 호출·코드·화면 조작"),
        "env": dict(x=372, y=336, w=132, h=54, t="환경 실행", s="샌드박스·브라우저·터미널"),
        "obs": dict(x=172, y=336, w=120, h=54, t="관찰", s="결과 읽기·성공 판단"),
        "mem": dict(x=250, y=218, w=132, h=50, t="기억", s="메모리·컨텍스트 관리"),
    }
    edges = {
        "goal>model": "M132,96 L205,96", "model>act": "M355,104 Q440,112 470,173",
        "act>env": "M470,227 Q452,300 438,322", "env>obs": "M306,336 L232,336",
        "obs>mem": "M184,309 Q200,262 224,243", "mem>model": "M262,193 L272,126",
    }
    steps = [
        dict(node="goal", edge=None, h="목표를 받는다",
             p="사용자가 목표와 제약을 줍니다. 프로젝트 지침과 쓸 수 있는 스킬·도구 목록이 함께 컨텍스트에 들어갑니다."),
        dict(node="model", edge="goal>model", h="생각하고 계획한다",
             p="모델이 지금 상태에서 다음 한 걸음을 정합니다. 길게 추론하거나 여러 갈래를 탐색하기도 합니다."),
        dict(node="act", edge="model>act", h="행동한다",
             p="도구를 호출하거나 코드를 실행하거나 화면을 조작합니다. 호출 형식은 공통 규격으로 수렴했습니다."),
        dict(node="env", edge="act>env", h="환경에서 실행된다",
             p="격리된 실행 공간, 브라우저, 터미널이 행동을 실제로 수행합니다. 권한 확인과 보안 통제가 걸리는 지점입니다."),
        dict(node="obs", edge="env>obs", h="결과를 본다",
             p="출력과 오류를 읽고 성공했는지 판단합니다. 실패했다면 무엇이 틀렸는지 스스로 정리합니다."),
        dict(node="mem", edge="obs>mem", h="남길 것을 기억한다",
             p="다음에 쓸 사실과 절차를 메모리에 적고 컨텍스트를 줄입니다. 그리고 다시 생각 단계로 돌아갑니다."),
    ]
    return loop(nodes, edges, steps, back_edge="mem>model", back_to=1, title=title,
                footnote="끝났다고 판단할 때까지 2 ~ 6을 반복합니다", footnote_xy=(86, 388))


def mcp_a2a(title: str | None = "도구와 에이전트를 잇는 공통 규격") -> HTML:
    """MCP(에이전트 ↔ 도구)와 A2A(에이전트 ↔ 에이전트)의 메시지 흐름."""
    boxes = {
        "user": dict(x=380, y=40, w=190, h=46, t="사용자·애플리케이션", pill=True),
        "host": dict(x=380, y=190, w=240, h=96, t="호스트 에이전트", s="모델 + 하니스",
                     tags=["AGENTS.md", "Agent Skills"]),
        "m1": dict(x=110, y=110, w=160, h=44, t="파일·데이터베이스", s="MCP 서버", soft=True),
        "m2": dict(x=110, y=190, w=160, h=44, t="사내 API", s="MCP 서버", soft=True),
        "m3": dict(x=110, y=270, w=160, h=44, t="SaaS 도구", s="MCP 서버", soft=True),
        "a1": dict(x=650, y=150, w=170, h=48, t="원격 에이전트", s="다른 팀·다른 프레임워크", soft=True),
        "a2": dict(x=650, y=240, w=170, h=48, t="원격 에이전트", s="외부 조직", soft=True),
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
    return sequence(boxes, links, flows, groups=groups, notes=notes, title=title)
