"""suanviz: 한번에 끝내기 · One-Shot Learning 2027 공용 모션 그래픽 모듈

Colab과 Jupyter 셀 안에서 바로 재생되는 SVG·JavaScript 애니메이션을 만듭니다.
외부 라이브러리와 웹 글꼴을 쓰지 않으므로 오프라인에서도 동작합니다.

    import suanviz as sv
    sv.agent_loop()          # 에이전트 실행 루프
    sv.mcp_a2a()             # MCP·A2A 메시지 흐름

    sv.loop(nodes, edges, steps)            # 나만의 순환 구조
    sv.sequence(boxes, links, flows)        # 나만의 메시지 흐름
    sv.title_card(...)                      # 편 표지
    sv.timeline(events)                     # 연표
    sv.pipeline(stages)                     # 왼쪽에서 오른쪽으로 흐르는 단계
    sv.stack(layers)                        # 위에서 아래로 내려가는 계층
    sv.bars(items)                          # 자라나는 막대 비교
    sv.cards(items)                         # 정보 카드
    sv.hash_compare(texts)                  # 해시 비교

Copyright © 2027 이수안 (Suan Lee), SuanLab. All rights reserved.
"""
from __future__ import annotations

import json
import uuid

from IPython.display import HTML

__all__ = ["BRAND", "logo", "loop", "sequence", "agent_loop", "mcp_a2a", "title_card", "timeline", "pipeline",
           "stack", "bars", "cards", "hash_compare"]

# 이수안컴퓨터연구소 채널 아트에서 뽑은 브랜드 색
BRAND = dict(sky="#427EF0", navy="#003096", purple="#6D319E", violet="#A842EA", yellow="#FCC000",
             gray="#A2A2A2", ink="#1A1F36", tint="#EEF4FE", line="#CFDDFB")

FONT = ("'Pretendard','Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR','Noto Sans CJK KR',"
        "'NanumGothic',sans-serif")

# 모든 부품이 같이 쓰는 스타일. {id}는 부품마다 고유한 id로 바뀝니다.
BASE_CSS = """
#{id}{--surface:#fff;--ink:#1A1F36;--ink2:#555d70;--ink3:#8a91a3;--rule:#d6dcea;--accent:#427EF0;--navy:#003096;
  --purple:#6D319E;--yellow:#FCC000;--tint:#EEF4FE;--ring:#CFDDFB;
  font-family:FONT;color:var(--ink);background:#F4F7FD;border-radius:12px;padding:14px;line-height:1.6;
  word-break:keep-all;max-width:1100px}
#{id} *{box-sizing:border-box}
#{id} .title{font-size:18px;font-weight:800;margin:2px 4px 10px;color:var(--navy)}
#{id} .panel{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:10px}
#{id} svg{width:100%;height:auto;display:block}
#{id} svg text{font-family:FONT;fill:var(--ink)}
#{id} .t2{fill:var(--ink2)} #{id} .t3{fill:var(--ink3)}
#{id} .btn{border:1px solid var(--navy);background:var(--navy);color:var(--surface);border-radius:6px;
  padding:5px 13px;font:700 13px FONT;cursor:pointer}
#{id} .btn.ghost{background:#fff;color:var(--navy);border-color:var(--ring)}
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
#{id} .sb rect{fill:var(--surface);stroke:var(--navy);stroke-width:1.5}
#{id} .sb.soft rect{stroke:var(--rule)}
#{id} .sb.on rect{stroke:var(--accent);stroke-width:2.5;fill:var(--tint)}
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


# ---------------------------------------------------------------- 로고와 편 표지 (logo, title_card)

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
    return (f'<svg class="{cls}" viewBox="0 0 200 200" style="width:{size}px;height:{size}px" aria-label="SuanLab 로고">'
            f'<g class="dzg">{d}</g>{gray}{path}{nodes}</svg>')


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
#{id}{background:#fff;padding:0;overflow:hidden;position:relative;border:1px solid #E3E9F6;border-radius:16px;max-width:1100px}
#{id} .bg{position:absolute;inset:0;width:100%;height:100%}
#{id} .bg text{font:700 14px ui-monospace,Menlo,Consolas,monospace;fill:#EDF1F9}
#{id} .bg text.k1{fill:#BFD3FB}#{id} .bg text.k2{fill:#D9C6EC}#{id} .bg text.k3{fill:#FFE38A}
#{id} .fade{position:absolute;inset:0;background:radial-gradient(ellipse 70% 90% at 42% 50%,rgba(255,255,255,.96) 45%,rgba(255,255,255,.55) 80%,rgba(255,255,255,0))}
#{id} .inner{position:relative;display:grid;grid-template-columns:auto 1fr;gap:30px;align-items:center;padding:30px 34px 34px}
@media (max-width:640px){#{id} .inner{grid-template-columns:1fr;gap:12px}#{id} .lgbox svg{width:96px;height:96px}}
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
#{id} .rise{opacity:0;transform:translateY(12px);transition:opacity .6s,transform .6s}
#{id} .rise.in{opacity:1;transform:none}
#{id} .bar{position:absolute;right:16px;top:14px;padding:0}
#{id} .lg .nd,#{id} .lg .ng{transform-box:fill-box;transform-origin:center;transition:transform .35s cubic-bezier(.3,1.6,.6,1)}
#{id} .lg.pre .nd,#{id} .lg.pre .ng{transform:scale(0)}
#{id} .lg .dzg{transition:opacity .8s}#{id} .lg.pre .dzg{opacity:0}
"""

TITLE_JS = """
const bg=S('svg',{class:'bg',viewBox:'0 0 1100 340',preserveAspectRatio:'xMidYMid slice'});
root.insertBefore(bg,root.firstChild);
const fade=H('div',{class:'fade'});root.insertBefore(fade,bg.nextSibling);
const cellsT=[];
for(let r=0;r<14;r++)for(let c=0;c<48;c++)cellsT.push(S('text',{x:8+c*23,y:20+r*24},bg,Math.random()<.5?'0':'1'));
function tick(){for(let k=0;k<16;k++){const t=cellsT[Math.floor(Math.random()*cellsT.length)];
  t.textContent=t.textContent==='0'?'1':'0';const q=Math.random();t.setAttribute('class',q<.12?'k1':q<.2?'k2':q<.25?'k3':'');}}
const lg=$('.lg'),sp=lg.querySelector('.sp'),L=sp.getTotalLength(),nodes=[...lg.querySelectorAll('.ng,.nd')];
let flip=null,timers=[],stopA=()=>{};
function play(){timers.forEach(clearTimeout);timers=[];stopA();
  $$('.rise').forEach(e=>e.classList.remove('in'));lg.classList.add('pre');
  sp.style.strokeDasharray=L;sp.style.strokeDashoffset=L;
  clearInterval(flip);flip=setInterval(tick,150);
  timers.push(setTimeout(()=>lg.classList.remove('pre'),150));
  nodes.forEach(n=>n.style.transform='scale(0)');
  timers.push(setTimeout(()=>{stopA=animate(1300,k=>{const e=1-Math.pow(1-k,3);sp.style.strokeDashoffset=L*(1-e);});},350));
  nodes.forEach((n,i)=>timers.push(setTimeout(()=>{n.style.transform='scale(1)';},400+i*190)));
  $$('.rise').forEach((e,i)=>timers.push(setTimeout(()=>e.classList.add('in'),700+i*170)));}
$('.restart').addEventListener('click',play);
play();
"""


def title_card(ep: str, title: str, stage: str = "", subtitle: str = "One-Shot Learning 2027",
               chapters=()) -> HTML:
    """편 첫머리에 두는 움직이는 표지입니다. 로고가 그려지고 글자가 차례로 떠오르며, 배경의 0과 1이 계속 깜빡입니다."""
    chips = "".join(f'<span class="chip">{c}</span>' for c in chapters)
    body = ('<div class="inner"><div class="lgbox">' + _logo_svg(150) + '</div><div>'
            '<div class="brand rise"><a class="sl" href="https://suanlab.com" target="_blank">SuanLab</a>'
            '<span class="dot">·</span><a href="https://www.youtube.com/@suanlab" target="_blank">'
            '<span class="k-sky">이수안</span> <span class="k-navy">컴퓨터</span> <span class="k-purple">연구소</span></a></div>'
            f'<div class="row rise"><span class="ep">#{ep}</span><span class="ttl">{title}</span></div>'
            f'<div class="sub rise"><b>{subtitle}</b>{" · " + stage if stage else ""}</div>'
            + (f'<div class="chips rise">{chips}</div>' if chips else "")
            + '</div></div><div class="stripe"><i style="background:#427EF0"></i><i style="background:#003096"></i>'
              '<i style="background:#6D319E"></i></div>'
              '<div class="bar"><button class="btn ghost restart" type="button">다시 재생</button></div>')
    return _render("title", TITLE_CSS, body, TITLE_JS, {})


# ---------------------------------------------------------------- 연표 (timeline)

TL_CSS = """
#{id} .axis{stroke:var(--rule);stroke-width:3;stroke-linecap:round}
#{id} .prog{stroke:var(--accent);stroke-width:3;stroke-linecap:round}
#{id} .ev circle{fill:var(--surface);stroke:var(--rule);stroke-width:2.5;cursor:pointer;transition:all .3s}
#{id} .ev.seen circle{stroke:var(--navy)}
#{id} .ev.on circle{fill:var(--yellow);stroke:var(--navy);r:11}
#{id} .ev text{text-anchor:middle;opacity:.35;transition:opacity .3s}
#{id} .ev.seen text,#{id} .ev.on text{opacity:1}
#{id} .ev .when{font-size:12px;font-weight:800;fill:var(--accent)}
#{id} .ev .lab{font-size:13px;font-weight:800}
#{id} .ev .stem{stroke:var(--rule);stroke-width:1}
#{id} .caption{min-height:2.6em;margin:2px 10px 6px;font-size:15px;font-weight:700}
#{id} .caption small{display:block;font-size:13.5px;font-weight:500;color:var(--ink2)}
"""

TL_JS = """
const n=D.events.length,W=1000,VH=230,x0=60,x1=940,y=118;
const svg=S('svg',{viewBox:`0 0 ${W} ${VH}`},$('.stage'));
S('line',{x1:x0-20,y1:y,x2:x1+20,y2:y,class:'axis'},svg);
const prog=S('line',{x1:x0-20,y1:y,x2:x0-20,y2:y,class:'prog'},svg);
const X=i=>n===1?(x0+x1)/2:x0+(x1-x0)*i/(n-1);
const evs=D.events.map((e,i)=>{const up=i%2===0,g=S('g',{class:'ev','data-i':i},svg),x=X(i);
  S('line',{x1:x,y1:y,x2:x,y2:up?y-34:y+34,class:'stem'},g);
  S('text',{x,y:up?y-62:y+56,class:'when'},g,e[0]);S('text',{x,y:up?y-44:y+74,class:'lab'},g,e[1]);
  S('circle',{cx:x,cy:y,r:8},g);g.addEventListener('click',()=>{stopAuto();go(i);});return g;});
const cap=$('.caption');let cur=-1,timer=null,stopA=()=>{};
function go(i){const from=cur<0?x0-20:X(Math.max(cur,0));cur=i;
  evs.forEach((g,j)=>{g.classList.toggle('on',j===i);g.classList.toggle('seen',j<i);});
  const e=D.events[i];cap.innerHTML=`${e[0]} · ${e[1]}<small>${e[2]||''}</small>`;
  stopA();const to=X(i);stopA=animate(500,k=>prog.setAttribute('x2',from+(to-from)*k));}
function next(){go(cur+1>=n?0:cur+1);}
function auto(){clearInterval(timer);timer=setInterval(next,D.interval);}
function stopAuto(){clearInterval(timer);timer=null;$('.toggle').textContent='자동 진행';}
$('.toggle').addEventListener('click',e=>{if(timer)stopAuto();else{auto();e.target.textContent='멈춤';}});
$('.restart').addEventListener('click',()=>{cur=-1;prog.setAttribute('x2',x0-20);go(0);auto();$('.toggle').textContent='멈춤';});
go(0);auto();
"""


def _controls(extra: str = "") -> str:
    return ('<div class="bar">' + extra
            + '<button class="btn ghost toggle" type="button">멈춤</button>'
              '<button class="btn ghost restart" type="button">처음부터</button></div>')


def timeline(events, *, title: str | None = None, interval: float = 2.2) -> HTML:
    """연표를 왼쪽부터 차례로 밝힙니다. events: [(시기, 사건, 설명), ...]. 점을 누르면 그 시점으로 갑니다."""
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="panel"><div class="stage"></div><p class="caption" aria-live="polite"></p>'
            + _controls() + '</div>')
    return _render("tl", TL_CSS, body, TL_JS, dict(events=[list(e) for e in events], interval=int(interval * 1000)))


# ---------------------------------------------------------------- 단계 흐름 (pipeline)

PIPE_CSS = """
#{id} .box rect{fill:var(--surface);stroke:var(--rule);stroke-width:1.5;transition:all .3s}
#{id} .box text{text-anchor:middle;font-size:14px;font-weight:800}
#{id} .box .sub{font-size:11.5px;font-weight:500;fill:var(--ink2)}
#{id} .box .num{font-size:11px;font-weight:800;fill:var(--ink3)}
#{id} .box.done rect{stroke:var(--navy)}
#{id} .box.on rect{stroke:var(--accent);stroke-width:2.5;fill:var(--tint)}
#{id} .arr{stroke:var(--rule);stroke-width:2;fill:none}
#{id} .arr.on{stroke:var(--accent)}
#{id} .caption{min-height:3em;margin:4px 10px 6px;font-size:15px;font-weight:700}
#{id} .caption small{display:block;font-size:13.5px;font-weight:500;color:var(--ink2)}
"""

PIPE_JS = """
const n=D.stages.length,perRow=Math.min(n,D.per_row),rowsN=Math.ceil(n/perRow);
const W=1000,gap=26,bw=(W-40-gap*(perRow-1))/perRow,bh=74,rowH=bh+46,VH=rowsN*rowH-16;
const svg=S('svg',{viewBox:`0 0 ${W} ${VH}`},$('.stage'));
S('defs',{},svg).innerHTML='<marker id="'+root.id+'-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>';
const pos=i=>{const r=Math.floor(i/perRow),c=i%perRow;return[20+c*(bw+gap)+bw/2,20+r*rowH+bh/2];};
const arrows=[];
for(let i=0;i<n-1;i++){const [ax,ay]=pos(i),[bx,by]=pos(i+1);let d;
  if(ay===by)d=`M${ax+bw/2+2},${ay} L${bx-bw/2-4},${by}`;
  else d=`M${ax},${ay+bh/2+2} C${ax},${ay+bh/2+30} ${bx},${by-bh/2-30} ${bx},${by-bh/2-4}`;
  arrows.push(S('path',{d,class:'arr','marker-end':`url(#${root.id}-ah)`},svg));}
const boxes=D.stages.map((s,i)=>{const [x,y]=pos(i),g=S('g',{class:'box',transform:`translate(${x},${y})`},svg);
  S('rect',{x:-bw/2,y:-bh/2,width:bw,height:bh,rx:10},g);
  S('text',{y:-bh/2+16,class:'num'},g,D.numbered?String(i+1).padStart(2,'0'):'');
  S('text',{y:s.s?3:8},g,s.t);if(s.s)S('text',{y:22,class:'sub'},g,s.s);
  g.style.cursor='pointer';g.addEventListener('click',()=>{stopAuto();go(i);});return g;});
const dot=S('circle',{r:6,class:'pulse',visibility:'hidden'},svg);
const cap=$('.caption');let cur=-1,timer=null,stopA=()=>{};
function go(i){const prev=cur;cur=i;
  boxes.forEach((b,j)=>{b.classList.toggle('on',j===i);b.classList.toggle('done',j<i);});
  arrows.forEach((a,j)=>a.classList.toggle('on',j===i-1));
  const s=D.stages[i];cap.innerHTML=`${i+1}. ${s.t}<small>${s.p||''}</small>`;
  stopA();if(i>0&&prev===i-1){const p=arrows[i-1],L=p.getTotalLength();dot.setAttribute('visibility','visible');
    stopA=animate(650,k=>{const pt=p.getPointAtLength(L*k);dot.setAttribute('cx',pt.x);dot.setAttribute('cy',pt.y);},
      ()=>dot.setAttribute('visibility','hidden'));}else dot.setAttribute('visibility','hidden');}
function next(){go(cur+1>=n?0:cur+1);}
function auto(){clearInterval(timer);timer=setInterval(next,D.interval);}
function stopAuto(){clearInterval(timer);timer=null;$('.toggle').textContent='자동 진행';}
$('.toggle').addEventListener('click',e=>{if(timer)stopAuto();else{auto();e.target.textContent='멈춤';}});
$('.restart').addEventListener('click',()=>{cur=-1;go(0);auto();$('.toggle').textContent='멈춤';});
go(0);auto();
"""


def pipeline(stages, *, title: str | None = None, per_row: int = 6, numbered: bool = True,
             interval: float = 2.6) -> HTML:
    """단계가 차례로 이어지는 흐름을 점이 따라가며 보여 줍니다.

    stages: [{"t": 이름, "s": 짧은 부제(선택), "p": 아래에 보일 설명}], per_row개를 넘으면 다음 줄로 내려갑니다.
    """
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="panel"><div class="stage"></div><p class="caption" aria-live="polite"></p>'
            + _controls() + '</div>')
    return _render("pipe", PIPE_CSS, body, PIPE_JS,
                   dict(stages=list(stages), per_row=per_row, numbered=numbered, interval=int(interval * 1000)))


# ---------------------------------------------------------------- 계층 (stack)

STACK_CSS = """
#{id} .layers{display:flex;flex-direction:column;gap:0;padding:6px}
#{id} .layer{display:grid;grid-template-columns:200px 1fr;gap:16px;align-items:center;border:1.5px solid var(--rule);
  border-radius:10px;padding:12px 16px;background:var(--surface);transition:all .35s;opacity:.45}
#{id} .layer.seen{opacity:1}
#{id} .layer.on{opacity:1;border-color:var(--accent);background:var(--tint);box-shadow:0 0 0 3px var(--ring)}
#{id} .layer b{display:block;font-size:15.5px}
#{id} .layer span{font-size:12.5px;color:var(--ink2)}
#{id} .layer code{font:600 14px ui-monospace,Menlo,Consolas,monospace;white-space:pre;color:var(--ink);overflow-x:auto}
#{id} .down{text-align:center;font-size:12.5px;font-weight:700;color:var(--ink3);height:26px;line-height:26px;transition:color .3s}
#{id} .down.on{color:var(--accent)}
#{id} .caption{min-height:1.6em;margin:2px 10px 6px;font-size:14px;color:var(--ink2)}
"""

STACK_JS = """
const box=$('.layers');const L=D.layers,downs=[],ls=[];
L.forEach((l,i)=>{if(i>0)downs.push(H('div',{class:'down'},box,'▼ '+(l.via||'번역')));
  const d=H('div',{class:'layer'},box,`<div><b>${l.t}</b><span>${l.s||''}</span></div><code></code>`);
  d.querySelector('code').textContent=l.code||'';ls.push(d);
  d.style.cursor='pointer';d.addEventListener('click',()=>{stopAuto();go(i);});});
const cap=$('.caption');let cur=-1,timer=null;
function go(i){cur=i;ls.forEach((d,j)=>{d.classList.toggle('on',j===i);d.classList.toggle('seen',j<i);});
  downs.forEach((d,j)=>d.classList.toggle('on',j===i-1));cap.textContent=L[i].p||'';}
function next(){go(cur+1>=L.length?0:cur+1);}
function auto(){clearInterval(timer);timer=setInterval(next,D.interval);}
function stopAuto(){clearInterval(timer);timer=null;$('.toggle').textContent='자동 진행';}
$('.toggle').addEventListener('click',e=>{if(timer)stopAuto();else{auto();e.target.textContent='멈춤';}});
$('.restart').addEventListener('click',()=>{go(0);auto();$('.toggle').textContent='멈춤';});
go(0);auto();
"""


def stack(layers, *, title: str | None = None, interval: float = 2.4) -> HTML:
    """위에서 아래로 한 칸씩 내려가며 계층을 보여 줍니다.

    layers: [{"t": 이름, "s": 부제, "code": 오른쪽에 보일 예시, "via": 위 칸에서 넘어오는 방법, "p": 설명}]
    """
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="panel"><div class="layers"></div><p class="caption" aria-live="polite"></p>'
            + _controls() + '</div>')
    return _render("stack", STACK_CSS, body, STACK_JS, dict(layers=list(layers), interval=int(interval * 1000)))


# ---------------------------------------------------------------- 막대 비교 (bars)

BARS_CSS = """
#{id} .rows{padding:8px 6px 2px}
#{id} .row{display:grid;grid-template-columns:150px 1fr 230px;gap:14px;align-items:center;margin:9px 0}
#{id} .lab b{display:block;font-size:14.5px}
#{id} .lab span{font-size:12px;color:var(--ink2)}
#{id} .track{height:26px;background:#eef1f5;border-radius:6px;overflow:hidden}
#{id} .fill{height:100%;width:0;border-radius:6px;background:var(--c,#427EF0)}
#{id} .val{font-size:13.5px;font-weight:800}
#{id} .val small{display:block;font-weight:500;color:var(--ink2);font-size:12px}
#{id} .note{font-size:12.5px;color:var(--ink2);margin:6px 10px 4px}
"""

BARS_JS = """
const rows=$('.rows'),vals=D.items.map(it=>it.v);
const lo=Math.min(...vals),hi=Math.max(...vals);
const pct=v=>D.log?8+92*(Math.log10(v)-Math.log10(lo))/((Math.log10(hi)-Math.log10(lo))||1):100*v/hi;
const fills=D.items.map((it,i)=>{const r=H('div',{class:'row'},rows,
  `<div class="lab"><b>${it.t}</b><span>${it.s||''}</span></div><div class="track"><div class="fill"></div></div>`+
  `<div class="val">${it.vt||it.v}<small>${it.note||''}</small></div>`);
  const f=r.querySelector('.fill');f.style.setProperty('--c',D.colors[i%D.colors.length]);
  r.querySelector('.val').style.opacity=0;return[f,r.querySelector('.val')];});
let stops=[];
function play(){stops.forEach(s=>s());stops=[];
  fills.forEach(([f,v],i)=>{f.style.width='0%';v.style.opacity=0;
    const t=setTimeout(()=>{stops.push(animate(900,k=>{const e=1-Math.pow(1-k,3);f.style.width=pct(D.items[i].v)*e+'%';
      v.style.opacity=k;}));},i*D.stagger);stops.push(()=>clearTimeout(t));});}
$('.restart').addEventListener('click',play);
play();
"""

PALETTE = [BRAND["sky"], BRAND["navy"], BRAND["purple"], BRAND["violet"], BRAND["yellow"], "#7F8796"]


def bars(items, *, title: str | None = None, log: bool = False, note: str = "", stagger: float = 0.45,
         colors=None) -> HTML:
    """막대가 차례로 자라나며 크기를 비교합니다. 차이가 수백만 배면 log=True로 둡니다.

    items: [{"t": 이름, "s": 부제, "v": 값(숫자), "vt": 값 표시 문자열, "note": 값 아래 작은 글씨}]
    """
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="panel"><div class="rows"></div>'
            + (f'<p class="note">{note}</p>' if note else "")
            + '<div class="bar"><button class="btn ghost restart" type="button">다시 재생</button></div></div>')
    return _render("bars", BARS_CSS, body, BARS_JS,
                   dict(items=list(items), log=log, stagger=int(stagger * 1000), colors=list(colors or PALETTE)))


# ---------------------------------------------------------------- 정보 카드 (cards)

CARDS_CSS = """
#{id} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
#{id} .card{background:var(--surface);border:1px solid var(--rule);border-top:4px solid var(--c);border-radius:10px;
  padding:12px 14px;opacity:0;transform:translateY(10px);transition:opacity .5s,transform .5s}
#{id} .card.in{opacity:1;transform:none}
#{id} .card .k{font-size:12.5px;font-weight:800;color:var(--ink2)}
#{id} .card .v{font-size:21px;font-weight:900;margin:4px 0 2px;word-break:break-all}
#{id} .card .n{font-size:12.5px;color:var(--ink2)}
"""

CARDS_JS = """
const g=$('.grid');
const cs=D.items.map((it,i)=>{const c=H('div',{class:'card'},g);c.style.setProperty('--c',D.colors[i%D.colors.length]);
  H('div',{class:'k'},c).textContent=it.k;H('div',{class:'v'},c).textContent=it.v;H('div',{class:'n'},c).textContent=it.n||'';return c;});
function play(){cs.forEach(c=>c.classList.remove('in'));cs.forEach((c,i)=>setTimeout(()=>c.classList.add('in'),120+i*160));}
$('.restart').addEventListener('click',play);play();
"""


def cards(items, *, title: str | None = None, colors=None) -> HTML:
    """정보를 카드로 하나씩 띄웁니다. items: [{"k": 항목, "v": 값, "n": 설명}]"""
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="grid"></div><div class="bar" style="padding-top:10px">'
              '<button class="btn ghost restart" type="button">다시 재생</button></div>')
    items = [dict(k=str(i["k"]), v=str(i["v"]), n=str(i.get("n", ""))) for i in items]
    return _render("cards", CARDS_CSS, body, CARDS_JS, dict(items=items, colors=list(colors or PALETTE)))


# ---------------------------------------------------------------- 해시 비교 (hash_compare)

HASH_CSS = """
#{id} .hrow{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:10px 14px;margin:8px 0}
#{id} .src{font-size:14px;font-weight:800}
#{id} .src code{font:700 14px ui-monospace,Menlo,Consolas,monospace;background:#f1f3f6;padding:1px 6px;border-radius:4px}
#{id} .src .tag{font-size:12px;font-weight:700;color:var(--ink2);margin-left:8px}
#{id} .hx{font:600 14.5px ui-monospace,Menlo,Consolas,monospace;letter-spacing:.04em;margin-top:6px;word-break:break-all;line-height:1.7}
#{id} .hx span{opacity:0;transition:opacity .15s}
#{id} .hx span.in{opacity:1}
#{id} .hx span.diff{background:#FFE58A;border-radius:2px}
#{id} .hx span.same{color:var(--ink3)}
"""

HASH_JS = """
const box=$('.rows'),base=D.rows[0].h;let all=[];
D.rows.forEach((r,ri)=>{let nd=0;for(let i=0;i<r.h.length;i++)if(r.h[i]!==base[i])nd++;
  const tag=ri===0?'기준':(r.t===D.rows[0].t?'같은 입력 → 해시도 같음':`${nd}/${r.h.length}자 다름`);
  const d=H('div',{class:'hrow'},box,`<div class="src"><code></code><span class="tag">${tag}</span></div><div class="hx"></div>`);
  d.querySelector('code').textContent=r.t;const hx=d.querySelector('.hx');
  for(let i=0;i<r.h.length;i++){const s=H('span',{},hx);s.textContent=r.h[i];
    if(ri>0)s.className=r.h[i]!==base[i]?'diff':'same';all.push([ri,s]);}});
let timers=[];
function play(){timers.forEach(clearTimeout);timers=[];all.forEach(([,s])=>s.classList.remove('in'));
  all.forEach(([ri,s],k)=>timers.push(setTimeout(()=>s.classList.add('in'),ri*500+(k%64)*18)));}
$('.restart').addEventListener('click',play);play();
"""


def hash_compare(texts, *, algo: str = "sha256", title: str | None = None) -> HTML:
    """입력이 한 글자만 달라도 해시 전체가 바뀌는 것을 보여 줍니다. 첫 줄과 다른 글자를 노랗게 칠합니다."""
    import hashlib
    rows = [dict(t=t, h=hashlib.new(algo, t.encode()).hexdigest()) for t in texts]
    body = ((f'<div class="title">{title}</div>' if title else "")
            + '<div class="rows"></div><div class="bar"><button class="btn ghost restart" type="button">다시 재생</button></div>')
    return _render("hash", HASH_CSS, body, HASH_JS, dict(rows=rows))
