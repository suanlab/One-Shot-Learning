// 스터디 노트 화면: API와 주고받고, 받은 데이터로 목록을 그립니다
const $ = (sel) => document.querySelector(sel);

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.status === 204 ? null : res.json();
}

function noteItem(note) {
  const li = document.createElement("li");
  li.className = "note" + (note.starred ? " starred" : "");
  const h3 = document.createElement("h3");
  h3.textContent = note.title;            // textContent: 글자로만 넣으므로 <script>를 넣어도 실행되지 않음
  const p = document.createElement("p");
  p.textContent = note.body;
  li.append(h3, p);
  if (note.tag) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = "#" + note.tag;
    li.append(tag);
  }
  const tools = document.createElement("div");
  tools.className = "tools";
  const star = document.createElement("button");
  star.textContent = note.starred ? "★" : "☆";
  star.title = "중요 표시";
  star.onclick = async () => { await api(`/api/notes/${note.id}`, { method: "PATCH", body: JSON.stringify({ starred: !note.starred }) }); render(); };
  const del = document.createElement("button");
  del.textContent = "✕";
  del.title = "지우기";
  del.onclick = async () => { await api(`/api/notes/${note.id}`, { method: "DELETE" }); render(); };
  tools.append(star, del);
  li.append(tools);
  return li;
}

async function render() {
  const q = encodeURIComponent($("#search").value);
  const notes = await api(`/api/notes?q=${q}`);
  $("#notes").replaceChildren(...notes.map(noteItem));
  const stats = await api("/api/stats");
  $("#stats").textContent = `노트 ${stats.total}개`;
}

$("#new-note").addEventListener("submit", async (event) => {
  event.preventDefault();                 // 폼의 기본 동작(페이지 새로 고침)을 막고 직접 보냄
  const form = event.target;
  const data = Object.fromEntries(new FormData(form));   // { title, tag, body }
  await api("/api/notes", { method: "POST", body: JSON.stringify(data) });
  form.reset();
  render();
});

$("#search").addEventListener("input", render);
render();
