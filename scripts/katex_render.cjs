// 표준 입력의 JSON 배열(LaTeX 원문들)을 KaTeX HTML 배열로 바꿔 표준 출력에 씁니다. 실패한 것은 null.
const katex = require(process.env.KATEX_MODULE || "katex");
let buf = "";
process.stdin.on("data", (c) => (buf += c));
process.stdin.on("end", () => {
  const out = JSON.parse(buf).map((src) => {
    try {
      return katex.renderToString(src, { throwOnError: true, output: "htmlAndMathml", strict: "ignore", trust: false });
    } catch (e) {
      return null;
    }
  });
  process.stdout.write(JSON.stringify(out));
});
