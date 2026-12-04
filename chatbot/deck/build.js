const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(
  "C:/Users/hi/AppData/Local/Claude-Data/claude_pzs8sxrjxfjjc/local-agent-mode-sessions/skills-plugin/6c84b50b-4632-49f4-a969-e5b330798718/8472cff3-32d6-49c0-a190-9aef130db5e5/skills/pptx/scripts/apply_theme.js"
);

const FONT = "Malgun Gothic";
const NAVY = "0F2A43", TEAL = "1F7A8C", AMBER = "F2A541", LIGHT = "EEF3F7";
const INK = "1B2B3A", MUTED = "5B6B7B", WHITE = "FFFFFF", SOFT = "BFD7E0";

const THEME = {
  name: "InsuRAG",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: INK, lt1: WHITE, dk2: NAVY, lt2: LIGHT,
    accent1: TEAL, accent2: AMBER, accent3: "3E8E5A", accent4: "C8553D", accent5: "7A8CA0", accent6: SOFT,
    hlink: TEAL, folHlink: MUTED,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "보험 상담사용 멀티턴 RAG 챗봇";

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  objects: [
    {
      placeholder: {
        options: {
          name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9,
          fontFace: FONT, fontSize: 30, bold: true, color: NAVY, valign: "middle", margin: 0,
        },
        text: "",
      },
    },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 11, color: "8A97A5" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: NAVY } });

const T = (s, text, o) =>
  s.addText(text, Object.assign({ isTextBox: true, fontFace: FONT, color: INK, margin: 0, valign: "top" }, o));
const R = (s, x, y, w, h, fill, extra) =>
  s.addShape(pres.ShapeType.rect, Object.assign({ x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 } }, extra));
const RR = (s, x, y, w, h, fill, extra) =>
  s.addShape(pres.ShapeType.roundRect, Object.assign({ x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill, width: 0 } }, extra));
const dot = (s, x, y, d, fill, label, color, size) => {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 } });
  T(s, label, { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: size || 16, color: color || WHITE });
};
const content = (title, section) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
};

// ---------- 1. 표지 ----------
pres.addSection({ title: "도입" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "도입" });
  s.addShape(pres.ShapeType.ellipse, { x: 8.6, y: -1.6, w: 7.2, h: 7.2, fill: { color: TEAL, transparency: 70 }, line: { color: TEAL, width: 0 } });
  s.addShape(pres.ShapeType.ellipse, { x: 10.4, y: 3.4, w: 4.6, h: 4.6, fill: { color: AMBER, transparency: 82 }, line: { color: AMBER, width: 0 } });
  T(s, "INSURANCE COUNSELING RAG CHATBOT", { x: 0.8, y: 1.2, w: 9, h: 0.4, fontSize: 14, bold: true, color: AMBER, charSpacing: 3 });
  T(s, "이어 묻고, 되묻고,\n근거로 답하는 약관 상담", { x: 0.8, y: 1.8, w: 10.5, h: 2.4, fontSize: 46, bold: true, color: WHITE, valign: "top" });
  T(s, "보험 상담사용 멀티턴 RAG 챗봇  ·  치아보험 약관 294쪽  ·  Claude Haiku 5.5", { x: 0.8, y: 4.4, w: 11, h: 0.5, fontSize: 18, color: SOFT });
  T(s, "발표자  최현이", { x: 0.8, y: 6.7, w: 6, h: 0.4, fontSize: 18, bold: true, color: WHITE });
  const chips = ["모든 답변에 조항·쪽 인용", "근거가 부족하면 먼저 되묻기", "선택 과제 5개 모두 구현"];
  chips.forEach((c, i) => {
    const x = 0.8 + i * 3.45;
    RR(s, x, 5.7, 3.25, 0.62, "1D4260");
    T(s, c, { x, y: 5.7, w: 3.25, h: 0.62, align: "center", valign: "middle", fontSize: 14, bold: true, color: WHITE });
  });
  s.addNotes("보험 상담사가 통화 중에 약관을 찾는 시간을 줄이는 웹 챗봇입니다. 원칙은 두 가지입니다. 모든 답변에 조항·쪽을 인용하고, 근거가 부족하면 지어내지 않고 상담사에게 먼저 되묻습니다. 되묻기로도 풀리지 않으면 보류합니다.");
}

// ---------- 2. 문제 정의 ----------
{
  const s = content("상담 현장의 문제와 해결 원칙", "도입");
  const probs = [
    ["반복되는 조항", "약관 294쪽. 주계약 1개와 특약 8개에 거의 같은 조항이 반복된다"],
    ["맥락에 기대는 질문", "\"그럼 임플란트는요?\"처럼 앞 대화를 알아야 뜻이 통하는 질문이 나온다"],
    ["그럴듯한 오답", "지어낸 답은 보장 여부를 잘못 안내하는 상담 사고로 이어진다"],
  ];
  probs.forEach((p, i) => {
    const y = 1.55 + i * 1.72;
    RR(s, 0.6, y, 6.9, 1.5, LIGHT);
    dot(s, 0.85, y + 0.4, 0.7, TEAL, String(i + 1), WHITE, 20);
    T(s, p[0], { x: 1.8, y: y + 0.22, w: 5.5, h: 0.4, fontSize: 18, bold: true, color: NAVY });
    T(s, p[1], { x: 1.8, y: y + 0.66, w: 5.5, h: 0.75, fontSize: 14, color: INK });
  });
  RR(s, 7.9, 1.55, 4.83, 5.0, NAVY);
  T(s, "해결 원칙", { x: 8.3, y: 1.85, w: 4.0, h: 0.5, fontSize: 22, bold: true, color: AMBER });
  const sol = ["검색 시스템을 도구로 연동", "모든 답변에 조항·쪽 인용", "근거가 부족하면 먼저 되묻기", "3턴 이상 멀티턴 대화"];
  sol.forEach((t, i) => {
    const y = 2.65 + i * 0.95;
    dot(s, 8.3, y, 0.5, TEAL, "✓", WHITE, 16);
    T(s, t, { x: 9.05, y, w: 3.4, h: 0.5, fontSize: 16, bold: true, color: WHITE, valign: "middle" });
  });
  s.addNotes("약관은 주계약과 특약이 비슷한 문구를 반복해서, 질문이 어느 특약을 가리키는지 구분하는 것이 핵심 난제입니다. 상담 중에는 앞 대화에 기대는 질문이 많고, 지어낸 답은 상담 사고로 이어집니다. 그래서 검색을 도구로 연동하고, 모든 답변에 인용을 붙이고, 근거가 부족하면 먼저 되묻는 원칙을 세웠습니다.");
}

// ---------- 3. MVP 로드맵 ----------
pres.addSection({ title: "구조" });
{
  const s = content("MVP 로드맵: 앞 단계 결과를 재사용했다", "구조");
  const mv = [
    ["MVP 0", "연습", "IT 헬프데스크 챗봇. 분류·추출, Function calling, 채점 3단 호출, 스트리밍, 평가 스크립트", "FastAPI 챗봇 + 평가 3종"],
    ["MVP 1", "검색 엔진", "약관 RAG 검색 대회. 250문항마다 근거 문단 Top-5 제출", "리더보드 1위 MRR@5 0.532 → 0.998"],
    ["MVP 2", "챗봇 최소 기능", "검색 도구 연동, 3턴 이상 멀티턴, 모든 답변 인용, 근거 없으면 보류", "8단계 파이프라인 종합 통과 0.708"],
    ["MVP 3", "선택 기능과 개선", "스트리밍, 하이라이트, 상담 요약, 안내 멘트, cache 측정. v1 → v5 개선", "선택 5개 완료 dev 통과 1.0"],
  ];
  mv.forEach((m, i) => {
    const x = 0.6 + i * 3.08;
    const hi = i >= 2;
    RR(s, x, 1.55, 2.9, 4.7, hi ? NAVY : LIGHT);
    T(s, m[0], { x: x + 0.25, y: 1.8, w: 2.4, h: 0.35, fontSize: 14, bold: true, color: hi ? AMBER : TEAL });
    T(s, m[1], { x: x + 0.25, y: 2.2, w: 2.45, h: 0.5, fontSize: 20, bold: true, color: hi ? WHITE : NAVY });
    T(s, m[2], { x: x + 0.25, y: 2.9, w: 2.45, h: 2.0, fontSize: 14, color: hi ? "E6EEF4" : INK });
    T(s, m[3], { x: x + 0.25, y: 5.05, w: 2.45, h: 0.95, fontSize: 14, bold: true, color: hi ? AMBER : TEAL, valign: "bottom" });
  });
  T(s, "대회에서 만든 검색 구성(e5 → bge-reranker)을 챗봇의 도구로 재사용했다", { x: 0.6, y: 6.5, w: 12.1, h: 0.4, fontSize: 16, bold: true, color: NAVY });
  s.addNotes("챗봇은 갑자기 만든 것이 아니라 앞 단계 결과물을 재사용했습니다. 연습으로 IT 헬프데스크 챗봇을 만들었고, 검색 대회에서 만든 검색 구성이 챗봇의 도구가 됐습니다. MVP 2에서 동작하는 최소 기능을 먼저 만들고, 평가로 약점을 찾아 MVP 3에서 고쳤습니다. (MVP 구분은 발표용으로 정리한 것입니다.)");
}

// ---------- 4. 구조 ----------
{
  const s = content("전체 구조", "구조");
  const box = (x, y, w, h, title, sub, dark) => {
    RR(s, x, y, w, h, dark ? NAVY : LIGHT);
    T(s, title, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: 0.4, fontSize: 16, bold: true, color: dark ? WHITE : NAVY, align: "center" });
    T(s, sub, { x: x + 0.15, y: y + 0.55, w: w - 0.3, h: h - 0.65, fontSize: 14, color: dark ? SOFT : MUTED, align: "center" });
  };
  const arrow = (x1, y1, x2, y2) =>
    s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipV: y2 < y1, line: { color: TEAL, width: 2, endArrowType: "triangle" } });
  box(0.6, 2.75, 2.3, 1.4, "브라우저", "chat.html");
  box(3.55, 2.75, 2.3, 1.4, "FastAPI", "app.py");
  box(6.5, 2.75, 2.3, 1.4, "pipeline.py", "한 턴 8단계", true);
  arrow(2.9, 3.45, 3.55, 3.45);
  arrow(5.85, 3.45, 6.5, 3.45);
  T(s, "SSE", { x: 2.9, y: 3.05, w: 0.65, h: 0.3, fontSize: 12, bold: true, color: TEAL, align: "center" });
  box(9.5, 1.6, 3.23, 1.2, "prompts.py", "프롬프트·JSON 스키마");
  box(9.5, 3.1, 3.23, 1.2, "llm.py", "Haiku 5.5 호출·cache");
  box(9.5, 4.6, 3.23, 1.2, "tools.py + retriever.py", "e5 Top-30 → bge 재순위");
  arrow(8.8, 3.2, 9.5, 2.2);
  arrow(8.8, 3.45, 9.5, 3.7);
  arrow(8.8, 3.7, 9.5, 5.2);
  box(0.6, 4.7, 8.2, 1.1, "평가  eval/", "시나리오 JSON → run_eval.py(규칙 채점 + Haiku 루브릭) → history.csv·xlsx");
  T(s, "API 키·모델 호출·도구 실행은 전부 서버  ·  약관 청크 772개, 가상 고객 계약 2건  ·  LLM은 claude-haiku-5-5만 사용", { x: 0.6, y: 6.25, w: 12.1, h: 0.6, fontSize: 14, color: MUTED });
  s.addNotes("API 키, 모델 호출, 도구 실행은 전부 서버에 있고, 화면은 SSE로 단계 진행과 결과만 받습니다. 파일 하나가 한 역할만 갖도록 나눠서, 프롬프트만 바꿔도 평가가 바로 돌아갑니다. LLM은 전부 Haiku 5.5, 임베딩은 multilingual-e5-small, 재순위는 bge-reranker-v2-m3(GPU fp16 약 1초)입니다.");
}

// ---------- 5. 8단계 ----------
{
  const s = content("한 턴의 8단계", "구조");
  const st = [
    ["질문 입력", "질문 + 상태 + 최근 3턴 + 고객 계약", "Context Engineering"],
    ["질의 재작성", "\"그거\"를 독립 질문으로 바꿈", "Chaining · Few-shot"],
    ["의도 분류", "보장·지급조건·면책·절차·약관외", "분류 · 검색과 병렬"],
    ["약관 검색", "LLM이 도구 선택, 앱이 실행", "Function calling"],
    ["근거 판정", "0·1·2점. 0점이면 질의를 바꿔 재검색", "Rubric · 정보 부족 처리"],
    ["답변 생성", "지급 조건을 하나씩 대조한 뒤 결론", "CoT · Markdown 템플릿"],
    ["구조화 출력", "답변·인용·상태를 JSON으로 고정", "Structured Outputs"],
    ["화면 표시", "근거 원문·쪽·인용문 하이라이트", "SSE 스트리밍"],
  ];
  st.forEach((t, i) => {
    const col = i < 4 ? 0 : 1, row = i % 4;
    const x = 0.6 + col * 6.2, y = 1.5 + row * 1.35;
    RR(s, x, y, 5.9, 1.2, LIGHT);
    dot(s, x + 0.2, y + 0.3, 0.6, i === 4 ? AMBER : TEAL, String(i + 1), i === 4 ? NAVY : WHITE, 18);
    T(s, t[0], { x: x + 1.05, y: y + 0.12, w: 4.7, h: 0.32, fontSize: 16, bold: true, color: NAVY });
    T(s, t[1], { x: x + 1.05, y: y + 0.46, w: 4.7, h: 0.3, fontSize: 14, color: INK });
    T(s, t[2], { x: x + 1.05, y: y + 0.82, w: 4.7, h: 0.28, fontSize: 12, italic: true, color: TEAL });
  });
  s.addNotes("한 번에 다 시키지 않고 5개 태스크로 쪼갰습니다. 재작성, 분류, 도구 선택, 판정, 답변입니다. 답변 상태는 answered, partial, clarify, refused, withheld 5가지입니다. 근거 판정이 0점이면 약관 용어로 질의를 바꿔 다시 검색하고, 그래도 0이면 보류합니다.");
}

// ---------- 6. 코드가 막은 것 ----------
pres.addSection({ title: "핵심 설계" });
{
  const s = content("지어내지 않게: 코드가 막은 것", "핵심 설계");
  RR(s, 0.6, 1.55, 4.4, 4.3, LIGHT);
  T(s, "프롬프트로 부탁", { x: 0.9, y: 1.8, w: 3.8, h: 0.45, fontSize: 20, bold: true, color: NAVY });
  T(s, [
    { text: "상담 원칙", options: { bullet: true, breakLine: true } },
    { text: "인용 규칙", options: { bullet: true, breakLine: true } },
    { text: "되묻기 기준", options: { bullet: true } },
  ], { x: 0.9, y: 2.5, w: 3.8, h: 2.0, fontSize: 16, color: INK, paraSpaceAfter: 10 });
  T(s, "부탁은 어길 수 있다", { x: 0.9, y: 5.2, w: 3.8, h: 0.4, fontSize: 14, italic: true, color: MUTED });
  RR(s, 5.3, 1.55, 7.43, 4.3, NAVY);
  T(s, "코드로 강제", { x: 5.65, y: 1.8, w: 6.7, h: 0.45, fontSize: 20, bold: true, color: AMBER });
  T(s, [
    { text: "인용 없는 답변은 withheld로 강제 변경", options: { bullet: true, breakLine: true } },
    { text: "쪽·조항은 LLM이 아니라 코드가 근거에서 채움", options: { bullet: true, breakLine: true } },
    { text: "인용문이 원문에 있는지 검증 (2-gram 85%)", options: { bullet: true, breakLine: true } },
    { text: "가입 후 경과 기간은 코드가 계산", options: { bullet: true, breakLine: true } },
    { text: "미가입 특약 구간은 검색 후보에서 제외", options: { bullet: true } },
  ], { x: 5.65, y: 2.5, w: 6.8, h: 3.2, fontSize: 16, color: WHITE, paraSpaceAfter: 10 });
  T(s, "신뢰가 필요한 부분은 프롬프트가 아니라 코드가 맡는다", { x: 0.6, y: 6.2, w: 12.1, h: 0.5, fontSize: 20, bold: true, color: TEAL });
  s.addNotes("프롬프트로 부탁하는 것과 코드로 막는 것을 구분했습니다. 인용이 없으면 코드가 withheld로 바꾸고, 쪽과 조항은 LLM이 쓰지 않고 근거 목록에서 코드가 채웁니다. 인용문이 원문에 실제로 있는지도 검증합니다. 가입 후 경과 기간도 코드가 계산하고, 고객이 가입하지 않은 특약 구간은 검색 후보에서 뺍니다.");
}

// ---------- 7. 기법 표 ----------
{
  const s = content("사용한 기법: 강의 필수 조건 대응", "핵심 설계");
  const rows = [
    ["System·User 분리, 파라미터", "원칙은 system, 질문·근거는 user. thinking 끔"],
    ["Markdown 템플릿, Few-shot", "구역을 나눈 user 입력, 경계 사례 예시"],
    ["Decomposition, Chaining", "재작성 → 분류 → 검색 → 판정 → 답변"],
    ["CoT, Rubric", "조건 대조(condition_checks), 근거 판정 0·1·2"],
    ["Structured Outputs, 도구 호출", "JSON Schema, 검색·조항·계약 도구 3개"],
    ["Context 선별, 상태 관리", "상태 요약 + 최근 3턴 + 근거만, 근거는 질문 앞"],
    ["Prefix cache", "고정 system은 앞, 가변값은 뒤 + cache_control"],
    ["평가", "평가셋 3개, 자동 채점, CSV·Excel, 지연·비용"],
  ];
  const hdr = { bold: true, color: WHITE, fill: { color: NAVY }, fontFace: FONT, fontSize: 14, valign: "middle" };
  const data = [[{ text: "강의 조건", options: hdr }, { text: "구현", options: hdr }]];
  rows.forEach((r, i) => {
    const f = { color: i % 2 ? WHITE : LIGHT };
    data.push([
      { text: r[0], options: { bold: true, color: NAVY, fill: f, fontFace: FONT, fontSize: 14, valign: "middle" } },
      { text: r[1], options: { color: INK, fill: f, fontFace: FONT, fontSize: 14, valign: "middle" } },
    ]);
  });
  s.addTable(data, { x: 0.6, y: 1.5, w: 12.13, colW: [4.4, 7.73], rowH: 0.55, margin: [0, 0.15, 0, 0.15], border: { type: "none" } });
  s.addNotes("강의 필수 조건을 모두 구현했습니다. 개발은 Claude Code로 진행했고, 프롬프트나 평가를 바꿀 때마다 --note로 변경 내용을 남겨 이력을 만들었습니다.");
}

// ---------- 8. 데모 ----------
{
  const s = content("데모 시나리오: 3턴 대화", "핵심 설계");
  const demo = [
    ["1턴 · 첫 질문", "\"틀니 치료비는 연간 몇 번까지 나와요?\"", "고객 C001의 계약을 읽고 약관을 검색한다. 답변에 조항·쪽 인용이 붙고, 대화 상태에 \"틀니\"가 저장된다"],
    ["2턴 · 이어 묻기", "\"그럼 브릿지는요?\"", "질의 재작성이 \"그럼\"을 풀어 독립 질문으로 바꾼 뒤 검색한다 (예: 브릿지 치료비 연간 횟수)"],
    ["3턴 · 계약 정보 활용", "\"가입한 지 얼마 안 됐으면 지급액이 줄어드나요?\"", "가입 후 경과 기간을 코드가 계산해 근거와 대조한다. 근거가 부족하면 지어내지 않고 먼저 되묻는다"],
  ];
  demo.forEach((d, i) => {
    const x = 0.6 + i * 4.1;
    RR(s, x, 1.55, 3.9, 4.5, LIGHT);
    dot(s, x + 0.3, 1.8, 0.6, TEAL, String(i + 1), WHITE, 18);
    T(s, d[0], { x: x + 1.05, y: 1.8, w: 2.6, h: 0.6, fontSize: 18, bold: true, color: NAVY, valign: "middle" });
    T(s, d[1], { x: x + 0.3, y: 2.65, w: 3.3, h: 1.0, fontSize: 15, bold: true, color: INK });
    T(s, "챗봇이 하는 일", { x: x + 0.3, y: 3.8, w: 3.3, h: 0.3, fontSize: 12, bold: true, color: TEAL });
    T(s, d[2], { x: x + 0.3, y: 4.15, w: 3.3, h: 1.75, fontSize: 14, color: INK });
  });
  T(s, "끝나면 \"상담 요약\"과 \"고객 안내 멘트\" 버튼으로 마무리하고, 오른쪽 패널에서 단계별 시간·토큰·캐시를 함께 보여준다", { x: 0.6, y: 6.25, w: 12.1, h: 0.6, fontSize: 15, bold: true, color: TEAL });
  s.addNotes("평가 시나리오 S2(고객 C001, 틀니 → 브릿지 → 가입 경과)를 그대로 쓴 3턴 데모입니다. 2턴의 재작성 결과는 설명용 예시이고, 실제 답변 내용은 발표 전에 한 번 돌려서 확인해 두세요. 라이브 데모 또는 화면 캡처로 보여줍니다. 서버는 cd rag\\chatbot 후 uvicorn app:app --port 8100으로 실행하고 모델 로드에 약 50초가 걸리니, 발표 전에 미리 띄워 둡니다.");
}

// ---------- 9. 개선 히스토리 ----------
pres.addSection({ title: "평가" });
{
  const s = content("평가 기반 개선: v1에서 v5까지", "평가");
  const cats = ["v1", "v2", "v3", "v4", "v5"];
  s.addChart(pres.charts.LINE, [
    { name: "종합 통과", labels: cats, values: [0.708, 0.833, 0.792, 0.875, 1.0] },
    { name: "인용 일치", labels: cats, values: [0.852, 0.767, 0.938, 0.964, 0.957] },
  ], {
    x: 0.6, y: 1.5, w: 7.3, h: 4.9,
    chartColors: [TEAL, AMBER], lineSize: 3, lineDataSymbolSize: 9,
    showTitle: true, title: "dev 24턴 지표 (규칙 채점)", titleFontFace: FONT, titleFontSize: 14, titleColor: INK,
    showLegend: true, legendPos: "b", legendFontFace: FONT, legendFontSize: 12, legendColor: INK,
    valAxisMinVal: 0.6, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    valAxisLabelFontFace: FONT, valAxisLabelFontSize: 12, valAxisLabelColor: MUTED,
    catAxisLabelFontFace: FONT, catAxisLabelFontSize: 12, catAxisLabelColor: MUTED,
    valGridLine: { color: "DDE5EC", size: 0.75 }, catGridLine: { style: "none" },
    showValue: true, dataLabelFormatCode: "0.00", dataLabelFontFace: FONT, dataLabelFontSize: 11, dataLabelColor: INK, dataLabelPosition: "t",
  });
  RR(s, 8.2, 1.5, 4.53, 4.9, LIGHT);
  T(s, "무엇을 바꿨나", { x: 8.5, y: 1.72, w: 4.0, h: 0.4, fontSize: 18, bold: true, color: NAVY });
  const ch = [
    ["v2", "특약 구간 라벨과 특약 필터"],
    ["v3", "인용 원문 복사, 2-gram 검증"],
    ["v4", "새 보장 질문은 이전 치료와 분리"],
    ["v5", "근거 0점이면 원 질문으로 재검색"],
  ];
  ch.forEach((c, i) => {
    const y = 2.3 + i * 0.72;
    dot(s, 8.5, y, 0.5, TEAL, c[0], WHITE, 12);
    T(s, c[1], { x: 9.15, y, w: 3.4, h: 0.5, fontSize: 14, color: INK, valign: "middle" });
  });
  T(s, "예: 임플란트가 특약 소속인데 비슷한 다른 특약 조항이 섞임 → 구간 라벨과 특약 필터", { x: 8.5, y: 5.3, w: 3.95, h: 0.95, fontSize: 14, bold: true, color: TEAL });
  s.addNotes("평가는 멀티턴 시나리오를 실제 파이프라인으로 돌려 규칙 채점(상태, 인용 쪽, 핵심 사실, 재작성)과 Haiku 루브릭(충실도, 완결성)을 합니다. 매번 실패 턴의 원인을 찾아 고쳤습니다. 다만 v1~v5는 매번 여러 변수를 함께 바꿨고, 한 변수씩 바꾼 실험은 따로 3건 진행했습니다.");
}

// ---------- 10. 정직한 평가 ----------
{
  const s = content("점수를 그대로 믿지 않았다", "평가");
  s.addChart(pres.charts.BAR, [
    { name: "정답 기준 정정 전", labels: ["dev (튜닝에 사용)", "홀드아웃", "홀드아웃2"], values: [0.986, 0.778, 0.711] },
    { name: "정정 후", labels: ["dev (튜닝에 사용)", "홀드아웃", "홀드아웃2"], values: [0.986, 0.917, 0.822] },
  ], {
    x: 0.6, y: 1.5, w: 6.9, h: 4.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [SOFT, TEAL],
    showTitle: true, title: "종합 통과 (3회 평균)", titleFontFace: FONT, titleFontSize: 14, titleColor: INK,
    showLegend: true, legendPos: "b", legendFontFace: FONT, legendFontSize: 12, legendColor: INK,
    valAxisMinVal: 0, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
    valAxisLabelFontFace: FONT, valAxisLabelFontSize: 12, valAxisLabelColor: MUTED,
    catAxisLabelFontFace: FONT, catAxisLabelFontSize: 12, catAxisLabelColor: MUTED,
    valGridLine: { color: "DDE5EC", size: 0.75 }, catGridLine: { style: "none" },
    showValue: true, dataLabelFormatCode: "0.00", dataLabelFontFace: FONT, dataLabelFontSize: 11, dataLabelColor: INK, dataLabelPosition: "outEnd",
  });
  RR(s, 7.8, 1.5, 4.93, 4.9, NAVY);
  T(s, [
    { text: "dev 1.0은 낙관적이다. 개선하며 계속 본 세트다", options: { bullet: true, breakLine: true } },
    { text: "같은 코드 반복 편차 ±0.05~0.10. 1~2턴 차이는 잡음이다", options: { bullet: true, breakLine: true } },
    { text: "정답 쪽 기준을 감사해 정정했다. 오른 점수는 개선이 아니라 기준 보정이다", options: { bullet: true, breakLine: true } },
    { text: "채택 기준은 결과를 보기 전에 고정했고, CX2b는 2회 미달로 불채택했다", options: { bullet: true } },
  ], { x: 8.1, y: 1.85, w: 4.35, h: 4.3, fontSize: 15, color: WHITE, paraSpaceAfter: 12 });
  s.addNotes("점수를 올리는 것만큼 이 점수를 믿어도 되는가를 검증하는 데 시간을 썼습니다. 튜닝에 쓴 dev는 0.99지만 처음 보는 세트의 실제 수준은 약 0.8입니다. 홀드아웃2 값은 정정 후 0.822±0.102이고, 홀드아웃은 정정 전 0.778에서 정정 후 0.917입니다. 정답 쪽 정정은 판정 규칙(R1~R4)을 먼저 고정한 뒤 page_ok 실패 턴만 감사한 것이라, 통과한 턴의 기준은 검증하지 않았다는 한계가 있습니다. 한 변수씩 비교한 실험(Few-shot 유무, 전체 이력 vs 상태 요약, JSON 순서)은 모두 잡음 범위여서 기본 설정을 유지했습니다.");
}

// ---------- 11. 속도·비용·캐시 ----------
{
  const s = content("속도·비용·캐시", "평가");
  const stats = [
    ["약 10초", "평균 지연\n(API 호출 6~7회)"],
    ["$0.0018", "턴당 비용"],
    ["36.8%", "입력 토큰 cache hit\n(cold 시작 6턴)"],
    ["+0.5초", "답변 JSON 순서를 바꿔\n앞당긴 첫 글자"],
  ];
  stats.forEach((st, i) => {
    const x = 0.6 + i * 3.08;
    RR(s, x, 1.55, 2.9, 2.5, i === 2 ? NAVY : LIGHT);
    T(s, st[0], { x: x + 0.2, y: 1.85, w: 2.5, h: 0.9, fontSize: 36, bold: true, color: i === 2 ? AMBER : TEAL, align: "center", valign: "middle" });
    T(s, st[1], { x: x + 0.2, y: 2.85, w: 2.5, h: 0.95, fontSize: 14, color: i === 2 ? WHITE : INK, align: "center" });
  });
  RR(s, 0.6, 4.4, 5.95, 2.2, LIGHT);
  T(s, "캐시 hit는 단계마다 다르다", { x: 0.9, y: 4.6, w: 5.4, h: 0.4, fontSize: 18, bold: true, color: NAVY });
  T(s, "분류·재작성은 system 비중이 커서 hit 0.60~0.78. 판정·답변은 근거가 입력 대부분이라 0.21~0.32.", { x: 0.9, y: 5.1, w: 5.4, h: 1.3, fontSize: 14, color: INK });
  RR(s, 6.78, 4.4, 5.95, 2.2, LIGHT);
  T(s, "지연의 대부분은 답변 이전 단계", { x: 7.08, y: 4.6, w: 5.4, h: 0.4, fontSize: 18, bold: true, color: NAVY });
  T(s, "재작성, 도구 선택, 근거 판정이 직렬로 이어진다. 단계 병합·병렬화가 다음 과제다.", { x: 7.08, y: 5.1, w: 5.4, h: 1.3, fontSize: 14, color: INK });
  s.addNotes("평균 지연은 약 10초, 턴당 비용은 약 0.0018달러입니다. Prefix cache는 cold 상태에서 6턴을 돌려 입력 토큰의 36.8%가 캐시에서 읽혔고, warm 상태에서는 45% 안팎입니다. 답변 JSON 순서를 바꾸는 실험은 첫 글자를 0.5초 정도만 앞당겼고, 그 대신 CoT 의미가 약해져 기본값은 기존 순서로 뒀습니다.");
}

// ---------- 12. 한계·다음·교훈 ----------
pres.addSection({ title: "마무리" });
{
  const s = content("한계와 다음 단계, 배운 점", "마무리");
  const cols = [
    ["한계", LIGHT, NAVY, INK, ["표 수치 질문에서 검색 누락", "인용 쪽 불일치가 주된 감점 원인", "평가 51턴으로 표본이 작음", "인증·세션 저장 없음"]],
    ["다음 단계", LIGHT, NAVY, INK, ["A1 표 청크에 제목·열 머리 붙이기", "B 단계 병합·병렬화로 지연 단축", "C 평가셋 확장, 긴 대화 검증"]],
    ["배운 점", NAVY, AMBER, WHITE, ["정답 기준부터 의심하라", "튜닝 점수는 부풀려진다. 홀드아웃과 반복으로 잡음을 재라", "신뢰는 프롬프트가 아니라 코드로 만들어라"]],
  ];
  cols.forEach((c, i) => {
    const x = 0.6 + i * 4.1;
    RR(s, x, 1.55, 3.9, 4.9, c[1]);
    T(s, c[0], { x: x + 0.3, y: 1.8, w: 3.3, h: 0.5, fontSize: 22, bold: true, color: c[2] });
    T(s, c[4].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < c[4].length - 1 } })), {
      x: x + 0.3, y: 2.55, w: 3.3, h: 3.7, fontSize: 15, color: c[3], paraSpaceAfter: 12,
    });
  });
  s.addNotes("가장 큰 약점은 표 수치 질문에서 정답 조각을 검색이 놓치는 것입니다. 다음 단계는 표 청크 보강, 지연 단축, 평가셋 확장입니다. 배운 점 세 가지: 정답 기준부터 의심할 것, 튜닝 점수는 부풀려진다는 것, 신뢰는 코드로 만든다는 것입니다.");
}

// ---------- 13. Q&A ----------
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "마무리" });
  s.addShape(pres.ShapeType.ellipse, { x: 9.2, y: -1.2, w: 6.2, h: 6.2, fill: { color: TEAL, transparency: 70 }, line: { color: TEAL, width: 0 } });
  T(s, "감사합니다", { x: 0.8, y: 2.4, w: 9, h: 1.1, fontSize: 48, bold: true, color: WHITE });
  T(s, "질문과 토론", { x: 0.8, y: 3.6, w: 9, h: 0.6, fontSize: 22, color: AMBER, bold: true });
  s.addNotes("예상 질문: 왜 Haiku만 썼나(과정 규칙, 5개 태스크로 쪼개 확보, 턴당 약 0.0018달러) / dev 1.0을 왜 못 믿나(계속 본 세트, 처음 보는 세트는 약 0.8) / 환각은 어떻게 막았나(인용 필수, 원문 검증, 쪽은 코드가 채움, 근거 0점이면 보류) / 왜 8단계인가(단계별 평가·교체 가능, 대신 지연이 늘어 B 과제로 남김) / 대회와 관계(검색 구성을 도구로 재사용, 챗봇은 응답 시간 때문에 run02 구성 e5+bge 사용).");
}

const out = path.join(__dirname, "..", "발표_보험상담_RAG챗봇.pptx");
pres.writeFile({ fileName: out }).then(async () => {
  await applyTheme(out, THEME);
  console.log("saved", out);
});
