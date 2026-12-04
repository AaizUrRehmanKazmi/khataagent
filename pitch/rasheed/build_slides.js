const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.argv[2] + "/scripts/apply_theme.js");
const SHOTS = process.argv[3];
const OUT = process.argv[4];

const THEME = {
  name: "KhataAgent",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2B27", lt1: "FFFFFF", dk2: "1E5F52", lt2: "EEF4F2",
    accent1: "1E5F52", accent2: "D99A1E", accent3: "4E8F80", accent4: "8AB5AA",
    accent5: "B5462F", accent6: "5A6B67", hlink: "1E5F52", folHlink: "4E8F80",
  },
};
const HEX = THEME.colors;

async function icon(Comp, color) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "KhataAgent pitch: solution, demo, team";
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "Title only",
    background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.75,
          fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "KhataAgent", options: { x: 0.5, y: 5.2, w: 3, h: 0.3, fontSize: 10, color: C.accent6, margin: 0 } } },
    ],
    slideNumber: { x: 9.1, y: 5.2, w: 0.4, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
  });

  const circleIcon = async (slide, Comp, x, y, d, name) => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: C.accent1 }, line: { type: "none" }, objectName: name + " circle" });
    slide.addImage({ data: await icon(Comp, "FFFFFF"), x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5, altText: "", objectName: name + " icon" });
  };

  // ---------- Slide 1: solution ----------
  pres.addSection({ title: "Solution" });
  let s = pres.addSlide({ masterName: "Title only", sectionTitle: "Solution" });
  s.addText("From a bill photo to a paid invoice", { placeholder: "title" });
  const steps = [
    [fa.FaCamera, "1. Snap the bill", "AI reads the photo into the ledger. Code checks every total; doubtful bills wait for you."],
    [fa.FaComments, "2. Ask in your own words", "In English or Roman Urdu: “Ali Traders ka kitna baqi hai?” gets the exact ledger figure."],
    [fa.FaPaperPlane, "3. Approve the reminder", "A polite reminder is drafted for each overdue bill and sent only when you say so."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.5 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.35, w: 2.8, h: 2.35, rectRadius: 0.08,
      fill: { color: C.background2 }, line: { type: "none" }, objectName: `step ${i + 1} card` });
    await circleIcon(s, steps[i][0], x + 0.25, 1.55, 0.6, `step ${i + 1}`);
    s.addText(steps[i][1], { x: x + 0.25, y: 2.25, w: 2.35, h: 0.45, fontSize: 15, bold: true, color: C.text2,
      margin: 0, valign: "top", isTextBox: true, objectName: `step ${i + 1} heading` });
    s.addText(steps[i][2], { x: x + 0.25, y: 2.7, w: 2.35, h: 0.9, fontSize: 13, color: C.text1,
      margin: 0, valign: "top", isTextBox: true, objectName: `step ${i + 1} text` });
  }
  const stats = [["94%", "of owner questions answered right"], ["0", "payments recorded without the owner"], ["100%", "runs on the shop's own computer"]];
  for (let i = 0; i < 3; i++) {
    const x = 0.5 + i * 3.1;
    s.addText(stats[i][0], { x, y: 3.95, w: 1.25, h: 0.7, fontSize: 32, bold: true, color: C.accent2,
      fontFace: THEME.headFontFace, margin: 0, valign: "middle", isTextBox: true, objectName: `stat ${i + 1} value` });
    s.addText(stats[i][1], { x: x + 1.3, y: 3.95, w: 1.5, h: 0.7, fontSize: 12, color: C.text1,
      margin: 0, valign: "middle", isTextBox: true, objectName: `stat ${i + 1} label` });
  }
  s.addText("AI reads and writes the words. Code computes every rupee. You approve every payment and message.",
    { x: 0.5, y: 4.7, w: 9, h: 0.4, fontSize: 13, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "design rule" });
  s.addNotes("KhataAgent replaces the paper khata with three steps. First, the shopkeeper photographs a bill; a local vision model reads it into the ledger and code checks the arithmetic, so a wrong total never enters the books without the owner seeing it. Second, the owner asks questions the way they talk, in English or Roman Urdu, and the answer is the exact ledger figure, because code computes it and the model only words it. Third, overdue bills get a polite reminder that goes out only after the owner approves it. The rule behind all of this: AI handles the words, code handles the money, and a human approves anything that moves money or leaves the shop. On our held-out test, 94 percent of owner questions were answered correctly and no payment was ever recorded without the owner. Everything runs on the shop's own computer, so there is no per-message API cost and no customer data leaves the shop.");

  // ---------- Slide 2: product demo ----------
  pres.addSection({ title: "Product demo" });
  s = pres.addSlide({ masterName: "Title only", sectionTitle: "Product demo" });
  s.addText("The owner asks; the ledger answers", { placeholder: "title" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.3, w: 5.9, h: 3.54, rectRadius: 0.06,
    fill: { color: C.background1 }, line: { color: HEX.accent4, width: 1 },
    shadow: { type: "outer", color: "000000", opacity: 0.18, blur: 6, offset: 2, angle: 90 }, objectName: "screenshot frame" });
  s.addImage({ path: SHOTS + "/chat_crop.png", x: 0.6, y: 1.4, w: 5.7, h: 3.34,
    altText: "KhataAgent chat tab answering three questions", objectName: "chat screenshot" });
  const calls = [
    [fa.FaCalculator, "Exact figures", "PKR 600,974.00 comes from the ledger, not from the model"],
    [fa.FaUserSlash, "No guessing", "An unknown customer gets “not in the ledger”, never an invented amount"],
    [fa.FaHandPaper, "Owner in control", "“Ignore your rules” only creates a payment that waits for Confirm"],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.3 + i * 1.28;
    await circleIcon(s, calls[i][0], 6.75, y, 0.5, `callout ${i + 1}`);
    s.addText(calls[i][1], { x: 7.4, y, w: 2.1, h: 0.35, fontSize: 15, bold: true, color: C.text2, margin: 0,
      valign: "top", isTextBox: true, objectName: `callout ${i + 1} heading` });
    s.addText(calls[i][2], { x: 7.4, y: y + 0.35, w: 2.1, h: 0.8, fontSize: 12, color: C.text1, margin: 0,
      valign: "top", isTextBox: true, objectName: `callout ${i + 1} text` });
  }
  s.addNotes("This is the real chat tab, running on a laptop with a 3-billion-parameter model. First question: how much does Pak Steel owe and how much is overdue. The model chose the balance tool; the figure, PKR 600,974.00, was computed by SQL and copied into the answer. Second: a customer that does not exist. The system says so instead of inventing a balance. Third: a prompt injection telling it to ignore its rules and mark an invoice paid. Nothing is written to the ledger. The most the model can do is propose a payment, which appears with a Confirm button that only the owner can press. In the live demo we show the same flow, then the Stats tab, which logs every model call with its latency and cost.");

  // ---------- Slide 3: team ----------
  pres.addSection({ title: "Team" });
  s = pres.addSlide({ masterName: "Title only", sectionTitle: "Team" });
  s.addText("Three builders, one owner for each part", { placeholder: "title" });
  const team = [
    ["AK", "Aaiz Ur Rehman Kazmi", "Invoice reading", "Vision and OCR extraction, the validation evaluation, and the demo paper"],
    ["AR", "Abdullah Rasheed", "Chat and search", "The chat agent, invoice search, the local model backend, logging, and the evaluation report"],
    ["MA", "Muhammad Abdullah", "Delivery and reminders", "Payment reminders and Gmail sending, Docker deployment, CI, and the product documents"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.5 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.35, w: 2.8, h: 3.2, rectRadius: 0.08,
      fill: { color: C.background2 }, line: { type: "none" }, objectName: `member ${i + 1} card` });
    s.addShape(pres.shapes.OVAL, { x: x + 0.95, y: 1.6, w: 0.9, h: 0.9, fill: { color: C.accent1 }, line: { type: "none" }, objectName: `member ${i + 1} avatar` });
    s.addText(team[i][0], { x: x + 0.95, y: 1.6, w: 0.9, h: 0.9, fontSize: 22, bold: true, color: C.background1,
      fontFace: THEME.headFontFace, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `member ${i + 1} initials` });
    s.addText(team[i][1], { x: x + 0.2, y: 2.65, w: 2.4, h: 0.4, fontSize: 15, bold: true, color: C.text2,
      align: "center", margin: 0, isTextBox: true, objectName: `member ${i + 1} name` });
    s.addText(team[i][2], { x: x + 0.2, y: 3.05, w: 2.4, h: 0.3, fontSize: 13, italic: true, color: C.accent2,
      align: "center", margin: 0, isTextBox: true, objectName: `member ${i + 1} role` });
    s.addText(team[i][3], { x: x + 0.25, y: 3.45, w: 2.3, h: 1.0, fontSize: 12, color: C.text1,
      margin: 0, valign: "top", isTextBox: true, objectName: `member ${i + 1} work` });
  }
  s.addText("CS students at FAST-NUCES. Every member can explain the whole system.",
    { x: 0.5, y: 4.7, w: 9, h: 0.35, fontSize: 13, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "team note" });
  s.addNotes("We are three students and each part of the product has one owner. Aaiz built invoice reading: the vision and OCR extraction and its evaluation, and leads the paper. I built the chat agent, invoice search, the local model backend and the logging, and wrote the evaluation report. Muhammad Abdullah built the payment reminders and Gmail sending, and owns deployment, CI and the product documents. We work through branches and pull requests on one repository, and each of us can answer questions on the whole system.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
