/* Quiz user interface: renders an attempt from QuizCore, collects answers,
 * shows score, per-option feedback and explanations. Works on any static host. */
(function () {
  "use strict";
  const params = new URLSearchParams(location.search);
  const bankId = params.get("bank");
  const app = document.getElementById("quiz");
  const banks = {};
  let attempt = null;
  let answers = [];
  let submitted = false;

  function md(text) {
    // Markdown (marked) with LaTeX protected from the Markdown parser.
    const store = [];
    const protectedText = String(text).replace(/\$\$[\s\S]+?\$\$|\$[^$\n]+?\$/g, (m) => {
      store.push(m);
      return "@@MATH" + (store.length - 1) + "@@";
    });
    let html = window.marked ? window.marked.parseInline(protectedText) : protectedText;
    html = html.replace(/@@MATH(\d+)@@/g, (_, i) => store[+i].replace(/</g, "&lt;"));
    return html;
  }

  function typeset(el) {
    if (window.renderMathInElement) {
      window.renderMathInElement(el, {
        delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }],
        throwOnError: false,
      });
    }
  }

  async function load(id) {
    if (banks[id]) return banks[id];
    const r = await fetch("banks/" + id + ".json", { cache: "no-cache" });
    if (!r.ok) throw new Error("Test '" + id + "' not found");
    banks[id] = await r.json();
    for (const dep of QuizCore.requiredBanks(banks[id])) await load(dep);
    return banks[id];
  }

  function bestKey() { return "nt-quiz-best-" + bankId; }
  function getBest() { try { return JSON.parse(localStorage.getItem(bestKey())); } catch (e) { return null; } }
  function setBest(v) { try { localStorage.setItem(bestKey(), JSON.stringify(v)); } catch (e) { /* ignore */ } }

  function newAttempt() {
    const seed = Math.floor(Math.random() * 2 ** 31);
    attempt = QuizCore.buildAttempt(banks[bankId], banks, seed);
    answers = attempt.questions.map(() => null);
    submitted = false;
    render();
    window.scrollTo(0, 0);
  }

  function render() {
    const best = getBest();
    let html = `<header class="quiz-head"><h1>${md(attempt.title)}</h1>
      <p class="muted">${attempt.questions.length} questions · pass mark ${Math.round(attempt.passMark * 100)} %
      · attempt #${attempt.seed}${best ? ` · your best: ${best.correct}/${best.total}` : ""}</p>
      <p class="muted">Self-assessment only – nothing is recorded on a server. New attempts draw new
      questions, variants and option orders.</p></header><div id="result"></div><ol class="questions">`;
    attempt.questions.forEach((q, i) => {
      html += `<li class="question" id="q${i}"><div class="topic">${q.topic}</div>
        <div class="prompt">${md(q.prompt)}</div>
        ${q.image ? `<img class="qimg" src="${q.image}" alt="figure for question ${i + 1}">` : ""}
        <div class="options" role="radiogroup">`;
      q.options.forEach((o, k) => {
        html += `<label class="option" data-q="${i}" data-k="${k}">
          <input type="radio" name="q${i}" value="${k}" ${answers[i] === k ? "checked" : ""} ${submitted ? "disabled" : ""}>
          <span class="otext">${md(o.text)}</span><span class="ofb"></span></label>`;
      });
      html += `</div><div class="explanation" hidden></div></li>`;
    });
    html += `</ol><div class="quiz-actions">
      <button id="submit" class="btn primary">Submit answers</button>
      <button id="again" class="btn" hidden>New attempt</button></div>`;
    app.innerHTML = html;
    app.querySelectorAll("input[type=radio]").forEach((inp) =>
      inp.addEventListener("change", (e) => {
        const i = +e.target.name.slice(1);
        answers[i] = +e.target.value;
      }));
    document.getElementById("submit").addEventListener("click", submit);
    document.getElementById("again").addEventListener("click", newAttempt);
    typeset(app);
  }

  function submit() {
    const res = QuizCore.score(attempt, answers);
    if (res.unanswered && !confirm(res.unanswered + " question(s) unanswered. Submit anyway?")) return;
    submitted = true;
    const best = getBest();
    if (!best || res.correct / res.total > best.correct / best.total) setBest({ correct: res.correct, total: res.total });
    attempt.questions.forEach((q, i) => {
      const li = document.getElementById("q" + i);
      const p = res.perQuestion[i];
      li.classList.add(p.isCorrect ? "right" : "wrong");
      li.querySelectorAll("input").forEach((inp) => (inp.disabled = true));
      li.querySelectorAll(".option").forEach((lab) => {
        const k = +lab.dataset.k;
        const o = q.options[k];
        if (k === q.correctIndex) lab.classList.add("is-correct");
        if (k === p.chosen && !p.isCorrect) lab.classList.add("is-wrong");
        if (k === p.chosen || k === q.correctIndex) lab.querySelector(".ofb").innerHTML = " – " + md(o.feedback);
      });
      const ex = li.querySelector(".explanation");
      ex.innerHTML = `<b>${p.isCorrect ? "✔ Correct." : p.chosen === null ? "Not answered." : "✘ Incorrect."}</b> ${md(q.explanation)}`;
      ex.hidden = false;
    });
    document.getElementById("result").innerHTML =
      `<div class="score ${res.passed ? "pass" : "fail"}">Score: <b>${res.correct} / ${res.total}</b>
       (${Math.round(res.fraction * 100)} %) – ${res.passed ? "passed 🎉" : "keep practising"}.
       Review the explanations below.</div>`;
    document.getElementById("submit").hidden = true;
    document.getElementById("again").hidden = false;
    typeset(app);
    window.scrollTo(0, 0);
  }

  (async function start() {
    if (!bankId) { app.innerHTML = "<p>No test selected. <a href='../tests.html'>Choose a test</a>.</p>"; return; }
    try {
      await load(bankId);
      newAttempt();
    } catch (e) {
      app.innerHTML = `<p class="error">Could not load the test: ${e.message}</p>`;
    }
  })();
})();
