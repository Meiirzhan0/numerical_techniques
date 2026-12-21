// Node test of the quiz engine against the built banks.
// Usage: node tools/test_quiz_core.js <banks-dir>
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const Q = require("../site/tests/quiz-core.js");

const dir = process.argv[2] || "_site/tests/banks";
const index = JSON.parse(fs.readFileSync(path.join(dir, "index.json")));
const banks = {};
for (const b of index) banks[b.id] = JSON.parse(fs.readFileSync(path.join(dir, b.id + ".json")));

let attempts = 0;
for (const b of index) {
  const bank = banks[b.id];
  assert.deepStrictEqual(Q.validateBank(bank), [], "invalid bank " + b.id);
  for (let seed = 1; seed <= 300; seed++) {
    const a = Q.buildAttempt(bank, banks, seed);
    attempts++;
    assert.strictEqual(a.questions.length, Math.min(bank.questions_per_attempt,
      bank.questions.length + (bank.include || []).reduce((s, i) => s + i.count, 0)));
    const uids = new Set(a.questions.map((q) => q.uid));
    assert.strictEqual(uids.size, a.questions.length, "duplicate question in attempt");
    for (const q of a.questions) {
      assert.ok(q.correctIndex >= 0 && q.options[q.correctIndex].correct, "bad correctIndex");
    }
    // scoring: all correct, all wrong, none answered
    const all = Q.score(a, a.questions.map((q) => q.correctIndex));
    assert.strictEqual(all.correct, a.questions.length); assert.ok(all.passed);
    const wrong = Q.score(a, a.questions.map((q) => (q.correctIndex + 1) % q.options.length));
    assert.strictEqual(wrong.correct, 0); assert.ok(!wrong.passed);
    const none = Q.score(a, []);
    assert.strictEqual(none.unanswered, a.questions.length);
    // reproducibility
    assert.deepStrictEqual(Q.buildAttempt(bank, banks, seed), a);
  }
  // included questions really come from the included banks
  if ((bank.include || []).length) {
    const a = Q.buildAttempt(bank, banks, 42);
    for (const inc of bank.include) {
      const n = a.questions.filter((q) => q.uid.startsWith(inc.bank + "/")).length;
      assert.ok(n <= inc.count);
    }
  }
}
// pass mark boundary
const fake = { passMark: 0.7, questions: Array.from({ length: 10 }, () => ({ correctIndex: 0 })) };
assert.ok(Q.score(fake, [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]).passed);
assert.ok(!Q.score(fake, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]).passed);
console.log(`quiz engine OK: ${index.length} banks, ${attempts} simulated attempts`);
