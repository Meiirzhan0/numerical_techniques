/* Quiz engine – pure logic (no DOM), shared by the browser UI and the Node tests.
 *
 * A bank (built by tools/build_tests.py) looks like
 *   { id, title, questions_per_attempt, pass_mark,
 *     include: [{bank, count}],                       // draw questions from other banks
 *     questions: [{ id, topic, variants: [{prompt, image?, explanation,
 *                                          options: [{text, correct, feedback}]}] }] }
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.QuizCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /** Small seeded PRNG (mulberry32) so that an attempt can be reproduced. */
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** Fisher–Yates shuffle returning a new array. */
  function shuffle(arr, rand) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  /** Banks that must be loaded before `bank` can be used. */
  function requiredBanks(bank) {
    return (bank.include || []).map((inc) => inc.bank);
  }

  /**
   * Build one attempt: choose questions (own + included), a variant of each,
   * and shuffle questions and options.
   * @param {object} bank          the bank to take
   * @param {object} banksById     map id → bank for included banks
   * @param {number} seed          random seed of this attempt
   * @param {object} [opts]        {shuffleQuestions=true, shuffleOptions=true}
   */
  function buildAttempt(bank, banksById, seed, opts) {
    opts = Object.assign({ shuffleQuestions: true, shuffleOptions: true }, opts || {});
    const rand = rng(seed);
    let pool = bank.questions.map((q) => ({ bank: bank.id, q }));
    for (const inc of bank.include || []) {
      const other = banksById[inc.bank];
      if (!other) throw new Error("Bank '" + inc.bank + "' is not loaded");
      const picked = shuffle(other.questions, rand).slice(0, inc.count);
      pool = pool.concat(picked.map((q) => ({ bank: other.id, q })));
    }
    if (opts.shuffleQuestions) pool = shuffle(pool, rand);
    const n = Math.min(bank.questions_per_attempt || pool.length, pool.length);
    pool = pool.slice(0, n);
    const questions = pool.map(({ bank: bid, q }, k) => {
      const variant = q.variants[Math.floor(rand() * q.variants.length)];
      const options = opts.shuffleOptions ? shuffle(variant.options, rand) : variant.options.slice();
      return {
        uid: bid + "/" + q.id,
        number: k + 1,
        topic: q.topic || "",
        prompt: variant.prompt,
        image: variant.image || null,
        explanation: variant.explanation,
        options: options,
        correctIndex: options.findIndex((o) => o.correct),
      };
    });
    return { bankId: bank.id, title: bank.title, seed: seed, passMark: bank.pass_mark || 0.7,
             questions: questions };
  }

  /**
   * Score an attempt.
   * @param {object} attempt   from buildAttempt
   * @param {Array<number|null>} answers   chosen option index per question (null = unanswered)
   */
  function score(attempt, answers) {
    const per = attempt.questions.map((q, i) => {
      const chosen = answers[i] === undefined ? null : answers[i];
      return { chosen: chosen, correctIndex: q.correctIndex, isCorrect: chosen === q.correctIndex };
    });
    const correct = per.filter((p) => p.isCorrect).length;
    const total = per.length;
    const fraction = total ? correct / total : 0;
    return { correct, total, fraction, passed: fraction >= attempt.passMark - 1e-12, perQuestion: per,
             unanswered: per.filter((p) => p.chosen === null).length };
  }

  /** Static validation of a bank (also done in Python at build time). */
  function validateBank(bank) {
    const problems = [];
    for (const q of bank.questions) {
      q.variants.forEach((v, k) => {
        const nc = v.options.filter((o) => o.correct).length;
        if (nc !== 1) problems.push(q.id + "[" + k + "]: " + nc + " correct options");
        if (v.options.length < 3) problems.push(q.id + "[" + k + "]: fewer than 3 options");
        if (!v.explanation) problems.push(q.id + "[" + k + "]: no explanation");
      });
    }
    return problems;
  }

  return { rng, shuffle, requiredBanks, buildAttempt, score, validateBank };
});
