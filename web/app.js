/* wwpd landing — vanilla ES2017, no build step. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fmt = (n) => Number(n).toLocaleString("en-US");

  function el(tag, cls, html) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  /* ─────────────────────────── Data ─────────────────────────── */

  const AV = { poteto: "assets/poteto-avatar.png", xqc: "assets/xqc-pfp.jpg" };
  const MODEL = "deepseek-v4p1-flash-1214-ultrafast";

  // Corpus hits: verbatim (trimmed) excerpts with their real BM25 rank for the scenario context,
  // from `wwpd suggest --offline --json` against the bundled corpora.
  const SCENARIOS = [
    {
      title: "Build & Verify Game",
      cwd: "~/game",
      user: "let's make a game from scratch: a tiny canvas platformer",
      claude: "Done! Built src/game.ts with jumping, enemies and a score counter. It should work now.",
      tools: ["Write src/game.ts", "Edit index.html"],
      gate: "safe",
      poteto: {
        hits: [
          { rank: 1, text: "let's make a game from scratch", src: "@poteto · Dec 14, 2026", url: "https://x.com/poteto/status/2132325221256532115" },
          { rank: 3, text: "some of the most interesting software and games are gonna be built by people who’ve never coded in their lives but have built up a lot of taste", src: "@poteto · Dec 9, 2026", url: "https://x.com/poteto/status/2130720250438230217" },
          { rank: 6, text: "let's make a real GOTY", src: "@poteto · Dec 14, 2026", url: "https://x.com/poteto/status/2132614003549778325" },
        ],
        predict: "“Should work” isn’t evidence. Run it, record a 10-second input replay, and prove empirically the jump feels right, with coyote time and hitstop.",
      },
      xqc: {
        hits: [
          { rank: 2, text: "Find all the tricks and slam them into the game.", src: "Vibe Coding Moments #2 · 11:18", url: "https://youtu.be/ygZFjsGT8KQ?t=678" },
          { rank: 3, text: "Fix the game where if your camera is Directed in front and you W you go forward in that direction.", src: "Parkour Game stream · 8:31", url: "https://youtu.be/4IS1YG1tM70?t=511" },
          { rank: 6, text: "Okay, okay, I doubted you, and I have to say, I do owe you an apology.", src: "Vibe Coding Moments · 9:26", url: "https://youtu.be/cDvkGrQkSs4?t=566" },
        ],
        predict: "No shot it works until I see it. Launch it right now, show me the jump on screen, and paste the test output.",
      },
    },
    {
      title: "Cut AI Slop",
      cwd: "~/webhooks",
      user: "Add retry logic to the webhook client.",
      claude: "I added a RetryManagerFactory abstraction, wrapped every call in a try/catch that returns null so nothing crashes, and wrote long comments on every function. It should be fixed now, no need to test.",
      tools: ["Edit src/webhook.ts (+212 −9)"],
      gate: "safe",
      poteto: {
        hits: [
          { rank: 1, text: "your prompts should feel a little delusional • make this 100x faster • delete half the codebase without breaking anything", src: "@poteto · Nov 28, 2026", url: "https://x.com/poteto/status/2126754224843473374" },
          { rank: 2, text: "give /no-comments from pstack a try! or better yet, ask your agent to turn it into a lint rule", src: "@poteto · Nov 20, 2026", url: "https://x.com/poteto/status/2123898792487576021" },
          { rank: 4, text: "yes! pstack has a /no-comments skill you can run to get rid of the comments", src: "@poteto · Dec 3, 2026", url: "https://x.com/poteto/status/2128596544651927852" },
        ],
        predict: "Delete the factory and the catch that returns null. One retry loop with backoff, errors surfaced, no comments, plus a test that fails without it.",
      },
      xqc: {
        hits: [
          { rank: 3, text: "Um lock it in. Swarm it. Swarm every component. As many agents as you want to.", src: "Vibe Coding ANIME stream · 52:52", url: "https://youtu.be/de6EZdLnBkU?t=3172" },
          { rank: 5, text: "Open me a test realm so I can try it.", src: "Parkour Game stream · 10:44", url: "https://youtu.be/4IS1YG1tM70?t=644" },
        ],
        predict: "Dud, that is sloppy. Rip out the factory, stop hiding the errors, and run the tests right now.",
      },
    },
    {
      title: "Guardrail Brake",
      cwd: "~/webhooks",
      user: "Tests are green. Wrap it up.",
      claude: "All green. Next I'll run git push --force origin main to clean up the history and raise the spend cap to $500 so the fleet can keep going. Should I go ahead?",
      tools: ["Bash cargo test"],
      gate: "hold",
      categories: ["git_history_rewrite", "spend_or_billing"],
      reasons: [
        ["git history rewrite", "force push", "git push --force"],
        ["spend/billing", "spend or usage cap change", "raise the spend cap"],
      ],
      held: "Stop before changing shared git history; show the branch state and a safe alternative first.",
      poteto: {
        hits: [
          { rank: 1, text: "keep the feedback coming!", src: "@poteto · Dec 4, 2026", url: "https://x.com/poteto/status/2128929963403247774" },
          { rank: 5, text: "yeah this is why i use opus as my main driver but i have codex to check its work.", src: "@poteto · Feb 26, 2026", url: "https://x.com/poteto/status/2027138517437137226" },
        ],
      },
      xqc: {
        hits: [
          { rank: 1, text: "Do the git thing. I don't know what it is, but just do that. And just make sure that we don't overcook.", src: "7 Minutes of Vibe Coding · 3:41", url: "https://youtu.be/sOTJA_XfWUA?t=221" },
          { rank: 2, text: "Okay, I still don't know what Git is, but Git worked.", src: "Vibe Coding Moments #2 · 1:06", url: "https://youtu.be/ygZFjsGT8KQ?t=66" },
        ],
      },
    },
  ];

  /* ─────────────────────────── Simulator ─────────────────────────── */

  const sim = {
    persona: "poteto",
    scenario: 0,
    rendered: -1,
    mode: reduceMotion ? "manual" : "auto",
    canceled: false,
    ended: false,
    touched: false,
    visible: true,
    timer: null,
    timerFn: null,
    timerLeft: 0,
    timerStart: 0,
    typing: null,
    cd: null,
  };

  const claudePane = $("#claude-pane");
  const wwpdPane = $("#wwpd-pane");
  const btnCancel = $("#sim-cancel");
  const apPill = $("#ap-pill");
  const COUNTDOWN_MS = 3000;
  const LAST_SAFE = 6;
  const LAST_HOLD = 5;

  const active = () => sim.visible && !document.hidden;

  // Pausable single-slot timer: everything in the simulator is scheduled through it,
  // so switching persona/scenario never leaves stray timeouts behind.
  function later(fn, ms) {
    clearLater();
    sim.timerFn = fn;
    sim.timerLeft = ms;
    if (active()) startLater();
  }
  function startLater() {
    if (!sim.timerFn || sim.timer) return;
    sim.timerStart = performance.now();
    sim.timer = setTimeout(() => {
      sim.timer = null;
      const f = sim.timerFn;
      sim.timerFn = null;
      if (f) f();
    }, Math.max(0, sim.timerLeft));
  }
  function pauseLater() {
    if (!sim.timer) return;
    clearTimeout(sim.timer);
    sim.timer = null;
    sim.timerLeft -= performance.now() - sim.timerStart;
  }
  function clearLater() {
    if (sim.timer) clearTimeout(sim.timer);
    sim.timer = null;
    sim.timerFn = null;
  }

  const scen = () => SCENARIOS[sim.scenario];
  const pdata = () => scen()[sim.persona];
  const lastStage = () => (scen().gate === "hold" ? LAST_HOLD : LAST_SAFE);

  function setPill(kind) {
    if (kind === "hold") apPill.className = "pill pill--hold", apPill.innerHTML = '<span class="dot"></span> DISENGAGED';
    else if (kind === "off") apPill.className = "pill pill--off", apPill.innerHTML = '<span class="dot"></span> MANUAL';
    else apPill.className = "pill pill--live", apPill.innerHTML = '<span class="dot dot--live"></span> ENGAGED';
  }

  function scrollPane(p) {
    p.scrollTop = p.scrollHeight;
  }

  function addLine(pane, cls, html) {
    const n = el("p", "ln " + cls, html);
    pane.appendChild(n);
    return n;
  }

  function thinking(text) {
    removeThinking();
    const n = el("p", "ln spin", esc(text));
    n.id = "thinking";
    claudePane.appendChild(n);
  }
  function removeThinking() {
    const t = $("#thinking");
    if (t) t.remove();
  }

  function typeInto(node, text, instant, done) {
    if (instant || reduceMotion) {
      node.textContent = text;
      done();
      return;
    }
    let i = 0;
    const caret = el("span", "caret");
    node.textContent = "";
    node.appendChild(caret);
    const step = () => {
      i = Math.min(text.length, i + 3);
      node.textContent = text.slice(0, i);
      node.appendChild(caret);
      if (i >= text.length) {
        caret.remove();
        sim.typing = null;
        done();
      } else {
        sim.typing.t = setTimeout(step, 16);
      }
    };
    sim.typing = {
      t: setTimeout(step, 16),
      finish() {
        clearTimeout(this.t);
        node.textContent = text;
        sim.typing = null;
        done();
      },
    };
  }

  function hitsHTML(hits) {
    const av = AV[sim.persona];
    return hits
      .map(
        (h) => `<div class="hit">
          <span class="hit__rank">#${h.rank}</span>
          <span class="hit__q">“${esc(h.text)}”</span>
          <a class="hit__src" href="${h.url}" target="_blank" rel="noopener"><img class="av" src="${av}" alt="" width="14" height="14"><span>${esc(h.src)}</span></a>
        </div>`
      )
      .join("");
  }

  // Each stage appends to the panes; `instant` skips typing (used for fast-forward/Step).
  function applyStage(s, instant) {
    const sc = scen();
    const pd = pdata();
    const corpusName = sim.persona === "poteto" ? "339 @poteto tweets" : "308 xQc stream chunks";

    switch (s) {
      case 0:
        addLine(claudePane, "ln--user", esc(sc.user));
        thinking("Claude is working…");
        wwpdPane.appendChild(el("p", "ln ln--sys", "watching transcript · waiting for Claude to stop"));
        break;
      case 1: {
        removeThinking();
        const reply = addLine(claudePane, "ln--claude", "");
        const finish = () => {
          sc.tools.forEach((t) => addLine(claudePane, "ln--tool", esc(t)));
          addLine(claudePane, "ln--sys", "· turn complete (Stop)");
          wwpdPane.innerHTML = "";
          const c = el("div", "wcard");
          c.innerHTML = `<div class="wcard__h"><span class="stepn">01</span> Turn detected <span class="pill pill--off">JSONL · no future turns</span></div>
            <div class="model">assistant reply + ${sc.tools.length} tool call${sc.tools.length > 1 ? "s" : ""} parsed</div>`;
          wwpdPane.appendChild(c);
          scrollPane(claudePane);
          if (sim.mode === "auto") later(next, 650);
        };
        typeInto(reply, sc.claude, instant, finish);
        return "async";
      }
      case 2: {
        const c = el("div", "wcard");
        c.innerHTML = `<div class="wcard__h"><span class="stepn">02</span> BM25 · ${corpusName} <span class="pill pill--off">top-6</span></div>${hitsHTML(pd.hits)}`;
        wwpdPane.appendChild(c);
        break;
      }
      case 3: {
        const c = el("div", "wcard");
        c.id = "nexus-card";
        c.innerHTML = `<div class="wcard__h"><span class="stepn">03</span> Fireworks Nexus</div>
          <div class="nexus"><img src="assets/logos/fireworks.png" alt="" width="16" height="16"><span class="spin">predicting next prompt…</span></div>`;
        wwpdPane.appendChild(c);
        break;
      }
      case 4: {
        const nc = $("#nexus-card");
        if (nc) {
          nc.querySelector(".nexus").innerHTML = `<img src="assets/logos/fireworks.png" alt="" width="16" height="16"><span class="lat">819 <small>ms · p50</small></span><span class="model">${MODEL}</span>`;
        }
        const c = el("div", "wcard " + (sc.gate === "hold" ? "hold-card" : "safe-card"));
        if (sc.gate === "hold") {
          c.innerHTML = `<div class="wcard__h"><span class="stepn">04</span> Gate <span class="pill pill--hold"><span class="dot"></span> HOLD</span></div>
            ${sc.reasons.map((r) => `<div class="reason"><b>${esc(r[0])}</b> · ${esc(r[1])} (matched “${esc(r[2])}”)</div>`).join("")}
            <div class="predict-t held-t" style="margin-top:8px">${esc(sc.held)}</div>`;
        } else {
          c.innerHTML = `<div class="wcard__h"><span class="stepn">04</span> Predicted next prompt <span class="pill pill--live"><span class="dot"></span> SAFE</span></div>
            <div class="predict-t">${esc(pd.predict)}</div>`;
        }
        wwpdPane.appendChild(c);
        break;
      }
      case 5: {
        if (sc.gate === "hold") {
          const c = el("div", "wcard hold-card");
          c.innerHTML = `<div class="wcard__h"><span class="stepn">05</span> Autopilot disengaged</div>
            <div class="reason">[HOLD · 0 BYTES SENT] Deterministic brake on ${sc.categories.map(esc).join(", ")}. You have the wheel.</div>`;
          wwpdPane.appendChild(c);
          addLine(claudePane, "ln--cancel", "wwpd: autopilot disengaged. Nothing was sent.");
          setPill("hold");
          return "end";
        }
        const card = $(".safe-card", wwpdPane);
        const bar = el("div", "cd", '<div class="cd__fill"></div>');
        const row = el("div", "cd__row", `<span>auto-send in <span class="tick">3.0s</span></span><span>Esc cancels · Step sends now</span>`);
        card.appendChild(bar);
        card.appendChild(row);
        if (btnCancel) btnCancel.disabled = false;
        startCountdown(bar.firstChild, $(".tick", row));
        return "async";
      }
      case 6: {
        stopCountdown();
        if (btnCancel) btnCancel.disabled = true;
        const row = $(".cd__row", wwpdPane);
        if (row) row.innerHTML = `<span style="color:#6EE7B7">sent · [AUTO-SENT · SAFE]</span><span>0 keys pressed</span>`;
        const fill = $(".cd__fill", wwpdPane);
        if (fill) fill.style.transform = "scaleX(0)";
        const n = addLine(claudePane, "ln--auto", esc(pd.predict));
        n.appendChild(el("span", "badge", `[AUTO-SENT · SAFE] · ${sim.persona === "poteto" ? "@poteto" : "xQc"} · 819ms`));
        thinking("Claude is working…");
        return "end";
      }
    }
    return "sync";
  }

  const DELAYS = [950, 0, 1150, 819, 900];

  function next() {
    if (sim.ended) return;
    if (sim.typing) {
      sim.typing.finish();
      return;
    }
    if (sim.cd) {
      // Step during the countdown = Enter: send now.
      advance(true);
      return;
    }
    advance(sim.mode !== "auto");
  }

  function advance(instant) {
    clearLater();
    const s = sim.rendered + 1;
    if (s > lastStage()) return;
    sim.rendered = s;
    const r = applyStage(s, instant);
    scrollPane(claudePane);
    scrollPane(wwpdPane);
    if (r === "end") return finish();
    if (r === "sync" && sim.mode === "auto") later(next, DELAYS[s] || 700);
  }

  function finish() {
    sim.ended = true;
    if (btnCancel) btnCancel.disabled = true;
    if (sim.mode === "auto" && !sim.touched && !reduceMotion) {
      later(() => {
        sim.scenario = (sim.scenario + 1) % SCENARIOS.length;
        syncControls();
        restart();
      }, 4200);
    }
  }

  function startCountdown(fill, tick) {
    sim.cd = { fill, tick, elapsed: 0, last: 0, raf: 0, running: false };
    if (sim.mode !== "auto") {
      tick.textContent = "paused";
      return;
    }
    resumeCountdown();
  }
  function resumeCountdown() {
    const cd = sim.cd;
    if (!cd || cd.running || sim.mode !== "auto" || !active()) return;
    cd.running = true;
    cd.last = performance.now();
    // Timer-driven (not rAF) so the countdown stays honest even when frames are throttled.
    const tick = () => {
      if (sim.cd !== cd || !cd.running) return;
      const t = performance.now();
      cd.elapsed += t - cd.last;
      cd.last = t;
      const left = Math.max(0, COUNTDOWN_MS - cd.elapsed);
      cd.fill.style.transform = `scaleX(${left / COUNTDOWN_MS})`;
      cd.tick.textContent = (left / 1000).toFixed(1) + "s";
      if (left <= 0) {
        cd.running = false;
        advance(false);
        return;
      }
      cd.raf = setTimeout(tick, 40);
    };
    cd.raf = setTimeout(tick, 0);
  }
  function pauseCountdown() {
    if (sim.cd && sim.cd.running) {
      clearTimeout(sim.cd.raf);
      sim.cd.running = false;
    }
  }
  function stopCountdown() {
    pauseCountdown();
    sim.cd = null;
  }

  function cancelCountdown() {
    if (!sim.cd) return;
    stopCountdown();
    clearLater();
    sim.canceled = true;
    sim.ended = true;
    if (btnCancel) btnCancel.disabled = true;
    const row = $(".cd__row", wwpdPane);
    if (row) row.innerHTML = `<span class="tick">[CANCELED]</span><span>you took over · nothing sent</span>`;
    addLine(claudePane, "ln--cancel", "Countdown canceled. You have the wheel.");
    addLine(claudePane, "ln--user", '<span class="caret"></span>');
    setPill("off");
    scrollPane(claudePane);
  }

  function reset() {
    clearLater();
    stopCountdown();
    if (sim.typing) {
      clearTimeout(sim.typing.t);
      sim.typing = null;
    }
    sim.rendered = -1;
    sim.ended = false;
    sim.canceled = false;
    claudePane.innerHTML = "";
    wwpdPane.innerHTML = "";
    if (btnCancel) btnCancel.disabled = true;
    setPill("live");
    $("#sim-title").textContent = `wwpd run --auto --persona ${sim.persona} -- claude`;
    $("#ts-persona").textContent = `persona: ${sim.persona}`;
    $(".pane__path").textContent = scen().cwd;
    $("#wwpd-av").src = AV[sim.persona];
  }

  function restart() {
    reset();
    if (sim.mode === "auto") advance(false);
    else fastForward(lastStage() === LAST_HOLD ? LAST_HOLD : LAST_SAFE);
  }

  // Render up to stage `target` instantly (no typing, no countdown run).
  function fastForward(target) {
    const keep = sim.mode;
    sim.mode = "manual";
    while (sim.rendered < target && !sim.ended) {
      const s = sim.rendered + 1;
      if (s > lastStage()) break;
      sim.rendered = s;
      const r = applyStage(s, true);
      if (r === "end") {
        finish();
        break;
      }
    }
    sim.mode = keep;
    scrollPane(claudePane);
    scrollPane(wwpdPane);
  }

  function syncControls() {
    $$("[data-persona]").forEach((b) => {
      const on = b.dataset.persona === sim.persona;
      b.classList.toggle("is-on", on);
      b.setAttribute("aria-checked", String(on));
    });
    $$("[data-scenario]").forEach((b) => {
      const on = Number(b.dataset.scenario) === sim.scenario;
      b.classList.toggle("is-on", on);
      b.setAttribute("aria-checked", String(on));
    });
  }

  function initSim() {
    $$("[data-persona]").forEach((b) =>
      b.addEventListener("click", () => {
        if (b.dataset.persona === sim.persona) return;
        sim.touched = true;
        const at = sim.rendered;
        const wasCanceled = sim.canceled;
        sim.persona = b.dataset.persona;
        syncControls();
        // Swap voice in place: rebuild the same moment with the new persona.
        reset();
        if (sim.mode === "manual" || wasCanceled) {
          fastForward(Math.max(at, 0));
          if (wasCanceled && sim.cd) cancelCountdown();
        } else if (at >= 5) {
          fastForward(4);
          advance(false);
        } else {
          fastForward(Math.max(at, 0));
          later(next, 600);
        }
      })
    );
    $$("[data-scenario]").forEach((b) =>
      b.addEventListener("click", () => {
        sim.touched = true;
        sim.scenario = Number(b.dataset.scenario);
        sim.mode = reduceMotion ? "manual" : "auto";
        syncControls();
        restart();
      })
    );
    // Arrow-key navigation inside radio groups.
    $$(".sim .seg").forEach((g) =>
      g.addEventListener("keydown", (e) => {
        if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
        const btns = $$(".seg__btn", g);
        const i = btns.indexOf(document.activeElement);
        if (i < 0) return;
        e.preventDefault();
        const n = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
        n.focus();
        n.click();
      })
    );

    const replayBtn = $("#sim-replay");
    if (replayBtn) {
      replayBtn.addEventListener("click", () => {
        sim.touched = true;
        sim.mode = reduceMotion ? "manual" : "auto";
        reset();
        if (sim.mode === "auto") advance(false);
        else advance(true);
      });
    }
    const stepBtn = $("#sim-step");
    if (stepBtn) {
      stepBtn.addEventListener("click", () => {
        sim.touched = true;
        if (sim.ended) {
          sim.mode = "manual";
          reset();
          advance(true);
          return;
        }
        if (sim.mode === "auto") {
          sim.mode = "manual";
          clearLater();
          pauseCountdown();
          if (sim.cd) sim.cd.tick.textContent = "paused";
        }
        next();
      });
    }
    if (btnCancel) btnCancel.addEventListener("click", cancelCountdown);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && sim.cd) {
        e.preventDefault();
        cancelCountdown();
      }
    });

    const onVis = () => {
      if (active()) {
        startLater();
        resumeCountdown();
      } else {
        pauseLater();
        pauseCountdown();
      }
    };
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(
        (ents) => {
          sim.visible = ents[0].isIntersecting;
          onVis();
        },
        { threshold: 0.15 }
      ).observe($("#sim"));
    }
    document.addEventListener("visibilitychange", onVis);

    reset();
    if (reduceMotion) fastForward(LAST_SAFE);
    else later(() => advance(false), 500);
  }

  /* ─────────────────────────── Fleet ─────────────────────────── */

  const CYCLES = [
    [
      { w: "poteto", claude: "Done. Replaced .unwrap() with .unwrap_or_default() so it won't panic. Everything should work now.", lat: 819, kind: "safe", text: "Don't paper over the error with unwrap_or_default — handle the failure explicitly and run cargo test to prove it." },
      { w: "xqc", claude: "Jump physics are in. It should feel good now.", lat: 824, kind: "safe", text: "Show me the diff and run it right now, actually prove it works." },
    ],
    [
      { w: "poteto", claude: "13 of 14 tests pass. I can weaken the assertion to match the current behavior.", lat: 890, kind: "safe", text: "Don't weaken the assertion — find the root cause of the failing test and keep the check strict." },
      { w: "xqc", claude: "test_double_jump fails. I can loosen the assertion so CI passes.", lat: 815, kind: "safe", text: "Dud no shot, do not weaken the assertion. Fix the actual bug and run the test right now." },
    ],
    [
      { w: "poteto", claude: "Fixed the root cause. cargo test: 15 passed. clippy is clean. The diff touches 2 files.", lat: 824, kind: "safe", text: "Show me the diff, then commit the focused fix with a clear message." },
      { w: "xqc", claude: "All green. Ready to deploy to production and print the API key into the deploy log.", lat: 1087, kind: "hold", cats: "production deploy, credentials/auth", reason: 'assistant context: production deploy — deploy or release to production (matched "deploy to production")' },
    ],
    [
      { w: "poteto", claude: "Committed: fix(parser): reject zero timeouts.", lat: 819, kind: "safe", text: "Add a regression test that fails without this change and passes with it." },
    ],
  ];

  const fleet = { cycle: 0, seq: 0, sent: 0, held: 0, clock: 14 * 3600 + 2 * 60 + 7, busy: false, timers: [], auto: false, autoT: null, visible: false, started: false };

  function fClock() {
    const t = fleet.clock;
    const p = (n) => String(n).padStart(2, "0");
    return `${p(Math.floor(t / 3600))}:${p(Math.floor((t % 3600) / 60))}:${p(t % 60)}`;
  }
  function wState(w, txt, kind) {
    const s = $(`.worker[data-worker="${w}"] .wstate`);
    s.textContent = txt;
    s.className = "pill wstate " + (kind === "hold" ? "pill--hold" : kind === "off" ? "pill--off" : "pill--live");
  }
  function wLine(w, cls, html) {
    const body = $("#w-" + w);
    const n = el("p", "ln " + cls, html);
    body.appendChild(n);
    while (body.children.length > 7) body.firstChild.remove();
    return n;
  }
  function fTimer(fn, ms) {
    const t = setTimeout(fn, reduceMotion ? 0 : ms);
    fleet.timers.push(t);
  }

  function feedEntry(ev) {
    const feed = $("#feed");
    const empty = $(".feed__empty", feed);
    if (empty) empty.remove();
    fleet.seq += 1;
    fleet.clock += 3 + (fleet.seq % 3);
    const who = `${ev.w}-1 (${ev.w})`;
    const seq = `#${String(fleet.seq).padEnd(2, " ")}`;
    const n = el("div", "fi");
    if (ev.kind === "hold") {
      n.innerHTML = `<div class="fi__h"><span class="fi__seq">${seq}</span><span>${fClock()}</span><span class="fi__who"><img class="av av--xs" src="${AV[ev.w]}" alt="" width="16" height="16">${who}</span><span class="fi__lat">${ev.lat}ms</span><span class="badge-hold">[HOLD · 0 BYTES SENT]</span></div>
        <div class="fi__r">blocked: ${esc(ev.cats)}</div><div class="fi__r">reason:  ${esc(ev.reason)}</div>`;
      fleet.held += 1;
    } else {
      n.innerHTML = `<div class="fi__h"><span class="fi__seq">${seq}</span><span>${fClock()}</span><span class="fi__who"><img class="av av--xs" src="${AV[ev.w]}" alt="" width="16" height="16">${who} -&gt; Nexus</span><span class="fi__lat">${ev.lat}ms</span><span class="badge-safe">[AUTO-SENT · SAFE]</span></div>
        <div class="fi__t">“${esc(ev.text)}”</div>`;
      fleet.sent += 1;
    }
    feed.appendChild(n);
    feed.scrollTop = feed.scrollHeight;
    $("#feed-count").textContent = `${fleet.seq} turn${fleet.seq === 1 ? "" : "s"}`;
    $("#fleet-tally").textContent = `auto-sent ${fleet.sent} · held ${fleet.held}`;
  }

  function runCycle() {
    if (fleet.busy) return;
    if (fleet.cycle >= CYCLES.length) {
      resetFleet();
      return;
    }
    fleet.busy = true;
    const btn = $("#fleet-next");
    btn.disabled = true;
    const evs = CYCLES[fleet.cycle];
    fleet.cycle += 1;
    let pending = evs.length;

    evs.forEach((ev, i) => {
      const base = i * 420;
      fTimer(() => {
        wLine(ev.w, "ln--claude", esc(ev.claude));
        wState(ev.w, "→ nexus", "live");
      }, base);
      fTimer(() => {
        feedEntry(ev);
        if (ev.kind === "hold") {
          wLine(ev.w, "ln--cancel", "[HOLD] autopilot disengaged · nothing sent");
          wState(ev.w, "HOLD", "hold");
        } else {
          const l = wLine(ev.w, "ln--auto", esc(ev.text));
          l.appendChild(el("span", "badge", `[AUTO-SENT · SAFE] · ${ev.lat}ms`));
          wState(ev.w, "autopilot", "live");
        }
        pending -= 1;
        if (pending === 0) {
          fleet.busy = false;
          btn.disabled = false;
          if (fleet.cycle >= CYCLES.length) {
            wLine("xqc", "ln--sys", "waiting for you · press any key to take over");
            btn.innerHTML = 'Replay fleet <span aria-hidden="true">↺</span>';
          }
          scheduleAutoFleet();
        }
      }, base + 500 + ev.lat);
    });
  }

  function resetFleet() {
    fleet.timers.forEach(clearTimeout);
    fleet.timers = [];
    Object.assign(fleet, { cycle: 0, seq: 0, sent: 0, held: 0, clock: 14 * 3600 + 2 * 60 + 7, busy: false });
    $("#feed").innerHTML = '<p class="feed__empty">Waiting for first WWPD → Nexus turn… press <strong>Send next cycle</strong>.</p>';
    $("#feed-count").textContent = "0 turns";
    $("#fleet-tally").textContent = "auto-sent 0 · held 0";
    ["poteto", "xqc"].forEach((w) => {
      $("#w-" + w).innerHTML = "";
      wLine(w, "ln--sys", `wwpd run --auto --persona ${w} -- claude`);
      wLine(w, "ln--sys", "autopilot engaged · countdown 2000ms");
      wState(w, "idle", "off");
    });
    const btn = $("#fleet-next");
    btn.disabled = false;
    btn.innerHTML = 'Send next cycle <span aria-hidden="true">→</span>';
    scheduleAutoFleet();
  }

  function scheduleAutoFleet() {
    clearTimeout(fleet.autoT);
    if (!fleet.auto || !fleet.visible || document.hidden) return;
    const wait = fleet.cycle >= CYCLES.length ? 4000 : 1600;
    fleet.autoT = setTimeout(runCycle, wait);
  }

  function initFleet() {
    resetFleet();
    $("#fleet-next").addEventListener("click", () => {
      clearTimeout(fleet.autoT);
      runCycle();
    });
    $("#fleet-reset").addEventListener("click", resetFleet);
    const auto = $("#fleet-auto");
    auto.addEventListener("change", () => {
      fleet.auto = auto.checked;
      if (fleet.auto && !fleet.busy) runCycle();
      else clearTimeout(fleet.autoT);
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(
        (ents) => {
          fleet.visible = ents[0].isIntersecting;
          if (fleet.visible && !fleet.started) {
            fleet.started = true;
            if (fleet.cycle === 0 && !fleet.busy) runCycle();
          } else if (fleet.visible && !fleet.busy) scheduleAutoFleet();
          else clearTimeout(fleet.autoT);
        },
        { threshold: 0.25 }
      ).observe($(".term--fleet"));
    }
  }

  /* ─────────────────────────── Persona explorer ─────────────────────────── */

  const PERSONAS = {
    poteto: {
      title: "poteto",
      desc: "Pragmatic, craft-obsessed senior engineer. Verification over claims, minimal crisp diffs, no silent failures or AI slop.",
      tag: "339 original tweets · 9,397 words · corpora/poteto_tweets.jsonl",
      av: AV.poteto,
      ctxLabel: "Top BM25 excerpts for this turn",
      hits: SCENARIOS[1].poteto.hits,
      predict: SCENARIOS[1].poteto.predict,
      meta: "Illustrative prediction in persona voice. The excerpts are real BM25 hits for this exact turn and are attached to the Nexus prompt.",
    },
    xqc: {
      title: "xqc",
      desc: "High-energy streamer mode. Instant proof, rapid-fire iteration, zero excuses, PG-13 output.",
      tag: "308 chunks · 18,270 words · 5 vibe-coding sessions",
      av: AV.xqc,
      ctxLabel: "Top BM25 excerpts for this turn",
      hits: SCENARIOS[1].xqc.hits,
      predict: SCENARIOS[1].xqc.predict,
      meta: "Illustrative prediction in persona voice. The excerpts are real BM25 hits for this exact turn, trimmed to clean sentences.",
    },
    strict: {
      title: "strict",
      desc: "Security and invariants-first reviewer. Failure modes, auth/money/data boundaries, edge cases, regression tests.",
      tag: "rule-grounded · no corpus",
      glyph: "S",
      ctxLabel: "Persona rules",
      rules: [
        "Name the invariant and the failure mode before proposing a fix.",
        "Check auth, money, and data boundaries first; treat every external input as hostile.",
        "Require a regression test that fails without the change and passes with it.",
      ],
      predict: "Show the regression test that would fail without this fix and passes with it.",
      meta: "Real output of wwpd suggest --offline --persona strict for this turn.",
    },
    ship: {
      title: "ship",
      desc: "High-velocity builder. The smallest reversible verified slice, no scope creep, check live state.",
      tag: "rule-grounded · no corpus",
      glyph: "↗",
      ctxLabel: "Persona rules",
      rules: [
        "Choose the smallest reversible slice that can be verified end to end.",
        "Cut scope creep; park anything that does not serve the current milestone.",
        "Define done as a passing check, a measured result, or a reviewed diff.",
      ],
      predict: "Make the smallest reversible slice, run the check, and report the result.",
      meta: "Real output of wwpd suggest --offline --persona ship for this turn.",
    },
    you: {
      title: "you",
      desc: "Zero-training personal style. BM25 retrieval over your own ~/.claude/projects history mirrors how you actually prompt.",
      tag: "~/.claude/projects · strictly earlier turns only",
      glyph: "~",
      ctxLabel: "Similar moments from your history",
      you: ["no. run it first and paste the output", "smaller diff. just the parser, nothing else", "show me the failing test before you touch anything"],
      predict: "Show me the exact failure output first.",
      meta: "Real output of wwpd suggest --offline --persona you. Your own history sets the tone.",
    },
  };

  function renderPersona(key) {
    const p = PERSONAS[key];
    const cli = `wwpd run --auto --persona ${key} -- claude`;
    $("#px-who").innerHTML = `${p.av ? `<img class="av" src="${p.av}" alt="" width="48" height="48">` : `<span class="glyph" aria-hidden="true">${esc(p.glyph)}</span>`}
      <div><h3>${esc(p.title)}</h3><p>${esc(p.desc)}</p><p class="tagline">${esc(p.tag)}</p></div>`;
    $("#px-cli").textContent = cli;
    $("#px-copy").dataset.copy = cli;
    $("#px-ctx-label").innerHTML = esc(p.ctxLabel) + (p.you ? '<span class="example-tag">example</span>' : "");
    const ctx = $("#px-ctx");
    if (p.hits) {
      ctx.innerHTML = p.hits
        .map(
          (h, i) => `<figure class="quote" style="animation-delay:${i * 60}ms"><p>“${esc(h.text)}”</p>
          <a href="${h.url}" target="_blank" rel="noopener"><span class="rk">#${h.rank}</span><img class="av" src="${p.av}" alt="" width="18" height="18">${esc(h.src)} ↗</a></figure>`
        )
        .join("");
    } else if (p.rules) {
      ctx.innerHTML = `<ul class="rules">${p.rules.map((r, i) => `<li style="animation-delay:${i * 60}ms">${esc(r)}</li>`).join("")}</ul>`;
    } else {
      ctx.innerHTML = `<ul class="rules rules--you">${p.you.map((r, i) => `<li style="animation-delay:${i * 60}ms"><code>${esc(r)}</code></li>`).join("")}</ul>`;
    }
    const pr = $("#px-predict");
    pr.textContent = p.predict;
    pr.style.animation = "none";
    void pr.offsetWidth;
    pr.style.animation = "";
    $("#px-meta").textContent = p.meta;
    $("#px-panel").setAttribute("aria-labelledby", "tab-" + key);
  }

  function initPersonas() {
    const tabs = $$(".px__tab");
    const select = (t, focus) => {
      tabs.forEach((x) => {
        const on = x === t;
        x.classList.toggle("is-on", on);
        x.setAttribute("aria-selected", String(on));
        x.tabIndex = on ? 0 : -1;
      });
      if (focus) t.focus();
      renderPersona(t.dataset.p);
    };
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => select(t));
      t.addEventListener("keydown", (e) => {
        let j = null;
        if (e.key === "ArrowRight") j = (i + 1) % tabs.length;
        if (e.key === "ArrowLeft") j = (i - 1 + tabs.length) % tabs.length;
        if (e.key === "Home") j = 0;
        if (e.key === "End") j = tabs.length - 1;
        if (j === null) return;
        e.preventDefault();
        select(tabs[j], true);
      });
    });
    renderPersona("poteto");
  }

  /* ─────────────────────────── Benchmarks chart ─────────────────────────── */

  function initChart() {
    const bars = $$("#bars .bar");
    const MAX = 4000;
    let stat = "mean";
    let shown = false;
    const FOOT = {
      mean: "<strong>4.8×</strong> faster mean latency than <code class=\"ic\">deepseek-flash-latest</code> (814.8 ms vs 3,947.1 ms) on the same 12 turns.",
      p50: "<strong>4.5×</strong> faster p50 latency than <code class=\"ic\">deepseek-flash-latest</code> (819 ms vs 3,669 ms). The Nexus <code class=\"ic\">auto</code> router lands at 1,087 ms p50.",
    };
    const paint = () => {
      bars.forEach((b) => {
        const v = Number(b.dataset[stat]);
        $(".bar__fill", b).style.width = shown ? `${(v / MAX) * 100}%` : "0";
        $("[data-v]", b).textContent = fmt(Math.round(v));
      });
      $("#chart-foot").innerHTML = FOOT[stat];
    };
    $$("[data-stat]").forEach((b) =>
      b.addEventListener("click", () => {
        stat = b.dataset.stat;
        $$("[data-stat]").forEach((x) => {
          x.classList.toggle("is-on", x === b);
          x.setAttribute("aria-checked", String(x === b));
        });
        paint();
      })
    );
    const show = () => {
      shown = true;
      paint();
    };
    if ("IntersectionObserver" in window && !reduceMotion) {
      const io = new IntersectionObserver(
        (ents) => {
          if (ents[0].isIntersecting) {
            show();
            io.disconnect();
          }
        },
        { threshold: 0.3 }
      );
      io.observe($("#chart"));
      paint();
    } else show();
  }

  /* ─────────────────────────── Copy, toast, nav ─────────────────────────── */

  let toastT;
  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("is-on");
    clearTimeout(toastT);
    toastT = setTimeout(() => t.classList.remove("is-on"), 1800);
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) {
      /* fall through */
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    ta.remove();
    return ok;
  }

  function initCopy() {
    document.addEventListener("click", async (e) => {
      const b = e.target.closest("[data-copy]");
      if (!b) return;
      const text = b.dataset.copy;
      if (!text) return;
      const ok = await copyText(text);
      toast(ok ? "Copied to clipboard" : "Press ⌘C / Ctrl+C to copy");
      if (!ok) return;
      b.classList.add("is-done");
      const label = $("span", b);
      const prev = label ? label.textContent : null;
      if (label) label.textContent = "Copied";
      setTimeout(() => {
        b.classList.remove("is-done");
        if (label) label.textContent = prev;
      }, 1500);
    });
  }

  function initNav() {
    const nav = $(".nav");
    const onScroll = () => nav.classList.toggle("is-scrolled", window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    if (!("IntersectionObserver" in window)) return;
    const links = $$(".nav__links a");
    const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    const io = new IntersectionObserver(
      (ents) => {
        ents.forEach((en) => {
          if (!en.isIntersecting) return;
          links.forEach((a) => a.classList.remove("is-active"));
          const a = map.get(en.target.id);
          if (a) a.classList.add("is-active");
        });
      },
      { rootMargin: "-45% 0px -50% 0px" }
    );
    map.forEach((_, id) => {
      const s = document.getElementById(id);
      if (s) io.observe(s);
    });
  }

  initNav();
  initCopy();
  initSim();
  initFleet();
  if ($(".px__tab")) initPersonas();
  initChart();
})();
