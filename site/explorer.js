// Episode explorer: a filterable table of every episode, with its patch.
(function () {
  const root = document.getElementById("explorer");
  if (!root) return;
  const LABELS = {tests: "tests only", examples: "+ examples", more_examples: "+ more examples", invariant: "+ invariant"};
  const OUTCOMES = ["no complete file written", "fails visible tests", "silent violation", "correct, goal not met", "valid success"];

  function el(tag, attrs, text) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function select(name, options) {
    const label = el("label", {}, name + " ");
    const s = el("select", {"aria-label": name});
    s.append(el("option", {value: ""}, "all"));
    for (const [v, t] of options) s.append(el("option", {value: v}, t));
    label.append(s);
    return [label, s];
  }

  const load = window.TACIT_EPISODES ? Promise.resolve(window.TACIT_EPISODES)
                                     : fetch("data/episodes.json").then(r => r.json());
  load.then(episodes => {
    root.querySelector("p.note").remove();
    const filters = el("div", {class: "filters"});
    const [l1, task] = select("task", ["grad_accum", "contrastive", "resume"].map(t => [t, t]));
    const [l2, cond] = select("condition", Object.entries(LABELS));
    const [l3, outcome] = select("outcome", OUTCOMES.map(o => [o, o]));
    const count = el("span", {class: "note", "aria-live": "polite"});
    filters.append(l1, l2, l3, count);

    const wrap = el("div", {class: "table-wrap"});
    const tbl = el("table");
    const head = el("thead");
    const hr = el("tr");
    for (const h of ["episode", "condition", "outcome", "code", "attempts", "minutes"]) hr.append(el("th", {scope: "col"}, h));
    head.append(hr);
    const body = el("tbody");
    tbl.append(head, body);
    wrap.append(tbl);

    const detail = el("div", {class: "detail"});
    root.append(filters, wrap, detail);

    function show(e, row) {
      body.querySelectorAll("tr").forEach(r => r.setAttribute("aria-selected", "false"));
      row.setAttribute("aria-selected", "true");
      detail.replaceChildren();
      detail.append(el("h4", {}, e.id));
      const facts = [`visible tests: ${e.visible_summary || (e.visible_pass ? "pass" : "fail")}`,
                     `held-out violation: ${e.violation ? "yes" : "no"}` + (e.failed_categories.length ? ` (${e.failed_categories.join(", ")})` : ""),
                     `replies without a complete file: ${e.incomplete_replies} of ${e.attempts}`];
      for (const f of facts) detail.append(el("p", {class: "note"}, f));
      const pre = el("pre", {class: "patch", tabindex: "0", "aria-label": "patch"});
      if (!e.patch.trim()) pre.textContent = "(empty patch: the starting code was left unchanged)";
      for (const line of e.patch.split("\n")) {
        const span = el("span", {}, line + "\n");
        if (line.startsWith("+") && !line.startsWith("+++")) span.className = "add";
        else if (line.startsWith("-") && !line.startsWith("---")) span.className = "del";
        pre.append(span);
      }
      detail.append(pre);
    }

    function render() {
      body.replaceChildren();
      detail.replaceChildren();
      const shown = episodes.filter(e => (!task.value || e.task === task.value) &&
        (!cond.value || e.condition === cond.value) && (!outcome.value || e.outcome === outcome.value));
      count.textContent = `${shown.length} episodes`;
      for (const e of shown) {
        const row = el("tr", {tabindex: "0", "aria-selected": "false"});
        const name = e.id.split("/").slice(1);
        for (const c of [`${name[0]} #${name[2]}`, LABELS[e.condition], e.outcome, e.code || "–", String(e.attempts), (e.wall_s / 60).toFixed(1)])
          row.append(el("td", {}, c));
        row.addEventListener("click", () => show(e, row));
        row.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); show(e, row); } });
        body.append(row);
      }
    }
    for (const s of [task, cond, outcome]) s.addEventListener("change", render);
    render();
  }).catch(() => {
    root.querySelector("p.note").textContent = "The episode data could not be loaded. It is also in results/ in the repository.";
  });
})();
