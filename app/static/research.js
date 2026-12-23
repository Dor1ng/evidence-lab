/* Replay only recorded events. Restoring a tab never calls a POST endpoint. */
const research = (() => {
  const el = id => document.getElementById(id);
  const mode = el("work-mode"), limit = el("research-limit");
  const events = el("research-events"), report = el("research-report");
  const status = el("research-status"), resume = el("research-resume");
  const key = "evidencelab.research";
  let generation = 0, controller, saved, cursor = 0;
  try { saved = JSON.parse(sessionStorage.getItem(key)); } catch {}
  const active = () => mode.value === "research";
  function remember(data) {
    saved = data;
    try {
      if (data) sessionStorage.setItem(key, JSON.stringify(data));
      else sessionStorage.removeItem(key);
    } catch {}
  }
  function reset() {
    generation++;
    controller?.abort();
    events.replaceChildren();
    report.replaceChildren();
    status.textContent = "提交问题后将显示研究步骤、报告和证据。";
    resume.hidden = true;
    cursor = 0;
    if (saved && (saved.collection !== currentCollection || !active())) remember(null);
    setLoading(false);
  }
  function change() {
    cancelAnswerForCollectionChange();
    limit.hidden = !active();
    el("research-panel").hidden = !active();
    document.querySelector(".result-grid").hidden = active();
    document.querySelector(".query-copy p").textContent = active()
      ? "可请 Agent 比较指标、计算变化并保存笔记。" : "回答、Claim 与引用会一起返回。";
  }
  function add(parent, tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    parent.append(node);
    return node;
  }
  function render(event) {
    if (event.seq <= cursor) return;
    if (event.kind === "error") throw Error(event.message);
    const row = add(events, "li", "");
    if (event.plan) {
      add(row,"strong",event.kind === "plan" ? "执行计划" : "调整后的计划");
      for (const step of event.plan.steps) add(row,"p",step.tool+" · "+step.purpose);
    } else if (event.step) {
      const call = event.step.tool_call;
      add(row,"strong",call.tool+" · "+call.status);
      add(row,"p",call.argument_summary);
      add(row,"small",Math.round(call.latency_ms)+" ms · 重试 "+(call.attempt-1)+" 次");
      add(row,"p",call.error?.message || call.result?.summary || "");
    } else {
      add(row,"strong",({stop:"停止",blocked:"依赖未满足",replan:"重新规划"})[event.kind] || event.kind);
      add(row,"p",event.missing || event.reason || "");
    }
    cursor = event.seq;
  }
  function finish(trace) {
    if ((trace.request?.collection || trace.collection) !== currentCollection) return;
    for (const e of trace.decisions || []) render(e);
    if (!cursor) {
      if (trace.plan) render({kind:"plan",seq:1,plan:trace.plan});
      for (const step of trace.steps) render({kind:"step",seq:cursor+1,step});
    }
    const r = trace.report;
    status.textContent = (trace.request?.question || trace.question)+" · "+trace.status+" · "+trace.run_id;
    report.replaceChildren();
    for (const e of trace.errors) add(report,"p",e.message);
    if (!r) return;
    add(report,"h3",r.status === "refused" ? "证据不足" : r.status === "partial" ? "部分报告" : "研究报告");
    add(report,"p",r.summary);
    for (const f of r.findings) add(report,"p",f.text+" ["+f.citation_ids.join(", ")+"]");
    for (const c of r.citations) {
      const quote = add(report,"blockquote",c.quote+"\n");
      const a = add(quote,"a",c.citation_id+" · "+c.source+" · "+c.chunk_id+" · 原引用 "+(c.original_citation_id || c.citation_id));
      a.href = "/api/v1/traces/"+encodeURIComponent(c.evidence_trace_id);
      a.target = "_blank";
      a.rel = "noopener";
    }
    for (const text of r.limitations) add(report,"p",text);
    for (const id of r.saved_note_ids) add(report,"p","已保存笔记 · "+id);
  }
  async function run(payload) {
    const id = ++generation;
    controller = new AbortController();
    const signal = controller.signal;
    setLoading(true);
    resume.hidden = true;
    status.textContent = "正在连接研究服务…";
    const check = () => { if (generation !== id) throw Error("stale"); };
    try {
      const config = await requestJson("/api/v1/research/config",{signal});
      check();
      const base = config.agent_base_url+"/api/v1/agent";
      async function get(path, options={}) {
        check();
        const response = await fetch(base+path,{...options,signal:AbortSignal.any([signal,AbortSignal.timeout(180000)])});
        check();
        if (!response.ok) throw Object.assign(Error("HTTP "+response.status),{code:response.status});
        const data = await response.json();
        check();
        return data;
      }
      if (payload) {
        const options = {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)};
        let job;
        try { job = await get("/jobs",options); }
        catch (error) {
          // Only an explicit missing endpoint permits switching to the v0 API.
          if (![404,405].includes(error.code)) throw error;
          job = await get("/run",options);
          remember({run:job.run_id,collection:payload.collection,sync:true});
          finish(job);
          return;
        }
        remember({run:job.run_id,collection:payload.collection});
      }
      const runId = encodeURIComponent(saved.run);
      if (!saved.sync) {
        status.textContent = "研究中 · "+saved.run;
        while (true) {
          const part = await get("/jobs/"+runId+"?after="+cursor);
          part.events.forEach(render);
          if (part.done) break;
          await new Promise(resolve => setTimeout(resolve,700));
        }
      }
      finish(await get("/runs/"+runId));
    } catch (error) {
      if (generation !== id) return;
      status.textContent = "研究服务连接失败或任务中断（"+error.message+"）。问答仍可用。";
      resume.hidden = !saved;
    } finally {
      if (generation === id) setLoading(false);
    }
  }
  return {active,reset,previousCollection:()=>saved?.collection,
    bind() {
      if (saved?.run) mode.value = "research";
      mode.addEventListener("change",change);
      resume.addEventListener("click",()=>run());
    },
    restore() {
      if (saved?.collection === currentCollection && saved.run && active()) {
        mode.value = "research";
        change();
        run();
      } else if (active() && el("research-panel").hidden) {
        mode.value = "answer";
        change();
      }
    },
    submit(query,collection) {
      if (submitButton.disabled) return;
      reset();
      remember(null);
      return run({question:query,collection,max_steps:Number(limit.value)});
    }
  };
})();
