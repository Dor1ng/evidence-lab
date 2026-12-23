// Run the shipped UI in a disposable local browser profile with deterministic HTTP fixtures.
import {mkdtempSync, readFileSync, writeFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {pathToFileURL} from "node:url";
import {spawnSync} from "node:child_process";

function scenario() {
  const $ = id => document.getElementById(id);
  const pause = () => new Promise(resolve => setTimeout(resolve,40));
  const assert = (ok,why) => { if (!ok) throw Error(why); };
  let scenario = "ok", payload, release, polls=0;
  const json = obj => new Response(JSON.stringify(obj));
  window.fetch = async (url,opts={}) => {
    if (url.endsWith("/config")) return json({agent_base_url:"http://localhost:8001"});
    if (url.endsWith("/knowledge-bases")) return json({default_collection:"default",
      knowledge_bases:["default","other"].map(collection=>({collection,document_count:0,chunk_count:0}))});
    if (url.includes("/documents")) return json({documents:[],total:0,page:1,page_size:10});
    if (url.endsWith("/jobs")) {
      if (scenario==="offline") throw Error("offline");
      sessionStorage.posts=String(Number(sessionStorage.posts||0)+1);
      payload=JSON.parse(opts.body);
      return json({run_id:"run_123456789abc"});
    }
    if (url.includes("/jobs/")) {
      if (scenario==="delay") await new Promise(resolve=>{release=resolve;});
      if (scenario==="drop" && !polls++) throw Error("disconnect");
      return json({done:true,events:[{kind:"step",seq:1,step:{tool_call:{
        tool:"rag_answer",argument_summary:"query=foo",attempt:2,status:"succeeded",latency_ms:5}}}]});
    }
    if (url.includes("/runs/")) return json({request:{collection:"other",question:"foo"},
      run_id:"run_123456789abc",errors:[],steps:[],status:scenario,
      report:{status:scenario,summary:"test report",findings:[],limitations:[],saved_note_ids:[],
        citations:scenario==="refused"?[]:[{citation_id:"C2",original_citation_id:"C1",source:"doc",
          quote:"<b>literal</b>",chunk_id:"chunk",evidence_trace_id:"t2"}]}});
    return json({status:"ok"});
  };
  window.addEventListener("load",async()=>{
    try {
      await pause();
      if (sessionStorage.reloaded) {
        assert($("research-report").textContent.includes("test report"),"restore");
        assert(sessionStorage.posts===sessionStorage.reloaded,"duplicate submission");
        assert($("knowledge-base-select").value==="other","collection restore");
        document.body.textContent="RESEARCH_UI_PASS";
        return;
      }
      await switchCollection("other");
      $("work-mode").value="research";
      $("work-mode").dispatchEvent(new Event("change"));
      $("research-limit").value="4";
      $("query-input").value="foo";
      const send=async()=>{$("query-form").requestSubmit();await pause();};
      await send();
      assert(payload.question==="foo"&&payload.max_steps===4&&payload.collection==="other","payload");
      assert($("research-events").textContent.includes("重试 1 次"),"retry");
      assert($("research-report").querySelector("a").getAttribute("href")==="/api/v1/traces/t2","trace");
      assert(!$("research-report").querySelector("b"),"untrusted html");
      for (const [state,text] of [["refused","证据不足"],["partial","部分报告"]]) {
        scenario=state; await send();
        assert($("research-report").textContent.includes(text),state);
      }
      scenario="offline"; await send();
      assert($("research-status").textContent.includes("问答仍可用"),"offline");
      scenario="delay"; await send();
      await switchCollection("default"); release(); await pause();
      assert(!$("research-report").textContent,"late response");
      await switchCollection("other");
      scenario="drop"; await send();
      const posts=sessionStorage.posts;
      $("research-resume").click();await pause();
      assert($("research-report").textContent.includes("test report")&&posts===sessionStorage.posts,"resume");
      sessionStorage.reloaded=posts;
      location.reload();
    } catch(e) {document.body.textContent="RESEARCH_UI_FAIL "+e.message;}
  });
}

const tmp=mkdtempSync(join(tmpdir(),"evidencelab-ui-"));
try {
  const asset=name=>readFileSync(new URL("../app/static/"+name,import.meta.url),"utf8");
  let page=asset("index.html").replace('<link rel="stylesheet" href="/static/styles.css">',()=>"<style>"+asset("styles.css")+"</style>")
    .replace("</head>",()=>"<script>("+scenario.toString()+")()</script></head>");
  for (const file of ["research.js","app.js"]) {
    page=page.replace('<script src="/static/'+file+'" defer></script>',()=>"<script>"+asset(file)+"</script>");
  }
  const path=join(tmp,"check.html");
  writeFileSync(path,page);
  const p=spawnSync(process.argv[2]||"chrome",["--headless","--disable-gpu","--no-first-run",
    "--disable-background-networking","--user-data-dir="+join(tmp,"profile"),"--virtual-time-budget=5000",
    "--dump-dom",pathToFileURL(path).href],{encoding:"utf8",windowsHide:true,timeout:30000});
  if (!p.stdout?.includes("<body>RESEARCH_UI_PASS</body>")) {
    throw Error(p.error || p.stdout?.match(/<body>RESEARCH_UI_FAIL[^<]+/)?.[0] || p.stderr?.slice(-350) || "missing result");
  }
  console.log("RESEARCH_UI_PASS");
} finally {rmSync(tmp,{recursive:true,force:true,maxRetries:5});}
