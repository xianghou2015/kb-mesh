"use strict";

const routes = {
  login: "/api/auth/login",
  kbs: "/api/kbs",
  documents: kb => "/api/kbs/" + encodeURIComponent(kb) + "/documents",
  document: id => "/api/documents/" + encodeURIComponent(id),
  reindex: id => "/api/documents/" + encodeURIComponent(id) + "/reindex",
  ask: "/api/ask",
  resume: id => "/api/threads/" + encodeURIComponent(id) + "/resume"
};

const messages = {
  400: "请求格式无效，请检查输入。",
  401: "凭据无效或登录已过期，请重新登录。",
  403: "当前账号没有该资源的操作权限。",
  404: "资源不存在或不可访问。",
  409: "当前资源状态不允许此操作，请刷新后重试。",
  413: "文件或请求超出服务器允许的大小。",
  422: "请求参数无效，请检查输入。",
  429: "请求过于频繁，请稍后重试。"
};

async function request(path, options = {}, token = "", transport = fetch) {
  if (!path.startsWith("/api/") || path.startsWith("//") || path.includes("\\")) {
    throw new Error("非法接口路径。");
  }
  const headers = new Headers({ Accept: "application/json" });
  if (token) headers.set("Authorization", "Bearer " + token);
  const init = {
    method: options.method || "GET", headers, cache: "no-store", credentials: "omit",
    redirect: "error", referrerPolicy: "no-referrer", signal: options.signal
  };
  if (options.json !== undefined) {
    headers.set("Content-Type", "application/json");
    init.body = JSON.stringify(options.json);
  }
  if (options.form) init.body = options.form;
  if (options.stream) headers.set("Accept", "text/event-stream");
  const res = await transport(path, init);
  if (!res.ok) {
    const error = new Error(messages[res.status] || "服务暂时不可用，请联系管理员或稍后重试。");
    error.status = res.status;
    throw error;
  }
  if (options.stream) {
    if (!(res.headers.get("Content-Type") || "").startsWith("text/event-stream") || !res.body) {
      throw new Error("问答服务未返回事件流。");
    }
    return res;
  }
  return res.status === 204 ? null : res.json();
}

function parseFrame(block) {
  let event = "", lines = [];
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) lines.push(line.slice(5).replace(/^ /, ""));
  }
  return event ? { event, data: JSON.parse(lines.join("\n") || "{}") } : null;
}

async function readEvents(response, callback) {
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const {done, value} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      let boundary;
      while ((boundary = /\r?\n\r?\n/.exec(buffer))) {
        const frame = parseFrame(buffer.slice(0, boundary.index));
        buffer = buffer.slice(boundary.index + boundary[0].length);
        if (frame) callback(frame);
      }
      if (buffer.length > 1_000_000) throw new Error("问答事件过大。");
      if (done) {
        if (buffer.trim()) throw new Error("问答事件未完整接收。");
        break;
      }
    }
  } finally { reader.releaseLock(); }
}

function resumeBody(choice, edited, kb) {
  return { choice: Number(choice), edited: edited.trim(), kb_id: kb };
}

function safeDegradedReasons(reasons) {
  if (!Array.isArray(reasons)) return [];
  const labels = [
    ["改写候选降级", "问题改写能力暂不可用"],
    ["定向重试改写降级", "定向重试能力暂不可用"],
    ["相关性判定不可用", "证据相关性判定暂不可用"],
    ["dense 路降级", "语义向量检索暂不可用"],
    ["heading 路降级", "标题检索暂不可用"],
    ["body 路降级", "正文检索暂不可用"],
    ["graph 路降级", "图谱检索暂不可用"],
    ["图谱路降级", "图谱检索暂不可用"],
    ["精排降级", "融合精排暂不可用"],
    ["精排跳过", "融合精排暂不可用"]
  ];
  return [...new Set(reasons.map(reason => {
    const match = typeof reason === "string" && labels.find(([prefix]) => reason.startsWith(prefix));
    return match ? match[1] : "部分问答能力暂不可用";
  }))];
}

function startUI() {
  const $ = id => document.getElementById(id);
  const state = { token:"", role:"", generation:0, selected:null, kbs:[], pending:null,
    stream:null, timer:null, docsVersion:0, asking:false, warnings:new Set() };
  const notice = text => { $("notice").textContent = text; };
  const isWriter = () => ["tenant_admin","platform_admin"].includes(state.role);
  const alive = generation => state.generation === generation && Boolean(state.token);
  const add = (parent, tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = String(text);
    parent.append(node); return node;
  };
  const action = (parent, label, callback) => {
    const button = add(parent, "button", label); button.type = "button";
    button.addEventListener("click", callback); return button;
  };
  const stopPoll = () => { clearTimeout(state.timer); state.timer = null; };
  function showDegraded(reasons) {
    safeDegradedReasons(reasons).forEach(reason=>state.warnings.add(reason));
    const warning=$("askWarning");
    warning.hidden=!state.warnings.size;
    warning.textContent=state.warnings.size ? "当前结果可能不完整："+[...state.warnings].join("；")+"。请谨慎使用并核实引用。" : "";
  }
  function clearAsk() {
    if (state.stream) state.stream.abort();
    state.stream=null; state.pending=null; state.asking=false;
    $("confirmForm").hidden=true; $("rewriteChoice").replaceChildren();
    $("rewriteEdited").value=""; $("question").value="";
    $("askStatus").textContent=""; $("answer").textContent="";
    state.warnings.clear();showDegraded([]);
    $("citations").replaceChildren(); $("citationsTitle").hidden=true;
    $("askForm").querySelector("button").disabled=false;
    $("confirmForm").querySelector("button").disabled=false;
  }
  function logout(message="已退出。") {
    state.generation++; state.token=""; state.role=""; state.kbs=[];
    state.selected=null; state.docsVersion++; stopPoll(); clearAsk();
    $("docRows").replaceChildren(); $("kbList").replaceChildren();
    $("docMeta").textContent=""; $("docDetail").hidden=true;
    $("selectedName").textContent="请选择知识库"; $("kbHint").textContent="先从左侧选择一个知识库。";
    $("docPanel").hidden=true; $("askPanel").hidden=true; $("loginPanel").hidden=false;
    $("workPanel").hidden=true; $("logout").hidden=true; $("identity").textContent="";
    $("loginForm").reset(); $("createKb").reset(); $("uploadForm").reset();
    $("createKb").hidden=true; $("uploadForm").hidden=true;
    notice(message);
  }
  async function api(path, options={}) {
    const token=state.token, generation=state.generation;
    try { return await request(path,options,token); }
    catch (e) {
      if (e.status===401 && token && alive(generation)) logout(messages[401]);
      throw e;
    }
  }
  function fail(e, generation=state.generation) {
    if (generation!==state.generation || e.name==="AbortError") return;
    notice(e.status ? e.message : "操作未完成；请检查服务连接并刷新。");
  }
  function renderKbs() {
    const list=$("kbList");
    list.replaceChildren();
    if (!state.kbs.length) add(list,"p","暂无知识库。");
    for (const kb of state.kbs) {
      const button=action(list,kb.name,()=>selectKb(kb));
      button.setAttribute("aria-pressed", String(state.selected?.id===kb.id));
    }
  }
  async function refreshKbs() {
    const generation=state.generation;
    try {
      const rows=await api(routes.kbs);
      if (!alive(generation)) return;
      state.kbs=rows;
      const match=rows.find(k=>k.id===state.selected?.id);
      if (match) state.selected=match;
      else if (rows.length) selectKb(rows[0]);
      else {
        state.selected=null; state.docsVersion++;stopPoll();clearAsk();
        $("docPanel").hidden=true;$("askPanel").hidden=true;
        $("selectedName").textContent="暂无知识库";
      }
      renderKbs();
    } catch(e) { fail(e,generation); }
  }
  function selectKb(kb) {
    state.selected=kb; state.docsVersion++; stopPoll(); clearAsk();
    $("docRows").replaceChildren(); $("docDetail").hidden=true; $("docMeta").textContent="";
    $("uploadForm").reset();
    $("selectedName").textContent=kb.name; $("kbHint").textContent="知识库 ID："+kb.id;
    $("docPanel").hidden=false; $("askPanel").hidden=false; $("uploadForm").hidden=!isWriter();
    renderKbs(); refreshDocs();
  }
  function statusName(status) {
    const names={PENDING:"等待",PARSING:"解析",CHUNKED:"切片",EMBEDDED:"向量化",
      GRAPH_QUEUED:"图谱排队",GRAPH_DONE:"图谱完成",DONE:"可检索",FAILED:"失败"};
    return names[status] || status || "未知";
  }
  async function showDoc(id) {
    const generation=state.generation, selection=state.selected?.id;
    try {
      const doc=await api(routes.document(id));
      if (!alive(generation)||selection!==state.selected?.id) return;
      $("docMeta").textContent=[doc.title, "文档 ID："+doc.id, "知识库 ID："+doc.kb_id,
        "索引："+statusName(doc.parse_status), "版本："+doc.index_version,
        "更新时间："+(doc.updated_at||"未知"),
        ...(doc.parse_status==="FAILED"?["索引失败，请联系管理员检查服务日志。"]:[])].join(" · ");
      $("docDetail").hidden=false;
      $("docDetail").scrollIntoView({block:"nearest"});
    } catch(e) { fail(e,generation); }
  }
  async function refreshDocs() {
    stopPoll();
    const id=state.selected?.id, generation=state.generation, serial=++state.docsVersion;
    if (!id) return;
    try {
      const docs=await api(routes.documents(id));
      if (!alive(generation)||serial!==state.docsVersion||state.selected?.id!==id) return;
      const rows=$("docRows"); rows.replaceChildren();
      if (!docs.length) {const td=add(add(rows,"tr"),"td","暂无文档");td.colSpan=4;}
      for (const doc of docs) {
        const tr=add(rows,"tr"); add(tr,"td",doc.title);
        add(tr,"td",statusName(doc.parse_status)); add(tr,"td",doc.index_version);
        const cell=add(tr,"td"); action(cell,"详情",()=>showDoc(doc.id));
        if(isWriter() && ["FAILED","DONE"].includes(doc.parse_status)) {
          const b=action(cell,"重索引",async()=>{
            if(!window.confirm("重新索引该文档？将重新执行后台处理任务。")) return;
            b.disabled=true;
            try { await api(routes.reindex(doc.id),{method:"POST"});
              if(alive(generation)&&state.selected?.id===id){notice("已提交重索引。");refreshDocs();}
            } catch(e){fail(e,generation);} finally{b.disabled=false;}
          });
        }
      }
      if (docs.some(d=>!["DONE","FAILED"].includes(d.parse_status))) {
        state.timer=setTimeout(refreshDocs,4000);
      }
    } catch(e) { fail(e,generation); }
  }
  function renderSources(sources) {
    const list=$("citations"); list.replaceChildren();
    $("citationsTitle").hidden=!sources.length;
    sources.forEach((src,i)=>{
      const li=add(list,"li");
      add(li,"span", [src.title||"文档",src.heading_path,src.page_no ? "第 "+src.page_no+" 页":"",
        src.chunk_id?"切片 "+src.chunk_id:""].filter(Boolean).join(" / "));
      if(src.doc_id) action(li,"文档详情",()=>showDoc(src.doc_id));
    });
  }
  async function streamAsk(path, body, thread, kb, resume=false) {
    const generation=state.generation;
    if(state.asking)return;
    const controller=new AbortController();
    state.stream=controller;state.asking=true;
    $("askForm").querySelector("button").disabled=true;
    $("confirmForm").querySelector("button").disabled=true;
    $("confirmForm").hidden=true;
    if(!resume){state.warnings.clear();showDegraded([]);}
    $("askStatus").textContent=resume?"继续检索…":"正在提交问题…";
    $("answer").textContent="";renderSources([]);
    let terminal=false;
    const current=()=>alive(generation)&&state.stream===controller&&state.selected?.id===kb;
    try {
      const response=await api(path,{method:"POST",json:body,stream:true,signal:controller.signal});
      await readEvents(response,({event,data})=>{
        if(!current())return;
        switch(event){
          case "route": $("askStatus").textContent="已完成意图判断…";break;
          case "rewrite_candidates": $("askStatus").textContent="正在准备人工确认…";break;
          case "degraded": showDegraded(data.degraded);break;
          case "retrieval_done": $("askStatus").textContent="检索完成，正在处理答案…";break;
          case "await_confirm": {
            terminal=true;state.pending={thread,kb};
            const choices=$("rewriteChoice");choices.replaceChildren();
            (data.rewrite_candidates||[]).forEach((candidate,i)=>{
              const option=add(choices,"option",typeof candidate==="string"?candidate:candidate.text);
              option.value=String(i+1);
            });
            $("rewriteEdited").value="";$("confirmForm").hidden=false;
            $("askStatus").textContent="等待确认检索问题。";break;
          }
          case "token": $("answer").textContent+=String(data.text||"");break;
          case "citations": renderSources(Array.isArray(data.citations)?data.citations:[]);break;
          case "done": {
            terminal=true;state.pending=null;
            showDegraded(data.degraded);
            const status=data.final_status || data.kind;
            if(status==="refused") {
              $("answer").textContent="证据不足，无法根据当前资料回答。";
              renderSources([]);$("askStatus").textContent="已拒答。";
            } else if(status==="answered"){
              $("answer").textContent=String(data.answer||"");
              renderSources(Array.isArray(data.citations)?data.citations:[]);
              $("askStatus").textContent="已完成回答。";
            } else {
              $("answer").textContent="";renderSources([]);
              $("askStatus").textContent=status==="expired"?"待确认会话已过期，请重新提问。":"本次问答未完成，请重新提问。";
            }
            break;
          }
          case "error": terminal=true;state.pending=null;
            $("answer").textContent="";renderSources([]);
            $("askStatus").textContent="问答服务执行失败，请联系管理员或重新提问。";break;
        }
      });
      if(current()&&!terminal)throw new Error("事件未完成");
    }catch(e){
      if(current()&&e.name!=="AbortError"){
        $("askStatus").textContent=e.status?e.message:"问答中断，请重新提问。";
        $("answer").textContent="";renderSources([]);
        if(resume && state.pending) $("confirmForm").hidden=false;
      }
    }finally{
      if(current()){
        state.asking=false;state.stream=null;
        $("askForm").querySelector("button").disabled=false;
        $("confirmForm").querySelector("button").disabled=false;
      }
    }
  }

  $("loginForm").addEventListener("submit",async event=>{
    event.preventDefault();const button=event.currentTarget.querySelector("button");
    button.disabled=true;notice("正在验证账号…");
    const tenant=$("tenant").value.trim(), username=$("username").value.trim();
    try{
      const result=await request(routes.login,{method:"POST",json:{
        tenant_id:tenant,username,password:$("password").value
      }});
      if(typeof result.access_token!=="string"||!result.access_token)throw new Error("invalid login response");
      state.generation++;state.token=result.access_token;state.role=result.role;
      $("identity").textContent=tenant+" · "+username+" · "+result.role;
      $("loginPanel").hidden=true;$("workPanel").hidden=false;$("logout").hidden=false;
      $("createKb").hidden=!isWriter();notice("登录成功。");refreshKbs();
    }catch(e){notice(e.status?e.message:"无法连接登录服务，请检查部署。");}
    finally{$("password").value="";button.disabled=false;}
  });
  $("logout").addEventListener("click",()=>logout());
  $("refreshKbs").addEventListener("click",refreshKbs);
  $("refreshDocs").addEventListener("click",refreshDocs);
  $("createKb").addEventListener("submit",async e=>{
    e.preventDefault();const button=e.currentTarget.querySelector("button"), generation=state.generation;
    button.disabled=true;
    try{
      const row=await api(routes.kbs,{method:"POST",json:{name:$("kbName").value.trim()}});
      if(alive(generation)){$("kbName").value="";await refreshKbs();
        if(alive(generation)){selectKb(row);notice("知识库已创建。");}}
    }catch(error){fail(error,generation);}finally{button.disabled=false;}
  });
  $("uploadForm").addEventListener("submit",async e=>{
    e.preventDefault();const file=$("documentFile").files[0], kb=state.selected?.id;
    if(!file||!file.size||!kb){notice("请选择非空文档。");return;}
    if(file.size>50*1024*1024){notice("文档超过 50 MiB，请拆分后上传。");return;}
    if(!/\.(pdf|docx|md|markdown|txt|xlsx)$/i.test(file.name)){notice("请选择支持的文档类型。");return;}
    const button=e.currentTarget.querySelector("button"), generation=state.generation;
    const form=new FormData();form.append("file",file);button.disabled=true;notice("正在上传文档…");
    try{
      const doc=await api(routes.documents(kb),{method:"POST",form});
      if(alive(generation)&&state.selected?.id===kb){
        $("uploadForm").reset();notice(doc.duplicate?"相同内容已存在。":"已提交后台索引，请查看状态。");refreshDocs();}
    }catch(error){fail(error,generation);}finally{button.disabled=false;}
  });
  $("askForm").addEventListener("submit",e=>{
    e.preventDefault();
    const query=$("question").value.trim(),kb=state.selected?.id;
    if(!query||!kb)return;
    // crypto.getRandomValues works on HTTPS and loopback secure contexts.
    const thread=Array.from(crypto.getRandomValues(new Uint8Array(20)),x=>x.toString(16).padStart(2,"0")).join("");
    state.pending=null;
    streamAsk(routes.ask,{query,thread_id:thread,kb_id:kb},thread,kb);
  });
  $("confirmForm").addEventListener("submit",e=>{
    e.preventDefault();
    const pending=state.pending;if(!pending)return;
    const body=resumeBody($("rewriteChoice").value || "0",$("rewriteEdited").value,pending.kb);
    if(!body.edited && body.choice<1){$("askStatus").textContent="请选择改写或输入问题。";return;}
    streamAsk(routes.resume(pending.thread),body,pending.thread,pending.kb,true);
  });
}

if(typeof module!=="undefined" && module.exports) {
  module.exports={routes,request,parseFrame,readEvents,resumeBody,safeDegradedReasons};
} else { startUI(); }
