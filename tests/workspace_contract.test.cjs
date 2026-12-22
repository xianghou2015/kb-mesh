"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const {routes, request, parseFrame, readEvents, resumeBody, safeDegradedReasons} =
  require("../src/kbmesh/api/workspace/app.js");

test("login matches LoginIn, never sends tenant ID with later authenticated requests", async () => {
  const calls=[];
  const transport=async(path,init)=>{
    calls.push([path,init]);return new Response(JSON.stringify({access_token:"fake-token",role:"reader"}));
  };
  const auth=await request(routes.login,{method:"POST",json:{
    tenant_id:"fictional-tenant-a",username:"fictional",password:"fake-password"
  }},"",transport);
  await request(routes.kbs,{},auth.access_token,transport);
  assert.equal(calls[0][0],"/api/auth/login");
  assert.deepEqual(JSON.parse(calls[0][1].body),{
    tenant_id:"fictional-tenant-a",username:"fictional",password:"fake-password"
  });
  assert.equal(calls[0][1].headers.get("Authorization"),null);
  assert.equal(calls[1][0],"/api/kbs");
  assert.equal(calls[1][1].headers.get("Authorization"),"Bearer fake-token");
  assert.equal(calls[1][1].body,undefined);
  assert.equal(calls[1][1].credentials,"omit");
  assert.equal(calls[1][1].redirect,"error");
});

test("create, list, upload, reindex and document endpoints match backend shape", async () => {
  const calls=[];
  const transport=async(path,init)=>{
    calls.push([path,init]);return new Response(JSON.stringify({id:"doc-1"}));
  };
  await request(routes.kbs,{method:"POST",json:{name:"Fictional Handbook"}},"fake",transport);
  await request(routes.documents("kb-1"),{},"fake",transport);
  const form=new FormData();form.append("file",new Blob(["fictional text"]),"sample.md");
  await request(routes.documents("kb-1"),{method:"POST",form},"fake",transport);
  await request(routes.document("doc-1"),{},"fake",transport);
  await request(routes.reindex("doc-1"),{method:"POST"},"fake",transport);
  assert.deepEqual(calls.map(([path,init])=>[path,init.method]),[
    ["/api/kbs","POST"],["/api/kbs/kb-1/documents","GET"],["/api/kbs/kb-1/documents","POST"],
    ["/api/documents/doc-1","GET"],["/api/documents/doc-1/reindex","POST"]
  ]);
  assert.deepEqual(JSON.parse(calls[0][1].body),{name:"Fictional Handbook"});
  assert.equal(calls[2][1].body.get("file").name,"sample.md");
  assert.equal(calls[2][1].headers.get("Content-Type"),null);
  assert.equal(routes.document("foreign/tenant"),"/api/documents/foreign%2Ftenant");
});

test("SSE incremental CRLF/UTF8 parsing, ask and one-based resume contract", async () => {
  const frames=[
    'event: route\r\ndata: {"intent":{}}\r\n\r\n',
    'event: await_confirm\r\ndata: {"rewrite_candidates":[{"text":"退货期限"}]}\r\n\r\n'
  ];
  const captured=[];
  const transport=async(path,init)=>{
    captured.push([path,init]);const bytes=new TextEncoder().encode(frames.join(""));
    return new Response(new ReadableStream({start(c){for(const b of bytes)c.enqueue(Uint8Array.of(b));c.close();}}),
      {headers:{"Content-Type":"text/event-stream; charset=utf-8"}});
  };
  const response=await request(routes.ask,{method:"POST",json:{query:"退货",thread_id:"abc",kb_id:"kb-1"},
    stream:true},"fake",transport);
  const received=[];await readEvents(response,frame=>received.push(frame));
  assert.equal(received[0].event,"route");
  assert.equal(received[1].data.rewrite_candidates[0].text,"退货期限");
  assert.equal(captured[0][0],"/api/ask");
  assert.deepEqual(JSON.parse(captured[0][1].body),{query:"退货",thread_id:"abc",kb_id:"kb-1"});
  await request(routes.resume("abc"),{method:"POST",json:resumeBody("1","", "kb-1"),stream:true},
    "fake",transport);
  assert.equal(captured[1][0],"/api/threads/abc/resume");
  assert.deepEqual(JSON.parse(captured[1][1].body),{choice:1,edited:"",kb_id:"kb-1"});
  assert.equal(parseFrame('event: done\ndata: {"final_status":"refused","citations":[]}').data.final_status,"refused");
  assert.equal(parseFrame('event: citations\ndata: {"citations":[{"doc_id":"doc-1","chunk_id":"c1","page_no":2}]}').data.citations[0].page_no,2);
  assert.equal(parseFrame(": ping"),null);
});

test("rejects unsafe targets, generic errors and malformed/incomplete SSE", async () => {
  for(const target of ["https://evil.invalid/api/x","//evil.invalid","/elsewhere","/api/\\evil"]) {
    await assert.rejects(request(target,{},"fake",()=>{throw Error("must not call");}),/非法接口/);
  }
  for(const code of [401,403,404,413,429,500]) {
    await assert.rejects(request(routes.kbs,{},"fake",async()=>new Response("private exception",{status:code})),
      error=>error.status===code&&!error.message.includes("private exception"));
  }
  await assert.rejects(request(routes.ask,{stream:true},"fake",async()=>new Response("wrong")),
    /未返回事件流/);
  const response=new Response('event: done\ndata: {"answer":"partial"}');
  await assert.rejects(readEvents(response,()=>{}),/未完整接收/);
});

test("degraded events and final reasons map to safe user-facing messages",()=>{
  const frame=parseFrame('event: degraded\ndata: {"degraded":["dense 路降级:private-host credential-SECRET","精排跳过:inner-detail"]}');
  assert.deepEqual(safeDegradedReasons(frame.data.degraded),[
    "语义向量检索暂不可用","融合精排暂不可用"
  ]);
  const done=parseFrame('event: done\ndata: {"final_status":"answered","degraded":["unexpected:private-host","图谱路降级:secret","graph 路降级:secret"]}');
  const result=safeDegradedReasons(done.data.degraded);
  assert.deepEqual(result,["部分问答能力暂不可用","图谱检索暂不可用"]);
  assert(!result.join().includes("secret"));
  assert(!result.join().includes("private-host"));
  assert.deepEqual(safeDegradedReasons(null),[]);
});
