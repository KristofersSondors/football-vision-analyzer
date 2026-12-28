"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("frame"), ctx = canvas.getContext("2d");
let session, token, index = 0, image = null, draft = null, down = null, moment = null;
let loading = false, busy = false, playing = false, requestId = 0;
const statuses = {select_required:"Select the active ball to begin",lost:"Lost — select the ball again",manual_selection:"Selected by you",assistant_selection:"AI draft selection — please verify",tracked:"Following the selected target",temporarily_missing:"Temporarily missing — no guessed position"};
function message(text, error=false){$("message").textContent=text;$("message").classList.toggle("error",error);}
function time(frame){return (frame/session.fps).toFixed(2)+" s";}
function controls(){
  const ready=!!session&&!loading&&!busy&&!playing;
  $("select").disabled=!ready||!draft;$("clear").disabled=!ready||!draft;
  $("lost").disabled=!ready;$("remove").disabled=!ready||!session?.state.events[String(index)];
  $("export").disabled=!ready||!Object.values(session?.state.events||{}).some(x=>x.action==="select");
  for(const id of ["okay","needsLabel","uncertain"]) $(id).disabled=!ready||!moment||!!draft;
  for(const id of ["previous","next","backSecond","nextSecond","timeline"]) $(id).disabled=!session||loading||busy;
  $("reload").disabled=busy;$("play").disabled=!session||busy||(loading&&!playing);
}
function paint(){
  if(!image||!session)return;
  ctx.drawImage(image,0,0,canvas.width,canvas.height);
  function box(b,color,label){ctx.strokeStyle=color;ctx.lineWidth=Math.max(2,canvas.width/640);ctx.strokeRect(...b);ctx.fillStyle=color;ctx.font=`${Math.max(14,canvas.width/90)}px sans-serif`;ctx.fillText(label,b[0],Math.max(18,b[1]-6));}
  const frame=session.frames[index/session.stride];
  frame.candidates.forEach((x,i)=>{const b=x.bbox;box([b.x1,b.y1,b.x2-b.x1,b.y2-b.y1],"#f0b34b",`C${i+1}`);});
  frame.guided.forEach(x=>{const b=x.bbox;box([b.x1,b.y1,b.x2-b.x1,b.y2-b.y1],"#f04e98",x.detection_id.startsWith("assistant-active-")?"AI DRAFT":"ACTIVE");});
  if(draft)box(draft,"#48aef2","UNSAVED");
}
async function go(next, allowDiscard=false){
  if(!session||busy)return false;
  if(draft&&!allowDiscard&&!confirm("Discard this unsaved ball selection?")){$("timeline").value=index/session.stride;return false;}
  const target=Math.max(0,Math.min(session.count-1,Math.round(next/session.stride)))*session.stride;
  const ticket=++requestId;loading=true;draft=null;down=null;controls();
  try{
    const nextImage=new Image();nextImage.src=`/api/frames/${target}`;await nextImage.decode();
    if(ticket!==requestId)return false;
    index=target;image=nextImage;canvas.width=session.width;canvas.height=session.height;
    $("timeline").value=index/session.stride;$("frameLabel").textContent=`SOURCE FRAME #${index}`;
    $("time").textContent=`${time(index)} / ${time((session.count-1)*session.stride)}`;
    $("trackStatus").textContent=statuses[session.frames[index/session.stride].status];
    loading=false;paint();controls();return true;
  }catch(e){if(ticket===requestId){image=null;ctx.clearRect(0,0,canvas.width,canvas.height);message("Frame could not load. Reload the session before selecting a ball.",true);loading=true;controls();}return false;}
}
function queue(){
  const root=$("queue");root.replaceChildren();let pending=0;
  for(const item of session.queue){
    const decision=session.state.reviews[item.id];if(!decision)pending++;
    if($("pendingOnly").checked&&decision)continue;
    const b=document.createElement("button");b.className="queue-item"+(moment?.id===item.id?" selected":"")+(decision?" reviewed":"");
    b.textContent=item.reason;const small=document.createElement("small");small.textContent=`${time(item.start)} — ${time(item.end)}${decision?" · "+decision.replaceAll("_"," "):""}`;b.append(small);
    b.onclick=async()=>{stop();if(await go(item.start)){moment=item;$("moment").textContent=`${item.reason} · ${time(item.start)}–${time(item.end)}. Inspect nearby frames before deciding.`;queue();controls();}};root.append(b);
  }
  $("progress").textContent=`${pending} pending`;$("queueEmpty").hidden=root.children.length!==0;
}
function applySession(value){session=value;if(value.token)token=value.token;$("saved").textContent=`Saved revision ${session.state.revision}`;$("timeline").max=session.count-1;$("previewNote").textContent=session.preview_note;$("controlsPath").textContent=`Tracking controls: ${session.controls_path}`;queue();controls();}
async function load(){stop();if(draft&&!confirm("Discard this unsaved selection and reload?"))return;try{const r=await fetch("/api/session");const value=await r.json();if(!r.ok)throw Error(value.error);applySession(value);await go(index,true);message(`${session.name} · Your training annotations are untouched.`);}catch(e){message(e.message,true);}}
async function save(payload){
  if(busy||loading)return;stop();busy=true;controls();let advance=false;
  try{const r=await fetch("/api/control",{method:"POST",headers:{"Content-Type":"application/json","X-Review-Token":token},body:JSON.stringify({...payload,revision:session.state.revision})});const value=await r.json();if(!r.ok)throw Error(value.error);draft=null;applySession(value);advance=payload.type==="review";message("Saved. Guided preview updated; training labels were not changed.");}
  catch(e){message(e.message,true);}finally{busy=false;if(advance){moment=session.queue.find(x=>!session.state.reviews[x.id])||null;if(moment){await go(moment.start,true);$("moment").textContent=`${moment.reason} · ${time(moment.start)}–${time(moment.end)}. Inspect nearby frames before deciding.`;}else{$("moment").textContent="All queued moments reviewed. Saved decisions are not training labels.";}queue();}if(session){$("trackStatus").textContent=statuses[session.frames[index/session.stride].status];paint();}controls();}
}
function point(e){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(session.width,(e.clientX-r.left)*session.width/r.width)),Math.max(0,Math.min(session.height,(e.clientY-r.top)*session.height/r.height))];}
canvas.onpointerdown=e=>{if(!session||loading||busy||playing)return;down=point(e);canvas.setPointerCapture(e.pointerId);};
canvas.onpointermove=e=>{if(!down)return;const p=point(e);draft=[Math.min(p[0],down[0]),Math.min(p[1],down[1]),Math.abs(p[0]-down[0]),Math.abs(p[1]-down[1])];paint();};
canvas.onpointerup=e=>{if(!down)return;const p=point(e);if(Math.hypot(p[0]-down[0],p[1]-down[1])<4){
  const nearby=session.frames[index/session.stride].candidates.map(x=>x.bbox).find(b=>p[0]>=b.x1-3&&p[0]<=b.x2+3&&p[1]>=b.y1-3&&p[1]<=b.y2+3);
  if(nearby)draft=[nearby.x1,nearby.y1,nearby.x2-nearby.x1,nearby.y2-nearby.y1];else{const size=Math.max(2,Math.min(100,Number($("boxSize").value)||14));const x=Math.max(0,Math.min(session.width-size,p[0]-size/2)),y=Math.max(0,Math.min(session.height-size,p[1]-size/2));draft=[x,y,Math.min(size,session.width-x),Math.min(size,session.height-y)];}
}down=null;paint();controls();};
canvas.onpointercancel=()=>{down=null;draft=null;paint();controls();};
$("select").onclick=()=>save({type:"event",frame:index,action:"select",bbox:draft});
$("lost").onclick=()=>save({type:"event",frame:index,action:"lost",bbox:null});
$("remove").onclick=()=>save({type:"event",frame:index,action:"remove"});
$("clear").onclick=()=>{draft=null;paint();controls();};
for(const [id,delta] of [["previous",-1],["next",1]])$(id).onclick=()=>{stop();go(index+delta*session.stride);};
$("backSecond").onclick=()=>{stop();go(index-session.fps);};$("nextSecond").onclick=()=>{stop();go(index+session.fps);};
$("timeline").onchange=()=>{stop();go(Number($("timeline").value)*session.stride);};
function stop(){playing=false;$("play").textContent="Play context · 8 fps";controls();}
$("play").onclick=async()=>{if(playing){stop();return;}if(!session||busy||loading)return;if(draft){message("Save or cancel your selection before playing.",true);return;}playing=true;$("play").textContent="Pause";controls();const end=Math.min((session.count-1)*session.stride,(moment?.end??index)+session.fps*2);while(playing&&index<end){const ok=await go(index+Math.max(session.stride,Math.round(session.fps/8/session.stride)*session.stride),true);if(!ok)break;await new Promise(r=>setTimeout(r,125));}stop();};
for(const [id,decision] of [["okay","okay"],["needsLabel","needs_label"],["uncertain","uncertain"]])$(id).onclick=()=>save({type:"review",id:moment.id,decision});
$("pendingOnly").onchange=queue;$("reload").onclick=load;
$("export").onclick=async()=>{if(draft){message("Save or cancel the pending selection before exporting.",true);return;}stop();busy=true;controls();message("Saving guided video and controls. This uses saved candidates, not new model inference…");try{const r=await fetch("/api/export",{method:"POST",headers:{"Content-Type":"application/json","X-Review-Token":token},body:JSON.stringify({revision:session.state.revision})});const value=await r.json();if(!r.ok)throw Error(value.error);message(`${value.message} Folder: ${value.output}`);}catch(e){message(e.message,true);}finally{busy=false;controls();}};
document.addEventListener("keydown",e=>{if(["INPUT","TEXTAREA"].includes(e.target.tagName))return;if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();stop();go(index+(e.key==="ArrowRight"?1:-1)*session.stride);}if(e.key==="Escape"){stop();draft=null;paint();controls();}});
window.addEventListener("beforeunload",e=>{if(draft){e.preventDefault();e.returnValue="";}});
controls();load();
