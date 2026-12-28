'use strict';
const $ = id => document.getElementById(id);
let state = null, selected = null, logType = 'output', posting = false;
const labels = {training:'Training',preparing:'Preparing',starting:'Starting',completed:'Completed',failed:'Failed',interrupted:'Stopped'};
function duration(value){if(value==null)return '—'; const m=Math.ceil(value/60); return m<60?`${m} min`:`${Math.floor(m/60)}h ${m%60}m`;}
function percent(value){return Number.isFinite(value)?`${(value*100).toFixed(1)}%`:'—';}
function notice(message,error=false){$('notice').hidden=!message;$('notice').textContent=message;$('notice').classList.toggle('error',error);}
function node(tag,text,className){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(className)e.className=className;return e;}
function configDetails(){const cfg=state?.configs.find(c=>c.id===$('config').value);$('config-detail').textContent=cfg?`${cfg.images.toLocaleString()} training images · starts from ${cfg.checkpoint}`:'';$('research').hidden=!cfg?.research_only;}
function render(){
  const runs=state.runs, run=runs.find(r=>r.id===selected)||runs[0];
  if(run)selected=run.id;
  const previous=$('config').value;
  const ready=state.configs.filter(c=>c.ready);
  if([...$('config').options].map(o=>o.value).join()!==ready.map(c=>c.id).join()){
    $('config').replaceChildren(...ready.map(c=>{const o=node('option',c.name);o.value=c.id;return o;}));
    if(ready.some(c=>c.id===previous))$('config').value=previous;
  }
  configDetails();
  $('start-button').disabled=state.busy||posting||!ready.length;
  $('start-button').firstChild.textContent=posting?'Starting… ':state.busy?'Training in progress ':'Start training ';
  $('start-note').textContent=state.busy?'A run is active. You can start another after it finishes.':'Runs on this PC. Keep it awake while training. Each new run preserves the previous results.';
  const gpu=state.gpu;
  $('gpu').replaceChildren(node('span','COMPUTE','eyebrow'),node('p',gpu.name||'GPU reading unavailable'));
  if(gpu.name){$('gpu').append(node('small',`${gpu.utilization}% busy · ${(gpu.used_mb/1024).toFixed(1)} / ${(gpu.total_mb/1024).toFixed(0)} GB`)); const meter=node('div',null,'gpu-meter'),fill=node('span');fill.style.width=`${gpu.utilization}%`;meter.append(fill);$('gpu').append(meter);}
  $('history').replaceChildren(...runs.map(r=>{const b=node('button',null,'run-item'+(r.id===selected?' active':''));b.type='button';b.append(node('strong',r.name),node('small',`${labels[r.status]||r.status} · ${r.images.toLocaleString()} images · ${r.epochs} epochs`));b.onclick=()=>{selected=r.id;render();};return b;}));
  $('run-count').textContent=`${runs.length} RUNS`;
  if(!run){$('run-name').textContent='Ready for your first run';$('chart').textContent='Start training to see validation results here.';return;}
  $('run-name').textContent=run.name;
  $('run-status').textContent=labels[run.status]||run.status;$('run-status').className='badge '+run.status;
  $('percentage').textContent=`${Math.floor(run.progress*100)}%`;
  $('epoch').textContent=run.status==='completed'?`${run.epochs} epochs completed`:`Epoch ${run.epoch} of ${run.epochs}`;
  $('timing').textContent=`${duration(run.elapsed_seconds)} elapsed${run.eta_seconds!=null?' · about '+duration(run.eta_seconds)+' remaining':''}`;
  $('progress-fill').style.width=`${run.progress*100}%`;$('progress').setAttribute('aria-valuenow',Math.floor(run.progress*100));
  $('step-count').textContent=`${run.steps.toLocaleString()} / ${run.total_steps.toLocaleString()} logged training steps`;
  $('image-count').textContent=`${run.images.toLocaleString()} images`;
  const validation=run.metrics.validation.at(-1)||{};
  $('precision').textContent=percent(validation['val/precision']);$('recall').textContent=percent(validation['val/recall']);$('map').textContent=percent(validation['val/mAP_50_95']);
  $('metric-note').textContent=run.metrics.validation.length?`Latest full validation: epoch ${Math.round(validation.epoch)+1}. These scores do not establish improvement over the previous model.`:'Scores appear after a full validation pass. Startup sanity checks are excluded.';
  drawChart(run.metrics.validation,run.epochs);
  $('checkpoints').replaceChildren(...run.checkpoints.map(c=>{const d=node('div',null,'checkpoint-file');d.append(node('div',c.name),node('span',`${c.mb.toFixed(0)} MB · saved`));return d;}));
  if(!run.checkpoints.length)$('checkpoints').textContent='First checkpoint appears after epoch 1.';
  const log=$('log'),atBottom=log.scrollTop+log.clientHeight>=log.scrollHeight-30;
  const text=run.logs[logType]||'No output yet. Dataset verification runs before training.';
  if(log.textContent!==text){log.textContent=text;if(atBottom)log.scrollTop=log.scrollHeight;}
}
function drawChart(rows,epochs){
  const host=$('chart');host.replaceChildren();
  if(!rows.length){host.textContent='Validation scores appear after epoch 1.';return;}
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 600 180');
  function add(tag,attrs,text){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text!=null)e.textContent=text;svg.append(e);return e;}
  for(const v of [0,.5,1]){const y=145-v*125;add('line',{x1:35,y1:y,x2:580,y2:y});add('text',{x:0,y:y+3},`${v*100}%`);}
  const x=epoch=>epochs===1?307:50+epoch*510/Math.max(1,epochs-1);
  for(let i=0;i<epochs;i++)add('text',{x:x(i),y:172,'text-anchor':'middle'},`E${i+1}`);
  for(const [key,color] of [['val/precision','#79bce0'],['val/recall','#e6b66e'],['val/mAP_50_95','#83c6ad']]){
    const points=rows.filter(r=>Number.isFinite(r[key]));add('polyline',{points:points.map(r=>`${x(r.epoch)},${145-r[key]*125}`).join(' '),fill:'none',stroke:color,'stroke-width':2});
    for(const r of points){const c=add('circle',{cx:x(r.epoch),cy:145-r[key]*125,r:4,fill:color});const title=document.createElementNS(ns,'title');title.textContent=`Epoch ${r.epoch+1}: ${percent(r[key])}`;c.append(title);}
  }
  host.append(svg);
}
async function refresh(){try{const response=await fetch('/api/status');const next=await response.json();if(!response.ok)throw Error(next.error);state=next;$('connection').textContent='● Live · '+new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});render();}catch(error){$('connection').textContent='Disconnected · retrying';notice('Dashboard connection lost: '+error.message,true);}finally{setTimeout(refresh,4000);}}
$('config').onchange=()=>{const cfg=state.configs.find(c=>c.id===$('config').value);$('epochs').value=cfg?.epochs||2;configDetails();};
$('start-form').onsubmit=async event=>{event.preventDefault();if(posting||state?.busy)return;posting=true;render();try{const response=await fetch('/api/start',{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':state.token},body:JSON.stringify({config_id:$('config').value,epochs:Number($('epochs').value)})});const result=await response.json();if(!response.ok)throw Error(result.error);selected=result.id;notice(result.message);state.busy=true;}catch(error){notice(error.message,true);}finally{posting=false;render();}};
$('output-tab').onclick=()=>{logType='output';$('output-tab').classList.add('selected');$('errors-tab').classList.remove('selected');render();};
$('errors-tab').onclick=()=>{logType='errors';$('errors-tab').classList.add('selected');$('output-tab').classList.remove('selected');render();};
refresh();
