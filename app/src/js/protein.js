;
(()=>{
const root=app.querySelector('#cf-predict-prot'), $=s=>root.querySelector(s), el=id=>$('#cp-'+id)
const structures=JSON.parse(el('coords').textContent)
const plate=el('ball'),stage=el('stage')
const design={stock:'#f6f6f3',texture:8,typography:'serif',finish:'stipple'}
const poses=[[.55,.24,-.34],[-.38,.12,-.21],[.2,.16,-.23]]
const defaultAA=[29,10,12]
const amino={
 A:['Ala','Alanine','알라닌'],R:['Arg','Arginine','아르기닌'],N:['Asn','Asparagine','아스파라긴'],D:['Asp','Aspartic acid','아스파트산'],C:['Cys','Cysteine','시스테인'],E:['Glu','Glutamic acid','글루탐산'],Q:['Gln','Glutamine','글루타민'],G:['Gly','Glycine','글리신'],H:['His','Histidine','히스티딘'],I:['Ile','Isoleucine','이소류신'],L:['Leu','Leucine','류신'],K:['Lys','Lysine','라이신'],M:['Met','Methionine','메티오닌'],F:['Phe','Phenylalanine','페닐알라닌'],P:['Pro','Proline','프롤린'],S:['Ser','Serine','세린'],T:['Thr','Threonine','트레오닌'],W:['Trp','Tryptophan','트립토판'],Y:['Tyr','Tyrosine','티로신'],V:['Val','Valine','발린']}
const initial={mol:0,fullResults:false,input:'xyz',mode:'ribbon',panes:'both',zoom:1,ko:true,rot:poses[0],sel:defaultAA[0],group:'all',source:'',page:0,q:'',open:null}
let state={...initial},drag=null,proj=null,lastHover=null,records=[],pages=1,loaded=false,raf=0
const trans=(en,ko)=>state.ko?ko:en
const n=x=>Number(x).toLocaleString('en-US')
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const number=(x,d=3)=>x==null?'—':(x!==0&&(Math.abs(x)<10**-d||Math.abs(x)>99999)?x.toExponential(2):x.toFixed(d)).replace('-','−')
const path=(d,w=16)=>'<svg aria-hidden="true" width="'+w+'" height="'+w+'" viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="'+d+'"/></svg>'
const add=path('M3 10h14M10 3v14',14),sub=path('M3 10h14',14)
el('emblem').innerHTML=Array.from({length:12},(_,i)=>'<ellipse cx="20" cy="20" rx="18.9" ry="7.1" transform="rotate('+15*i+' 20 20)"/>').join('')
el('out').innerHTML=sub;el('in').innerHTML=add;el('reset').innerHTML=path('M3.2 8a7 7 0 1 1 .9 6M3 3v5h5')
function grain(){
 const c=$('.grain'),w=Math.round(c.clientWidth),h=Math.round(c.clientHeight)
 if(!w||!h||c.width===w&&c.height===h)return
 c.width=w;c.height=h
 const g=c.getContext('2d'),im=g.createImageData(w,h)
 let seed=752010
 const rnd=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
 for(let i=0;i<im.data.length;i+=4){
 const a=Math.round(255-132*(rnd()**2)-29*rnd())
 im.data[i]=a;im.data[i+1]=a;im.data[i+2]=a;im.data[i+3]=255
 }
 g.putImageData(im,0,0)
 g.beginPath()
 for(let i=0;i<w*h/125;i++){let x=rnd()*w,y=rnd()*h;g.moveTo(x,y);g.quadraticCurveTo(x+rnd()*4,y+rnd()*2-1,x+rnd()*9-4,y+rnd()*5-2)}
 g.lineWidth=.55;g.strokeStyle='rgba(32,29,24,.42)';g.stroke()
}
function styleSheet(){
 root.dataset.type=design.typography
 root.style.setProperty('--stock',design.stock)
 $('.grain').style.opacity=design.texture/100
 root.style.setProperty('--title',design.typography==='serif'?'"Newsreader","Times New Roman",serif':'"Inter","Helvetica Neue",Arial,sans-serif')
 paint()
}

function arrows(key,i,l){
 const btn=(dir,name,shape,off)=>'<button data-'+key+'="'+dir+'" aria-label="'+name+'" '+(off?'disabled':'')+'>'+path(shape,17)+'</button>'
 return btn(-1,trans('Previous','이전'),'M17 10H2m6-6-6 6 6 6',key==='page'&&!i)+'<span>'+String(i+1).padStart(2,'0')+' / '+String(l).padStart(2,'0')+'</span>'+btn(1,trans('Next','다음'),'M3 10h15m-6-6 6 6-6 6',key==='page'&&i+1>=l)
}
const vadd=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]]
const diff=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]]
const times=(a,s)=>[a[0]*s,a[1]*s,a[2]*s]
const unit=a=>times(a,1/(Math.hypot(...a)||1))
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
const cross=(u,v)=>[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
const perp=(v,t)=>unit(diff(v,times(t,dot(v,t))))
const lerp=(a,b,q)=>vadd(a,times(diff(b,a),q))
const clamp=(n,u=0,v=1)=>Math.min(v,Math.max(u,n))
const pAt=(pts,i)=>pts[clamp(i,0,pts.length-1)]
function curve(pts,q){
 const k=Math.floor(q),s=q-k,p0=pAt(pts,k-1),p1=pAt(pts,k),p2=pAt(pts,k+1),p3=pAt(pts,k+2)
 return vadd(lerp(p1,p2,s*s*(3-2*s)),vadd(times(diff(p2,p0),.5*s*(1-s)**2),times(diff(p3,p1),.5*s*s*(s-1))))
}
for(const p of structures){
 p.ca=p.coor.map(t=>t.slice(0,3))
 p.segs=p.ca.map((_,i)=>p.ss.find(([a,b])=>i+1>=a&&i+1<=b)||null)
 p.mesh={}
}
function drawMarks(){
 const cross='<path d="M14 13h10m-5-5v10m277-5h10m-5-5v10M14 172h10m-5-5v10m277-5h10m-5-5v10" stroke="#777" stroke-width=".8"/>'
 const ribbon=[]
 for(let k=0;k<=24;k++){
  const s=k/24
  const point=(a,b)=>Number((a+(b-a)*s).toFixed(2))
  const d=['M',point(54,70),point(110,132),'C',point(89,95),point(43,84),point(112,132),point(20,53),point(152,167),point(66,76),'S',point(224,233),point(145,120),point(273,248),point(57,39),'C',point(245,262),point(133,120),point(192,197),point(174,169),point(154,143),point(126,114),'S',point(85,105),point(46,52),point(54,70),point(110,132)].join(' ')
  ribbon.push('<path d="'+d+'" stroke="'+(k%6===0?'#232323':'#565656')+'" stroke-width="'+(k%6===0?1.12:.63)+'"/>')
 }
 el('fold-mark').innerHTML=cross+'<g transform="rotate(-12 160 92)">'+ribbon.join('')+'</g>'
 const ticks=[]
 for(let row=0;row<4;row++){
  for(let i=0;i<(row===3?18:32);i++){
   const y=row*34+32,x=48+7.18*i,h=5+17*Math.abs(Math.cos(i*.37+row*.8)*Math.sin(i*.19+1.2*row+1))
   ticks.push('<path d="M'+x+' '+(y+21-h)+'v'+h+'" stroke="'+((i+row)%11===0?'#898989':'#252525')+'" stroke-width="'+(i%5?2.4:3.8)+'"/>')
  }
 }
 el('sequence-mark').innerHTML=cross+ticks.join('')
}
drawMarks()
const textInput=el('input')
const isXYZ=()=>state.input==='xyz'
const samples=structures.map(p=>{
 const rows=p.ca.map(v=>v.map(x=>x.toFixed(3)))
 const widths=rows[0].map((_,i)=>Math.max(...rows.map(r=>r[i].length)))
 return rows.map(r=>r.map((value,i)=>value.padStart(widths[i])).join('  ')).join(String.fromCharCode(10))
})
// Each protein tab owns its input, example and viewer. The two panels within that tab refer to the same record.
const paired=(index,fields={},mode='seq')=>({kind:'pair',index,...(mode==='xyz'?{xyz:samples[index]}:{seq:structures[index].seq}),...fields,dirty:false,custom:null,error:'',note:''})
const draft=(kind,text='')=>({kind,text,index:0,dirty:true,custom:null,error:'',note:'',attempted:false})
let protein=paired(0)
const proteinTabs={seq:null,xyz:null}
const current=()=>protein
const savedIndex=d=>d.kind==='pair'?d.index:null
const pairedNow=()=>protein.kind==='pair'
const inputValue=()=>pairedNow()?protein[state.input]:protein.text
const hasStructure=()=>pairedNow()?isXYZ()||state.panes==='both':protein.kind==='xyz'&&!protein.dirty
// A reference preview is a separate display state, never a prediction.
const sequenceForDisplay=()=>{
 const job=protein.inverse
 if(!isXYZ()||!hasStructure()||!job||job.input!==inputValue())return ''
 if(job.status==='preview'&&pairedNow()&&job.example===protein.index)return structures[protein.index].seq
 return job.status==='ready'?job.sequence:''
}
const hasMap=()=>isXYZ()?!!sequenceForDisplay():pairedNow()||protein.kind==='seq'
const displayingReference=()=>!isXYZ()&&pairedNow()&&state.panes==='both'
const sampleTag=i=>trans('Example ','예시 ')+String(i+1).padStart(2,'0')
const current3D=()=>protein.custom||structures[state.mol]
function resetPose(){
 state.mol=protein.index;state.rot=poses[state.mol];state.zoom=1
 state.sel=pairedNow()?defaultAA[state.mol]:0
 state.mode=protein.kind==='xyz'?'trace':'ribbon';state.open=null
 state.panes=isXYZ()?'xyz':'both'
 lastHover=null;proj=null;drag=null
}
function tabRecord(mode,record){
 const fallback=mode==='xyz'?1:0
 const sample=record?.sample!==false
 const i=sample&&Number.isInteger(record?.mol)&&structures[record.mol]?record.mol:fallback
 const s={...initial,mol:i,input:mode,sel:defaultAA[i],rot:[...poses[i]]}
 if(record&&sample){
  if(Number.isInteger(record.sel))s.sel=clamp(record.sel,0,structures[i].ca.length-1)
  if(Array.isArray(record.rot)&&record.rot.length===3&&record.rot.every(Number.isFinite))s.rot=record.rot.slice()
  if(Number.isFinite(record.zoom))s.zoom=clamp(record.zoom,.6,1.8)
  if(record.mode==='trace')s.mode='trace'
  if(record.panes===mode)s.panes=mode
  s.fullResults=mode==='seq'&&record.fullResults===true
  if(Object.hasOwn(groupLabels(),record.group))s.group=record.group
  if(Number.isInteger(record.page)&&record.page>=0)s.page=record.page
  if(typeof record.q==='string')s.q=record.q.slice(0,150)
  if(typeof record.source==='string')s.source=record.source.slice(0,130)
  if(Number.isInteger(record.open))s.open=record.open
 }
 if(mode==='xyz')s.panes='xyz'
 if(!sample){s.sel=0;s.mol=0;s.mode=mode==='xyz'?'trace':'ribbon'}
 return {state:s,protein:sample?paired(i,{},mode):draft(mode),scrollTop:0,scrollLeft:0}
}
function tabSnapshot(mode){
 const active=state.input===mode
 const tab=proteinTabs[mode]
 if(!tab)return null
 const {ko,...view}=active?state:tab.state
 return {...view,sample:(active?protein:tab.protein).kind==='pair'}
}
function activateTab(mode,ko){
 const tab=proteinTabs[mode]
 state=tab.state;protein=tab.protein;state.ko=ko
 proj=null;drag=null;lastHover=null;startAt=-1;mapped=''
 render()
 textInput.scrollTop=tab.scrollTop;textInput.scrollLeft=tab.scrollLeft
}
function switchInput(mode,ko){
 proteinTabs[state.input]={state,protein,scrollTop:textInput.scrollTop,scrollLeft:textInput.scrollLeft}
 activateTab(mode,ko)
}
function parseSequence(input){
 const lines=input.trim().split(/\r?\n/).map(s=>s.trim())
 if(lines[0]?.startsWith('>'))lines.shift()
 if(lines.some(x=>x.startsWith('>')))throw Error(trans('Enter one FASTA record.','FASTA 서열은 하나씩 입력해 주세요.'))
 const seq=lines.join('').replace(/\s/g,'').toUpperCase()
 if(!seq||!/^[ACDEFGHIKLMNPQRSTVWYXBZJUO]+$/.test(seq))throw Error(trans('Check the amino acid sequence.','아미노산 한 글자 기호 또는 FASTA 형식으로 입력해 주세요.'))
 return seq
}
function parsePositions(input){
 const rows=input.trim().split(/\r?\n/)
 const pdb=rows.some(s=>/^ATOM  /.test(s))
 const pts=[],chains=new Set(),seen=new Set()
 for(const line of rows){
  if(!line.trim()||line.trim().startsWith('#'))continue
  let xyz
  if(pdb){
   if(/^ENDMDL/.test(line))break
   if(!/^ATOM  /.test(line)||line.slice(12,16).trim()!=='CA'||![' ','A'].includes(line[16]))continue
   chains.add(line[21])
   if(chains.size>1)throw Error(trans('Use a single protein chain in this preview.','이 시안에서는 PDB 사슬 하나만 입력해 주세요.'))
   const key=line.slice(21,27)
   if(seen.has(key))continue
   seen.add(key)
   xyz=[30,38,46].map(k=>line.slice(k,k+8).trim())
  }else xyz=line.trim().split(/[,\s]+/)
  if(xyz.length!==3||xyz.some(a=>!/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$/.test(a)||!Number.isFinite(Number(a))||Math.abs(Number(a))>1000000)){
    throw Error(trans('Use PDB ATOM records or three numbers per line.','PDB의 ATOM 레코드 또는 한 줄에 X, Y, Z 세 값을 입력해 주세요.'))
  }
  pts.push(xyz.map(Number))
  if(pts.length>1500)throw Error(trans('This preview displays up to 1,500 Cα points.','이 시안에서는 Cα 좌표 1,500개까지 볼 수 있습니다.'))
 }
 if(pts.length<2||!pts.some(v=>Math.hypot(...diff(v,pts[0]))>.0001))throw Error(trans('At least two distinct Cα coordinates are required.','서로 다른 Cα 좌표가 두 개 이상 필요합니다.'))
 return {ca:pts,coor:pts,segs:pts.map(()=>null),mesh:{},pdb,chain:[...chains][0]||''}
}
function submitInput(show=true){
 const d=current()
 if(!isXYZ()&&!d.dirty&&predictor.failed){predictor.clear();render();return}
 if(pairedNow()||!d.dirty||!d.text.trim())return
 d.note='';d.error=''
 try{
  let found=-1,custom=null
  if(d.kind==='xyz'){
   custom=parsePositions(d.text)
   if(!protFiles.row()&&!custom.pdb)found=structures.findIndex(p=>p.ca.length===custom.ca.length&&p.ca.every((v,i)=>v.every((x,j)=>x===custom.ca[i][j])))
  }else{
   const seq=parseSequence(d.text)
   found=structures.findIndex(s=>s.seq===seq)
   if(found<0)custom={length:seq.length,seq}
  }
  if(found>=0){
   const pos=state.sel
   changeMol(found,{[d.kind]:d.text})
   if(pos>0)state.sel=clamp(pos,0,structures[found].ca.length-1)
  }else{
   d.custom=custom;d.dirty=false;d.attempted=false
   state.mol=0;state.fullResults=false
   state.sel=clamp(state.sel,0,(custom.ca?.length||custom.length)-1)
  }
 }catch(e){d.error=e.message;d.dirty=true}
 if(show){render();save()}
}
function editProtein(){
 const old=current(),value=textInput.value
 if(value===inputValue())return
 protFiles.edit(value)
 const changed=!old.dirty||old.kind!==state.input
 protein=draft(state.input,value)
 resetPose();state.fullResults=false;render()
 if(changed)save()
}
// Only the example action can open a reference. A failed or unfinished model call never does.
const sequenceOutput=null
async function requestSequence(){
 if(!isXYZ()||protein.inverse?.status==='pending')return
 if(!pairedNow()&&protein.dirty)submitInput(false)
 if(!hasStructure()){
  render();save()
  if(protein.error)textInput.focus({preventScroll:true})
  return
 }
 const source=protein,job={input:inputValue(),status:'pending'}
 source.inverse=job
 render()
 try{
  if(!sequenceOutput){
   if(pairedNow()){
    job.example=source.index
    job.status='preview'
   }else job.status='unavailable'
   return
  }
  const result=await sequenceOutput(job.input)
  const seq=typeof result==='string'?parseSequence(result):''
  if(!seq||seq.length!==(source.custom||structures[source.index]).ca.length)throw Error()
  job.sequence=seq;job.status='ready'
 }catch{job.status='failed'}
 finally{
  if(isXYZ()&&protein===source&&source.inverse===job&&inputValue()===job.input){
   render();save()
   if(hasMap()&&!root.hidden&&!activeViewer){
    const pane=el('seq-out')
    pane.querySelector('.dismiss-ref').focus({preventScroll:true})
    if(root.clientWidth<680)el('seq-head').scrollIntoView({block:'nearest'})
    if(!matchMedia('(prefers-reduced-motion: reduce)').matches)
     el('map-area').animate([{opacity:.3,transform:'translateY(5px)'},{opacity:1,transform:'translateY(0)'}],{duration:180,easing:'ease-out'})
   }
  }
 }
}
el('inverse').onclick=requestSequence
el('fold').onclick=()=>{
 if(isXYZ())return
 if(!pairedNow()&&protein.dirty)submitInput(false)
 if(pairedNow())state.panes='both'
 else protein.attempted=!protein.dirty
 render();save()
 if(protein.error)textInput.focus({preventScroll:true})
 else if(pairedNow()){
  const pane=el('output-3d')
  pane.querySelector('.dismiss-ref').focus({preventScroll:true})
  if(root.clientWidth<680)pane.scrollIntoView({block:'nearest'})
 }
}
for(const close of root.querySelectorAll('.dismiss-ref'))close.onclick=()=>{
 if(isXYZ())delete protein.inverse
 else state.panes='seq'
 render();save()
 el(isXYZ()?'inverse':'fold').focus({preventScroll:true})
}
el('example').onchange=e=>{
 if(e.target.value==='')return
 protFiles.reset()
 changeMol(+e.target.value);render();save()
}
el('form').onsubmit=e=>e.preventDefault()
el('go').onclick=()=>submitInput()
textInput.onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();submitInput()}}
textInput.oninput=editProtein
const protFiles=attachFiles(el,()=>state.input,trans,path,(r,mode)=>{
 if(mode==='xyz')r.info=['','','',parsePositions(r.text).ca.length]
 else{
  const seq=parseSequence(r.text)
  r.info=['','',seq.length]
  const i=structures.findIndex(p=>p.seq===seq)
  if(i>=0)r.sample=i
 }
},r=>{
 protein=draft(state.input,r?.text||'')
 resetPose()
 Object.assign(state,{q:'',page:0,group:'all',source:'',fullResults:false})
 if(r&&!r.error)submitInput(false)
 textInput.scrollTop=textInput.scrollLeft=0
 render();save()
})
el('clear').onclick=()=>{protFiles.reset();textInput.value='';editProtein();textInput.focus()}
const residueClasses=[
 ['AVLIMFGPW','#24796c','Nonpolar','비극성'],
 ['STNCQY','#b88e46','Polar','극성'],
 ['KRH','#476da6','Basic','염기성'],
 ['DE','#b6533c','Acidic','산성'],
 ['XBZJUO','#777872','Other','기타']
]
const residuePalette=Object.fromEntries(residueClasses.flatMap(g=>Array.from(g[0],c=>[c,g])))
const classLabel=g=>g[state.ko?3:2]
const mapBox=el('map'),letters=el('letters'),scrub=el('scrub'),band=el('band')
let mapped='',columns=20,rowsShown=4,startAt=-1,bandWidth=0
function drawBand(){
 const w=band.clientWidth,scale=window.devicePixelRatio||1
 if(!mapped.length||!w)return
 band.width=Math.round(w*scale);band.height=Math.round(band.clientHeight*scale)
 const ctx=band.getContext('2d'),size=mapped.length,marks=Math.min(size,band.width)
 const gap=band.width/marks>4*scale?Math.max(1,Math.round(.8*scale)):0
 for(let i=0;i<marks;i++){
  const x=Math.round(i*band.width/marks),right=Math.round((i+1)*band.width/marks)
  const letter=mapped[Math.floor(i*size/marks)]
  ctx.fillStyle=residuePalette[letter][1]
  ctx.fillRect(x,0,right-x-(i===marks-1?0:gap),band.height)
 }
}
function drawLetters(i){
 startAt=Math.floor(i/(columns*rowsShown))*columns*rowsShown
 const end=Math.min(mapped.length,startAt+columns*rowsShown)
 letters.style.setProperty('--columns',columns)
 let html=''
 for(let j=startAt;j<end;j++){
  if((j-startAt)%columns===0)html+='<span class="ruler" aria-hidden="true">'+(j+1)+'</span>'
  const c=mapped[j],group=residuePalette[c],title=amino[c]?.[state.ko?2:1]||c
  html+='<button type="button" data-pos="'+j+'" aria-label="'+(j+1)+' · '+title+' · '+classLabel(group)+'" aria-pressed="false" style="--tone:'+group[1]+'">'+c+'</button>'
 }
 letters.innerHTML=html
 const paged=mapped.length>columns*rowsShown
 el('step').hidden=!paged
 if(paged){
  const step=el('step')
  if(!step.querySelector('[data-window]'))step.innerHTML=arrows('window',0,1)
  step.querySelector('span').textContent=(startAt+1)+'–'+end
  const [prev,next]=step.querySelectorAll('button')
  prev.disabled=startAt===0;next.disabled=end===mapped.length
  prev.setAttribute('aria-label',trans('Previous residues','앞 잔기 보기'))
  next.setAttribute('aria-label',trans('Next residues','다음 잔기 보기'))
 }
}
function chooseResidue(i,focus=false){
 if(!mapped||!hasMap())return
 i=clamp(i,0,mapped.length-1)
 const c=mapped[i],a=amino[c],g=residuePalette[c]
 state.sel=i
 lastHover=null
 if(hasStructure())showAA(i)
 else syncSequenceIndex(i)
 if(startAt<0||i<startAt||i>=startAt+columns*rowsShown)drawLetters(i)
 const before=letters.querySelector('[aria-pressed=true]'),now=letters.querySelector('[data-pos="'+i+'"]')
 if(before!==now){before?.setAttribute('aria-pressed','false');now.setAttribute('aria-pressed','true')}
 if(focus)now.focus({preventScroll:true})
 const title=a?a[state.ko?2:1]:trans('Other code','기타 기호')
 el('selected').innerHTML='<div class="picked-aa"><strong>'+(a?a[0]:c)+' '+n(i+1)+'</strong><span>'+title+'</span><span class="group"><i style="background:'+g[1]+'"></i>'+classLabel(g)+'</span></div><div class="coordnote"><span>'+trans('Sequence position','서열 내 위치')+'</span><span>'+n(i+1)+' / '+n(mapped.length)+'</span></div>'
 scrub.value=String(i+1)
 scrub.setAttribute('aria-valuetext',(i+1)+' · '+title+' · '+classLabel(g))
 el('hairline').style.left=(100*(i+.5)/mapped.length)+'%'
}
function layoutMap(){
 if(!hasMap()||!mapped||!mapBox.clientWidth)return
 const width=mapBox.clientWidth
 bandWidth=width
 const coarse=matchMedia('(pointer:coarse)').matches
 const pairedLayout=root.clientWidth>=680
 columns=coarse?(width>=484?10:width>=396?8:5):pairedLayout?(mapped.length<=50?10:width>=332?16:width>=265?12:10):width>=348?20:width>=280?16:10
 const maxRows=coarse?5:pairedLayout?6:columns===20?4:6
 const rowCount=Math.ceil(mapped.length/columns)
 rowsShown=Math.ceil(rowCount/Math.ceil(rowCount/maxRows))
 const digits=String(mapped.length).length
 letters.style.setProperty('--ruler',Math.max(2.1,digits*.64+.55)+'em')
 startAt=-1
 drawBand()
 chooseResidue(state.sel)
}
function renderMap(){
 const d=current()
 let issue=''
 try{mapped=isXYZ()?sequenceForDisplay():pairedNow()?structures[d.index].seq:parseSequence(d.text)}catch(e){mapped='';issue=e.message}
 mapBox.setAttribute('aria-label',trans('Sequence map','서열 지도'))
 scrub.setAttribute('aria-label',trans('Residue position','잔기 위치'))
 for(const item of ['strandwrap','scale','key','selected'])el(item).hidden=!mapped.length
 letters.classList.toggle('empty-map',!mapped)
 if(!mapped.length){
  el('step').hidden=true;el('selected').replaceChildren()
  letters.textContent=d.text.trim()?(d.error?'':issue):trans('Enter a sequence to see the residue map.','서열을 입력하면 잔기별로 표시됩니다.')
  return
 }
 scrub.max=String(mapped.length)
 const ticks=mapped.length===1?[1]:mapped.length<6?[1,mapped.length]:[1,Math.ceil(mapped.length/2),mapped.length]
 el('scale').innerHTML=ticks.map(t=>'<span>'+n(t)+'</span>').join('')
 el('key').innerHTML=residueClasses.filter((g,i)=>i<4||/[XBZJUO]/.test(mapped)).map(g=>'<span><i style="background:'+g[1]+'"></i>'+classLabel(g)+'</span>').join('')
 layoutMap()
}
scrub.oninput=()=>chooseResidue(Number(scrub.value)-1)
scrub.onchange=()=>save()
letters.onclick=e=>{
 const b=e.target.closest('[data-pos]')
 if(b){chooseResidue(+b.dataset.pos);save()}
}
letters.onkeydown=e=>{
 const delta={ArrowLeft:-1,ArrowRight:1,ArrowUp:-columns,ArrowDown:columns,Home:-mapped.length,End:mapped.length}[e.key]
 if(delta&&e.target.closest('[data-pos]')){e.preventDefault();chooseResidue(state.sel+delta,true);save()}
}
el('step').onclick=e=>{
 const btn=e.target.closest('[data-window]')
 if(!btn)return
 chooseResidue(startAt+Number(btn.dataset.window)*columns*rowsShown)
 save()
}
new ResizeObserver(()=>{if(mapBox.clientWidth!==bandWidth)layoutMap()}).observe(mapBox)
let catalogFailed=false
const predictor=inferenceClient('protein',root,el,trans,next=>{records=next},()=>{
 if(!isXYZ())render()
})
function inputForm(){
 const d=current(),xyz=isXYZ(),sample=savedIndex(d)!==null,ref=displayingReference()
 const p=structures[d.index],draw=hasStructure(),mode=state.input
 if(!xyz)predictor.update(d.dirty?'':sample?p.seq:d.custom?.seq,loaded?records:[])
 root.dataset.input=mode
 el('struct-head').textContent=trans('Protein structure','단백질 구조')
 el('name').textContent=trans('Sequence map','서열 지도')
 protFiles.update()
 examples(el('example'),structures.map(p=>'PDB '+p.pdb+' · '+(xyz?p.ca.length+trans(' points','개 좌표'):p.seq.length+' aa')),state.ko)
 el('label').textContent=xyz?trans('Structure coordinates','구조 좌표'):trans('Amino acid sequence','아미노산 서열')
 textInput.setAttribute('aria-label',xyz?trans('PDB or Cα coordinates in angstroms','PDB 또는 Cα 좌표 (Å)'):trans('Amino acid sequence or FASTA','아미노산 서열 또는 FASTA'))
 textInput.placeholder=xyz?trans('Paste PDB or one Cα coordinate per line','PDB 또는 한 줄에 Cα 좌표 한 개씩 입력'):trans('Paste an amino acid sequence or FASTA','아미노산 서열 또는 FASTA 입력')
 const raw=inputValue(),isSource=sample||d.kind===mode
 textInput.setAttribute('aria-invalid',String(isSource&&!!d.error))
 if(textInput.value!==raw){textInput.value=raw;textInput.scrollTop=0;textInput.scrollLeft=0}
 const example=sample?trans('Example ','예시 ')+String(d.index+1).padStart(2,'0')+' · PDB '+p.pdb+' · '+(xyz?p.ca.length+trans(' points','개 좌표'):p.seq.length+' aa'):''
 const size=xyz?(d.custom?.ca?n(d.custom.ca.length)+trans(' points','개 좌표'):trans('Single chain','단일 사슬')):n(raw.trim().replace(/^>.*$/gm,'').replace(/\s/g,'').length)+' aa'
 el('amount').textContent=sample?example:isSource?size:xyz?trans('No coordinates','좌표 없음'):trans('No sequence','서열 없음')
 el('clear').setAttribute('aria-label',xyz?trans('Clear coordinates','좌표 지우기'):trans('Clear sequence','서열 지우기'))
 el('clear').disabled=!raw
 const active=localInference&&!xyz
 el('go').hidden=!(active&&(predictor.busy||predictor.failed)||d.dirty&&raw.trim())
 el('go').disabled=active&&predictor.busy
 const action=active?(predictor.busy?predictor.running():predictor.failed?predictor.retry():trans('Analyze','분석하기')):trans('Apply sequence','서열 적용')
 el('go').innerHTML=(xyz?trans('Show structure','구조 보기'):action)+path('M3 10h14m-6-6 6 6-6 6',15)
 promptLine(el('notice'),isSource?d.error||d.note:'',isSource&&!!d.error)
 el('stage').hidden=$('.figtools').hidden=!draw
  expandControl(el('expand'),draw)
 const coordDraft=d.kind==='xyz'&&!draw
 el('no-coords').hidden=!coordDraft
 el('no-coords').textContent=coordDraft&&d.text.trim()?trans('Apply coordinates to see the structure.','좌표를 적용하면 3D 구조가 표시됩니다.'):trans('Enter coordinates to view the structure.','좌표를 입력하면 구조가 표시됩니다.')
 el('wait-3d').hidden=draw||coordDraft
 el('wait-seq').hidden=hasMap()
 el('output-3d').hidden=!sample||!draw
 el('seq-out').hidden=xyz?!hasMap():!sample
 el('info').hidden=!draw
 el('provenance').textContent=sample?trans('Chain A','사슬 A')+' · '+trans('Resolution ','해상도 ')+p.resolution+' Å':''
 el('map-area').hidden=!hasMap()
 el('step').hidden=true
 el('fold').innerHTML=trans('Predict structure','구조 예측')+path('M3 10h14m-6-6 6 6-6 6',16)
 const status=d.inverse?.status
 el('inverse').innerHTML=status==='pending'?trans('Predicting…','예측 중…'):trans('Predict sequence','서열 예측')+path('M3 10h14m-6-6 6 6-6 6',16)
 el('inverse').disabled=!xyz||(!draw&&!d.text.trim())||status==='pending'
 el('inverse-help').textContent=status==='unavailable'?trans('Sequence prediction for custom coordinates is unavailable. Choose an example to preview a reference.','직접 입력한 좌표는 아직 서열을 예측할 수 없습니다. 예시를 선택하면 참조 서열로 미리 볼 수 있습니다.'):status==='failed'?trans('Prediction failed. Try again.','서열 예측에 실패했습니다. 다시 시도해 주세요.'):sample&&!sequenceOutput?trans('Preview with the PDB reference sequence','PDB 참조 서열로 결과 화면을 미리 봅니다.'):''
 el('inverse-help').hidden=!el('inverse-help').textContent
 el('fold').disabled=!sample&&!d.text.trim()
 const hint=el('fold-help')
 hint.textContent=d.attempted?trans('The structure prediction model is not connected.','구조 예측 모델이 아직 연결되지 않았습니다.'):trans('Choose an example to preview the result.','예시를 선택하면 결과 화면을 미리 볼 수 있습니다.')
 hint.classList.toggle('attempted',!!d.attempted)
 el('origin-3d').textContent=sample?(xyz?'RCSB PDB '+p.pdb:trans('Reference','참조 구조')+' · PDB '+p.pdb):''
 el('origin-seq').textContent=xyz?(hasMap()?(status==='preview'?trans('Preview · PDB '+p.pdb+' reference sequence','미리보기 · PDB '+p.pdb+' 참조 서열'):trans('Predicted sequence','예측 서열')):''):sample?trans('Input sequence','입력 서열')+' · PDB '+p.pdb:''
 for(const close of root.querySelectorAll('.dismiss-ref')){
  const structure=el('output-3d').contains(close)
  close.hidden=structure?!ref:!xyz||!hasMap()
  close.innerHTML=path('M4 4l12 12M16 4 4 16',16)
  close.setAttribute('aria-label',structure?trans('Close structure','구조 닫기'):trans('Close sequence map','서열 지도 닫기'))
 }
 const available=!xyz&&(localInference?predictor.ready:sample&&loaded)
 if(!available&&(xyz||!predictor.busy))state.fullResults=false
 predictionMode(el,'browse','sub',available,loaded,state.fullResults,trans,path)
 root.querySelector('[data-mode=ribbon]').disabled=!sample
}
function mesh(p,mode){
 if(p.mesh[mode])return p.mesh[mode]
 const trace=mode==='trace',ca=p.ca,N=ca.length
 const path=ca.map((v,i)=>{
 if(trace||i===0||i===N-1)return v
 const k=p.segs[i]?.[2],alpha=k==='E'?.46:k==='H'||k==='G'?.08:.28
 return lerp(v,lerp(ca[i-1],ca[i+1],.5),alpha)
 })
 const axes=[]
 for(let i=0;i<N;i++){
 const tg=unit(diff(pAt(path,i+1),pAt(path,i-1))),s=p.segs[i]
 let w=p.coor[i].length===3?(Math.abs(tg[0])<.8?[1,0,0]:[0,1,0]):diff(p.coor[i].slice(3,6),p.coor[i].slice(6,9))
 if(s&&s[2]!=='E'){
 const a=clamp(i-2,s[0]-1,s[1]-3),b=clamp(a+4,s[0]+1,s[1]-1)
 w=diff(ca[b],ca[a])
 }else if(!s&&i)w=axes[i-1]
 let v=perp(w,tg)
 if(Math.hypot(...v)<.001)v=perp(Math.abs(tg[0])<.8?[1,0,0]:[0,1,0],tg)
 if(i&&dot(v,axes[i-1])<0)v=times(v,-1)
 axes.push(v)
 }
 const step=trace?5:10, sections=(N-1)*step, ring=16
 const pathS=[]
 for(let j=0;j<=sections;j++){
 const u=j/step
 pathS.push(trace?lerp(ca[Math.floor(u)],pAt(ca,Math.floor(u)+1),u%1):curve(path,u))
 }
 const verts=[],mv=[],idx=[],tone=[],width=[]
 let prior=null
 for(let j=0;j<=sections;j++){
 const u=j/step,ij=Math.round(u),seg=p.segs[ij]
 const center=pathS[j],t=unit(diff(pAt(pathS,j+1),pAt(pathS,j-1)))
 let e=perp(curve(axes,u),t)
 if(prior&&dot(prior,e)<0)e=times(e,-1)
 prior=e
 const f=unit(cross(t,e))
 let xrad=.268,yrad=.268,albedo=.8
 if(trace){
 const q=Math.abs(u-ij)
 xrad=yrad=q<=.2?.43:.21;albedo=.77
 }else if(seg){
 const [start,stop,kind]=seg
 const a=u-start+1.5,b=stop-u-.5
 const t0=clamp(a/.6)
 if(kind==='E'){
 xrad=b>1.15?.27+1.07*t0:b>1.02?1.34+(.71*(1.15-b)/.13):.10+1.95*b/1.02
 xrad=Math.max(.12,xrad)
 yrad=.19;albedo=.88
 }else{
 const amount=Math.min(t0,clamp(b/.55))
 xrad=.27+1.1*amount;yrad=.27-.075*amount;albedo=.94
 }
 }
 const end= Math.min(j,sections-j)
 if(!end){xrad=.025;yrad=.025}
 width.push(xrad)
 for(let k=0;k<ring;k++){
 const ang=k*2*Math.PI/ring,cos=Math.cos(ang),sin=Math.sin(ang)
 const normal=unit(vadd(times(e,cos/xrad),times(f,sin/yrad)))
 verts.push(vadd(center,vadd(times(e,xrad*cos),times(f,yrad*sin))))
 mv.push(normal)
 tone.push(albedo*(1-(xrad>.65?.27:0)*Math.abs(cos)**10))
 idx.push(ij)
 }
 }
 return p.mesh[mode]={path,verts,mv,idx,tone,ring,sections}
}
function rotation([x,y,z]){
 const a=Math.cos(x),b=Math.sin(x),c=Math.cos(y),d=Math.sin(y),e=Math.cos(z),f=Math.sin(z)
 return ([X,Y,Z])=>{
 const j=Y*a-Z*b,k=Y*b+Z*a,i=X*c+k*d
 return [i*e-j*f,-i*f-j*e,k*c-X*d]
 }
}
function project(canvas,p,mode,ang,zoom,size){
 const r=size||canvas.getBoundingClientRect()
 if(r.width<15||r.height<15)return null
 const moving=!size&&drag!=null
 const quick=moving||(!size&&wheelMotion.has(stage))
 const ratio=sampleRatio(r,quick?1.05:2.45,quick)
 const W=Math.round(r.width*ratio),H=Math.round(r.height*ratio)
 if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
 const c=canvas.getContext('2d'), m=mesh(p,mode),rot=rotation(ang)
 const verts=m.verts.map(rot),normal=m.mv.map(rot),centers=p.ca.map(rot)
 let xmax=-Infinity,xmin=Infinity,ymax=-Infinity,ymin=Infinity
 for(const [x,y] of verts){xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y)}
 const mx=(xmax+xmin)*.5,my=(ymax+ymin)*.5
 const fit=Math.min(W/(xmax-xmin+2.8),H/(ymax-ymin+2.8))*.98
 const scale=(moving?drag.scale*ratio:fit*zoom)
 const projectPoint=([x,y,z])=>[(x-mx)*scale+W*.5,(y-my)*scale+H*.5,z*scale]
 const pts=verts.map(projectPoint), marks=centers.map(projectPoint)
 const shade=normal.map(([x,y,z],i)=>{
 const d=Math.max(0,z*.70-.5*x-.51*y),h=Math.max(0,z*.92-.27*x-.28*y)
 return .105+m.tone[i]*(.69*d+.14*Math.pow(h,12))+.055*Math.abs(z)
 })
 const zBuffer=new Float32Array(W*H).fill(-1e7),lum=new Float32Array(W*H),ids=new Uint16Array(W*H)
 function tri(i,j,k){
 const A=pts[i],B=pts[j],C=pts[k]
 const dx=B[0]-A[0],dy=B[1]-A[1],ex=C[0]-A[0],ey=C[1]-A[1],det=dx*ey-dy*ex
 if(Math.abs(det)<1e-5)return
 const x0=Math.max(0,Math.floor(Math.min(A[0],B[0],C[0]))),x1=Math.min(W-1,Math.ceil(Math.max(A[0],B[0],C[0])))
 const y0=Math.max(0,Math.floor(Math.min(A[1],B[1],C[1]))),y1=Math.min(H-1,Math.ceil(Math.max(A[1],B[1],C[1])))
 for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
 const a=((x-A[0])*ey-(y-A[1])*ex)/det,b=((y-A[1])*dx-(x-A[0])*dy)/det
 if(a<-.00001||b<-.00001||a+b>1.00001)continue
 const z=A[2]+a*(B[2]-A[2])+b*(C[2]-A[2]),q=y*W+x
 if(z<zBuffer[q])continue
 zBuffer[q]=z;lum[q]=shade[i]+a*(shade[j]-shade[i])+b*(shade[k]-shade[i])
 ids[q]=m.idx[a>b&&a>.45?j:b>.45?k:i]+1
 }
 }
 for(let j=1;j<=m.sections;j++){
 const h=j*m.ring
 for(let i=0;i<m.ring;i++){
 const x=h+i,y=h+(i+1)%m.ring
 tri(x-m.ring,y-m.ring,x)
 tri(y-m.ring,y,x)
 }
 }
 const im=c.createImageData(W,H),px=im.data,dotFreq=2*Math.PI/(ratio*1.7)
 const pigments=p.segs.map(seg=>!seg?0:seg[2]==='E'?1:2)
 const trace1=Math.max(1,Math.round(ratio*.72)),trace2=Math.max(2,Math.round(ratio*2.2))
 let rnd=101
 for(let y=0;y<H;y++)for(let x=0;x<W;x++){
 const pos=y*W+x,z=zBuffer[pos]
 if(!ids[pos])continue
 let t=lum[pos]
 const edge= Math.min(zBuffer[pos-trace1],zBuffer[pos+trace1],zBuffer[pos-W*trace1],zBuffer[pos+W*trace1])
 if(z-edge>scale*.6)t*=.22
 if(Math.max(zBuffer[pos-trace2],zBuffer[pos+trace2],zBuffer[pos-W*trace2],zBuffer[pos+W*trace2])-z>scale*.9)t*=.72
 if(!quick&&design.finish==='stipple'){
 rnd=Math.imul(rnd,1664525)+1013904223>>>0
 const pattern=.50+.204*Math.sin((x*.86+y*.51)*dotFreq)+.204*Math.sin((y*.86-x*.51)*dotFreq)+.33*(rnd/4294967296-.5)
 t=.39*t+.61*clamp(.5+(t-pattern)*3.8)
 }
 const q=pos*4
 px[q]=11;px[q+1]=11;px[q+2]=10;px[q+3]=255*(1-t)
 dye(px,q,pigments[ids[pos]-1],t,lum[pos])
 }
 c.putImageData(im,0,0)
 return {width:r.width,height:r.height,ratio,ids,W,H,marks:marks.map(k=>[k[0]/ratio,k[1]/ratio]),scale:scale/ratio}
}
function labelMarker(i){
 const letter=hasMap()?mapped[i]:null
 const label=(letter?amino[letter]?.[0]||letter:'Cα')+' '+(i+1)
 structureMarker(el('marker'),proj?.marks,i,lastHover,label)
}
function paint(){
 cancelAnimationFrame(raf)
 raf=requestAnimationFrame(()=>{
 if(root.hidden||!hasStructure()){proj=null;return}
 proj=project(plate,current3D(),state.mode,state.rot,state.zoom)
 labelMarker(state.sel)
 })
}
function hit(e){
 if(!proj)return null
 const r=plate.getBoundingClientRect(),u=Math.round((e.clientX-r.left)*proj.ratio),v=Math.round((e.clientY-r.top)*proj.ratio)
 for(let rad=0;rad<=8;rad+=2)for(let j=0;j<(rad?8:1);j++){
 const x=Math.round(u+rad*Math.cos(j*Math.PI/4)),y=Math.round(v+rad*Math.sin(j*Math.PI/4))
 const k=proj.ids[y*proj.W+x]
 if(k)return k-1
 }
 return null
}
plate.onpointerdown=e=>{
 if(e.button!==0||drag||!proj)return
 plate.setPointerCapture(e.pointerId)
 drag={x:e.clientX,y:e.clientY,rot:[...state.rot],id:e.pointerId,scale:proj.scale,hit:hit(e),moved:false}
}
plate.onpointermove=e=>{
 if(!drag){if(e.pointerType==='mouse')hover(hit(e));return}
 if(e.pointerId!==drag.id)return
 const dx=e.clientX-drag.x,dy=e.clientY-drag.y
 if(!drag.moved&&Math.hypot(dx,dy)<3)return
 drag.moved=true
 lastHover=null
 state.rot=[drag.rot[0]+dy*.012,drag.rot[1]+dx*.012,drag.rot[2]]
 paint()
}
plate.onpointerleave=()=>{if(!drag)hover(null)}
plate.onpointerup=plate.onpointercancel=e=>{
 if(!drag||drag.id!==e.pointerId)return
 const pick=!drag.moved&&e.type==='pointerup'?drag.hit:null
 drag=null;lastHover=null
 if(plate.hasPointerCapture(e.pointerId))plate.releasePointerCapture(e.pointerId)
 if(pick!=null)goResidue(pick)
 el('cursor').focus({preventScroll:true})
 paint();save()
}
plate.onlostpointercapture=()=>{if(drag){drag=null;paint()}}
const ssLabel=type=>({H:trans('α-helix','α-나선'),G:trans('3₁₀ helix','3₁₀ 나선'),E:trans('β-strand','β-가닥'),L:trans('Other','기타')})[type]
const sClass=type=>type==='E'?'ee':type==='L'?'ll':'hh'
const ssAt=(p,i)=>p.segs[i]?.[2]||'L'
function segment(p,i){
 if(p.segs[i])return p.segs[i]
 let lo=i,hi=i
 while(lo>0&&!p.segs[lo-1])lo--
 while(hi+1<p.ca.length&&!p.segs[hi+1])hi++
 return [lo+1,hi+1,'L']
}
function syncSequenceIndex(i){
 if(!mapped||!hasMap())return
 const code=mapped[i],aa=amino[code],j=i+1
 const text=(aa?aa[0]:code)+' '+n(j)+(aa?'　'+aa[state.ko?2:1]:'')
 el('current').firstElementChild.textContent=text
 el('current').lastElementChild.textContent=n(j)+' / '+n(mapped.length)
 el('cursor').value=String(j)
 positionFill(el('cursor'),i,mapped.length)
 el('cursor').setAttribute('aria-valuetext',text)
}
function configureIndex(){
 const draw=hasStructure(),custom=draw&&!!current().custom
 const count=draw?current3D().ca.length:hasMap()?mapped.length:0
 const slider=el('cursor')
 slider.max=String(Math.max(1,count))
 slider.disabled=count<2
 slider.setAttribute('aria-label',custom?trans('Cα position','Cα 좌표 위치'):trans('Residue position','잔기 위치'))
 el('start').textContent=count?'1':'—'
 el('end').textContent=count?n(count):'—'
 el('jump').hidden=!draw
 el('current').hidden=draw||!count
 if(!count){
  slider.value='1'
  positionFill(slider,0,0)
  slider.removeAttribute('aria-valuetext')
 }else if(!draw){
  syncSequenceIndex(clamp(state.sel,0,count-1))
 }
}
function showAA(i){
 if(!hasStructure())return
 const p3=current3D(),v=p3.ca[i]
 if(!v)return
 const custom=!!current().custom,letter=hasMap()?mapped[i]:undefined,aainfo=amino[letter]
 const aaName=aainfo?.[0]||letter
 const name=(aaName||'Cα')+' '+(i+1)
 const xyz=formatXYZ(v)
 residueButtons(i,p3.ca.length,state.ko,custom&&!aaName?'point':'residue')
 const id=aaName?name:trans('Residue ','잔기 ')+n(i+1)
 const title=aainfo?.[state.ko?2:1]||''
 let secondary=''
 if(custom){
  const chain=p3.chain?.trim()
  secondary=(chain?trans('Chain ','사슬 ')+chain+' · ':'')+n(i+1)+' / '+n(p3.ca.length)
 }else{
  const [start,end,type]=segment(p3,i)
  secondary=ssLabel(type)+' '+(start===end?start:start+'–'+end)
 }
 const [position,identity,part]=el('residue').children
 position.textContent=id
 identity.textContent=title
 part.textContent=secondary
 el('residue-data').firstElementChild.textContent=trans('Cα coordinates','Cα 좌표')
 el('residue-data').lastElementChild.textContent=xyz
 el('cursor').value=String(i+1)
 el('cursor').setAttribute('aria-valuetext',[id,title,secondary,'Cα '+xyz].filter(Boolean).join(' · '))
 labelMarker(i)
}
function hover(k){
 if(k===state.sel)k=null
 if(k===lastHover)return
 lastHover=k;labelMarker(state.sel)
}
function goResidue(i){
 if(hasMap()&&mapped){chooseResidue(i);return}
 if(!hasStructure())return
 state.sel=clamp(i,0,current3D().ca.length-1)
 lastHover=null;showAA(state.sel)
}
const residueButtons=positionButtons(el,arrows,goResidue)
function control(){
 for(const b of root.querySelectorAll('[data-mode]')){
 b.setAttribute('aria-pressed',String(b.dataset.mode===state.mode))
 b.textContent=b.dataset.mode==='ribbon'?trans('Ribbon','리본'):trans('Cα trace','Cα 궤적')
 }
 el('percent').textContent=Math.round(state.zoom*100)+'%'
 el('out').disabled=state.zoom<=.6;el('in').disabled=state.zoom>=1.8
 el('out').setAttribute('aria-label',trans('Zoom out','축소'));el('in').setAttribute('aria-label',trans('Zoom in','확대'))
 el('reset').setAttribute('aria-label',trans('Reset view','시점 초기화'))
 paint()
}
function overview(){
 const p=structures[state.mol],xyz=isXYZ(),d=current(),sample=savedIndex(d)!==null
 el('predict').textContent=hub.prediction(1,state.ko)
 if(xyz)el('basis').textContent=trans('Structure-based','구조 기반')
 else predictor.describe(sample&&loaded?trans('Saved sequence predictions','서열 기반 · 저장된 예측값'):'',d.dirty&&!d.text.trim())
 if(!xyz&&(localInference?predictor.ready:sample&&loaded)){
  if(state.fullResults)resultList()
  else directProtein.refresh()
 }
 else{
  el('picks').replaceChildren()
  el('rows').replaceChildren()
  if(xyz)el('absent').textContent=trans('The structure-based function prediction model is not connected yet.','구조 기반 기능 예측 모델이 아직 연결되지 않았습니다.')
  else if(!loaded)el('absent').textContent=catalogFailed?trans('Unable to read the prediction catalog.','예측 항목을 불러오지 못했습니다.'):trans('Loading tasks…','항목 불러오는 중…')
  else if(!localInference)unlinked(el('absent'),state.ko,d.dirty&&!d.text.trim())
 }
 if(hasMap()){
  renderMap()
 }else{
  mapped='';startAt=-1;letters.replaceChildren();el('selected').replaceChildren()
  el('step').replaceChildren();el('key').replaceChildren();el('scale').replaceChildren()
  scrub.value='1';scrub.max='1';el('band').width=0
  scrub.removeAttribute('aria-valuetext')
  for(const span of el('current').children)span.textContent=''
 }
 configureIndex();control()
 if(!hasStructure()){
  proj=null;lastHover=null;drag=null;el('marker').replaceChildren()
  plate.removeAttribute('aria-label')
  if(plate.width>0)plate.width=0
  for(const child of root.querySelectorAll('#cp-info>div>*'))child.textContent=''
  return
 }
 if(sample){
  plate.setAttribute('aria-label',p.pdb+trans(' · Drag to rotate, click a residue to select',' · 드래그로 회전, 클릭으로 잔기 선택'))
 }else plate.setAttribute('aria-label',trans('Input Cα coordinates · Drag to rotate','입력한 Cα 좌표 · 드래그로 회전'))
 showAA(state.sel)
}
const picks=[1993,1921,1936,349]
const known={
 1993:['Isoelectric point','등전점','IPC2','pI'],
 1921:['α-helix fraction','α-나선 비율','SecNet · DSSP','helix'],
 1936:['β-sheet fraction','β-시트 비율','SecNet · DSSP','sheetfrac'],
 349:['Solubility','용해성','SoluProt','sol'],
 698:['Solubility','용해성','DeepSol','sol'],
 1646:['Isoelectric point','등전점','PIP-DB','pI']
}
const proteinName=r=>known[r[0]]?.[state.ko?1:0]||(state.ko&&r[8]?r[8]:r[7])
function titleFor(r){
 const base=proteinName(r)
 if(r[3]==='regression')return base
 if(r[2]==='soluprot'||r[2]==='deepsol')return trans('Solubility','가용성 여부')
 if(!state.ko||base.includes('여부'))return base
 if(r[2]==='HPA')return base+' 검출 여부'
 if(r[9]==='Molecular function')return base+' 여부'
 if(r[9]==='Biological process'||r[9]==='Pathway'||r[9]==='Mitochondrial pathway')return base+' 관여 여부'
 if(r[9]==='Cellular component'||r[9]==='Plant cell location')return base+' 내 위치 여부'
 if(r[9]==='Protein modification')return base+' 여부'
 if(['Domain','Repeat','Sequence motif','Active site','Binding site','DNA-binding domain','Conserved site'].includes(r[9]))return base+' 보유 여부'
 if(r[2]==='sgd')return '유전자 결손 시 생존 불가 여부'
 if(r[2]==='qsbio')return base+' 형성 여부'
 return base+' 해당 여부'
}
const proteinSources={paxdb_v6_1:'PaxDb 6.1',secnet_dssp:'SecNet · DSSP',planttfdb:'PlantTFDB',human_tfs:'Human TFs',qsbio:'QSbio',gtopdb:'GtoPdb',targettrack:'TargetTrack',gpcrdb:'GPCRdb',fpbase:'FPbase',dbptm:'dbPTM',rbp2go:'RBP2GO',disprot:'DisProt',sgd:'SGD',pdb_promotif:'PDB · PROMOTIF',prothermdb_human:'ProThermDB',prothermdb_yeast:'ProThermDB',prothermdb_arabidopsis:'ProThermDB',esol:'eSOL',tape_stability:'TAPE',human_domainome:'Human Domainome',flip_meltome_mixed:'FLIP · Meltome',flip_meltome_human_cell:'FLIP · Meltome',flip_meltome_human:'FLIP · Meltome',brenda_pH:'BRENDA',megascale:'MegaScale',novozymes:'Novozymes',mathieson_2018_human_primary_cell_half_lives:'Mathieson et al.',li_2021_human_cell_line_half_lives:'Li et al.',zecha_2018_hela_half_lives:'Zecha et al.',yeast_turnover:'Yeast turnover','TAPE:remote_homology':'TAPE'}
const provider=r=>known[r[0]]?.[2]||proteinSources[r[2]]||(r[2]==='CAFA5'&&r[3]==='explicit_pn'?trans('CAFA5 et al.','CAFA5 등'):r[2])
const pcategories={'Active site':'활성 부위','Architecture':'구조 유형','Assembly state':'조립 상태','Binding site':'결합 부위','Biological process':'생물학적 과정','Cellular component':'세포 구성 요소','Charge':'전하 특성','Conserved site':'보존 부위','DNA-binding domain':'DNA 결합 도메인','Domain':'도메인','Enzyme activity':'효소 활성','Enzyme class':'효소 분류','Enzyme sub-subclass':'효소 세부 분류','Enzyme subclass':'효소 하위 분류','Experimental outcome':'실험 결과','Family':'단백질군','Fluorescence':'형광 특성','Homologous superfamily':'상동 단백질 상위군','Mass spectrometry':'질량분석','Membrane association':'막 결합성','Mitochondrial pathway':'미토콘드리아 경로','Molecular function':'분자 기능','Orthologous group':'직계 상동 유전자군','Orthology':'직계 상동성','Pathway':'생물학적 경로','Phenotype':'표현형','Plant cell location':'식물세포 내 위치','Plant transcription factor':'식물 전사인자','Protein abundance':'단백질 함량','Protein expression':'단백질 발현','Protein family':'단백질군','Protein fitness':'단백질 적합도','Protein fold':'단백질 접힘','Protein function':'단백질 기능','Protein keyword':'단백질 특성','Protein modification':'단백질 변형','Protein stability':'단백질 안정성','Protein turnover':'단백질 교체','Receptor family':'수용체 분류','Repeat':'반복 영역','Secondary structure':'이차 구조','Sequence motif':'서열 모티프','Solubility':'용해성','Structural class':'구조 분류','Structural disorder':'비정형 구조','Structural superfamily':'구조 상위군','Target type':'표적 분류','Thermal stability':'열 안정성','Tissue staining':'조직 내 검출','Topology':'구조적 배열'}
const protCategory=r=>r[9]==='Solubility'?trans('Physical property','물리적 특성'):state.ko?(pcategories[r[9]]||r[9]):r[9]
const unitLookup={'fraction':'%','C':'°C','ug/ml':'µg/mL','uM':'µM','pH_unit':'','h^-1':'h⁻¹','source_kcal_per_mol':'kcal/mol'}
const punit=r=>unitLookup[r[11]]??(r[11].startsWith('source_')?'':r[11])
const groupLabels=()=>({all:trans('All results','전체 결과'),picks:trans('Overview','대표 항목'),regression:trans('Values','수치 예측'),binary:trans('All O/X','O/X 전체'),explicit_pn:trans('Standard classification','일반 분류'),positive_unlabeled:trans('PU classification','PU 분류')})
const rawProtein=(r,i)=>localInference?r.liveValue:r[4][i]
const proteinScore=(r,i)=>sigmoid(rawProtein(r,i))
function proteinResult(r,i){
 const v=rawProtein(r,i)
 if(r[3]==='regression'){
  const unit=r[11]
  if((['ppm','fraction','%','h','min','ug/ml','uM','nm','h^-1'].includes(unit)&&v<0)||(unit==='fraction'&&v>1)||(unit==='%'&&v>100))return outcome(trans('Out of range','범위 밖'),'','relative')
  return outcome(number(unit==='fraction'?100*v:v,unit==='fraction'?1:Math.abs(v)<.1?3:2),punit(r))
 }
 return binaryResult(v,trans)
}
function protMeaning(r){
 if(r.definition)return r.definition[state.ko?0:1]
 const name=proteinName(r)
 if(r[2]==='paxdb_v6_1')return trans('The amount of this protein relative to the total protein in the indicated sample, in parts per million.','해당 시료 전체의 단백질 중 이 단백질이 차지하는 상대적인 양을 백만분율로 나타냅니다.')
 if(r[1].startsWith('HPA:IHC:'))return trans('Whether the protein is detected by immunohistochemical staining in the specified tissue and cell type.','해당 조직의 세포를 면역 염색했을 때 이 단백질이 검출되는지 예측합니다.')
 if(r[9]==='Cellular component'||r[9]==='Plant cell location')return trans('Whether this protein is associated with the cellular structure “'+name+'”.','‘'+name+'’에 이 단백질이 위치하거나 그 구조의 일부를 이루는지 살펴보는 항목입니다.')
 if(r[9]==='Biological process')return trans('Whether this protein participates in the process “'+name+'”.','이 단백질이 ‘'+name+'’ 과정에 참여하는지를 나타내는 항목입니다.')
 if(r[9]==='Molecular function')return trans('Whether this protein can carry out the molecular function “'+name+'”.','이 단백질이 분자 수준에서 ‘'+name+'’ 기능을 수행하는지 살펴보는 항목입니다.')
 if(['CATH','TAPE:remote_homology','SCOPe'].includes(r[2]))return trans('Indicates whether the protein belongs to this structural group, based on how its chain folds.','단백질 사슬이 접힌 모양을 바탕으로 ‘'+name+'’ 구조 그룹에 속하는지 구분합니다.')
 if(['InterPro','PROSITE','Gene3D','Pfam'].includes(r[2]))return trans('This label describes a sequence or structural feature used to group related proteins.','‘'+name+'’처럼 서로 관련 있는 단백질을 구분하는 데 쓰이는 서열 또는 구조상의 특징입니다.')
 if(r[2]==='CLEAN')return trans('The class of chemical reaction associated with the enzyme in the EC classification.','효소가 관여하는 화학 반응의 종류에 따른 EC 분류입니다.')
 if(r[2]==='qsbio')return trans('An assembly state describes the number of protein subunits observed together.','단백질이 관측됐을 때 몇 개의 단위체로 구성됐는지 나타내는 항목입니다.')
 if(r[9]==='Protein modification')return trans('Whether the reference data record this change to the protein after translation.','단백질이 만들어진 후 ‘'+name+'’ 변형이 관측된 기록에 관한 항목입니다.')
 if(r[3]==='positive_unlabeled')return trans('The “'+name+'” label belongs to the '+r[9].toLowerCase()+' category in '+provider(r)+'.',provider(r)+'에서 ‘'+name+'’에 해당하는 기록을 다루는 항목입니다. 분류는 ‘'+protCategory(r)+'’입니다.')
 return trans('The source study records the outcome for “'+name+'”.',provider(r)+'에서 ‘'+name+'’ 결과를 기록한 항목입니다.')
}
function proteinReading(r,i){
 const res=proteinResult(r,i),output=valueText(res),name=proteinName(r)
 const yes=res.text==='O'
 if(r[3]==='positive_unlabeled'){
  const en=yes?'The model associates this sequence with “'+name+'”.':'The model did not predict “'+name+'” for this sequence. This feature may still be present.'
  let ko
  if(r[9]==='Biological process'||r[9]==='Pathway'||r[9]==='Mitochondrial pathway')ko=yes?'이 단백질은 ‘'+name+'’ 과정에 관여할 것으로 예측했습니다.':'모델은 이 단백질이 ‘'+name+'’ 과정에 관여한다고 예측하지 않았습니다.'
  else if(r[9]==='Cellular component'||r[9]==='Plant cell location')ko=yes?'이 단백질이 ‘'+name+'’에 위치할 것으로 예측했습니다.':'이 단백질은 ‘'+name+'’에 위치하는 것으로 예측되지 않았습니다.'
  else if(r[9]==='Molecular function')ko=yes?'이 단백질이 ‘'+name+'’ 기능을 할 것으로 예측했습니다.':'이 서열에서 ‘'+name+'’ 기능은 예측되지 않았습니다.'
  else ko=yes?'모델은 이 단백질이 ‘'+name+'’ 항목에 해당한다고 예측했습니다.':'모델은 이 단백질을 ‘'+name+'’ 항목으로 분류하지 않았습니다.'
  return trans(en,ko+(yes?'':' X만으로 해당 특성을 배제할 수는 없습니다.'))
 }
 if(r[3]==='regression'){
  if(res.cls==='relative')return trans('The prediction falls outside the valid range. The original output is available in Model details.','가능한 범위를 벗어난 예측이라 해석하기 어렵습니다. 원래 값은 모델 상세 정보에서 확인할 수 있습니다.')
  if(r[1].endsWith('experimental_pI'))return trans('The protein is predicted to have zero net charge near pH '+res.text+'.','pH '+res.text+' 부근에서 이 단백질의 순전하가 0이 될 것으로 예측했습니다.')
  if(r[11]==='fraction'&&r[9]==='Secondary structure'){
   const isHelix=/helix|alpha/.test(r[1])
   return trans('The model estimates that '+output+' of observed residues form '+(isHelix?'α-helices':'β-sheets')+'.','관측 대상 잔기의 약 '+output+'가 '+(isHelix?'α-나선':'β-시트')+' 구조를 이룰 것으로 예측했습니다.')
  }
  if(r[11]==='C')return trans('The predicted melting temperature is '+output+'.','이 단백질의 예상 열변성 온도는 '+output+'입니다.')
  if(r[11]==='ppm')return trans('Predicted relative abundance in this sample is '+output+'.','이 시료에서 이 단백질의 예상 상대 함량은 '+output+'입니다.')
  return trans('The predicted value for this sequence is '+output+'.','이 서열의 예측값은 '+output+'입니다.')
 }
 if(r[2]==='soluprot'||r[2]==='deepsol')return yes?trans('The protein is predicted to be soluble under the study conditions.','원자료의 실험 조건에서 이 단백질은 가용성으로 예측됐습니다.'):trans('The protein is predicted to be insoluble under the study conditions.','원자료의 실험 조건에서 이 단백질은 불용성으로 예측됐습니다.')
 if(r[1].startsWith('HPA:IHC:'))return yes?trans('The model predicts detection in the indicated cell type.','이 조직의 해당 세포에서 단백질이 검출될 것으로 예측했습니다.'):trans('The model predicts no detection in the indicated cell type.','이 조직의 해당 세포에서 단백질이 검출되지 않을 것으로 예측했습니다.')
 if(r[1]==='GO:0003677'||r[1]==='GO:0005524'){
  const what=r[1]==='GO:0003677'?'DNA':'ATP'
  return yes?trans('The model predicts binding to '+what+'. This prediction has not been experimentally verified.','모델은 이 단백질이 '+what+'에 결합할 것으로 예측했습니다. 실험으로 확인한 결과는 아닙니다.'):trans('The model did not predict binding to '+what+'.','모델은 이 단백질의 '+what+' 결합을 예측하지 않았습니다.')
 }
 if(r[9]==='Cellular component')return yes?trans('The model associates this sequence with the indicated cellular location.','이 단백질이 해당 세포 구조에 위치할 것으로 예측했습니다.'):trans('The model did not assign the indicated cellular location.','이 단백질은 해당 세포 구조에 위치하는 것으로 예측되지 않았습니다.')
 if(r[2]==='targettrack')return yes?trans('The model predicts a successful outcome.','이 과정이 성공할 것으로 예측했습니다.'):trans('The model did not predict a successful outcome.','모델은 이 과정의 성공을 예측하지 않았습니다.')
 return yes?trans('The model assigned this protein to “'+name+'”.','모델은 이 단백질이 ‘'+name+'’ 항목에 해당한다고 예측했습니다.'):trans('The model did not assign this protein to “'+name+'”.','모델은 이 단백질을 ‘'+name+'’ 항목으로 분류하지 않았습니다.')
}
function detail(r){
 const i=state.mol,v=rawProtein(r,i),facts=[],name=titleFor(r),english=known[r[0]]?.[0]||r[7]
 const pu=r[3]==='positive_unlabeled',reg=r[3]==='regression'
 let note='',extra=r[10]
 if(!reg){
  facts.push([trans('Sigmoid score','시그모이드 점수'),modelScore(proteinScore(r,i))])
  facts.push([trans('Logit','로짓'),prettyRaw(v,8)])
  note=scoreNotice(trans)
  if(pu)note+=trans(' The model learned from recorded positives and unlabelled examples.',' 특성이 기록된 사례와 미기록 사례를 이용해 학습했습니다.')
  else if(r[1].startsWith('GO:'))note+=trans(' Negatives were explicitly marked as absent.',' 음성은 해당 기능이나 위치가 아니라고 명시된 사례만 포함합니다.')
 }else{
  facts.push([trans('Raw output','원래 예측값'),prettyRaw(v,8)+(r[11]==='fraction'||!punit(r)?'':' '+punit(r))])
  if(r[11]==='fraction')note=trans('The fraction is displayed as a percentage.','모델이 출력한 비율에 100을 곱해 백분율로 표시합니다.')
 }
 if(r[10]?.startsWith('CATH parent'))extra=trans('The parent topology is shown because the superfamily has no recorded name.','이 상위군의 이름이 없어 한 단계 위의 구조 이름으로 표시했습니다.')
 if(r[2]==='OrthoDB')extra=trans('The group is unnamed, so its broader category is shown.','상세 그룹명이 확인되지 않아 상위 분류를 표시했습니다.')
 const source=r[2]==='CAFA5'&&!pu?trans('GO combined · CAFA5 and others','GO 통합 · CAFA5 등'):provider(r)
 return explanation({protein:true,model:r.model,name,english,meaning:protMeaning(r),interpret:proteinReading(r,i),extra,facts,note,source,id:r[1],index:r[0],test:r.test,mode:pu?'pu':reg?'reg':'binary',errUnit:['fraction','%'].includes(r[11])?'%p':punit(r),errScale:r[11]==='fraction'?100:1},trans)
}
function rowFor(r,main,index){
 const open=state.open===r[0],key=main?' data-ordinal="'+index+'"':''
 const cells=namedCells(titleFor(r),proteinResult(r,state.mol))
 const plus='<span class="plus">'+(open?sub:add)+'</span>'
 return '<div class="'+(main?'resultitem':'block')+'"><button type="button" data-record="'+r[6]+'"'+key+' aria-expanded="'+open+'" class="'+(main?'resultcell':'reportrow')+'">'+cells+plus+'</button>'+(open?detail(r):'')+'</div>'
}
const directProtein=predictionList(el,'picks',{
 read:()=>state,data:()=>records,selected:()=>state.open,
 query:q=>{state.q=q;state.page=0;state.open=null},
 head:()=>headNames(trans),
 row:(r,index)=>rowFor(r,true,index)
})
const byGroup=(r,key)=>key==='all'||(key==='picks'?picks.includes(r[0]):key==='binary'?r[3]!=='regression':r[3]===key)
function matchedTasks(){
 const words=queryTerms(state.q)
 return records.filter(r=>byGroup(r,state.group)&&(!state.source||r[2]===state.source)&&words.every(w=>r.indexText.includes(w)))
}
function list(){
 const rows=matchedTasks()
 const per=7
 pages=Math.max(1,Math.ceil(rows.length/per));state.page=Math.min(state.page,pages-1)
 const shown=rows.slice(state.page*per,(state.page+1)*per)
 const head=reportHead(trans)
 el('rows').innerHTML=head+(shown.length?shown.map(r=>rowFor(r,false)).join(''):'<div class="blank">'+trans('No matching predictions','일치하는 예측 항목이 없습니다.')+'</div>')
 el('count').textContent=n(rows.length)+trans(' predictions','개 항목')
 el('pages').innerHTML=arrows('page',state.page,pages)
}
function sources(){
 const ss=[...new Set(records.filter(r=>byGroup(r,state.group)).map(r=>r[2]))].sort((a,b)=>a.localeCompare(b))
 if(!ss.includes(state.source))state.source=''
 el('source').innerHTML='<option value="">'+trans('All sources','전체 출처')+'</option>'+ss.map(x=>'<option value="'+esc(x)+'">'+esc(x)+'</option>').join('')
 el('source').value=state.source
}
function resultList(){
 el('sub').innerHTML='<span>'+sampleTag(state.mol)+'</span><div class="arrows">'+arrows('move',state.mol,3)+'</div>'
 el('sub').hidden=!!protFiles.row()||!pairedNow()
 el('group').innerHTML=Object.entries(groupLabels()).map(([k,v])=>'<option value="'+k+'">'+v+' ('+n(records.filter(r=>byGroup(r,k)).length)+')</option>').join('')
 el('group').value=state.group;el('search').value=state.q
 el('search').placeholder=trans('Search names, sources or IDs','항목명, 출처 또는 ID 검색')
 sources();list()
}
function render(){
 root.lang=state.ko?'ko':'en'
 hub.controls(root,1,state.ko,state.input)
 el('lang').textContent=trans('한국어','English')
 inputForm()
 lastHover=null
 overview()
 const fresh=current().dirty||current().custom
 if(localInference&&!isXYZ())el('code').textContent=predictor.model||'ChemFacet Protein'
 else if(hasStructure()&&!fresh)el('code').textContent='ChemFacet Protein'
 else el('code').textContent=isXYZ()?(fresh?trans('Cα coordinates · Input','Cα 좌표 · 직접 입력'):trans('Reference structure','참조 구조')+'　·　RCSB PDB'):fresh?'ChemFacet Protein':trans('Example · Saved sequence predictions','예시 · 저장된 서열 기반 예측값')+'　·　ChemFacet Protein'
}
function save(){hub.save()}
function restore(data){
 protFiles.clearAll()
 const p=data?.privateContent?.protein
 const mode=p?.input==='seq'?'seq':'xyz'
 for(const input of ['seq','xyz']){
  const item=p?.tabs?.[input]??(input===mode&&!p?.tabs?p:null)
  proteinTabs[input]=tabRecord(input,item)
 }
 activateTab(mode,p?.ko!==false)
}
function changeMol(i,fields){
 if(!Number.isInteger(i)||!structures[i])return
 const same=pairedNow()&&protein.index===i
 protein=paired(i,fields,state.input)
 state.fullResults=false;state.open=null;state.panes=isXYZ()?'xyz':'both'
 if(!same)resetPose()
}
el('search').oninput=e=>{state.q=e.target.value;state.open=null;state.page=0;list();save()}
el('source').onchange=e=>{state.source=e.target.value;state.open=null;state.page=0;list();save()}
el('group').onchange=e=>{state.group=e.target.value;state.source='';state.open=null;state.page=0;sources();list();save()}
root.addEventListener('click',e=>{
 const b=e.target.closest('button')
 if(!b||b.disabled)return
 const d=b.dataset
 let focus=''
 if(b===el('browse')){
  Object.assign(state,{fullResults:!state.fullResults,group:'all',page:0,source:'',open:null})
 }
 else if(b===el('lang'))state.ko=!state.ko
 else if(d.move){
  changeMol((state.mol+Number(d.move)+3)%3)
  state.fullResults=true
  focus='#cp-sub [data-move="'+d.move+'"]'
 }
 else if(d.page){state.page+=Number(d.page);state.open=null;focus='[data-page="'+d.page+'"]'}
 else if(d.record!==undefined){
  const row=records[+d.record];state.open=state.open===row[0]?null:row[0]
  focus=(!state.fullResults?'#cp-picks ':'#cp-rows ')+'[data-record="'+d.record+'"]'
 }
 else{
 if(d.mode)state.mode=d.mode
 else if(b===el('reset')){state.rot=poses[state.mol];state.zoom=1}
 else if(b===el('in')||b===el('out'))state.zoom=wheelLevel(state.zoom,b===el('in')?.2:-.2,1.8)
 else return
 control();save();return
 }
 render()
 if(focus)$(focus)?.focus({preventScroll:true})
 save()
})
hub.pages[1]={root,restore,paint,
 read:()=>({input:state.input,ko:state.ko,tabs:{seq:tabSnapshot('seq'),xyz:tabSnapshot('xyz')}}),
 show(ko,mode){
  if(mode!==state.input)switchInput(mode,ko)
  else{state.ko=ko;render()}
  grain();paint()
 },
 summary:()=>({input:state.input,example:pairedNow()?state.mol+1:null,reference:pairedNow()?'PDB '+structures[state.mol].pdb:null,position:pairedNow()?state.sel+1:null,sequenceView:isXYZ()&&hasMap()?(protein.inverse.status==='preview'?'reference-preview':'predicted'):null,panes:isXYZ()?(hasMap()?'both':'xyz'):pairedNow()?state.panes:protein.kind,view:'view',language:state.ko?'ko':'en',selectedTask:state.open===null?null:records.find(r=>r[0]===state.open)?.[1]||null})}
mountViewer(el('structure'),el('expand'),paint)
bindZoom(stage,()=>!root.hidden&&hasStructure()&&!drag,()=>state.zoom,z=>{state.zoom=z;lastHover=null;control()},1.8,paint)
new ResizeObserver(()=>{grain();paint()}).observe($('.sheet'))
new ResizeObserver(paint).observe(stage)
styleSheet()
if(globalThis.Tweak){
 const tweak=new Tweak({container:root,onChange:styleSheet})
 tweak.addSlider(design,'texture',{label:'종이 질감',min:0,max:22,unit:'%'})
 tweak.addColorPicker(design,'stock',{label:'종이 색상',reference:'--stock'})
 tweak.addSelect(design,'typography',{label:'제목 서체',options:[{label:'세리프',value:'serif'},{label:'산세리프',value:'sans'}]})
 tweak.addSelect(design,'finish',{label:'리본 표현',options:[{label:'망점 인쇄',value:'stipple'},{label:'연속 음영',value:'smooth'}]})
}
async function loadPanel(){
 const rows=await readPanel(el('data'))
 if(rows.length!==2243)throw new Error('Task count')
 const rank=new Map([...picks,405].map((v,i)=>[v,i]))
 rows.sort((a,b)=>(rank.get(a[0])??999)-(rank.get(b[0])??999))
 records=rows.map((r,i)=>{
  const row=[...r.slice(0,6),i,...r.slice(6)]
  row.slot=r.slot
  row.test=r.test
  row.definition=r.definition
  row.indexText=normalizedQuery([r[0],r[1],r[2],r[3],...r.slice(6),titleFor(row),provider(row),pcategories[row[9]],...known[r[0]]||[],({regression:'회귀 수치',positive_unlabeled:'PU 분류 판정 O/X',explicit_pn:'일반 분류 판정 O/X'})[r[3]]||''].join(' '))
  return row
 })
 loaded=true
 render()
}
loadPanel().catch(()=>{catalogFailed=true;render()})
/* prot:export:start */
wireOutput(el,protFiles,trans,path,f=>{
 const xyz=isXYZ(),mode=state.input,at=f?.at??0,rot=state.rot.slice(),shape=state.mode
 const rows=f?.rows||[{index:0,name:pairedNow()?structures[state.mol].pdb:xyz?'Structure':'Sequence',text:inputValue(),sample:!xyz&&pairedNow()?state.mol:undefined}]
 for(const r of rows){
  if(r.error)continue
  try{
   if(xyz){
    r.points=r.index===at&&hasStructure()?current3D().ca:parsePositions(r.text).ca
    if(r.index===at&&hasMap()){
     r.seq=sequenceForDisplay()
     r.seqOrigin=protein.inverse?.status==='preview'?'reference':'predicted'
    }
   }else{
    r.seq=parseSequence(r.text)
    if(r.index===at&&hasStructure()){
     r.points=current3D().ca
     r.xyzOrigin=displayingReference()?'reference':'predicted'
    }
   }
   if(r.index===at&&hasStructure())r.structure=current3D()
  }catch{r.error=true}
 }
 function picture(r,kind){
  if(kind==='map')return sequenceDrawing(r.seq,residuePalette)
  const p=r.structure||{ca:r.points,coor:r.points,segs:r.points.map(()=>null),mesh:{}}
  const canvas=document.createElement('canvas')
  project(canvas,p,r.structure?shape:'trace',r.structure?rot:poses[0],1,{width:680,height:510})
  return canvas
 }
 return {mode,at,rows,picture,preferred:xyz?'trace':'map',
  live:localInference&&!xyz,
  tasks:!xyz&&loaded&&(!localInference||predictor.ready)?records:[],
  filtered:!xyz&&loaded&&(!localInference||predictor.ready)?matchedTasks():[],
  describe:(t,i)=>({name:titleFor(t),source:provider(t),id:t[1],result:proteinResult(t,i),score:t[3]!=='regression'?proteinScore(t,i):null,unit:punit(t)})}
})
/* prot:export:end */
})()
