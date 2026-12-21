const formatXYZ=(coords,precision=3)=>coords?'('+coords.map(x=>x!==0&&Math.abs(x)<.5*10**-precision?x.toExponential(2):x.toFixed(precision)).join(', ')+') Å':''
// All positions are in CSS pixels relative to the same drawing surface.
function structureMarker(mark,points,index,hover,label,edges=[]){
 const point=points?.[index],w=mark.clientWidth,h=mark.clientHeight
 if(!point||!w||!h){mark.replaceChildren();return}
 const [x,y]=point,side=x>w/2?1:-1,vertical=y<h/2?-1:1
 const width=Math.ceil(label.length*7.25),pad=7,gap=6
 const obstacles=[]
 const add=(u,v,r,weight)=>{
  if(Math.abs(u-x)<250+r&&Math.abs(v-y)<95+r)obstacles.push({u,v,r,weight})
 }
 points.forEach(([u,v,r],i)=>{if(i!==index)add(u,v,r||7,1)})
 for(const [a,b] of edges){
  if(!points[a]||!points[b])continue
  const [u,v]=points[a],[s,t]=points[b]
  const count=Math.min(48,Math.ceil(Math.hypot(s-u,t-v)/7))
  for(let j=1;j<count;j++)add(u+(s-u)*j/count,v+(t-v)*j/count,3,.35)
 }
 // Prefer a short 45-degree leader with room for its text and the fullscreen button.
 let best=null
 for(const dir of [side,-side]){
  const room=(dir>0?w-x:x)-width-gap-pad
  if(room<24)continue
  for(const dy of [36,-36,60,-60,76,-76,22,-22]){
   const ey=y+dy*vertical
   if(ey<13||ey>h-13)continue
   const leg=Math.min(Math.abs(dy),room-14),bend=x+dir*leg
   for(const reach of [84,114,146,60]){
    const span=Math.min(room,reach)
    if(span<leg+12)continue
    const tx=x+dir*span,ex=tx+dir*gap,mid=ex+dir*width*.5
    if(ey>h-60&&mid+width*.5>w-56)continue
    let cost=(dir===side?0:32)+(dy<0?9:0)+Math.abs(Math.abs(dy)-36)*.43+Math.abs(span-84)*.27
    if(best&&best.cost<=cost)continue
    for(const {u,v,r,weight} of obstacles){
     const ax=Math.abs(u-mid)-width*.5,ay=Math.abs(v-ey)
     if(ax<r+7&&ay<r+11)cost+=weight*150
     const px=dir*(u-x),py=v-y
     if(px>0&&px<span&&Math.abs(py)<95){
      const dist=px<leg?Math.abs(px*(ey-y)-py*leg)/Math.hypot(leg,dy):ay
      if(dist<r+2)cost+=weight*15*(1-dist/(r+2))
     }
     if(best&&cost>=best.cost)break
    }
    if(!best||cost<best.cost)best={cost,dir,bend,ey,tx,ex}
   }
  }
 }
 if(!best){mark.replaceChildren();return}
 const {dir,bend,ey,tx,ex}=best,anchor=dir>0?'start':'end'
 const d='M'+x+' '+y+'L'+bend+' '+ey+'H'+tx
 mark.innerHTML='<path d="'+d+'" fill="none" stroke="var(--stock)" stroke-width="2.6"/><path d="'+d+'" stroke="var(--focus)" fill="none" stroke-width=".95"/><circle cx="'+x+'" cy="'+y+'" r="4.6" fill="var(--focus)" stroke="var(--stock)" stroke-width="1.8"/><text x="'+ex+'" y="'+(ey+4)+'" text-anchor="'+anchor+'" fill="var(--ink)" style="font:500 12px var(--mono);paint-order:stroke;stroke:var(--stock);stroke-width:4px;stroke-linejoin:round"></text>'
 mark.lastElementChild.textContent=label
 const near=points[hover]
 if(near&&hover!==index)mark.insertAdjacentHTML('beforeend','<circle cx="'+near[0]+'" cy="'+near[1]+'" r="6.5" fill="none" stroke="var(--stock)" stroke-width="3"/><circle cx="'+near[0]+'" cy="'+near[1]+'" r="6.5" fill="none" stroke="var(--focus)" stroke-width="1"/>')
}
const wheelMotion=new WeakSet()
function sampleRatio(box,ratio,interactive){
 const budget=interactive?1200000:4400000
 return Math.min(ratio,Math.sqrt(budget/Math.max(1,box.width*box.height)),8192/Math.max(1,box.width,box.height))
}
const wheelLevel=(value,amount,max)=>Math.round(Math.max(.6,Math.min(max,value+amount))*100)/100
function bindZoom(surface,available,read,update,limit,paint){
 let pending=0,idle=0
 surface.addEventListener('wheel',e=>{
  if(!available()||e.ctrlKey||e.metaKey||e.shiftKey||!e.deltaY||Math.abs(e.deltaX)>Math.abs(e.deltaY))return
  const pixels=e.deltaY*(e.deltaMode===1?32:e.deltaMode===2?surface.clientHeight:1)
  const before=read()
  if(!activeViewer&&!idle&&(before>=limit&&pixels<0||before<=.6&&pixels>0))return
  e.preventDefault()
  e.stopPropagation()
  pending+=Math.max(-.2,Math.min(.2,-pixels/500))
  const after=wheelLevel(before,pending,limit)
  pending=after===limit||after===.6?0:pending-(after-before)
  if(before!==after){
   wheelMotion.add(surface)
   update(after,e)
  }
  clearTimeout(idle)
  idle=setTimeout(()=>{
   idle=0;pending=0
   if(wheelMotion.delete(surface)){paint();hub.save()}
  },155)
 },{passive:false})
}
let activeViewer=null
const currentFull=()=>document.fullscreenElement||document.webkitFullscreenElement
const supportsNative=el=>!!((document.fullscreenEnabled||document.webkitFullscreenEnabled)&&(el.requestFullscreen||el.webkitRequestFullscreen))
function expandControl(button,available){
 const full=activeViewer?.button===button
 const ko=button.closest('[lang]').lang==='ko'
 const native=full?currentFull()===activeViewer.panel:supportsNative(button)&&!currentFull()
 const label=native?(ko?(full?'전체 화면 종료':'전체 화면'):(full?'Exit fullscreen':'Fullscreen')):(ko?(full?'원래 크기로 돌아가기':'구조 크게 보기'):(full?'Restore viewer':'Expand viewer'))
 button.hidden=!available
 button.setAttribute('aria-label',label)
 button.setAttribute('aria-pressed',String(full))
 const path=full?'M3 8h5V3m8 0v5h5m0 8h-5v5M8 21v-5H3':'M9 3H3v6m12-6h6v6m0 6v6h-6M9 21H3v-6'
 button.innerHTML='<svg viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true" focusable="false"><path d="'+path+'"/></svg>'
 if(full&&!available)exitViewer()
}
function viewerSize(){
 const v=activeViewer
 if(!v)return
 const h=currentFull()===v.panel?innerHeight:Math.min(innerHeight,screen.availHeight||innerHeight)
 v.panel.style.setProperty('--view-height',Math.max(280,Math.round(h))+'px')
 v.panel.toggleAttribute('data-short',h<530)
 v.redraw()
}
function collapseViewer(v){
 if(activeViewer!==v)return
 activeViewer=null
 v.panel.classList.remove('viewer-open')
 v.panel.style.removeProperty('--view-height')
 v.panel.removeAttribute('data-short')
 delete app.dataset.viewer
 expandControl(v.button,!v.button.hidden)
 v.redraw()
 v.button.focus({preventScroll:true})
 window.scrollTo({top:v.scroll,left:0,behavior:'instant'})
 v.button.scrollIntoView({block:'nearest',inline:'nearest',behavior:'instant'})
}
async function exitViewer(){
 const v=activeViewer
 if(!v)return
 if(currentFull()===v.panel){
  try{await (document.exitFullscreen||document.webkitExitFullscreen).call(document)}catch{}
  if(currentFull()===v.panel)return
 }
 collapseViewer(v)
}
function mountViewer(panel,button,redraw){
 button.addEventListener('click',e=>{
  e.stopPropagation()
  if(activeViewer){exitViewer();return}
  fold(true)
  const v=activeViewer={panel,button,redraw,scroll:window.scrollY,native:false}
  app.dataset.viewer=panel.id
  panel.classList.add('viewer-open')
  expandControl(button,true)
  viewerSize()
  button.focus({preventScroll:true})
  const fitFrame=()=>{
   if(activeViewer!==v)return
   viewerSize()
   panel.scrollIntoView({block:'start',inline:'nearest',behavior:'instant'})
  }
  const enter=panel.requestFullscreen||panel.webkitRequestFullscreen
  if(supportsNative(panel)&&!currentFull()){
   try{
    Promise.resolve(enter.call(panel)).then(()=>{
     if(activeViewer!==v&&currentFull()===panel){
      const leave=document.exitFullscreen||document.webkitExitFullscreen
      if(leave)Promise.resolve(leave.call(document)).catch(()=>{})
     }else if(activeViewer===v&&currentFull()===panel)fullChanged()
    },fitFrame)
   }catch{fitFrame()}
  }else fitFrame()
 })
}
function fullChanged(){
 const v=activeViewer
 if(!v)return
 if(currentFull()===v.panel){v.native=true;expandControl(v.button,true);viewerSize()}
 else if(v.native)collapseViewer(v)
}
document.addEventListener('fullscreenchange',fullChanged)
document.addEventListener('webkitfullscreenchange',fullChanged)
window.addEventListener('resize',viewerSize)
document.addEventListener('keydown',e=>{
 if(!activeViewer)return
 if(e.key==='Escape'){e.preventDefault();e.stopPropagation();exitViewer();return}
 if(e.key!=='Tab')return
 const order=[...activeViewer.panel.querySelectorAll('button:not(:disabled),input:not(:disabled),summary')].filter(x=>x.getClientRects().length)
 const first=order[0],last=order.at(-1)
 if(!first)return
 if(!order.includes(document.activeElement)||document.activeElement===(e.shiftKey?first:last)){
  e.preventDefault();(e.shiftKey?last:first).focus()
 }
},true)
