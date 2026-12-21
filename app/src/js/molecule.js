;
(()=>{
const root=app.querySelector('#cf-predict-mol'), $=s=>root.querySelector(s), el=id=>$('#cm-'+id)
const coords=JSON.parse(el('coords').textContent)
const plate=el('ball'),ctx=plate.getContext('2d'),select=el('stage')
const angles=[[.64,-.135,-.28],[-.42,.25,-.12],[.52,-.08,-.32]]
const design={stock:'#f6f6f3',texture:8,typography:'serif',finish:'stipple'}
const initial={mol:0,atom:0,fullResults:false,dim:3,zoom:1,flatZoom:1,ko:true,expand:null,group:'all',kind:'all',page:0,q:'',rot:angles[0]}
let state={...initial},molecules,records=[],lookup=new Map(),total=0,loaded=false,drag=null
const trans=(en,ko)=>state.ko?ko:en
const n=x=>Number(x).toLocaleString('en-US')
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const number=(x,d=3)=>x==null?'—':(x!==0&&(Math.abs(x)<10**-d||Math.abs(x)>99999)?x.toExponential(2):x.toFixed(d)).replace('-','−')
const path=(d,w=16)=>'<svg aria-hidden="true" width="'+w+'" height="'+w+'" viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="'+d+'"/></svg>'
const add=path('M3 10h14M10 3v14',14),sub=path('M3 10h14',14)
el('emblem').innerHTML=Array.from({length:12},(_,i)=>'<ellipse cx="20" cy="20" rx="18.9" ry="7.1" transform="rotate('+15*i+' 20 20)"/>').join('')
for(const prefix of ['','flat-']){
 el(prefix+'out').innerHTML=sub;el(prefix+'in').innerHTML=add;el(prefix+'reset').innerHTML=path('M3.2 8a7 7 0 1 1 .9 6M3 3v5h5')
}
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
let raf=0
function paint(){
 cancelAnimationFrame(raf)
 if(!canPaint())return
 raf=requestAnimationFrame(draw)
}
function draw(){
 if(!canPaint())return
 renderBall(plate,shownMolecule(),select.getBoundingClientRect(),state.rot,state.zoom,!!userMolecule,true)
}
function renderBall(plate,d,rect,angles,zoom,invert,live=false){
 if(rect.width<2||rect.height<2)return
 const ctx=plate.getContext('2d')
 const quick=live&&(drag||wheelMotion.has(select))
 const res=sampleRatio(rect,quick?1.15:Math.max(2.4,Math.min(3,devicePixelRatio*2)),quick)
 const w=Math.round(rect.width*res), h=Math.round(rect.height*res)
 if(plate.width!==w||plate.height!==h){plate.width=w;plate.height=h}
 const [ax,ay,az]=angles,cx=Math.cos(ax),sx=Math.sin(ax),cy=Math.cos(ay),sy=Math.sin(ay),cz=Math.cos(az),sz=Math.sin(az)
 const S={H:.249,C:.47,N:.451,O:.435,F:.394,S:.55,P:.56,Cl:.53,Br:.59,I:.64}
 const at=d.atoms.map(([e,a,b,c])=>{
 if(invert){b=-b;c=-c}
 const v=b*cx-c*sx,z=b*sx+c*cx,u=a*cy+z*sy
 return {e,x:u*cz-v*sz,y:v*cz+u*sz,z:z*cy-a*sy,r:S[e]??.48,neigh:[]}
 })
 const minX=Math.min(...at.map(a=>a.x-a.r)),maxX=Math.max(...at.map(a=>a.x+a.r))
 const minY=Math.min(...at.map(a=>a.y-a.r)),maxY=Math.max(...at.map(a=>a.y+a.r))
 const base=Math.min(w/(maxX-minX+.96),h/(maxY-minY+.66))
 const scale=(live&&drag?drag.fit*res:base)*zoom
 if(!drag)plate.dataset.fit=base/res
 for(const p of at){
 p.x=(p.x-(minX+maxX)*.5)*scale+w*.5
 p.y=(p.y-(minY+maxY)*.5)*scale+h*.5
 p.z*=scale;p.r*=scale
 }
 const buf=new Float32Array(w*h).fill(-1e6),tone=new Float32Array(w*h),material=new Uint8Array(w*h)
 for(const [i,j,order] of d.bonds){
 const a=at[i],b=at[j],dx=b.x-a.x,dy=b.y-a.y,dz=b.z-a.z
 const len=Math.hypot(dx,dy,dz),l=Math.hypot(dx,dy)
 a.neigh.push([dx/len,dy/len,dz/len,b.r/scale])
 b.neigh.push([-dx/len,-dy/len,-dz/len,a.r/scale])
 if(l<1)continue
 const ux=dx/l,uy=dy/l
 const R=scale*(order===3?.04:order===2?.049:(a.e==='H'||b.e==='H'?.071:.092))
 for(const k of (order===2?[-1,1]:order===3?[-1.45,0,1.45]:[0])){
 const ox=a.x-uy*k*.092*scale,oy=a.y+ux*k*.092*scale
 const x0=Math.max(0,Math.floor(Math.min(ox,ox+dx)-R)),x1=Math.min(w,Math.ceil(Math.max(ox,ox+dx)+R))
 const y0=Math.max(0,Math.floor(Math.min(oy,oy+dy)-R)),y1=Math.min(h,Math.ceil(Math.max(oy,oy+dy)+R))
 for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
 const f=(x-ox)*ux+(y-oy)*uy,t=((y-oy)*ux-(x-ox)*uy)/R
 if(Math.abs(t)>1||f<0||f>l)continue
 const s=Math.sqrt(1-t*t),q=f/l-s*R*dz/(l*len),z=a.z+q*dz+s*R*l/len
 const pi=y*w+x
 if(q<0||q>1||z<buf[pi])continue
 buf[pi]=z
 const light=(-.44*(-uy*t-ux*s*dz/len)-.62*(ux*t-uy*s*dz/len)+.65*s*l/len)
 const depth=Math.min(1,Math.min(q,1-q)*2.4)
 tone[pi]=Math.max(.015,Math.min(.92,.23+light*.65)*(.55+.45*depth)-Math.max(0,.49-s)*1.75)
 }
 }
 }
 for(const a of at){
 const pigment=({N:1,O:2,H:3,S:4,F:5,Cl:5,I:6,Br:2,P:7})[a.e]??0
 const x0=Math.max(0,Math.floor(a.x-a.r)),x1=Math.min(w,Math.ceil(a.x+a.r))
 const y0=Math.max(0,Math.floor(a.y-a.r)),y1=Math.min(h,Math.ceil(a.y+a.r))
 const albedo={C:.51,H:1.075,O:.69,N:.825}[a.e]??.82
 for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
 const nx=(x-a.x)/a.r,ny=(y-a.y)/a.r,t=1-nx*nx-ny*ny
 if(t<0)continue
 const nz=Math.sqrt(t),z=a.z+nz*a.r,pi=y*w+x
 if(z<=buf[pi])continue
 buf[pi]=z
 const light=Math.max(0,-.43*nx-.63*ny+.648*nz)
 const spec=Math.max(0,-.24*nx-.34*ny+.909*nz)
 let shade=0
 for(const adj of a.neigh){
 const align=Math.max(0,nx*adj[0]+ny*adj[1]+nz*adj[2])
 shade+=align**6*adj[3]*1.32
 }
 const u=albedo*(.126+.887*light)+.14*light**6+.60*spec**20+.13*(1-nz)**2
 const edge=Math.min(1,t*a.r/res*.72)
 tone[pi]=Math.max(.006,Math.min(1.02,u-Math.min(.64,shade))*edge)
 material[pi]=pigment
 }
 }
 const im=ctx.createImageData(w,h),pixels=im.data,paper=design.finish==='stipple'&&!quick
 let random=2381
 const step=2*Math.PI/(res*1.9)
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
 const i=y*w+x
 if(buf[i]<-1e5)continue
 const raw=tone[i]
 let ton=raw
 if(paper){
 random=Math.imul(random,1664525)+1013904223>>>0
 const g=(random/4294967296)-.5
 const screen=.5+.215*Math.sin((x*.859+y*.512)*step)+.215*Math.sin((y*.859-x*.512)*step)+.31*g
 ton=raw*.34+.66*Math.min(1,Math.max(0,.5+(raw-screen)*4.6))
 }
 const k=i*4
 pixels[k]=12;pixels[k+1]=12;pixels[k+2]=11;pixels[k+3]=Math.round(255*(1-ton))
 dye(pixels,k,material[i],ton,raw)
 }
 ctx.putImageData(im,0,0)
 if(!live)return
 projected=at.map(a=>[a.x/res,a.y/res,a.r/res,a.z/res])
 atomMark()
}
plate.onpointerdown=e=>{
 if(e.button!==0||drag||!canPaint())return
 plate.setPointerCapture(e.pointerId)
 drag={id:e.pointerId,moved:false,x:e.clientX,y:e.clientY,rot:[...state.rot],fit:Number(plate.dataset.fit||45)}
}
plate.onpointermove=e=>{
 if(!drag){previewAtom(e);return}
 if(drag.id!==e.pointerId)return
 if(!drag.moved&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<3)return
 drag.moved=true;nearAtom=-1
 state.rot=[drag.rot[0]-(e.clientY-drag.y)*.012,drag.rot[1]+(e.clientX-drag.x)*.012,drag.rot[2]]
 paint()
}
plate.onlostpointercapture=()=>{if(drag){drag=null;paint();save()}}
plate.onpointerup=plate.onpointercancel=e=>{
 if(drag?.id!==e.pointerId)return
 pickAtom(e,drag.moved)
 if(plate.hasPointerCapture(e.pointerId))plate.releasePointerCapture(e.pointerId)
}
function save(){hub.save()}
function restore(data){
 molFiles.clearAll();++requestId
 const obj=data?.privateContent?.molecule
 state={...initial,...obj}
 molEditing=!!obj&&obj.sample!==true;userMolecule=null;molFeedback='';molError=false
 resetInteraction(false)
 delete state.sample
 if(molEditing)field.value=''
 if(![0,1,2].includes(state.mol))state.mol=0
 if(!Array.isArray(state.rot)||state.rot.length!==3||!state.rot.every(Number.isFinite))state.rot=angles[state.mol]
 if(!Number.isFinite(state.zoom)||state.zoom<.6||state.zoom>1.6)state.zoom=1
 if(!Number.isFinite(state.flatZoom)||state.flatZoom<.6||state.flatZoom>1.8)state.flatZoom=1
 if(![2,3].includes(state.dim))state.dim=3
 delete state.view
 state.fullResults=!molEditing&&state.fullResults===true
 if(!['all','featured','property','target','role','admet'].includes(state.group))state.group='all'
 if(!['all','c','r'].includes(state.kind))state.kind='all'
 if(!Number.isInteger(state.page)||state.page<0)state.page=0
 if(typeof state.q!=='string')state.q=''
 if(!lookup.has(state.expand))state.expand=null
 if(!loaded&&state.group!=='featured')state.group='all'
 render()
}
const highlight=[4972,5153,3539,12,64,9]
const en={4972:'Water solubility',5153:'Partition coefficient',3539:'Melting point',12:'Metabolite',64:'Biochemical role',9:'Biological role',5105:'Melting point · Patiny'}
const ko={4972:'수용해도',5153:'분배계수',3539:'녹는점',12:'대사산물',64:'생화학적 역할',9:'생물학적 역할'}
const ico=(open)=>'<span class="plus">'+(open?sub:add)+'</span>'
const direction=t=>!!(t[10]&1)
const unitMap={'degree_Celsius':'°C','log10 mol/L':'log₁₀(mol/L)','log10 partition/distribution coefficient':'log P/D','log10 distribution coefficient':'log D','negative log10(molar concentration)':'−log₁₀ M','-log10(activity / mol/L)':'−log₁₀ M','pXC50 = -log10(XC50 / mol/L)':'pXC50','-log10(Ki / mol/L)':'pKᵢ','-log10(EC50 / mol/L)':'pEC₅₀','-log10(IC50 / mol/L)':'pIC₅₀','pIC50 (-log10 mol/L)':'pIC₅₀','-log10 mol/L':'−log₁₀ M','macroscopic pKa':'pKₐ','percent':'%','percent unbound':'%','percent compound remaining':'%','0-100 rating points':'/ 100','percent inhibition at1uM':'% (1 µM)','percent inhibition at10uM':'% (10 µM)','10^-6 cm/s':'10⁻⁶ cm/s','micromolar':'µM','mg/m3':'mg/m³','mg/kg-day':'mg/kg/day','A/m^2':'A/m²','Hartree':'Ha','kelvin':'K','Bohr^2':'a₀²','Bohr^3':'a₀³','Debye':'D','atomic unit oscillator strength (length representation)':'a.u.','dimensionless Emax vs positive control':'Emax','dimensionless positive-control-relative Emax':'Emax','dimensionless efflux ratio':'','Echo-MS integrated peak area native instrument units':'a.u.'}
const units=t=>t[0]===5153?'log P':t[4]==='unknown'||!t[4]?'':unitMap[t[4]]??t[4]
const baseName=t=>state.ko?(ko[t[0]]||t[1]||t[14]):(en[t[0]]||t[14]||t[1])
function getName(t){
 const name=baseName(t)
 if(!direction(t)||!state.ko||name.includes('여부')||t[10]&4)return name
 if(t[2]==='ChEBI'){
  if(t[0]===64)return '생화학적 역할 유무'
  if(t[0]===9)return '생물학적 역할 유무'
  if(t[0]===12)return '대사산물 여부'
  if(t[0]===17)return '용도 기록 여부'
  return name+(/역할$/.test(name)?' 유무':' 해당 여부')
 }
 if(t[2]==='ExCAPE-ML')return name.replace(' · pXC50',' 활성 여부 · pXC50')
 if(t[2]==='OpenPOM')return name+' 기록 여부'
 if(t[2]==='MoleculeNet'&&t[0]>=2025&&t[0]<=2046)return name+' 기록 여부'
 if(t[2]==='ChEMBL-LSC'||t[2]==='PCBA'||t[2]==='FS-Mol'||t[2]==='LIT-PCBA')return name
 if(t[3]==='role')return name.replace(/^(.*?)( · .*|$)$/,(_,v,end)=>v+' 해당 여부'+end)
 if(t[7]==='Biodegradation')return '쉽게 생분해되는지 여부'
 return name.replace(/(억제|활성|차단|결합)( · |$)/,(_,v,delim)=>v+' 여부'+delim)
}
const molProvider=t=>direction(t)&&(t[10]&4)?trans('TDC · source label','TDC · 원본 라벨'):({BradleyOpenMeltingPoint:'Bradley',SangsterLogP:'Sangster LogP',CheminfoFlashPoint:'Cheminfo',PatinyMeltingPoint:'Patiny',MansouriReadyBiodegradation:'Mansouri',HuangBiodegradationCuratedSCS:'Huang',PSDI_PChProp:'PSDI'}[t[2]]||t[2])
const categories={role:['Role','역할'],property:['Property','물성'],target:['Target activity','표적 활성'],admet:['ADMET','ADMET'],Functional:['Functional assay','기능 시험'],Binding:['Binding assay','결합 시험'],Screening:['Screening','활성 선별'],Bioactivity:['Bioactivity','생물활성'],Toxicology:['Toxicology','독성'],Toxicity:['Toxicity','독성'],Odor:['Odor','향 특성'],Quantum:['Quantum property','양자화학 물성'],ADME:['ADME','ADME'],Physicochemical:['Physical property','물리화학적 특성'],Biodegradation:['Biodegradation','생분해성']}
const molCategory=t=>t[2]==='OpenPOM'?trans('Odor','향 특성'):t[3]==='role'?trans('Role or use','역할·용도'):t[7]==='Physicochemical'?trans('Property','물성'):trans(...(categories[t[7]]||categories[t[3]]))
const rawMol=(t,i)=>localInference?t.liveValue:t[5][i]
const above=(t,i)=>positiveLogit(rawMol(t,i))
function molOutcome(t,i,short=false){
 const v=rawMol(t,i),flag=t[10]
 if(!direction(t)){
  const unit=units(t)
  if((['nM','µM','mg/L','mg/m³','mg/kg','mg/kg/day','mL/min/kg','K','a.u.'].includes(unit)&&v<0)||((unit==='%'||unit==='/ 100')&&(v<0||v>100)))return outcome(trans('Out of range','범위 밖'),'','relative')
  return outcome(number(v,Math.abs(v)<.1?3:2),short?'':unit)
 }
 return binaryResult(v,trans,!!(flag&4))
}
const molDefinitions={
 4972:['The amount that dissolves in water, on a base-10 logarithmic scale.','물에 녹는 몰 농도에 상용로그를 취한 값입니다.'],
 5153:['The log ratio of concentrations in octanol and water.','옥탄올과 물 사이의 분배 비율을 상용로그로 나타냅니다.'],
 3539:['The temperature at which the solid melts.','고체가 액체로 바뀌는 온도입니다.'],
 12:['A substance formed or used in metabolism.','생물의 대사 과정에서 만들어지거나 사용되는 물질입니다.'],
 64:['A role in a biochemical reaction or process.','생화학 반응이나 그 과정에서 수행하는 역할입니다.'],
 9:['A role in a biological system.','생물체 안에서 수행하는 역할을 뜻합니다.'],
 0:['A molecule that can accept an electron, atom or chemical group.','다른 분자로부터 전자, 원자 또는 작용기를 받을 수 있는 물질입니다.'],
 1:['A molecule that can donate an electron, atom or chemical group.','다른 분자에 전자, 원자 또는 작용기를 전달할 수 있는 물질입니다.'],
 2:['A substance that counteracts oxidation.','산화를 억제하는 물질입니다.']
}
const specimenName=i=>trans('Molecule ','분자 ')+String(i+1).padStart(2,'0')
function arrows(key,i,l){
 const btn=(dir,name,shape,off)=>'<button data-'+key+'="'+dir+'" aria-label="'+name+'" '+(off?'disabled':'')+'>'+path(shape,17)+'</button>'
 return btn(-1,trans('Previous','이전'),'M17 10H2m6-6-6 6 6 6',key==='page'&&!i)+'<span>'+String(i+1).padStart(2,'0')+' / '+String(l).padStart(2,'0')+'</span>'+btn(1,trans('Next','다음'),'M3 10h15m-6-6 6 6-6 6',key==='page'&&i+1>=l)
}
function molMeaning(t){
 const name=baseName(t)
 if(t[0]===30)return trans('ChEBI uses this role for substances classified as antipsychotic agents. The model estimates whether this role would be recorded.','정신병적 증상을 완화하는 약물에 부여되는 분류입니다. 이 항목은 ChEBI에 해당 역할로 기록될지를 예측합니다.')
 if(t.definition)return t.definition[state.ko?0:1]
 if(molDefinitions[t[0]])return trans(...molDefinitions[t[0]])
 if(t[2]==='OpenPOM')return trans('Predicts whether the source odor profile lists “'+name+'”.','해당 분자의 냄새를 설명한 기록에 ‘'+name+'’ 특성이 포함되는지 예측합니다.')
 if(t[2]==='MoleculeNet'&&t[0]===2024)return trans('Models the FDA approval label recorded in ClinTox.','ClinTox에서 FDA 승인 약물로 기록된 분자를 구분하는 항목입니다.')
 if(t[2]==='MoleculeNet'&&t[0]>=2025&&t[0]<=2046)return trans('Predicts whether SIDER lists this adverse effect category.','SIDER에 이 범주의 이상반응이 기록됐는지를 예측합니다.')
 if(t[2]==='ExCAPE-ML'&&direction(t))return trans('Tests whether the activity of this molecule meets the pXC50 cutoff shown for the target.','이 표적에 대한 분자의 활성 지표가 항목명에 표시된 pXC50 값 이상인지 구분합니다.')
 if(t[10]&8)return trans('Checks for the role “'+name+'” in the source catalogue.','원자료에 ‘'+name+'’ 분류가 기록될지 예측합니다.')
 if(t[10]&4)return trans('This task predicts the original TDC label for “'+name+'”. O represents 1 and X represents 0.','‘'+name+'’에 대해 TDC 원자료의 라벨을 예측합니다. O는 1, X는 0에 해당합니다.')
 if(t[7]==='Biodegradation')return trans('Whether the molecule was classified as readily biodegradable.','시험에서 미생물에 의해 쉽게 분해되는 물질로 분류되는지 나타냅니다.')
 if(direction(t)){
  if(t[2]==='FS-Mol'||t[2]==='ExCAPE-ML'||t[2]==='LIT-PCBA')return trans('This test classifies molecules as active or inactive under the conditions of the named assay.','해당 시험에서 정한 조건에 따라 이 분자에 활성이 나타나는지 구분합니다.')
  return trans('Predicts how the source study labels the outcome of the “'+name+'” assay.','‘'+name+'’ 시험에서 이 분자가 양성으로 기록될 가능성을 모델이 평가합니다.')
 }
 if(t[2]==='BindingDB'){
  if(name.includes('IC50'))return trans('The concentration associated with a 50% reduction of the measured response in this assay.','이 시험에서 측정한 반응을 절반으로 줄이는 데 해당하는 농도입니다.')
  if(name.includes('EC50'))return trans('The concentration associated with half the maximum response in this assay.','해당 시험의 최대 반응 중 절반이 나타나는 농도입니다.')
  return trans('A binding or inhibition constant for the named target. Smaller values indicate stronger association under comparable conditions.','이 표적과의 결합 또는 억제 특성을 나타내는 상수입니다. 같은 시험 조건에서는 값이 작을수록 상호작용이 강합니다.')
 }
 if(t[2]==='ChEMBL'||t[2]==='FS-Mol'||t[2]==='ExCAPE-ML'||t[2]==='MoleculeACE')return trans('The activity measurement uses a negative base-10 logarithm of molar concentration. A higher value corresponds to a lower concentration.','활성 농도(mol/L)의 상용로그에 음수를 취한 값입니다. 값이 클수록 같은 반응에 해당하는 농도는 낮습니다.')
 if(t[2]==='pKaHub')return trans('The pH associated with the indicated change in charge state.','해당 전하 상태 사이에서 양성자가 얼마나 쉽게 떨어져 나가는지를 나타내는 값입니다.')
 if(t[2]==='SangsterLogP')return trans('The log concentration ratio between two phases under the specified conditions.','주어진 조건에서 두 용매에 나뉘어 녹은 물질의 농도 비율을 상용로그로 나타냅니다.')
 if(t[2]==='DREAM')return trans('A summary of the ratings given to this odor descriptor, on a scale of 0 to 100.','냄새 특성을 0~100점으로 평가한 기록에서 구한 지표입니다.')
 if(t[4]==='degree_Celsius'&&name.includes(trans('Melting','녹는점')))return trans(...molDefinitions[3539])
 return trans('The value of “'+name+'” under the measurement conditions reported by '+molProvider(t)+'.',molProvider(t)+'의 측정 조건에서 얻은 ‘'+name+'’ 값을 예측하는 항목입니다.')
}
function moleculeReading(t,i){
 const yn=above(t,i),name=baseName(t)
 if(direction(t)){
  if(t[10]&4)return trans('The model predicts source label '+(yn?'1 (O)':'0 (X)')+'. The biological meaning of these codes has not been verified.', '이 분자의 예측 라벨은 '+(yn?'1(O)':'0(X)')+'입니다. 각 숫자가 어떤 실험 결과를 뜻하는지는 확인되지 않았습니다.')
  if(t[0]===30)return yn?trans('The model assigned the antipsychotic role. This does not establish clinical efficacy.','모델은 이 분자를 항정신병제로 분류했습니다. 실제 약효를 확인한 결과는 아닙니다.'):trans('The model did not assign the antipsychotic role. This result cannot rule out a pharmacological effect.','모델은 이 분자를 항정신병제로 분류하지 않았습니다. 이 결과만으로 약리 작용의 유무를 판단할 수는 없습니다.')
  if(t[0]===12)return yn?trans('The model classified this molecule as a metabolite.','모델은 이 분자를 대사산물로 분류했습니다.'):trans('The model did not classify this molecule as a metabolite. The catalogue may be incomplete.','모델은 이 분자를 대사산물로 분류하지 않았습니다. 기록이 누락된 사례도 있어 실제 역할은 다를 수 있습니다.')
  if(t[0]===64||t[0]===9)return yn?trans('The model predicts a '+name.toLowerCase()+' for this molecule. This broad label does not specify the exact role.','이 분자에 '+name+'이 있을 것으로 예측했습니다. 어떤 역할인지는 이 항목만으로 특정할 수 없습니다.'):trans('The model did not assign this role. Missing annotations are possible.','이 분자에 해당 역할이 있을 것으로 예측하지 않았습니다. 실제 기록에는 누락이 있을 수 있습니다.')
  if(t[0]===2024)return trans('The predicted dataset label is '+(yn?'approved':'not approved')+'. Check the official record for actual status.','모델은 '+(yn?'승인':'미승인')+'으로 분류했습니다. 실제 승인 상태는 공식 기록에서 확인해야 합니다.')
  if(t[10]&8||t[0]>=2025&&t[0]<=2046){
   const positive=trans('The model predicts a record for “'+name+'”.','모델은 ‘'+name+'’ 항목에 해당한다고 예측했습니다.')
   const negative=trans('No “'+name+'” label was predicted. Unrecorded examples can still have this property.','모델은 ‘'+name+'’ 항목에 해당한다고 예측하지 않았습니다. 기록이 없는 사례도 있어 이 특성을 배제할 수는 없습니다.')
   return (yn?positive:negative)+(t[0]>=2025&&t[0]<=2046?trans(' This does not estimate individual risk.',' 개인의 이상반응 위험을 뜻하지 않습니다.'):'')
  }
  if(t[7]==='Biodegradation')return yn?trans('The molecule is predicted to be readily biodegradable.','이 분자는 쉽게 생분해될 것으로 예측됩니다.'):trans('The model did not classify this molecule as readily biodegradable.','이 분자는 쉽게 생분해되는 물질로 분류되지 않았습니다.')
  if(['ExCAPE-ML','LIT-PCBA','FS-Mol'].includes(t[2]))return yn?trans('This molecule is predicted to be active under the conditions of this assay.','이 시험 조건에서는 분자에 활성이 나타날 것으로 예측했습니다.'):trans('This molecule is predicted to be inactive under the conditions of this assay.','이 시험 조건에서는 분자에 활성이 나타나지 않을 것으로 예측했습니다.')
  return yn?trans('The model predicts a positive result in this assay.','모델은 해당 시험에서 양성 결과가 나올 것으로 예측했습니다.'):trans('The model predicts a negative result in this assay.','모델은 해당 시험에서 음성 결과가 나올 것으로 예측했습니다.')
 }
 const result=molOutcome(t,i),v=rawMol(t,i)
 if(result.cls==='relative')return trans('The output is outside the valid range. See the unmodified value in Model details.','예측값이 가능한 범위를 벗어나 해석하기 어렵습니다. 원래 값은 모델 상세 정보에서 확인할 수 있습니다.')
 if(t[0]===4972){
  const mm=prettyRaw(10**v*1000,3)
  return trans('The predicted concentration is about '+mm+' mmol/L. Solubility can vary with temperature and pH.','예상 수용해도는 약 '+mm+' mmol/L입니다. 실제 용해도는 온도와 pH에 따라 달라집니다.')
 }
 if(t[0]===5153){
  const ratio=prettyRaw(10**v,3)
  return trans('The concentration in octanol is predicted to be about '+ratio+' times the concentration in water.','옥탄올에서의 농도가 물에서의 농도의 약 '+ratio+'배일 것으로 예측했습니다.')
 }
 const output=valueText(result)
 if(t[0]===3539||t[0]===5105)return trans('The molecule is predicted to melt near '+output+'.','이 분자의 예상 녹는점은 '+output+'입니다.')
 if(t[4]==='unknown')return trans('The model returned '+output+'. The source does not specify the unit.','예측값은 '+output+'입니다. 원자료에서 단위를 확인할 수 없습니다.')
 return trans('Predicted value for this molecule under these conditions: '+output+'.','이 조건에서 예측한 값은 '+output+'입니다.')
}
function evidence(t){
 const i=state.mol,cl=direction(t),facts=[],flag=t[10],v=rawMol(t,i)
 if(cl)facts.push([trans('Score','시그모이드 점수'),modelScore(sigmoid(v))],[trans('Logit','로짓'),prettyRaw(v,9)])
 else facts.push([trans('Raw output','원래 예측값'),prettyRaw(v,8)+(units(t)?' '+units(t):'')])
 let note=cl?scoreNotice(trans):''
 if(cl&&flag&4)note+=trans(' O and X refer to source labels 1 and 0.',' O와 X는 각각 원자료의 1과 0을 의미합니다.')
 if(flag&8)note+=trans(' Unlabelled examples served as controls.',' 분류 기록이 없는 사례를 비교 대상으로 사용했습니다.')
 if(flag&16)note=trans('The reference data are calculated values.','계산된 값을 정답 자료로 사용했습니다.')
 const interpret=moleculeReading(t,i)
 const extra=t[2]==='BindingDB'||t[2]==='ChEMBL'?t[8]:''
 return explanation({model:t.model,name:getName(t),english:en[t[0]]||t[14],meaning:molMeaning(t),interpret,extra,facts,note,source:t[2],id:t[6],index:t[0],mode:cl?'binary':'reg',test:t.test,encoded:!!(flag&4),recorded:!!(flag&8),errUnit:units(t)==='%'?'%p':units(t)},trans)
}
const field=el('input'),plane=el('plane')
let userMolecule=null,molEditing=false,molFeedback='',molError=false
let flatDrag=null,offsetX=0,offsetY=0
const shownMolecule=()=>molEditing?null:userMolecule?userMolecule.geometry:coords[state.mol]
const onlyFlat=()=>!!userMolecule&&!userMolecule.geometry&&!userMolecule.pending
const dimension=()=>onlyFlat()?2:state.dim
const canPaint=()=>!root.hidden&&dimension()===3&&!!shownMolecule()
// Atom centres in the three existing 580 x 330 drawings. Positions use the same indices as the stored conformers.
const flatSites=[
 [[406.1,277.6],[357.7,218.5],[282.4,230.8],[255.4,302.4],[234,171.7],[261,100.3],[201.4,52.5],[137.6,94.4],[157.7,168.1],[110,227.7],[336.4,87.9],[363.4,16.5],[384.7,147],[460.1,134.9]],
 [[486.3,228.7],[427.5,175.6],[444,98.4],[352.1,200.2],[293.4,147],[309.9,69.5],[251.1,16.5],[175.8,40.9],[159.3,118.3],[218.1,171.3],[201.5,248.8],[260.3,302],[126.2,273.3]],
 [[29,185.5],[114,162.8],[136.8,78],[176.2,225],[261.2,202.2],[323.4,264.4],[408.4,241.6],[431.2,156.6],[516.2,134.1],[369,94.4],[284,117.2]]
]
const symbols='H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split(' ')
const names={H:'Hydrogen 수소',B:'Boron 붕소',C:'Carbon 탄소',N:'Nitrogen 질소',O:'Oxygen 산소',F:'Fluorine 플루오린',Si:'Silicon 규소',P:'Phosphorus 인',S:'Sulfur 황',Cl:'Chlorine 염소',Br:'Bromine 브로민',I:'Iodine 아이오딘',Se:'Selenium 셀레늄',Li:'Lithium 리튬',Na:'Sodium 나트륨',K:'Potassium 칼륨',Mg:'Magnesium 마그네슘',Ca:'Calcium 칼슘',Al:'Aluminium 알루미늄',Cu:'Copper 구리',Mn:'Manganese 망가니즈',Zn:'Zinc 아연',Pt:'Platinum 백금',Fe:'Iron 철',Co:'Cobalt 코발트',Ni:'Nickel 니켈',Ag:'Silver 은',Au:'Gold 금'}
let sites=[],projected=[],nearAtom=-1
const atomButtons=positionButtons(el,arrows,selectAtom)
function atomMark(){
 structureMarker(el('marker'),projected,state.atom,nearAtom,el('atom').firstElementChild.textContent,shownMolecule()?.bonds)
}
function flatProjection(){
 const svg=el('sketch').querySelector('svg'),t=svg?.getScreenCTM()
 if(!t)return
 const r=el('marker').getBoundingClientRect()
 projected=sites.map(({xy:[x,y],e})=>{
  const pt=new DOMPoint(x,y).matrixTransform(t)
  const size=userMolecule?8:15
  return [pt.x-r.left,pt.y-r.top,Math.max(6,e==='C'?7:Math.abs(t.a)*size)]
 })
 atomMark()
}
function selectAtom(i){
 if(!sites[i])return
 state.atom=i;nearAtom=-1
 const site=sites[i],e=site.e,idx=site.id+1
 const name=names[e]?.split(' ')[state.ko?1:0]||'',number=symbols.indexOf(e)+1
 const title=e+' '+idx
 el('atom').firstElementChild.textContent=title
 el('element').textContent=name
 el('atomic').textContent=number?trans('Atomic number ','원자 번호 ')+number:''
 const bar=el('cursor')
 bar.value=String(i+1)
 bar.setAttribute('aria-valuetext',[title,name,el('atomic').textContent].filter(Boolean).join(' · '))
 atomButtons(i,sites.length,state.ko,'atom')
 atomMark()
}
function atomControls(){
 const mol=shownMolecule(),flat=dimension()===2
 const prev=sites[state.atom]
 if(flat){
  sites=userMolecule?userMolecule.drawing.sites:flatSites[state.mol].map((xy,id)=>({xy,e:mol.atoms[id][0],id}))
 }else sites=mol?.atoms.map(([e],id)=>({id,e}))||[]
 let i=state.atom
 if(!Number.isInteger(i)||i<0)i=0
 if(prev&&mol){
  const bond=mol.bonds.find(([a,b])=>a===prev.id||b===prev.id)
  const parent=bond?.[0]===prev.id?bond[1]:bond?.[0]
  const same=sites.findIndex(a=>a.id===prev.id)
  i=same>=0?same:sites.findIndex(a=>a.id===parent)
 }
 const count=sites.length,bar=el('cursor')
 el('jump').hidden=el('readout').hidden=!count
 el('marker').style.display=count?'':'none'
 if(!count){projected=[];return}
 bar.disabled=count<2
 bar.max=el('end').textContent=String(count)
 bar.setAttribute('aria-label',trans('Atom position','원자 위치'))
 selectAtom(i>=0&&i<count?i:0)
}
function hitAtom(e){
 const box=el('marker').getBoundingClientRect(),flat=dimension()===2
 let pick=-1,best=-Infinity
 projected.forEach(([x,y,r,z],i)=>{
  const d=Math.hypot(x-e.clientX+box.left,y-e.clientY+box.top)
  if(d>Math.max(r,flat?13:7,e.pointerType==='touch'?18:0))return
  const score=flat?-d:d>r?-1e6-d:z+Math.sqrt(Math.max(0,r*r-d*d))
  if(score>best){best=score;pick=i}
 })
 return pick
}
function previewAtom(e){
 const next=e?.pointerType==='mouse'?hitAtom(e):-1
 if(next!==nearAtom){nearAtom=next;atomMark()}
}
function pickAtom(e,moved){
 if(e.type!=='pointerup')return
 const i=moved?-1:hitAtom(e)
 if(i>=0)selectAtom(i)
 el('cursor').focus({preventScroll:true});save()
}
plate.onpointerleave=plane.onpointerleave=()=>previewAtom(null)
function resetInteraction(resetZoom=true){
 drag=null;flatDrag=null;offsetX=0;offsetY=0
 sites=[];projected=[];nearAtom=-1
 if(resetZoom)state.atom=0
 if(resetZoom)state.flatZoom=1
}
function transformPlane(){
 if(plane.hidden||!plane.clientWidth)return
 const x=plane.clientWidth*Math.max(0,state.flatZoom-1)/2
 const y=plane.clientHeight*Math.max(0,state.flatZoom-1)/2
 offsetX=Math.max(-x,Math.min(x,offsetX));offsetY=Math.max(-y,Math.min(y,offsetY))
 el('sketch').style.transform='translate('+offsetX+'px,'+offsetY+'px) scale('+state.flatZoom+')'
 plane.classList.toggle('pannable',state.flatZoom>1)
 flatProjection()
}
plane.onpointerdown=e=>{
 if(e.button!==0||molEditing||flatDrag)return
 plane.setPointerCapture(e.pointerId)
 flatDrag={id:e.pointerId,sx:e.clientX,sy:e.clientY,moved:false,x:e.clientX-offsetX,y:e.clientY-offsetY}
}
plane.onpointermove=e=>{
 if(!flatDrag){previewAtom(e);return}
 if(flatDrag.id!==e.pointerId)return
 if(!flatDrag.moved&&Math.hypot(e.clientX-flatDrag.sx,e.clientY-flatDrag.sy)<3)return
 flatDrag.moved=true;nearAtom=-1
 if(state.flatZoom<=1)return
 offsetX=e.clientX-flatDrag.x;offsetY=e.clientY-flatDrag.y;transformPlane()
}
plane.onpointerup=plane.onpointercancel=e=>{
 if(flatDrag?.id!==e.pointerId)return
 pickAtom(e,flatDrag.moved)
 flatDrag=null
 if(plane.hasPointerCapture(e.pointerId))plane.releasePointerCapture(e.pointerId)
}
plane.onlostpointercapture=()=>{flatDrag=null}
let submittedSmiles='',catalogFailed=false
const predictor=inferenceClient('smiles',root,el,trans,next=>{
 records=next
 lookup=new Map(records.map(t=>[t[0],t]))
},render)
function moleculeExample(i){
 submittedSmiles=''
 userMolecule=null;molEditing=false;molError=false;molFeedback=''
 resetInteraction()
 Object.assign(state,{mol:i,fullResults:false,expand:null,page:0,group:'all',q:'',kind:'all',rot:angles[i],zoom:1})
 field.value=coords[i].smiles
}
function foreignSvg(value){
 if(!window.SmilesDrawer)throw Error('offline')
 if(value.length>850||/\s/.test(value)||/[<>{}"'&]/.test(value))throw Error('syntax')
 const rings=value.replace(/\[[^\]]*\]/g,'').match(/%\d\d|\d/g)||[]
 const parity=new Set()
 for(const ring of rings)parity.has(ring)?parity.delete(ring):parity.add(ring)
 if(parity.size)throw Error('syntax')
 let graph=null
 SmilesDrawer.parse(value,g=>graph=g,()=>{})
 if(!graph)throw Error('syntax')
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
 svg.id='cm-foreign';svg.setAttribute('aria-hidden','true')
 const drawer=new SmilesDrawer.SvgDrawer({width:480,height:300,padding:10,compactDrawing:false})
 Object.assign(drawer.opts.themes.light,{C:'#10100f',N:'#295da3',O:'#b13e2d',S:'#9b6816'})
 const scratch=document.createElement('div')
 scratch.style.cssText='position:absolute;left:0;top:0;width:480px;height:300px;overflow:hidden;visibility:hidden;pointer-events:none'
 scratch.append(svg);app.append(scratch)
 try{
  drawer.draw(graph,svg,'light')
  svg.sites=drawer.preprocessor.graph.vertices.filter(v=>v.value.isDrawn!==false).map((v,id)=>({id,e:v.value.element.replace(/^./,c=>c.toUpperCase()),xy:[v.position.x,v.position.y]}))
  const b=svg.getBBox(),w=Math.max(b.width+16,64),h=Math.max(b.height+16,47)
  if(!b.width||!b.height||!Number.isFinite(w+h))throw Error('syntax')
  svg.setAttribute('viewBox',[b.x+(b.width-w)/2,b.y+(b.height-h)/2,w,h].join(' '))
  svg.setAttribute('preserveAspectRatio','xMidYMid meet')
  svg.style.width='100%';svg.style.height='100%'
  return svg
 }finally{scratch.remove()}
}
function projectedSvg(mol){
 const doc=new DOMParser().parseFromString(mol.toSVG(480,320,'cm-foreign'),'image/svg+xml')
 const svg=doc.documentElement
 if(svg.localName!=='svg')throw Error('syntax')
 svg.sites=Array.from(svg.querySelectorAll('circle.event'),node=>{
  const id=Number(node.id.split(':').pop())
  return {id,e:mol.getAtomLabel(id),xy:[+node.getAttribute('cx'),+node.getAttribute('cy')]}
 }).sort((a,b)=>a.id-b.id)
 for(const extra of svg.querySelectorAll('style,.event,script,foreignObject'))extra.remove()
 const colors={'rgb(0,0,0)':'#121310','rgb(255,13,13)':'#b13e2d','rgb(48,80,248)':'#295da3','rgb(255,255,48)':'#aa7519','rgb(31,240,31)':'#177349','rgb(144,224,80)':'#177349'}
 for(const node of svg.querySelectorAll('*')){
  for(const key of ['fill','stroke']){
   const color=node.getAttribute(key)?.replace(/\s/g,'')
   if(colors[color])node.setAttribute(key,colors[color])
  }
 }
 svg.setAttribute('stroke-linecap','round')
 svg.setAttribute('stroke-linejoin','round')
 svg.setAttribute('font-family','Arial, sans-serif')
 svg.setAttribute('aria-hidden','true')
 const scratch=document.createElement('div')
 scratch.style.cssText='position:absolute;left:0;top:0;visibility:hidden;pointer-events:none;overflow:hidden;width:480px;height:320px'
 scratch.append(svg);app.append(scratch)
 try{
  const b=svg.getBBox(),w=Math.max(148,b.width+18),h=Math.max(100,b.height+18)
  if(!Number.isFinite(b.x+b.y+w+h)||(!b.width&&!b.height))throw Error('syntax')
  svg.setAttribute('viewBox',[b.x+(b.width-w)*.5,b.y+(b.height-h)*.5,w,h].join(' '))
  svg.setAttribute('preserveAspectRatio','xMidYMid meet')
  return svg
 }finally{scratch.remove()}
}
function ballData(form){
  if(!form||!form.getAllAtoms())throw Error('missing')
  const atoms=Array.from({length:form.getAllAtoms()},(_,i)=>[form.getAtomLabel(i),form.getAtomX(i),form.getAtomY(i),form.getAtomZ(i)])
  const bonds=Array.from({length:form.getAllBonds()},(_,i)=>[form.getBondAtom(0,i),form.getBondAtom(1,i),form.getBondOrder(i)])
  if(atoms.some(a=>!a.slice(1).every(Number.isFinite))||bonds.some(([a,b])=>!atoms[a]||!atoms[b]||Math.hypot(...atoms[a].slice(1).map((v,j)=>v-atoms[b][j+1]))<.001))throw Error('invalid')
  return {atoms,bonds}
}
function makeConformer(entry,mol){
 if(userMolecule!==entry)return
 try{entry.geometry=ballData(entry.supplied?mol:new OCL.ConformerGenerator(42).getOneConformerAsMolecule(mol))}
 catch{entry.geometry=null}
 entry.pending=false
 if(userMolecule===entry){render();save()}
}
let requestId=0
async function submitMol(){
 const serial=++requestId
 const value=field.value.trim(),record=molFiles.row()
 if(localInference){
  submittedSmiles=value
  if(predictor.failed)predictor.clear()
  if(molEditing)render()
 }
 const index=record?.molfile?-1:coords.findIndex(v=>v.smiles===value)
 molError=false;molFeedback=''
 if(index!==-1){
  moleculeExample(index)
  if(!localInference)molFeedback=trans('Saved predictions loaded','저장된 예측값을 불러왔습니다.')
 }else{
  try{
   if(!value)throw Error('empty')
   if(!record?.molfile&&(value.length>850||/\s/.test(value)||/[<>{}"'&]/.test(value)))throw Error('syntax')
   if(!window.OCL){
    promptLine(el('notice'),trans('Loading the structure viewer…','구조 뷰어를 불러오는 중입니다.'))
    for(let i=0;i<50&&!window.OCL&&serial===requestId;i++)await new Promise(ok=>setTimeout(ok,75))
    if(serial!==requestId||field.value.trim()!==value)return
   }
   let molecule=null,drawing=null,facts=null
   const supplied=!!record?.is3D
   if(window.OCL){
    molecule=record?.molfile?OCL.Molecule.fromMolfile(record.molfile):OCL.Molecule.fromSmiles(value)
    if(!molecule.getAllAtoms())throw Error('syntax')
    molecule.validate()
    facts=molecule.getMolecularFormula()
    const flat=supplied?OCL.Molecule.fromMolfile(record.molfile):molecule
    if(supplied)flat.inventCoordinates()
    drawing=projectedSvg(flat)
   }else drawing=foreignSvg(value)
   const pending=!!molecule&&(supplied||!value.includes('.')&&molecule.getAllAtoms()<=80&&molecule.getRotatableBondCount()<=20)
   resetInteraction()
   userMolecule={value,drawing,geometry:null,pending,facts,supplied};molEditing=false
   Object.assign(state,{fullResults:false,zoom:1,expand:null,rot:angles[0]})
   const submitted=userMolecule
   if(pending)requestAnimationFrame(()=>requestAnimationFrame(()=>makeConformer(submitted,molecule)))
  }catch(error){
   userMolecule=null;molEditing=true;molError=true
   molFeedback=error.message==='empty'?trans('Enter a SMILES string.','SMILES를 입력해 주세요.'):error.message==='offline'?trans('The 2D renderer is unavailable. Try an example.','2D 시각화 모듈을 불러오지 못했습니다. 예시를 선택해 주세요.'):value.length>850?trans('This preview accepts up to 850 characters.','이 시안은 850자까지 그릴 수 있습니다.'):trans('Unable to draw this SMILES. Check the input.','구조를 그릴 수 없습니다. SMILES 표기를 확인해 주세요.')
  }
 }
 render();save()
}
field.addEventListener('input',()=>{
 ++requestId
 submittedSmiles=''
 molFiles.edit(field.value)
 const changed=!molEditing
 userMolecule=null;molEditing=true;molFeedback='';molError=false;state.fullResults=false;state.expand=null
 if(changed)resetInteraction()
 render()
 if(changed)save()
})
el('form').onsubmit=e=>{e.preventDefault();submitMol()}
el('go').onclick=submitMol
const molFiles=attachFiles(el,()=>'mol',trans,path,r=>{
 const v=r.text.trim()
 const i=r.molfile?-1:coords.findIndex(p=>p.smiles===v)
 if(i>=0)r.sample=i
 try{
  if(!r.molfile&&(v.length>850||/[\s<>{}"'&]/.test(v)))throw Error()
  if(!window.OCL){if(!r.molfile)return;throw Error()}
  const m=r.molfile?OCL.Molecule.fromMolfile(r.molfile):OCL.Molecule.fromSmiles(v)
  if(!m?.getAllAtoms())throw Error()
  m.validate()
  const f=m.getMolecularFormula()
  r.info=[f.formula,Number(f.relativeWeight.toFixed(6))]
 }catch{throw Error(v.length>850&&!r.molfile?trans('Up to 850 SMILES characters.','SMILES는 850자까지 표시합니다.'):trans('Invalid molecule.','분자 형식을 확인해 주세요.'))}
},async r=>{
 ++requestId;submittedSmiles='';userMolecule=null;molEditing=true;molError=false;molFeedback=''
 field.value=r?.text||'';field.scrollTop=field.scrollLeft=0
 resetInteraction();Object.assign(state,{q:'',page:0,group:'all',kind:'all',fullResults:false,expand:null})
 if(r&&!r.error)await submitMol()
 else {render();save()}
})
field.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing){e.preventDefault();submitMol()}}
el('clear').onclick=()=>{molFiles.reset();field.value='';field.dispatchEvent(new Event('input'));field.focus()}
el('example').onchange=e=>{if(e.target.value==='')return;molFiles.reset();++requestId;moleculeExample(+e.target.value);render();save()}
function molForm(){
 const sample=!molEditing&&!userMolecule,has3D=!!shownMolecule()
 predictor.update(sample?coords[state.mol].smiles:submittedSmiles,loaded?records:[])
 const available=localInference?predictor.ready:sample&&loaded
 el('name').textContent=trans('Molecular structure','분자 구조')
 el('label').textContent='SMILES'
 el('dimensions').setAttribute('aria-label',trans('Molecular view','구조 표시 방식'))
 el('title').textContent=hub.prediction(0,state.ko)
 predictor.describe(sample&&loaded?trans('Example ','예시 ')+String(state.mol+1).padStart(2,'0')+trans(' · Saved predictions',' · 저장된 예측값'):'',!field.value.trim())
 el('sketch').setAttribute('aria-label',trans('2D molecular structure','2D 분자 구조'))
 plate.setAttribute('aria-label',trans('3D molecular structure · Drag to rotate, click an atom to select','3D 분자 구조 · 드래그로 회전, 클릭으로 원자 선택'))
 if(!molEditing&&!userMolecule&&field.value!==coords[state.mol].smiles)field.value=coords[state.mol].smiles
 field.placeholder=trans('Enter SMILES','SMILES 입력')
 field.setAttribute('aria-invalid',String(molError))
 el('clear').setAttribute('aria-label',trans('Clear SMILES','SMILES 지우기'))
 el('clear').disabled=!field.value
 el('go').innerHTML=(predictor.busy?predictor.running():predictor.failed?predictor.retry():trans('Analyze','분석하기'))+path('M3 10h14m-6-6 6 6-6 6',15)
 el('go').disabled=!!userMolecule?.pending||predictor.busy
 el('go').hidden=!(predictor.busy||predictor.failed||molEditing&&!predictor.ready&&field.value.trim())
 molFiles.update()
 el('amount').textContent=(sample?trans('Example ','예시 ')+String(state.mol+1).padStart(2,'0')+' · ':'')+field.value.trim().length+trans(' characters','자')
 examples(el('example'),coords.map(m=>m.formula),state.ko)
 const fallback=onlyFlat()?trans('3D coordinates are unavailable for this input. Showing the 2D structure.','이 입력은 3D 좌표를 만들 수 없어 2D 구조로 표시합니다.'):''
 promptLine(el('notice'),molFeedback||fallback,molError)
 if(!available&&!predictor.busy)state.fullResults=false
 predictionMode(el,'link','select',available,loaded,state.fullResults,trans,path)
 const flat=dimension()===2
 el('facts').hidden=molEditing||(!sample&&!userMolecule?.facts)
 el('stage').hidden=flat||!has3D
 plane.hidden=molEditing||!flat
 el('no-3d').hidden=!molEditing&&(has3D||flat)
 expandControl(el('expand'),!el('stage').hidden||!plane.hidden)
 el('tools').hidden=molEditing
 if(molEditing){
  el('readout').hidden=el('jump').hidden=true
  el('marker').replaceChildren()
 }
 el('3d-tools').hidden=flat||!has3D
 el('2d-tools').hidden=!flat
 for(const button of el('dimensions').querySelectorAll('[data-dim]')){
  const dim=Number(button.dataset.dim)
  button.disabled=dim===3&&onlyFlat()
  button.setAttribute('aria-pressed',String(dim===dimension()))
 }
 if(flat){cancelAnimationFrame(raf);drag=null}
 else flatDrag=null
 if(!has3D){
  cancelAnimationFrame(raf);drag=null
  if(plate.width)plate.width=0
  el('formula').replaceChildren();el('mass').textContent=''
  el('no-3d').textContent=molEditing?trans('Enter SMILES or choose an example.','SMILES를 입력하거나 예시를 선택해 주세요.'):trans('Calculating 3D coordinates…','3D 좌표 계산 중…')
 }
 if(molEditing)el('sketch').replaceChildren()
 if(!available){
  el('highlights').replaceChildren()
  el('rows').replaceChildren()
  if(!loaded)el('absent').textContent=catalogFailed?trans('Unable to read the prediction catalog.','예측 항목을 불러오지 못했습니다.'):trans('Loading tasks…','항목 불러오는 중…')
  else if(!localInference)unlinked(el('absent'),state.ko,molEditing)
 }
}
function enteredMol(){
 if(el('sketch').firstChild!==userMolecule.drawing)el('sketch').replaceChildren(userMolecule.drawing)
 const f=userMolecule.facts
 if(f){
  el('formula').innerHTML=esc(f.formula).replace(/([A-Z][a-z]?)(\d*)/g,(_,s,n)=>'<span class="'+(s==='N'?'nitrogen':s==='O'?'oxygen':'carbon')+'">'+s+(n?'<sub>'+n+'</sub>':'')+'</span>')
  el('mass').textContent=Number.isFinite(f.relativeWeight)?f.relativeWeight.toFixed(2)+' g/mol':''
 }
 viewControls()
}
const directMol=predictionList(el,'highlights',{
 read:()=>state,data:()=>records,selected:()=>state.expand,
 query:q=>{state.q=q;state.page=0;state.expand=null},
 head:()=>headNames(trans),
 row(t,index){
  const open=state.expand===t[0]
  const cells=namedCells(getName(t),molOutcome(t,state.mol))
  return '<div class="resultitem"><button type="button" data-row="'+t[0]+'" data-ordinal="'+index+'" aria-expanded="'+open+'" class="resultcell">'+cells+ico(open)+'</button>'+(open?evidence(t):'')+'</div>'
 }
})
function overview(){
 const m=coords[state.mol]
 el('formula').innerHTML=m.formula.replace(/([A-Z])(\d*)/g,(_,s,n)=>'<span class="'+(s==='N'?'nitrogen':s==='O'?'oxygen':'carbon')+'">'+s+(n?'<sub>'+n+'</sub>':'')+'</span>')
 el('mass').textContent=(Math.round(m.mass*100)/100).toFixed(2)+' g/mol'
 if(el('sketch').dataset.example!==String(state.mol)||!el('sketch').querySelector('svg')||el('sketch').querySelector('#cm-foreign')){
  el('sketch').innerHTML=molecules[state.mol][2]
  el('sketch').dataset.example=String(state.mol)
 }
 viewControls()
}
function viewControls(){
 for(const [prefix,level,max] of [['',state.zoom,1.6],['flat-',state.flatZoom,1.8]]){
  const label=prefix?'2D ':'3D '
  el(prefix+'percent').textContent=Math.round(level*100)+'%'
  el(prefix+'in').disabled=level>=max;el(prefix+'out').disabled=level<=.6
  el(prefix+'out').setAttribute('aria-label',label+trans('Zoom out','축소'))
  el(prefix+'in').setAttribute('aria-label',label+trans('Zoom in','확대'))
  el(prefix+'reset').setAttribute('aria-label',label+trans('Reset view','시점 초기화'))
 }
 atomControls();transformPlane();paint()
}
function entry(t){
 const open=t[0]===state.expand
 const cells=namedCells(getName(t),molOutcome(t,state.mol))
 return '<div class="block"><button type="button" class="reportrow" data-row="'+t[0]+'" aria-expanded="'+open+'">'+cells+ico(open)+'</button>'+(open?evidence(t):'')+'</div>'
}
function matchedTasks(){
 const group=state.group
 const words=queryTerms(state.q)
 return (group==='featured'?highlight.map(id=>lookup.get(id)):records).filter(t=>(group==='all'||group==='featured'||t[3]===group)&&(state.kind==='all'||(state.kind==='c')===direction(t))&&words.every(k=>t.indexText.includes(k)))
}
function list(){
 const matches=matchedTasks()
 const per=7
 total=Math.max(1,Math.ceil(matches.length/per));state.page=Math.min(state.page,total-1)
 const shown=matches.slice(state.page*per,(state.page+1)*per)
 const head=reportHead(trans)
 el('rows').innerHTML=head+(shown.length?shown.map(entry).join(''):'<div class="blank">'+trans('No matching predictions','일치하는 예측 항목이 없습니다.')+'</div>')
 el('count').textContent=n(matches.length)+trans(' predictions','개 항목')
 el('pages').innerHTML=arrows('page',state.page,total)
}
function archive(){
 el('select').innerHTML='<span>'+specimenName(state.mol)+'</span><div class="arrows">'+arrows('move',state.mol,3)+'</div>'
 el('select').hidden=!!molFiles.row()||molEditing||!!userMolecule
 const options=o=>Object.entries(o).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('')
 el('group').innerHTML=options({all:trans('All tasks','전체'),featured:trans('Overview','대표 항목'),property:trans('Properties','물성'),role:trans('Roles','역할·용도'),admet:'ADMET',target:trans('Target activity','표적 활성')})
 el('kind').innerHTML=options({all:trans('All results','전체 결과'),r:trans('Values','수치 예측'),c:trans('Decisions','판정 결과')})
 el('group').value=state.group;el('kind').value=state.kind;el('search').value=state.q
 el('search').placeholder=trans('Search names, sources or IDs','항목명, 출처 또는 ID 검색')
 list()
}
function render(){
 root.lang=state.ko?'ko':'en'
 hub.controls(root,0,state.ko)
 el('lang').textContent=trans('한국어','English')
 molForm()
 if(!molEditing)userMolecule?enteredMol():overview()
 if(localInference?predictor.ready:loaded&&!molEditing&&!userMolecule){
  if(loaded&&state.fullResults)archive()
  else directMol.refresh()
 }
 if(localInference){
  el('code').textContent=predictor.badge()||'ChemFacet SMILES'
  el('version').textContent=predictor.model||'ChemFacet SMILES'
  return
 }
 el('code').textContent=userMolecule||molEditing||!loaded?trans('SMILES input','SMILES 입력'):specimenName(state.mol)+trans(' · Saved predictions',' · 저장된 예측값')
 el('version').textContent=userMolecule?.geometry&&userMolecule.supplied?trans('3D coordinates from file','첨부 파일의 3D 좌표'):userMolecule?.geometry?trans('Computed 3D conformer · OpenChemLib','계산된 3D 구조 · OpenChemLib'):userMolecule?trans('2D structure preview','2D 구조 미리보기'):molEditing?'ChemFacet SMILES':savedModel(false)
}
function replaceData([ms,ts]){
 molecules=ms
 records=ts
 const ix=new Map(highlight.map((id,i)=>[id,i]))
 records.sort((a,b)=>(ix.get(a[0])??999)-(ix.get(b[0])??999))
 lookup=new Map(records.map(t=>[t[0],t]))
 for(const t of records)t.indexText=normalizedQuery([t[0],t[1],t[2],t[3],t[4],t[6],t[7],t[8],t[12],t[14],getName(t),molProvider(t),en[t[0]]||'',ko[t[0]]||'',...(categories[t[3]]||[]),...(categories[t[7]]||[]),units(t),direction(t)?'classification 분류 판정':'regression 회귀 수치'].join(' '))
}
function pageChange(){
 state.page=0;state.expand=null
 list();save()
}
el('search').oninput=e=>{state.q=e.target.value;pageChange()}
for(const k of ['group','kind'])el(k).onchange=e=>{state[k]=e.target.value;pageChange()}
root.addEventListener('click',e=>{
 const b=e.target.closest('button')
 if(!b||b.disabled)return
 const d=b.dataset
 let focus=''
 if(d.dim){
  state.dim=Number(d.dim)
  molForm();viewControls();save()
  return
 }
 if(b===el('link')){
  Object.assign(state,{fullResults:!state.fullResults,group:'all',kind:'all',page:0,expand:null})
 }else if(b===el('lang')){state.ko=!state.ko;if(!molError)molFeedback=''}
 else if(d.move){
 state.mol=(state.mol+Number(d.move)+3)%3
 state.rot=angles[state.mol];state.zoom=1;resetInteraction();state.expand=null
 focus='#cm-select [data-move="'+d.move+'"]'
 }else if(d.page){
 state.page=Math.max(0,Math.min(total-1,state.page+Number(d.page)));state.expand=null
 focus='[data-page="'+d.page+'"]'
 }else if(d.row){
 state.expand=state.expand===+d.row?null:+d.row
 focus=(!state.fullResults?'#cm-highlights ':'#cm-rows ')+'[data-row="'+d.row+'"]'
 }else{
 if(b===el('flat-reset')){state.flatZoom=1;offsetX=offsetY=0}
  else if(b===el('flat-in')||b===el('flat-out'))state.flatZoom=wheelLevel(state.flatZoom,b===el('flat-in')?.2:-.2,1.8)
 else if(b===el('reset')){state.zoom=1;state.rot=angles[state.mol]}
  else if(b===el('in')||b===el('out'))state.zoom=wheelLevel(state.zoom,b===el('in')?.2:-.2,1.6)
 else return
 viewControls();save();return
 }
 render()
 if(focus)$(focus)?.focus({preventScroll:true})
 save()
})
molecules=JSON.parse(el('fallback').textContent)
hub.pages[0]={root,restore,paint,read:()=>({...state,sample:!molEditing&&!userMolecule}),show(ko){state.ko=ko;render();grain();paint()},summary:()=>({input:'SMILES',example:molEditing||userMolecule?null:state.mol+1,view:'view',atom:!molEditing&&!userMolecule?state.atom+1:null,dimension:molEditing?null:dimension(),language:state.ko?'ko':'en',selectedTask:molEditing||userMolecule||!lookup.has(state.expand)?null:getName(lookup.get(state.expand))})}
mountViewer(el('view'),el('expand'),viewControls)
bindZoom(select,()=>canPaint()&&!drag,()=>state.zoom,z=>{state.zoom=z;viewControls()},1.6,paint)
bindZoom(plane,()=>!root.hidden&&!plane.hidden&&!flatDrag,()=>state.flatZoom,(z,event)=>{
 const r=plane.getBoundingClientRect(),k=z/state.flatZoom
 offsetX=offsetX*k+(event.clientX-r.left-r.width/2)*(1-k)
 offsetY=offsetY*k+(event.clientY-r.top-r.height/2)*(1-k)
 state.flatZoom=z;viewControls()
},1.8,transformPlane)
new ResizeObserver(transformPlane).observe(plane)
new ResizeObserver(()=>{grain();paint()}).observe($('.sheet'))
new ResizeObserver(paint).observe(select)
styleSheet()
if(globalThis.Tweak){
 const tweak=new Tweak({container:root,onChange:styleSheet})
 tweak.addSlider(design,'texture',{label:'종이 질감',min:0,max:22,unit:'%'})
 tweak.addColorPicker(design,'stock',{label:'종이 색상',reference:'--stock'})
 tweak.addSelect(design,'typography',{label:'제목 서체',options:[{label:'세리프',value:'serif'},{label:'산세리프',value:'sans'}]})
 tweak.addSelect(design,'finish',{label:'3D 표현',options:[{label:'망점 인쇄',value:'stipple'},{label:'연속 음영',value:'smooth'}]})
}
async function unpack(){
 const hydrated=await readPanel(el('data'))
 if(hydrated.length!==6766)throw Error('Task count')
 replaceData([molecules,hydrated]);loaded=true;render()
}
unpack().catch(()=>{catalogFailed=true;render()})
/* mol:export:start */
wireOutput(el,molFiles,trans,path,f=>{
 const at=f?.at??0
 const rows=f?.rows||[{index:0,name:!molEditing&&!userMolecule?specimenName(state.mol):'Molecule',text:field.value.trim(),sample:molEditing||userMolecule?undefined:state.mol}]
 const rot=state.rot.slice()
 for(const r of rows){
  r.text=r.text.trim()
  if(!r.text)r.error=true
  if(r.error)continue
  if(!f&&molEditing&&!predictor.ready){
   try{
    if(r.text.length>850||/[\s<>{}"'&]/.test(r.text))throw Error()
    if(window.OCL){
     const m=OCL.Molecule.fromSmiles(r.text)
     m.validate()
     if(!m.getAllAtoms())throw Error()
    }else foreignSvg(r.text)
   }catch{r.error=true;continue}
  }
  if(r.sample!=null)r.geometry=coords[r.sample]
  if(r.index===at&&!molEditing)r.geometry=shownMolecule()
  r.flat=!!(window.OCL||r.sample!=null||window.SmilesDrawer)
  r.spatial=!!(r.geometry||window.OCL&&(r.is3D||r.index!==at&&!r.text.includes('.')))
 }
 function read(r){
  return r.molfile?OCL.Molecule.fromMolfile(r.molfile):OCL.Molecule.fromSmiles(r.text)
 }
 function structure(r,required=false){
  if(!r.geometry&&r.spatial){
   try{
    const m=read(r)
    if(r.is3D)r.geometry=ballData(m)
    else if(m.getAllAtoms()<=80&&m.getRotatableBondCount()<=20)r.geometry=ballData(new OCL.ConformerGenerator(42).getOneConformerAsMolecule(m))
   }catch{}
  }
  if(required&&!r.geometry)throw Error(trans('3D view unavailable. Select a 2D image.','3D 구조가 없는 항목입니다. 2D 이미지를 선택해 주세요.'))
  return r.geometry
 }
 function picture(r,kind){
  if(kind==='flat'){
   let svg
   if(r.sample!=null){
    const box=document.createElement('div')
    box.innerHTML=molecules[r.sample][2]
    svg=box.querySelector('svg')
   }else if(window.OCL){
    const m=read(r)
    if(r.is3D)m.inventCoordinates()
    svg=projectedSvg(m)
   }else svg=foreignSvg(r.text)
   const copy=svg.cloneNode(true)
   copy.removeAttribute('style')
   copy.setAttribute('width','1600');copy.setAttribute('height','960')
   copy.setAttribute('preserveAspectRatio','xMidYMid meet')
   return new XMLSerializer().serializeToString(copy)
  }
  const g=structure(r,true),canvas=document.createElement('canvas')
  renderBall(canvas,g,{width:740,height:480},r.index===at?rot:angles[r.sample??0],1,r.sample==null,false)
  return canvas
 }
 return {mode:'mol',rows,at,picture,preferred:dimension()===3?'spatial':'flat',
  molecular:r=>{if(!r.molfile)structure(r);return exportMolfile(r,r.name,trans)},
  live:localInference,
  tasks:loaded&&(!localInference||predictor.ready)?records:[],
  filtered:loaded&&(!localInference||predictor.ready)?matchedTasks():[],
  describe:(t,i)=>({name:getName(t),source:t[2],id:t[6]||t[0],result:molOutcome(t,i),score:direction(t)?sigmoid(rawMol(t,i)):null,unit:units(t)})}
})
/* mol:export:end */
})()
