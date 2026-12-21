const fileFormats={mol:'smi smiles mol sdf csv tsv txt',seq:'fasta fa faa csv tsv txt',xyz:'pdb ent cif mmcif csv txt'}
const fileIcon='M16 10.5l-6.7 6.7a4.4 4.4 0 0 1-6.2-6.2L12 2.1a3.1 3.1 0 0 1 4.4 4.4l-8.6 8.6a1.7 1.7 0 0 1-2.4-2.4l7.2-7.2'
function attachFiles(el,mode,tr,path,inspect,apply){
 const form=el('form'),input=el('file'),open=el('openfile'),entry=el('entry')
 const section=app.querySelector('#cf-filebar').content.cloneNode(true)
 const get=key=>section.querySelector('.'+key)
 const drop=get('droptarget'),bar=get('fileline'),name=get('filenames'),count=get('filemeta'),pick=get('records'),remove=get('discard'),notice=get('notice')
 form.querySelector('.sourcebox').after(section)
 const slots=new Map()
 const exp=el('export')
 const slot=()=>{if(!slots.has(mode()))slots.set(mode(),{files:[],index:0});return slots.get(mode())}
 const current=()=>slot().files[slot().index]
 const row=()=>current()?.rows[current().at]
 let epoch=0,shown=null,locale='',busy=false,drag=0,origin=''
 function note(text='',bad=false){promptLine(notice,text,bad)}
 function stop(){
  ++epoch;busy=false;exp.disabled=false;drag=0;drop.hidden=true;note()
 }
 function reset(){stop();slots.delete(mode());shown=null;bar.hidden=true}
 function edit(value){
  stop()
  const r=row()
  if(!r)return
  const f=current()
  if(r.error)f.bad--
  r.text=value;r.modified=true;delete r.molfile;delete r.is3D;delete r.error;delete r.info;delete r.sample
  if(shown===f)pick.options[f.at].text=label(r,f.at)
 }
 const label=(r,i)=>(r.error?'!  ':r.modified?'*  ':'')+(i+1)+'   ·   '+r.name
 function update(){
  const m=mode(),formats=fileFormats[m].split(' '),s=slot(),f=current()
  const key=m+tr('en','ko')
  if(locale!==key){
   if(locale&&locale.slice(0,-2)!==m)stop()
   locale=key;shown=null
   input.accept=formats.map(v=>'.'+v).join(',')
   const list=formats.join(' · ').toUpperCase()
   open.innerHTML=path(fileIcon,17)+tr('Attach file','파일 첨부')
   open.setAttribute('data-tooltip',list)
   open.setAttribute('aria-label',tr('Attach file','파일 첨부')+' · '+list)
   drop.firstElementChild.textContent=tr('Drop files here','여기에 파일을 놓으세요')
   drop.lastElementChild.textContent=list
   name.setAttribute('aria-label',tr('Attached files','첨부 파일'))
   pick.setAttribute('aria-label',tr('Choose record','항목 선택'))
   exp.innerHTML=path('M10 2v11m-4-4 4 4 4-4M3 13v4h14v-4',17)+tr('Export','내보내기')
   remove.innerHTML=path('M5 5l10 10M15 5 5 15',17)
   remove.setAttribute('aria-label',tr('Remove file','첨부 파일 제거'))
  }
  exp.disabled=busy
  bar.hidden=!f
  if(!f){shown=null;return}
  if(shown!==f){
   shown=f
   name.replaceChildren(...s.files.map((file,i)=>new Option((s.files.length>1?(i+1)+' / '+s.files.length+'   ':'')+file.name,i)))
   name.disabled=s.files.length===1;name.classList.toggle('single',name.disabled)
   const options=document.createDocumentFragment()
   f.rows.forEach((r,i)=>options.append(new Option(label(r,i),i)))
   pick.replaceChildren(options)
   pick.disabled=f.rows.length===1;pick.classList.toggle('single',pick.disabled)
   pick.hidden=pick.disabled&&row().name===f.base
  }
  name.value=String(s.index);pick.value=String(f.at)
  name.setAttribute('data-tooltip',f.name);pick.setAttribute('data-tooltip',row().name)
  count.textContent=prettyCount(f.rows.length)+tr(f.rows.length===1?' record':' records','개 항목')+(f.bad?' · '+tr(f.bad+' invalid','오류 '+f.bad+'개'):'')
 }
 async function choose(){
  const r=row()
  note(r?.error||'',!!r?.error)
  update();await apply(r)
 }
 name.onchange=()=>{stop();slot().index=+name.value;choose()}
 pick.onchange=()=>{stop();current().at=+pick.value;choose()}
 remove.onclick=()=>{
  stop()
  const s=slot()
  s.files.splice(s.index,1);s.index=Math.max(0,Math.min(s.index,s.files.length-1));shown=null
  choose();if(!current())el('input').focus({preventScroll:true})
 }
 function examine(r,m){
  if(r.error)return
  try{
   if(!r.text.trim())throw Error(tr('Empty input.','입력값이 비어 있습니다.'))
   if(r.text.length>el('input').maxLength)throw Error(tr('This record exceeds the input length limit.','입력 가능한 길이를 초과한 항목입니다.'))
   inspect(r,m)
  }catch(e){r.error=e.message}
 }
 async function read(files){
  if(!files.length)return
  stop()
  const m=mode(),ticket=epoch,s=slot(),added=[],warnings=[]
  const cancelled=()=>ticket!==epoch||m!==mode()
  busy=true;update();note(tr('Reading files…','파일을 읽는 중입니다…'))
  let last=window.performance.now()
  try{
   for(const file of files){
    const ext=file.name.split('.').pop().toLowerCase(),base=file.name.replace(/\.[^.]+$/,'')||file.name
    try{
     if(!fileFormats[m].split(' ').includes(ext)||!file.name.includes('.'))throw Error(tr('Supported formats: ','지원 형식 · ')+fileFormats[m].split(' ').join(', '))
     const text=await file.text()
     if(cancelled())return
     if(!text.trim()||text.includes('\0'))throw Error(tr('Select a nonempty text file.','내용이 있는 텍스트 파일을 선택해 주세요.'))
     if(m==='mol')for(let i=0;i<65&&!window.OCL&&!cancelled();i++)await new Promise(ok=>setTimeout(ok,70))
     if(cancelled())return
     const rows=m==='xyz'?structureRecords(text,ext,base,tr):ext==='sdf'||ext==='mol'?molfileRecords(text,ext,base,window.OCL,tr):tableRecords(text,ext,base,m,tr)
     let bad=0
     for(const r of rows){
      if(window.performance.now()-last>46){
       await new Promise(ok=>setTimeout(ok,0));last=window.performance.now()
       if(cancelled())return
      }
      examine(r,m);if(r.error)bad++
     }
     const at=rows.findIndex(v=>!v.error)
     if(at<0)throw Error(rows[0]?.error||tr('No usable records.','읽을 수 있는 항목이 없습니다.'))
     added.push({rows,base,at,bad,name:file.name})
    }catch(e){warnings.push(file.name+' · '+e.message)}
   }
   if(cancelled())return
   if(added.length){
    s.index=s.files.length;s.files.push(...added)
    await choose()
   }
  }finally{
   if(!cancelled()){busy=false;update();note(warnings.join(' / '),!!warnings.length)}
  }
 }
 open.onclick=()=>{origin=mode();input.click()}
 input.onchange=()=>{
  const files=Array.from(input.files);input.value=''
  if(!origin||origin===mode())read(files)
  origin=''
 }
 const hasFiles=e=>Array.from(e.dataTransfer?.types||[]).includes('Files')
 entry.ondragenter=e=>{if(hasFiles(e)){e.preventDefault();drag++;drop.hidden=false}}
 entry.ondragover=e=>{if(hasFiles(e)){e.preventDefault();e.dataTransfer.dropEffect='copy';drop.hidden=false}}
 entry.ondragleave=e=>{if(!entry.contains(e.relatedTarget)||--drag<=0){drag=0;drop.hidden=true}}
 entry.ondrop=e=>{
  if(!e.dataTransfer?.files.length)return
  e.preventDefault();drag=0;drop.hidden=true
  read(Array.from(e.dataTransfer.files))
 }
 function items(){
  const f=current()
  if(!f)return null
  const rows=f.rows.map((r,index)=>{
   const copy={...r,index}
   if(copy.modified){
    delete copy.error;delete copy.info;delete copy.sample
    examine(copy,mode())
   }
   return copy
  })
  return {...f,rows}
 }
 return {update,edit,reset,row,items,stop,clearAll(){stop();slots.clear();shown=null}}
}
