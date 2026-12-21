function exportTrace(points,name,ext,tr=en=>en){
 const fail=()=>{throw Error(tr('Check the Cα coordinates.','Cα 좌표를 확인해 주세요.'))}
 if(!points?.length||points.some(p=>p.length!==3||!p.every(Number.isFinite)))fail()
 const id=String(name||'').replace(/[^a-zA-Z0-9_.-]+/g,'_').slice(0,56)||'ChemFacet'
 if(ext==='csv')return 'residue_index,x,y,z\r\n'+points.map((p,i)=>[i+1,...p].join(',')).join('\r\n')+'\r\n'
 if(ext==='pdb'){
  const n=points.length,field=(v,width)=>String(v).padStart(width)
  const overflow=()=>{throw Error(tr('Outside PDB field limits. Use mmCIF.','PDB 저장 범위를 초과했습니다. mmCIF를 선택해 주세요.'))}
  if(n>9999)overflow()
  const lines=['TITLE     '+id,'REMARK 900 CHEMFACET CA TRACE ONLY. CHAIN A. UNK = IDENTITY OMITTED.',
   'REMARK 900 SEQUENTIAL INDEX. OCCUPANCY AND B FACTOR ARE PLACEHOLDERS.']
  points.forEach((p,i)=>{
   const xyz=p.map(x=>{const v=x.toFixed(3);if(v.length>8)overflow();return field(v,8)}).join('')
   lines.push('ATOM  '+field(i+1,5)+'  CA  UNK A'+field(i+1,4)+'    '+xyz+'  1.00  0.00           C')
  })
  lines.push('TER   '+field(n+1,5)+'      UNK A'+field(n,4),'END')
  return lines.map(l=>l.padEnd(80)).join('\n')+'\n'
 }
 if(ext!=='cif'&&ext!=='mmcif')fail()
 const tags='group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num'
 const out=['data_'+id,'# ChemFacet CA trace only. UNK = identity omitted. Occupancy and B factor are placeholders.',
  "_entry.id '"+id+"'","_entity.id 1",'_entity.type polymer','_struct_asym.id A','_struct_asym.entity_id 1','#','loop_',
  ...tags.split(' ').map(t=>'_atom_site.'+t)]
 points.forEach((p,i)=>out.push(['ATOM',i+1,'C CA . UNK A 1',i+1,'?',...p,'1.00 0.00',i+1,'UNK A CA 1'].join(' ')))
 return out.join('\n')+'\n#\n'
}
function exportMolfile(row,name,tr=en=>en){
 const title=String(name||'ChemFacet').replace(/[\u0000-\u001f$]/g,' ').trim().slice(0,80)||'ChemFacet'
 const named=s=>title+'\n'+s.slice(s.indexOf('\n')+1).trimEnd()+'\n'
 if(row.molfile)return named(row.molfile.replace(/\r\n?/g,'\n'))
 const M=window.OCL?.Molecule
 if(!M)throw Error(tr('MOL/SDF writer unavailable.','MOL/SDF 변환 모듈을 불러올 수 없습니다.'))
 const mol=M.fromSmiles(row.text.trim())
 if(!mol?.getAllAtoms())throw Error(tr('Invalid SMILES.','SMILES를 확인해 주세요.'))
 const write=m=>m.getAllAtoms()>999||m.getAllBonds()>999?m.toMolfileV3():m.toMolfile()
 const code=mol.getIDCode(),flat=write(mol),g=row.geometry
 if(g?.atoms&&g.bonds){
  // Only reuse the displayed coordinates if the atom mapping and stereochemistry survive.
  const {atoms,bonds}=g,edges=new Set(bonds.map(([a,b])=>Math.min(a,b)+','+Math.max(a,b)))
  if(atoms.length!==mol.getAllAtoms())mol.addImplicitHydrogens()
  if(atoms.length!==mol.getAllAtoms()||edges.size!==mol.getAllBonds())return named(flat)
  for(let i=0;i<edges.size;i++){
   const a=mol.getBondAtom(0,i),b=mol.getBondAtom(1,i)
   if(!edges.has(Math.min(a,b)+','+Math.max(a,b)))return named(flat)
  }
  for(let i=0;i<atoms.length;i++){
   const [s,x,y,z]=atoms[i]
   if(s!==mol.getAtomLabel(i)||![x,y,z].every(Number.isFinite))return named(flat)
   mol.setAtomX(i,x);mol.setAtomY(i,y);mol.setAtomZ(i,z)
  }
  // A 2D wedge on an added hydrogen can conflict with the stereochemistry of the 3D coordinates.
  const lines=write(mol).split('\n')
  if(lines[3].includes('V2000')){
   lines[1]='  ChemFac'+' '.repeat(11)+'3D'
   for(let j=4+atoms.length;j<4+atoms.length+edges.size;j++){
    const line=lines[j]
    if(/^  [16]$/.test(line.slice(9,12)))lines[j]=line.slice(0,9)+'  0'+line.slice(12)
   }
  }
  const spatial=lines.join('\n')
  try{
   const fresh=M.fromMolfile(spatial)
   fresh.validate()
   if(fresh.getIDCode()===code)return named(spatial)
  }catch{}
 }
 return named(flat)
}
function* predictionTable(mode,items,tasks,tr,describe){
 const mol=mode==='mol'
 yield [
  tr('Input #','입력 번호'),tr('Input name','입력 이름'),tr('Prediction task','예측 항목'),
  tr('Result','예측 결과'),tr('Unit','단위'),tr('Sigmoid score','시그모이드 점수'),
  tr('Source','출처'),tr('Task ID','항목 ID'),tr('Task type','예측 유형'),
  tr('Raw output','원래 예측값'),tr('Raw unit','원래 단위'),tr('Logit','로짓'),
  tr('Test cases','테스트 건수'),tr('Test F1','테스트 F1'),tr('Test precision','테스트 정밀도'),
  tr('Test recall','테스트 재현율'),tr('Test AP','테스트 AP'),tr('Test AUROC','테스트 AUROC'),
  tr('Test R²','테스트 R²'),tr('Test MAE','테스트 MAE'),tr('Test RMSE','테스트 RMSE'),
  tr('Error unit','오차 단위'),tr('Sigmoid cutoff','시그모이드 임계값'),tr('Model','모델')
 ]
 const num=(v,f=1)=>Number.isFinite(v)?v*f:null
 for(const item of items){
  const i=localInference?0:item.sample
  if(!Number.isInteger(i)||i<0||i>2)continue
  for(const t of tasks){
   const {name,source,id,result,score,unit=result.unit}=describe(t,i)
   const binary=result.cls==='binary',reg=!binary
   const pu=!mol&&t[3]==='positive_unlabeled'
   const type=reg?tr('Regression','회귀'):pu?tr('PU classification','PU 분류'):
    mol&&t[10]&8?tr('Recorded vs unlabelled','기록·미기록 분류'):
    mol&&t[10]&4?tr('Source labels 1/0','원본 라벨 1/0 분류'):tr('Classification','분류')
   const raw=localInference?t.liveValue:t[mol?5:4][i],fraction=reg&&!mol&&t[11]==='fraction',scale=fraction?100:1
   const [,,n,,f1,pr,rec,ap,roc,r2,mae,rmse]=t.test||[]
   const value=binary||result.cls==='relative'?result.text:num(raw,scale)
   yield [
    item.index+1,item.name,name,value,reg?unit:null,binary?num(score):null,
    source,id,type,reg?num(raw):null,reg?(fraction?'fraction':unit):null,
    binary?num(raw):null,num(n),num(f1),num(pr),num(rec),num(ap),pu?null:num(roc),
    num(r2),num(mae,scale),num(rmse,scale),reg?(unit==='%'?'%p':unit):null,binary?0.5:null,t.model||savedModel(!mol)
   ]
  }
 }
}
async function exportZip(entries){
 const parts=[],central=[],enc=new TextEncoder(),names=new Set()
 const table=Uint32Array.from({length:256},(_,n)=>{
  for(let k=8;k--; )n=(n>>>1)^(n&1?0xedb88320:0)
  return n
 })
 let offset=0,length=0
 for(const [path,value] of entries){
  const name=enc.encode(path),file=value instanceof Blob?value:new Blob([value])
  if(!path||names.has(path)||/^[\\/]|(?:^|[\\/])\.\.(?:[\\/]|$)|\0/.test(path))throw Error('Invalid ZIP path')
  if(name.length>65535||names.size>=65535||offset+file.size+length+76+2*name.length>0xffffffff)throw Error('ZIP size limit')
  names.add(path)
  let crc=-1
  const reader=file.stream().getReader()
  for(;;){
   const block=await reader.read()
   if(block.done)break
   for(const b of block.value)crc=(crc>>>8)^table[(crc^b)&255]
  }
  const local=new DataView(new ArrayBuffer(30)),dir=new DataView(new ArrayBuffer(46))
  local.setUint32(0,0x04034b50,true)
  local.setUint16(4,20,true)
  local.setUint16(6,2048,true)
  local.setUint16(12,33,true)
  local.setUint32(14,~crc,true)
  for(const k of [18,22])local.setUint32(k,file.size,true)
  local.setUint16(26,name.length,true)
  dir.setUint32(0,0x02014b50,true)
  dir.setUint16(4,20,true)
  new Uint8Array(dir.buffer,6).set(new Uint8Array(local.buffer,4))
  dir.setUint32(42,offset,true)
  parts.push(local,name,file);central.push(dir,name)
  offset+=30+name.length+file.size;length+=46+name.length
 }
 const end=new DataView(new ArrayBuffer(22))
 end.setUint32(0,0x06054b50,true)
 for(const k of [8,10])end.setUint16(k,names.size,true)
 end.setUint32(12,length,true);end.setUint32(16,offset,true)
 return new Blob([...parts,...central,end],{type:'application/zip'})
}
async function exportBook(rows){
 const ns='http://schemas.openxmlformats.org/',rel=ns+'officeDocument/2006/relationships'
 const mime='application/vnd.openxmlformats-officedocument.spreadsheetml.',xml=ns+'spreadsheetml/2006/main'
 const links=s=>'<Relationships xmlns="'+ns+'package/2006/relationships">'+s+'</Relationships>'
 const link=(id,t,p)=>'<Relationship Id="r'+id+'" Type="'+rel+'/'+t+'" Target="'+p+'"/>'
 const files=[['_rels/.rels',links(link(1,'officeDocument','xl/workbook.xml'))]]
 const letters=i=>i>25?letters(Math.floor(i/26)-1)+String.fromCharCode(65+i%26):String.fromCharCode(65+i)
 const escape=s=>s.replace(/_x[\da-f]{4}_/ig,v=>'_x005F'+v).replace(/[\x00-\x08\x0b-\x0d\x0e-\x1f\ufffe\uffff]/g,c=>'_x'+c.charCodeAt(0).toString(16).padStart(4,'0')+'_').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
 let tabs='',rels='',types='',header,cols,widths,n=0,id=0,buf='',chunks=[]
 function append(row){
  buf+='<row r="'+(++n)+'">'
  for(let i=0;i<row.length;i++){
   const v=row[i]
   if(v==null)continue
   const s=String(v)
   if(s.length>32767||!cols[i])throw Error('Excel cell limit')
   if(n<=256)widths[i]=Math.min(52,Math.max(widths[i],s.replace(/[^\x00-\x7f]/g,'xx').length+4))
   buf+='<c r="'+cols[i]+n+'"'+(Number.isFinite(v)?'><v>'+s+'</v>':' t="inlineStr"><is><t xml:space="preserve">'+escape(s)+'</t></is>')+'</c>'
  }
  buf+='</row>'
  if(buf.length>524288){chunks.push(new Blob([buf]));buf=''}
 }
 function finish(){
  const p='worksheets/sheet'+(++id)+'.xml'
  tabs+='<sheet name="ChemFacet '+id+'" sheetId="'+id+'" r:id="r'+id+'"/>'
  rels+=link(id,'worksheet',p)
  types+='<Override PartName="/xl/'+p+'" ContentType="'+mime+'worksheet+xml"/>'
  const sizes=widths.map((w,i)=>'<col min="'+(i+1)+'" max="'+(i+1)+'" width="'+w+'" customWidth="1"/>').join('')
  const start='<worksheet xmlns="'+xml+'"><dimension ref="A1:'+cols.at(-1)+n+'"/><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>'+sizes+'</cols><sheetData>'
  const end='</sheetData><autoFilter ref="A1:'+cols.at(-1)+n+'"/></worksheet>'
  files.push(['xl/'+p,new Blob([start,...chunks,buf,end])])
  chunks=[];buf='';n=0
 }
 for(const row of rows){
  if(!header){
   if(!row.length||row.length>16384)throw Error('Invalid Excel columns')
   header=Array.from(row);cols=header.map((_,i)=>letters(i));widths=cols.map(()=>12)
  }
  if(n===1048576){finish();append(header)}
  append(row)
  if(n%16384===0)await new Promise(ok=>setTimeout(ok,0))
 }
 if(!header)throw Error('Missing header')
 finish()
 files.push(['xl/workbook.xml','<workbook xmlns="'+xml+'" xmlns:r="'+rel+'"><bookViews><workbookView/></bookViews><sheets>'+tabs+'</sheets></workbook>'],
  ['xl/_rels/workbook.xml.rels',links(rels)],
  ['[Content_Types].xml','<Types xmlns="'+ns+'package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/xl/workbook.xml" ContentType="'+mime+'sheet.main+xml"/>'+types+'</Types>'])
 return new Blob([await exportZip(files)],{type:mime+'sheet'})
}
function sequenceDrawing(seq,colors){
 const cols=40,width=1110,height=70+Math.ceil(seq.length/cols)*36
 const parts=['<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+height+'" viewBox="0 0 '+width+' '+height+'"><rect width="100%" height="100%" fill="#fafaf8"/><g font-family="Consolas,monospace" text-anchor="middle">']
 for(let i=0;i<seq.length;i++){
  const j=i%cols,x=95+25*j+Math.floor(j/10)*5,y=56+36*Math.floor(i/cols),c=seq[i],ink=colors[c][1]
  if(!j)parts.push('<text x="64" y="'+y+'" text-anchor="end" font-size="14" fill="#555">'+(i+1)+'</text>')
  parts.push('<text x="'+x+'" y="'+y+'" fill="'+ink+'" font-size="20">'+c+'</text><rect x="'+(x-10)+'" y="'+(y+6)+'" width="20" height="3" fill="'+ink+'"/>')
 }
 return parts.join('')+'</g></svg>'
}
async function outputImage(picture,ext,tr){
 const vector=typeof picture==='string'
 if(ext==='svg'&&vector)return picture
 let c=picture
 if(vector){
  const img=new Image(),url=URL.createObjectURL(new Blob([picture],{type:'image/svg+xml'}))
  try{
   img.src=url;await img.decode()
   c=document.createElement('canvas')
   const k=Math.min(1.6,16000/Math.max(img.naturalHeight,img.naturalWidth))
   if(k<.4)throw Error(tr('Choose SVG for a long sequence.','긴 서열은 SVG 형식을 선택해 주세요.'))
   c.width=img.naturalWidth*k;c.height=img.naturalHeight*k
   c.getContext('2d').drawImage(img,0,0,c.width,c.height)
  }finally{URL.revokeObjectURL(url)}
 }
 if(!c.width||!c.height)throw Error(tr('Image unavailable.','이미지를 만들 수 없습니다.'))
 const ctx=c.getContext('2d')
 ctx.globalCompositeOperation='destination-over';ctx.fillStyle='#fafaf8';ctx.fillRect(0,0,c.width,c.height)
 if(ext==='svg')return '<svg xmlns="http://www.w3.org/2000/svg" width="'+c.width+'" height="'+c.height+'" viewBox="0 0 '+c.width+' '+c.height+'"><image width="100%" height="100%" href="'+c.toDataURL()+'"/></svg>'
 return new Promise((ok,no)=>c.toBlob(blob=>blob?ok(blob):no(Error('PNG')),'image/png'))
}
function csvRows(rows){
 const quote=x=>{
  if(typeof x==='number')return String(x)
  let s=String(x??'')
  if(/^\s*[=+@-]/.test(s)&&!Number.isFinite(Number(s)))s="'"+s
  return '"'+s.replaceAll('"','""')+'"'
 }
 const chunks=['\uFEFF']
 for(const row of rows)chunks.push(row.map(quote).join(',')+'\r\n')
 return chunks.join('')
}
const safeFile=s=>String(s).normalize().replace(/[<>:"/\\|?*\u0000-\u001F\u007F]+/g,'-').replace(/^\.+|[ .]+$/g,'').slice(0,72)||'ChemFacet'
const fileTitle=r=>String(r.name||'Record '+(r.index+1)).replace(/[\u0000-\u001F]+/g,' ').trim()
function packMode(kind,ext,n){return n>1&&(['mol','pdb','cif','mmcif','svg','png'].includes(ext))}
async function prepareOutput(job,items,kind,ext,tasks,tr,progress){
 if(kind==='results'){
  const rows=predictionTable(job.mode,items,tasks,tr,job.describe)
  return ext==='xlsx'?exportBook(rows):csvRows(rows)
 }
 if(kind==='info')return csvRows([['record','name','type','status','formula','mass_g_mol','amino_acids','ca_points'],...items.map(r=>[r.index+1,r.name,job.mode,r.error?String(r.error):job.live&&r.index===job.at&&job.tasks.length?'Local prediction':!job.live&&r.sample!=null&&job.tasks.length?'Saved example':'Input summary',r.info?.[0],r.info?.[1],r.seq?.length,r.points?.length])])
 if(kind==='smiles'){
  if(ext==='csv')return csvRows([['name','smiles'],...items.map(r=>[r.name,r.text])])
  return items.map(r=>r.text+(ext==='smi'?'\t'+fileTitle(r):'')).join('\n')+'\n'
 }
 if(kind==='sequence'){
  if(ext==='csv')return csvRows([['name','sequence'],...items.map(r=>[r.name,r.seq])])
  return items.map(r=>ext==='fasta'||items.length>1?'>'+fileTitle(r).replace(/^>+/,'')+'\n'+r.seq.match(/.{1,80}/g).join('\n'):r.seq).join('\n')+'\n'
 }
 if(kind==='coords'&&ext==='csv'&&items.length>1){
  function* grouped(){
   yield ['structure_id','residue_index','x','y','z']
   for(const r of items)for(const [i,p]of r.points.entries())yield [(r.index+1)+'_'+r.name,i+1,...p]
  }
  return csvRows(grouped())
 }
 const parts=[]
 for(const [i,r] of items.entries()){
  progress(i+1)
  if(i&&i%4===0)await new Promise(ok=>setTimeout(ok,0))
  let value
  try{
   if(kind==='molecule')value=job.molecular(r)+(ext==='sdf'?'$$$$\n':'')
   else if(kind==='coords')value=exportTrace(r.points,r.name,ext,tr)
   else value=await outputImage(job.picture(r,kind),ext,tr)
  }catch(e){throw Error((r.index+1)+' · '+fileTitle(r)+' — '+e.message)}
  parts.push([String(r.index+1).padStart(3,'0')+'-'+safeFile(r.name)+'.'+ext,value])
 }
 if(packMode(kind,ext,items.length))return exportZip(parts)
 return parts.length===1?parts[0][1]:parts.map(pair=>pair[1]).join('')
}
function wireOutput(el,files,tr,path,prepare){
 const button=el('export'),sheet=button.closest('.sheet'),canSave=app.hasAttribute('data-save-file')
 const panel=app.querySelector('#cf-export-ui').content.firstElementChild.cloneNode(true)
 panel.id=button.id+'-panel';sheet.append(panel);button.setAttribute('aria-controls',panel.id)
 const q=s=>panel.querySelector('.'+s)
 const type=q('out-type'),format=q('out-format'),range=q('out-range'),filter=q('out-filter'),search=q('out-search'),list=q('out-list')
 const submit=q('out-save'),msg=q('out-message'),fallback=q('out-copy'),notice=q('out-note')
 const say=(s,en,ko)=>q(s).textContent=tr(en,ko)
 const options=(select,rows)=>select.replaceChildren(...rows.map(([key,label])=>new Option(label,key)))
 const count=n=>n.toLocaleString('en-US')
 const radios=Array.from(range.querySelectorAll('button'))
 let context=null,file=null,scope='one',checked,choices,available,selected,taskRows,working=false,step=0,visible=[],lastFocus
 let url=''
 function release(){
  if(url)URL.revokeObjectURL(url)
  url='';fallback.hidden=true;fallback.value=''
  q('out-preview').hidden=true;q('out-preview').removeAttribute('src')
 }
 function close(focus=true){
  if(panel.hidden)return
  ++step;working=false;release();panel.hidden=true
  button.setAttribute('aria-expanded','false')
  list.replaceChildren();search.value=''
  context=file=selected=available=choices=taskRows=checked=null;visible=[]
  if(focus)button.focus({preventScroll:true})
 }
 function position(){
  if(panel.hidden)return
  const a=button.getBoundingClientRect(),box=sheet.getBoundingClientRect()
  const x=a.right-box.left-panel.offsetWidth+18
  panel.style.left=Math.max(10,Math.min(sheet.clientWidth-panel.offsetWidth-10,x))+'px'
  panel.style.top=(a.bottom-box.top+7)+'px'
 }
 function describe(){
  const rows=context.rows,mode=context.mode,known=mode==='mol',seq=mode==='seq'
  const def=(key,label,formats,ok)=>[key,label,formats,ok]
  const seqTitle=seq?tr('Amino acid sequence','아미노산 서열'):rows.some(r=>r.seqOrigin==='predicted')?tr('Predicted sequence','예측 서열'):tr('Reference sequence','참조 서열')
  const traceTitle=!seq?tr('Protein structure','단백질 구조'):rows.some(r=>r.xyzOrigin==='predicted')?tr('Predicted structure','예측 구조'):tr('Reference structure','참조 구조')
  const data=known?[
   def('smiles','SMILES','smi csv txt',r=>!!r.text),
   def('molecule',tr('Molecular structure','분자 구조'),'sdf mol',r=>!!(r.molfile||window.OCL))
  ]:[
   def('sequence',seqTitle,'fasta csv txt',r=>!!r.seq),
   def('coords',traceTitle,'pdb cif csv',r=>!!r.points)
  ]
  if(mode==='xyz')data.reverse()
  const images=known?[
   def('flat',tr('2D structure image','2D 구조 이미지'),'png svg',r=>r.flat),
   def('spatial',tr('3D structure image','3D 구조 이미지'),'png svg',r=>r.spatial)
  ]:[
   def('map',tr('Sequence map image','서열 지도 이미지'),'png svg',r=>!!r.seq),
   def('trace',tr('3D structure image','3D 구조 이미지'),'png svg',r=>!!r.points)
  ]
  if(context.preferred===images[1][0])images.reverse()
  data.push(...images,def('results',known?tr('Properties & activity','물성·활성 예측'):tr('Function predictions','기능 예측'),'csv xlsx',r=>context.tasks.length&&(context.live?r.index===context.at:r.sample!=null)))
  if(file)data.push(def('info',tr('Input summary','입력 요약'),'csv',()=>true))
  return data.filter(([key,,,ok])=>rows.some(r=>(!r.error||key==='info')&&ok(r)))
 }
 function refresh(){
  if(!context)return
  release()
  const kind=type.value,ext=format.value,counts=available.length
  selected=available.filter(r=>scope==='all'||(scope==='one'?r.index===context.at:checked.has(r.index)))
  const n=selected.length,results=kind==='results'
  taskRows=filter.value==='filtered'?context.filtered:context.tasks
  const zip=packMode(kind,ext,n)
  const disabled=!n||results&&!taskRows.length
  const multi=scope!=='one'&&context.rows.length!==counts
  const unit=tr(n===1?' record':' records','개 항목')
  const info=[]
  if(kind==='coords')info.push(tr('Cα coordinates only.','Cα 좌표만 저장됩니다.'))
  if(kind==='results')info.push(context.live?tr('Local predictions for the current record with available test metrics.','현재 선택한 항목의 로컬 예측값과 확인된 테스트 성능이 포함됩니다.'):tr('Saved predictions with test metrics.','저장된 예측값과 테스트 성능이 포함됩니다.'))
  if(ext==='svg'&&(kind==='trace'||kind==='spatial'))info.push(tr('SVG includes a raster 3D view.','SVG 안에 3D 렌더링 이미지를 담습니다.'))
  if(zip)info.push(tr('Individual files in a ZIP archive.','항목별 파일을 ZIP으로 묶습니다.'))
  if(multi)info.push(tr(count(context.rows.length-counts)+' unavailable records excluded.',count(context.rows.length-counts)+'개 항목은 데이터가 없어 제외됩니다.'))
  const binary=!canSave&&(zip||ext==='xlsx')
  if(binary)info.push(tr('Use the browser file to save '+(zip?'ZIP':'XLSX')+'.',(zip?'ZIP':'XLSX')+' 저장은 브라우저용 파일에서 지원합니다.'))
  notice.textContent=info.join(' ');notice.hidden=!info.length
  msg.textContent=disabled?(!n?scope==='some'?tr('Select records','항목을 선택해 주세요.'):tr('No data in this selection','선택한 범위에 데이터가 없습니다.'):tr('No matching tasks','검색 결과가 없습니다.')):count(n)+unit+' · '+(results?count(n*taskRows.length)+tr(' rows','행'):(zip?'ZIP':ext.toUpperCase()))
  submit.disabled=disabled||working||binary
  submit.textContent=canSave?tr('Save','저장'):ext==='png'||ext==='svg'?tr('Preview','미리보기'):tr('Copy','복사')
  if(binary)submit.textContent=tr('Save','저장')
  q('out-toggle').textContent=visible.length&&visible.every(r=>checked.has(r.index))?tr('Deselect all','선택 해제'):tr('Select all','모두 선택')
  q('out-toggle').disabled=!visible.length
 }
 function fillList(){
  let word=search.value.trim().toLowerCase()
  visible=scope==='some'?available.filter(r=>!word||((r.index+1)+' '+r.name).toLowerCase().includes(word)):[]
  const frag=document.createDocumentFragment()
  for(const r of visible){
   const label=document.createElement('label'),box=document.createElement('input'),name=document.createElement('span')
   box.type='checkbox';box.value=r.index;box.checked=checked.has(r.index)
   name.textContent=(r.index+1)+'  ·  '+r.name;name.setAttribute('data-tooltip',r.name)
   label.append(box,name);frag.append(label)
  }
  list.replaceChildren(frag);list.scrollTop=0
  if(!visible.length)list.textContent=tr('No matching records','일치하는 항목이 없습니다.')
  refresh()
 }
 function changeScope(value){
  scope=value
  for(const b of radios)b.setAttribute('aria-pressed',String(b.value===value))
  q('out-custom').hidden=value!=='some'
  search.value='';fillList()
 }
 function changeType(){
  const kind=type.value,choice=choices.find(d=>d[0]===kind)
  available=context.rows.filter(r=>(!r.error||kind==='info')&&choice[3](r))
  const formats=choice[2].split(' ')
  options(format,formats.map(e=>[e,e==='cif'?'mmCIF (.cif)':e.toUpperCase()]))
  const filtered=context.filtered.length!==context.tasks.length
  q('out-predict').hidden=kind!=='results'
  options(filter,[['all',tr('All tasks','전체 예측 항목')+' · '+count(context.tasks.length)],['filtered',tr('Current search and filters','검색·필터 적용')+' · '+count(context.filtered.length)]])
  filter.value=filtered?'filtered':'all'
  radios[0].disabled=!available.some(r=>r.index===context.at)
  changeScope(scope)
 }
 function open(){
  file=files.items()
  context=prepare(file)
  checked=new Set([context.at]);scope='one';working=false
  choices=describe()
  const title=tr('Export','내보내기')
  panel.setAttribute('aria-label',title);q('out-title').textContent=title
  q('out-close').setAttribute('aria-label',tr('Close','닫기'))
  q('out-close').innerHTML=path('M4 4l12 12M4 16 16 4',18)
  say('out-a','Data','저장할 데이터');say('out-b','Format','파일 형식')
  say('out-c','Records','저장 범위');say('out-d','Predictions','예측 항목')
  say('out-cancel','Cancel','취소');say('out-empty','Enter valid data or select an example.','입력값을 확인하거나 예시를 선택해 주세요.')
  search.placeholder=tr('Search names or numbers','이름 또는 번호 검색');search.setAttribute('aria-label',search.placeholder)
  radios[0].textContent=tr('Current','현재 항목');radios[1].textContent=tr('All','전체')+' '+count(context.rows.length);radios[2].textContent=tr('Select','직접 선택')
  q('out-scope').hidden=context.rows.length<2
  q('out-empty').hidden=!!choices.length;q('out-form').hidden=!choices.length
  q('out-form').disabled=false
  options(type,choices)
  if(choices.length)changeType()
  panel.hidden=false;button.setAttribute('aria-expanded','true')
  position()
  ;(choices.length?type:q('out-close')).focus({preventScroll:true})
 }
 button.onclick=()=>panel.hidden?open():close()
 q('out-close').onclick=q('out-cancel').onclick=()=>close()
 type.onchange=changeType;format.onchange=filter.onchange=refresh
 radios.forEach(b=>b.onclick=()=>changeScope(b.value))
 search.oninput=fillList
 list.onchange=e=>{const b=e.target;b.checked?checked.add(+b.value):checked.delete(+b.value);refresh()}
 q('out-toggle').onclick=()=>{
  const reset=visible.every(r=>checked.has(r.index))
  for(const r of visible)reset?checked.delete(r.index):checked.add(r.index)
  fillList()
 }
 document.addEventListener('pointerdown',e=>{if(!panel.hidden&&!panel.contains(e.target)&&!button.contains(e.target))close(false)},true)
 panel.addEventListener('keydown',e=>{
  if(e.key==='Escape'){e.preventDefault();e.stopPropagation();close()}
  if(e.key==='Tab'){
   const order=[...panel.querySelectorAll('button:enabled,input:enabled,select:enabled,textarea')].filter(x=>x.getClientRects().length)
   if(order.length&&e.target===(e.shiftKey?order[0]:order.at(-1))){e.preventDefault();(e.shiftKey?order.at(-1):order[0]).focus()}
  }
 })
 new ResizeObserver(position).observe(sheet)
 new MutationObserver(()=>{if(!panel.hidden&&sheet.parentElement.hidden)close(false)}).observe(sheet.parentElement,{attributes:true,attributeFilter:['hidden']})
 submit.onclick=async()=>{
  const id=++step,kind=type.value,ext=format.value,n=selected.length,zip=packMode(kind,ext,n)
  const suffix=zip?'zip':ext
  const origin=(kind==='sequence'||kind==='map')?selected[0]?.seqOrigin:(kind==='coords'||kind==='trace')?selected[0]?.xyzOrigin:''
  const name=safeFile(file?.base||selected[0].name)+'-'+(origin?origin+'-':'')+kind+(file&&scope!=='all'&&n===1?'-'+(selected[0].index+1):'')+'.'+suffix
  working=true;q('out-form').disabled=true;release()
  try{
   const result=await prepareOutput(context,selected,kind,ext,taskRows,tr,i=>{
    if(step!==id)throw Error('cancelled')
    msg.textContent=i+' / '+n
   })
   if(step!==id)return
   const data=result instanceof Blob?result:new Blob([result],{type:ext==='svg'?'image/svg+xml':ext==='csv'?'text/csv;charset=utf-8':'text/plain;charset=utf-8'})
   if(canSave){
    const a=document.createElement('a')
    a.href=URL.createObjectURL(data);a.download=name;a.setAttribute('data-cf-export','')
    panel.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),60000)
    close()
   }else if(ext==='png'||ext==='svg'){
    const image=q('out-preview');image.src=url=URL.createObjectURL(data);image.hidden=false
    msg.textContent=tr('Preview','미리보기')+' · '+name
   }else{
    fallback.hidden=false;fallback.value=String(result).replace(/^\uFEFF/,'');fallback.focus({preventScroll:true});fallback.select()
    let copied=false
    try{copied=document.execCommand('copy')}catch{}
    if(copied){fallback.hidden=true;fallback.value='';msg.textContent=tr('Copied.','복사했습니다.')}
    else msg.textContent=tr('Copy with Ctrl+C or ⌘C','Ctrl+C 또는 ⌘C로 복사하세요.')
   }
  }catch(err){
   if(step===id)msg.textContent=err.message||tr('Export failed.','내보내지 못했습니다.')
  }finally{if(id===step){working=false;q('out-form').disabled=false}}
 }
}
