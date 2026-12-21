function tableRecords(text,ext,fallback,mode,tr=en=>en){
 const mol=mode==='mol',out=[]
 const aliases=mol?['smiles','canonicalsmiles','isomericsmiles','smilesstring','moleculesmiles','cansmi','smi','스마일스']:['sequence','proteinsequence','aminoacidsequence','aasequence','seq','proteinseq','aaseq','aminoacids','서열','아미노산서열','단백질서열']
 const key=s=>s.toLowerCase().replace(/[\s_.-]/g,'')
 const nonempty=()=>{if(!out.length)throw Error(tr('No records found.','파일에 읽을 항목이 없습니다.'));return out}
 function add(name,value,error){
  value=(value||'').trim()
  if(!mol)value=value.replace(/\s/g,'').toUpperCase()
  const item={name:(name||'').trim()||fallback,text:value}
  if(!value||error)item.error=error||tr('Empty input.','입력값이 비어 있습니다.')
  out.push(item)
 }
 text=text.replace(/^\uFEFF/,'').replace(/\r\n?/g,'\n')
 if(ext!=='csv'&&ext!=='tsv'){
  let name=null,parts=[]
  for(let s of text.split('\n')){
   s=s.trim()
   if(!s||s.startsWith('#')||s.startsWith(';'))continue
   if(mol){
    const v=s.match(/^\S+/)[0]
    if(!out.length&&aliases.includes(key(v)))continue
    add(s.slice(v.length),v)
   }else if(s.startsWith('>')){
    if(name!==null||parts.length)add(name,parts.join(''))
    name=s.slice(1);parts=[]
   }else parts.push(s)
  }
  if(name!==null||parts.length)add(name,parts.join(''))
  return nonempty()
 }
 const sep=ext==='csv'?',':'\t'
 let col=-1,id=-1,width=0
 function row(a){
  if(a.length===1&&!a[0])return
  if(!width){
   width=a.length
   const h=a.map(key)
   id=h.findIndex(x=>/^(?:(?:compound|mol|molecule|protein|seq|sequence|sample|uniprot|chembl|entry)?(?:name|id)|identifier|label|accession|entry|title|cid|이름|명칭|아이디)$/.test(x))
   const fail=()=>{throw Error(mol?tr('Specify a SMILES column.','SMILES 열 이름을 지정해 주세요.'):tr('Specify a sequence column.','sequence 열 이름을 지정해 주세요.'))}
   for(const k of aliases){
    col=h.indexOf(k)
    if(col>=0){
     if(h.lastIndexOf(k)!==col)fail()
     return
    }
   }
   if(id>=0||h.some(x=>/^(?:smiles|sequence|seq|smi|value|data|structure|description|index|서열)$/.test(x)))fail()
   const looks=s=>mol?/^(?:\[|Br|Cl|[BCNOPSFIbcnops*])/.test(s)&&!/[a-z]/.test(s.replace(/\[[^\]]*\]|Br|Cl|[bcnops]/g,'')):/^[a-zA-Z\s]+$/.test(s)
   const choices=a.map((v,i)=>looks(v)?i:-1).filter(i=>i>=0)
   if(choices.length!==1)fail()
   col=choices[0]
   if(width===2)id=1-col
  }
  add(a[id],a[col],a.length===width?'':tr('Column count mismatch.','열 개수가 일치하지 않습니다.'))
 }
 const bad=()=>{throw Error(tr('Check quotation marks in the table.','표의 따옴표가 올바른지 확인해 주세요.'))}
 let quoted=false,closed=false,value='',cells=[]
 for(let i=0;i<=text.length;i++){
  const c=text[i]??'\n'
  if(quoted){
   if(c!=='"')value+=c
   else if(text[i+1]==='"'){value+='"';i++}
   else{quoted=false;closed=true}
  }else if(c===sep||c==='\n'){
   cells.push(value.trim());value='';closed=false
   if(c==='\n'){row(cells);cells=[]}
  }else if(closed){
   if(!/\s/.test(c))bad()
  }else if(c==='"'){
   if(value.trim())bad()
   value='';quoted=true
  }else value+=c
 }
 if(quoted)bad()
 return nonempty()
}
function structureRecords(text,ext,fallback,tr=en=>en){
 const groups=new Map(),bad=tr('Check the coordinate columns.','좌표 열을 확인해 주세요.')
 const clean=v=>v==null||v==='.'||v==='?'?'':v
 function add(block,model,chain,xyz,res='',alt=''){
  const key=JSON.stringify([block,model,chain])
  let g=groups.get(key)
  if(!g){
   const name=[block||fallback,model&&tr('Model ','모델 ')+model,chain&&tr('Chain ','사슬 ')+chain].filter(Boolean).join(' · ')
   groups.set(key,g={name,points:[],sites:new Map()})
  }
  if(g.error)return
  let i=g.points.length
  if(res){
   const rank=!alt?0:alt==='A'||alt==='1'?1:2,old=g.sites.get(res)
   if(old&&old.rank<=rank)return
   if(old)i=old.i
   g.sites.set(res,{rank,i})
  }
  if(i>=1500){g.error=tr('Up to 1,500 Cα points per chain.','사슬당 Cα 좌표는 1,500개까지 지원합니다.');return}
  g.points[i]=xyz
 }
 const atom=(id,kind,type)=>id==='CA'&&(!type||type==='C')&&(!kind||kind==='ATOM'||kind==='HETATM'&&type==='C')
 text=text.replace(/^\uFEFF/,'').replace(/\r\n?/g,'\n')
 if(ext==='cif'||ext==='mmcif'||ext==='txt'&&/^_atom_site\./im.test(text)){
  // Only unquoted tokens can start a new loop, data block or item.
  function* tokens(){
   let multi=false
   for(const [line] of text.matchAll(/[^\n]+/g)){
    if(line[0]===';'){
     multi=!multi
     if(multi)yield ['','']
     continue
    }
    if(multi)continue
    for(let i=0;i<line.length;){
     if(/\s/.test(line[i])){i++;continue}
     if(line[i]==='#')break
     const c=line[i]
     if(c==="'"||c==='"'){
      const start=++i
      while(i<line.length&&(line[i]!==c||line[i+1]&&!/\s/.test(line[i+1])))i++
      if(i===line.length)throw Error(bad)
      yield [line.slice(start,i++),'']
     }else{
      const start=i++
      while(i<line.length&&!/\s/.test(line[i]))i++
      const s=line.slice(start,i)
      yield [s,/^(?:_|data_|loop_$|stop_$|save_|global_$)/i.test(s)?s.toLowerCase():'']
     }
    }
   }
   if(multi)throw Error(bad)
  }
  let cols=null,block='',row=[],width=0
  const get=(...names)=>{for(const k of names){const s=clean(row[cols[k]]);if(s)return s}return ''}
  for(const [value,control] of tokens()){
   if(cols&&!width&&control.startsWith('_')){
    cols[control.replace(/^_atom_site\./,'')]=cols.n++
   }else if(control){
    if(row.length)throw Error(bad)
    if(control.startsWith('data_'))block=value.slice(5)
    cols=control==='loop_'?{n:0}:null
    width=0
   }else if(cols){
    if(!width){
     if(cols.label_atom_id==null&&cols.auth_atom_id==null){cols=null;continue}
     width=cols.n
    }
    row.push(value)
    if(row.length===width){
     if(atom(get('label_atom_id','auth_atom_id'),get('group_pdb'),get('type_symbol'))){
      const id=get('auth_seq_id','label_seq_id')
      add(block,get('pdbx_pdb_model_num'),get('auth_asym_id','label_asym_id'),
       ['x','y','z'].map(a=>get('cartn_'+a).replace(/\(\d+\)$/,'')),
       id&&id+':'+get('pdbx_pdb_ins_code'),get('label_alt_id','auth_alt_id'))
     }
     row=[]
    }
   }
  }
  if(row.length)throw Error(bad)
 }else if(ext==='pdb'||ext==='ent'||/^ATOM  /m.test(text)){
  let model='',idx=0
  for(const line of text.split('\n')){
   if(/^MODEL\s/.test(line)){idx++;model=line.slice(5).trim()||String(idx);continue}
   if(!/^(?:ATOM  |HETATM)/.test(line))continue
   if(atom(line.slice(12,16).trim(),line.slice(0,6).trim(),line.slice(76,78).trim()))
    add('',model,line.slice(21,22).trim(),[30,38,46].map(i=>line.slice(i,i+8).trim()),line.slice(22,27).trim(),line[16]?.trim())
  }
 }else{
  const lines=text.split('\n').map(l=>l.trim()).filter(l=>l&&!l.startsWith('#'))
  if(!lines.length)throw Error(bad)
  const table=lines.map(line=>{
   if(!line.includes(','))return line.split(/[\s;]+/)
   const fields=[]
   let field='',quoted=false
   for(let i=0;i<line.length;i++){
    const c=line[i]
    if(c==='"'){
     if(quoted&&line[i+1]==='"'){field+='"';i++}
     else quoted=!quoted
    }else if(c===','&&!quoted){fields.push(field.trim());field=''}
    else field+=c
   }
   if(quoted)throw Error(bad)
   fields.push(field.trim())
   return fields
  })
  const header=table[0].map(s=>s.toLowerCase().replace(/[\s_.-]/g,''))
  const find=(...keys)=>header.findIndex(s=>keys.includes(s))
  let pos=['x','y','z'].map(k=>find(k,'ca'+k,'cartn'+k)),chain=-1,model=-1,id=-1
  const named=pos.every(i=>i>=0)
  if(named){
   table.shift()
   chain=find('chain','chainid','asymid','authasymid','labelasymid')
   model=find('model','modelid','modelnum')
   id=find('structureid','proteinid','pdbid','structure','protein','name')
   if(id<0)id=find('id')
  }else{
   const n=table[0].length
   if(n!==3&&n!==4)throw Error(bad)
   if(n===4)id=0
   pos=[n-3,n-2,n-1]
  }
  if(id>=0&&(!named||header[id]==='id')&&new Set(table.map(r=>r[id])).size===table.length)id=-1
  for(const fields of table)add(clean(fields[id]),clean(fields[model]),clean(fields[chain]),pos.map(i=>fields[i]))
 }
 if(!groups.size)throw Error(tr('No Cα coordinates found.','Cα 좌표를 찾지 못했습니다.'))
 return Array.from(groups.values(),({name,points,error})=>{
  if(!error&&points.some(p=>p.some(v=>!/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$/.test(v)||!(Math.abs(+v)<=1e6))))error=bad
  if(!error&&!points.some(p=>Math.hypot(...p.map((v,i)=>v-points[0][i]))>.0001))
   error=tr('At least two distinct Cα points required.','서로 다른 Cα 좌표가 두 개 이상 필요합니다.')
  const data=points.map(p=>p.join(' ')).join('\n')
  return error?{name,text:data,error}:{name,text:data}
 })
}
function molfileRecords(text,ext,fallback,OCL,tr=en=>en){
 if(!OCL?.Molecule)throw Error(tr('MOL/SDF reader unavailable.','MOL/SDF 모듈을 불러오지 못했습니다.'))
 const blocks=text.replace(/^\uFEFF/,'').replace(/\r\n?/g,'\n').split(/^\$\$\$\$[ \t]*(?:\n|$)/m).filter(x=>x.trim())
 return blocks.map((raw,i)=>{
  let name=blocks.length>1?fallback+' #'+(i+1):fallback
  try{
   const end=/^M  END[ \t]*$/m.exec(raw)
   if(!end)throw Error()
   const lines=raw.slice(0,end.index).split('\n')
   const at=lines.findIndex(x=>/^\s*\d[\d \t]+V[23]000\s*$/.test(x))
   if(at<0||lines.slice(0,Math.max(0,at-3)).some(x=>x.trim()))throw Error()
   const head=['','','',...lines.slice(0,at)].slice(-3)
   const prop=/^>[^\n]*<(?:NAME|TITLE|ID|COMPOUND_NAME|PUBCHEM_COMPOUND_CID)>[^\n]*\n([^\n]+)/im.exec(raw.slice(end.index))
   name=head[0].trim()||prop?.[1].trim()||name
   const molfile=head.concat(lines.slice(at)).join('\n')+'M  END\n'
   const count=/V3000/.test(lines[at])?Number(/^M  V30\s+COUNTS\s+(\d+)/m.exec(molfile)?.[1]):Number(lines[at].slice(0,3))
   if(!Number.isInteger(count)||count<1||count>lines.length)throw Error()
   const mol=OCL.Molecule.fromMolfile(molfile)
   if(!mol||mol.getAllAtoms()!==count)throw Error()
   const smiles=mol.toIsomericSmiles()
   if(!smiles)throw Error()
   return {name,text:smiles,molfile,is3D:mol.is3D()}
  }catch{
   return {name,text:'',error:tr('Invalid MOL/SDF record.','MOL/SDF 구조를 읽을 수 없습니다.')}
  }
 })
}
