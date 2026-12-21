// Only the local inference server marks the page. A static copy never sends input.
const localInference=location.protocol!=='file:'&&
 document.querySelector('meta[name="chemfacet-inference"]')?.content==='local'
const savedModel=protein=>(protein?'ChemFacet Protein':'ChemFacet SMILES')+' · Pure Random Top-K · Linear · seed 20261210'
function launchLink(tr){
 const a=document.createElement('a')
 a.href='http://127.0.0.1:8766/'
 a.className='local-launch'
 a.textContent=tr('Open local app ↗','로컬 앱 열기 ↗')
 a.title=tr('Start ChemFacet.cmd first.','먼저 ChemFacet.cmd를 실행해 주세요.')
 a.target='_blank';a.rel='noopener noreferrer'
 return a
}
function inferenceClient(domain,root,el,tr,receive,redraw){
 let input='',status='idle',request=null,issue='',elapsed=0,model=''
 const live=()=>tr('Local prediction','로컬 추론')
 const running=()=>tr('Analyzing…','분석 중…')
 const retry=()=>tr('Retry','다시 시도')
 const localError=()=>tr('Check that the local server is running, then retry.','로컬 서버가 실행 중인지 확인한 뒤 다시 시도해 주세요.')
 function clear(){
  request?.abort()
  input='';request=null;status='idle';model='';issue=''
 }
 async function predict(controller,rows){
  const timer=setTimeout(()=>controller.abort(),180000)
  let failure=''
  try{
   const response=await fetch('/api/predict',{
    method:'POST',cache:'no-store',mode:'same-origin',redirect:'error',
    signal:controller.signal,headers:{'Content-Type':'application/json'},
    body:JSON.stringify({domain,input,lang:root.lang==='ko'?'ko':'en'})
   })
   const data=await response.json()
   if(request!==controller)return
   if(!response.ok){
    failure=typeof data.error==='string'?data.error.slice(0,360):''
    throw Error('API')
   }
   const {values,metrics}=data,n=rows.length
   if(data.domain!==domain||!Array.isArray(values)||values.length!==n||!values.every(Number.isFinite)
      ||!Array.isArray(metrics)||metrics.length!==14||!metrics.every(col=>Array.isArray(col)&&col.length===n&&col.every(v=>v===null||Number.isFinite(v)))){
    failure=tr('Prediction data do not match this task catalog.','예측 결과가 현재 항목 목록과 일치하지 않습니다.')
    throw Error('Schema')
   }
   // The task list is sorted for display. The server uses the original catalog order.
   model=typeof data.model==='string'&&data.model?data.model:'ChemFacet · Random Top-K'
   if(Number.isInteger(data.seed))model+=' · seed '+data.seed
   elapsed=data.cached?null:Number(data.elapsed_ms)
   const next=rows.map(t=>{
    const slot=t.slot
    const row=Object.assign(t.slice(),{slot,indexText:t.indexText,definition:t.definition,
     test:metrics.map(col=>col[slot]),liveValue:values[slot],model})
    row[domain==='smiles'?5:4]=null
    return row
   })
   receive(next)
   status='ready'
  }catch(error){
   if(request!==controller)return
   status='error'
   issue=controller.signal.aborted?tr('The prediction timed out.','분석 시간이 초과됐습니다.'):failure
  }finally{clearTimeout(timer)}
  if(request===controller){request=null;redraw()}
 }
 function update(key,rows){
  if(!localInference)return
  if((key||'')!==input)clear()
  if(!key||!rows.length||root.hidden||status!=='idle')return
  input=key;status='busy';request=new AbortController()
  predict(request,rows)
 }
 function badge(){
  if(status==='busy')return running()
  if(status==='ready')return live()+(elapsed===null?tr(' · Cached',' · 캐시 사용'):Number.isFinite(elapsed)?' · '+(elapsed/1000).toFixed(2)+tr(' s','초'):'')
  if(status==='error')return tr('Prediction failed','분석 실패')
  return ''
 }
 function describe(saved,draft){
  const label=el('basis')
  label.textContent=localInference?badge():saved
  if(!localInference){
   if(saved)label.append(' · ',launchLink(tr))
   return
  }
  const box=el('absent')
  box.setAttribute('role','status')
  if(status==='ready'){box.replaceChildren();return}
  const note=document.createElement('span')
  note.textContent=status==='busy'?tr('Running the model locally. The first prediction can take longer.','이 컴퓨터에서 모델을 실행하고 있습니다. 첫 분석은 시간이 조금 더 걸릴 수 있습니다.'):
   status==='error'?issue||localError():draft?tr('Enter an input or choose an example.','직접 입력하거나 예시를 선택해 주세요.'):tr('Select Analyze to see predictions.','분석하기를 누르면 예측 결과가 표시됩니다.')
  box.replaceChildren(note)
  if(status==='error'){
   const button=document.createElement('button')
   button.type='button';button.className='local-retry';button.textContent=retry()
   button.onclick=()=>{clear();redraw()}
   box.append(button)
  }
 }
 return {update,describe,clear,badge,running,retry,
  get ready(){return status==='ready'},get busy(){return status==='busy'},
  get failed(){return status==='error'},get model(){return model}}
}
