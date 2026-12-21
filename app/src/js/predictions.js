function promptLine(node,txt='',error=false){
 node.textContent=txt;node.hidden=!txt;node.classList.toggle('problem',error)
}
function examples(control,options,ko){
 const key=[ko,...options].join('|')
 if(control.dataset.key!==key){
  control.dataset.key=key
  control.replaceChildren(new Option(ko?'예시 선택':'Examples',''),...options.map((name,i)=>new Option(String(i+1).padStart(2,'0')+'  ·  '+name,String(i))))
  control.options[0].disabled=true
  control.setAttribute('aria-label',ko?'예시 불러오기':'Load example')
 }
 control.value=''
}
function unlinked(box,ko,draft){
 const title=document.createElement('b'),note=document.createElement('span')
 title.textContent=draft?(ko?'예측 전':'Ready for input'):(ko?'예측 모델 미연결':'Prediction model offline')
 note.textContent=ko?'새 입력을 분석하려면 ChemFacet.cmd를 실행한 뒤 로컬 앱을 열어 주세요. ':'Start ChemFacet.cmd and open the local app to analyze new inputs. '
 box.replaceChildren(title,note,launchLink((en,kr)=>ko?kr:en))
}
function normalizedQuery(v){
 return String(v).normalize('NFKC').toLowerCase().replaceAll('α','alpha').replaceAll('β','beta').replace(/[^\p{L}\p{N}]+/gu,'')
}
function queryTerms(v){
 return String(v).trim().split(/\s+/).map(normalizedQuery).filter(Boolean)
}
function outcome(text,unit='',cls=''){
 return {text:String(text),unit,cls}
}
const safeText=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
async function readPanel(node){
 const bytes=Uint8Array.from(atob(node.textContent.trim()),ch=>ch.charCodeAt(0))
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
 const [cols,stats,definitions]=JSON.parse(await new Response(stream).text())
 const gaps=new Set(cols[0]),n=cols[1].length
 if(cols.slice(1).some(a=>a.length!==n)||stats.some(a=>a.length!==n))throw Error('Invalid task metadata')
 let seq=0
 return Array.from({length:n},(_,i)=>{
  while(gaps.has(seq))seq++
  const r=[seq++,...cols.slice(1).map(c=>c[i])]
  r.slot=i
  r.test=stats.map(c=>c[i])
  r.definition=definitions[r[0]]
  return r
 })
}
const sigmoid=v=>1/(1+Math.exp(-v))
// sigmoid(logit) >= 0.5. Test before rounding the displayed score.
const positiveLogit=logit=>logit>=0
function scoreText(v){
 if(v<.00005)return '<0.0001'
 if(v>=.99995)return '>0.9999'
 if(v!==.5&&Math.abs(v-.5)<.0005){
  const rounded=v.toFixed(4)
  return rounded==='0.5000'?(v<.5?'<0.5000':'>0.5000'):rounded
 }
 return v.toFixed(v<.001||v>.999?4:3)
}
function binaryResult(logit,tr,encoded=false){
 const positive=positiveLogit(logit),score=sigmoid(logit)
 const text=positive?'O':'X',unit=score===.5&&logit!==0?(positive?'>0.5000':'<0.5000'):scoreText(score)
 const desc=encoded?tr('Predicted source label ','원본 라벨 예측 ')+(positive?'1':'0'):tr(positive?'Predicted positive':'Predicted negative',positive?'해당한다고 예측':'해당한다고 예측하지 않음')
 return {text,unit,cls:'binary',help:desc+' · '+tr('Model score','예측 점수')+' '+unit+tr(' (uncalibrated)',' (보정 전)')}
}
const scoreNotice=tr=>tr('The score in parentheses is an uncalibrated sigmoid output.','괄호 안은 시그모이드 점수이며 확률로 보정되지 않았습니다.')
function answer(res){
 const {text,unit,cls}=res
 if(cls==='binary')return '<b class="answer binary" aria-label="'+safeText(res.help)+'" data-tooltip="'+safeText(res.help)+'"><span class="verdict">'+text+'</span><span class="scorevalue">('+safeText(unit)+')</span></b>'
 if(unit==='%')return '<b class="answer">'+safeText(text)+'%</b>'
 return '<b class="answer '+cls+'" data-tooltip="'+safeText([text,unit].filter(Boolean).join(' '))+'">'+safeText(text)+(unit?'<span class="measure">'+safeText(unit)+'</span>':'')+'</b>'
}
function namedCells(name,res){
 const label=safeText(name)
 return '<span class="readname" data-tooltip="'+label+'">'+label+'</span>'+answer(res)
}
const headNames=tr=>[tr('Property or function','예측 항목'),tr('Prediction','예측 결과')]
function reportHead(tr){return '<div class="reportrow head">'+headNames(tr).map(s=>'<span>'+s+'</span>').join('')+'</div>'}
function valueText(r){if(r.cls==='binary')return r.text+' ('+r.unit+')';return r.text+(r.unit?(r.unit==='%'?'':' ')+r.unit:'')}
const prettyCount=v=>Number(v).toLocaleString('en-US')
function readableNum(v,decimals=3){
 if(!Number.isFinite(v))return '—'
 if(Math.abs(v)>99999||Math.abs(v)>0&&Math.abs(v)<.0005)return prettyRaw(v,3)
 if(v>0.9995&&v<1)return v>=.99995?'>0.9999':v.toFixed(4)
 return v.toFixed(decimals).replace('-','−')
}
function modelScore(v){
 if(v===1)return '>0.999999'
 if(v===0)return '<0.000001'
 return prettyRaw(v,8)
}
function prettyRaw(v,d=7){
 if(!Number.isFinite(v))return '—'
 return (Math.abs(v)>0&&(Math.abs(v)<.00001||Math.abs(v)>9999999)?v.toExponential(d-1):String(Number(v.toPrecision(d)))).replace('-','−')
}
function performance(meta,tr){
 if(!meta.test)return ''
 const [ntrain,ncal,n,pos,f1,pr,rec,ap,roc,r2,mae,rmse,tp,fp]=meta.test
 const reg=meta.mode==='reg',pu=meta.mode==='pu'
 const defs=[],reasons=[]
 const item=(label,num,meaning,suffix='')=>{
  defs.push('<button type="button" data-explain="'+safeText(meaning)+'" aria-label="'+safeText(label+' '+num+' '+suffix+tr(' · Definition',' · 지표 설명'))+'" aria-expanded="false"><span class="mtitle">'+safeText(label)+'<i aria-hidden="true">i</i></span><strong>'+safeText(num)+'</strong>'+(suffix?'<small>'+safeText(suffix)+'</small>':'')+'</button>')
 }
 const count=tr(prettyCount(n)+' test cases','테스트 '+prettyCount(n)+'건')
 let samples=count
 if(reg){
  const scale=meta.errScale||1
  item('R²',readableNum(r2),tr('Compares the predictions to using the test mean for every case. 1 is a perfect fit and 0 is the mean baseline.','모든 사례에 테스트 평균을 적용한 결과와 비교합니다. 1이면 완전히 일치하고 0이면 평균으로 예측했을 때와 오차가 같습니다.'))
  item('MAE',readableNum(mae===null?null:mae*scale),tr('Average absolute difference between the prediction and the reference value. Lower is better.','예측값과 기준값이 평균적으로 얼마나 차이 나는지 나타냅니다. 차이의 절댓값을 평균하며 작을수록 좋습니다.'))
  item('RMSE',readableNum(rmse===null?null:rmse*scale),tr('Square root of the mean squared error. It gives greater weight to large errors.','각 오차를 제곱해 평균한 뒤 제곱근을 구한 값입니다. 큰 오차의 영향을 더 많이 받으며 작을수록 좋습니다.'))
  if(meta.errUnit)reasons.push(tr('MAE and RMSE in ','MAE·RMSE 단위는 ')+meta.errUnit+tr('.','입니다.'))
  if(r2===null)reasons.push(tr('R² is undefined because all reference values are equal.','테스트 정답이 모두 같아 R²를 계산할 수 없습니다.'))
  else if(r2<0)reasons.push(tr('The squared error exceeds that of the test mean.','테스트 평균만 사용했을 때보다 예측 오차가 컸습니다.'))
 }else{
  const recorded=pu||meta.recorded,encoded=meta.encoded
  const noCalls=tp!=null&&fp!=null&&tp+fp===0
  if(pos!==null)samples+=' · '+(recorded?tr('Recorded ','기록 '):encoded?tr('Label 1 × ','라벨 1인 사례 '):tr('Positive ','양성 '))+prettyCount(pos)+tr('','건')
  const precisionHelp=noCalls?tr('The model made no positive predictions, so precision is undefined.','테스트에서 O로 예측한 사례가 없어 정밀도를 계산할 수 없습니다.'):
   recorded?tr('Of the cases predicted O, the fraction with a matching record in this test sample. Unrecorded cases may have this feature too.','테스트 표본에서 O로 예측한 사례 중 이 특성이 실제로 기록된 비율입니다. 기록이 없어도 해당 특성이 있을 수 있습니다.'):
   encoded?tr('Of the cases predicted O, the fraction labeled 1 by the source.','O로 예측한 사례 중 원자료의 라벨이 1인 비율입니다.'):
   tr('Among positive predictions, the share labeled positive in the test data.','모델이 O로 예측한 사례 중 테스트 자료에서도 양성으로 표시된 비율입니다.')
  const recallHelp=recorded?tr('Of all recorded cases, the fraction the model predicted O.','해당 특성이 기록된 사례 중 모델이 O로 예측한 비율입니다.'):
   encoded?tr('Of all cases labeled 1, the fraction predicted O.','원자료의 라벨이 1인 사례 중 모델이 O로 예측한 비율입니다.'):
   tr('Among labeled positives, the share predicted positive.','테스트 자료의 양성 사례 중 모델이 O로 찾아낸 비율입니다.')
  if(f1!=null)item('F1',readableNum(f1),tr('Harmonic mean of precision and recall. It is zero when the model finds none of the positive labels.','정밀도와 재현율의 조화평균입니다. 두 값이 높을수록 1에 가까워지며 양성 사례를 하나도 찾지 못하면 0입니다.'))
  if(pr!=null||noCalls)item(tr('Precision','정밀도'),readableNum(pr),precisionHelp)
  if(rec!=null)item(tr('Recall','재현율'),readableNum(rec),recallHelp)
  item('AP',readableNum(ap),recorded?tr('Average precision at the ranks of recorded cases. Higher values indicate that cases with records tend to rank earlier.','점수가 높은 순서로 정렬했을 때 기록된 사례가 얼마나 앞에 모이는지 나타냅니다. 기록된 사례가 나올 때마다 계산한 정밀도의 평균입니다.'):tr('Average precision at the ranks of labeled positives. Higher means positive examples tend to appear earlier.','예측 점수 순으로 정렬해 양성 사례가 나타나는 순위마다 정밀도를 계산한 뒤 평균합니다. 양성이 앞에 모일수록 높습니다.'))
  if(!pu)item('AUROC',readableNum(roc),tr('How often a positive example scores higher than a negative one. A tie counts as half.','양성과 음성에서 한 건씩 뽑았을 때 양성의 점수가 더 높은 비율입니다. 동점은 절반으로 계산합니다.'))
  if(noCalls)reasons.push(precisionHelp)
  if(pu)reasons.push(tr('These metrics compare recorded (1) and unlabelled (0) samples. Missing records can include true positives.','PU 평가에서는 기록된 사례를 1, 미기록 사례를 0으로 계산했습니다. 기록이 없어도 해당 특성이 있을 수 있습니다.'))
  else if(pos===0||pos===n)reasons.push(tr('Only one class was present. AUROC is undefined. Other scores cannot show how well the two classes are separated.','테스트에 한 종류의 정답만 있어 AUROC는 계산할 수 없습니다. 다른 점수도 양성과 음성을 구별하는 능력을 보여주지 못합니다.'))
  else if(pos!==null&&Math.min(n-pos,pos)<10)reasons.push(tr('Only '+prettyCount(Math.min(n-pos,pos))+' '+(pos>n/2?'negative':'positive')+' examples were tested. Interpret these scores with care.',(pos>n/2?'음성':'양성')+' 사례가 '+prettyCount(Math.min(n-pos,pos))+'건뿐이라 성능 수치를 해석할 때 주의가 필요합니다.'))
 }
 if(!ncal)reasons.push(tr('No calibration cases were available.','이 항목에는 별도의 검증 표본이 없었습니다.'))
 return '<section class="testpane"><header><h4>'+tr('Test performance','테스트 성능')+'</h4><span class="nobs">'+safeText(samples)+'</span></header><div class="stats">'+defs.join('')+'</div><p class="hint" hidden aria-live="polite"></p>'+(reasons.length?'<p class="model-note">'+safeText(reasons.join(' '))+'</p>':'')+'</section>'
}
app.addEventListener('click',e=>{
 const trigger=e.target.closest('button[data-explain]')
 if(!trigger)return
 const pane=trigger.closest('.testpane'),hint=pane.querySelector('.hint'),show=trigger.getAttribute('aria-expanded')!=='true'
 for(const btn of pane.querySelectorAll('[data-explain]'))btn.setAttribute('aria-expanded',String(show&&btn===trigger))
 hint.hidden=!show
 hint.textContent=show?trigger.querySelector('.mtitle').firstChild.textContent+' · '+trigger.dataset.explain:''
},true)
function explanation(meta,tr){
 const {protein,name,english,meaning,interpret,extra,note,source,id,index,test,facts}=meta
 const line=(key,value,nums=false)=>value!==''&&value!=null?'<dt>'+safeText(key)+'</dt><dd'+(nums?' class="numeric"':'')+'>'+safeText(value)+'</dd>':''
 const data=protein?tr('Protein sequence clusters','단백질 서열 군집별 분할'):tr('Molecular scaffolds','분자 골격별 분할')
 const model=meta.model||savedModel(protein)
 const trainCount=test?[tr('Train ','학습 ')+prettyCount(test[0]),tr('Calibration ','검증 ')+prettyCount(test[1]),tr('Test ','테스트 ')+prettyCount(test[2])].join('  /  '):''
 const heading=tr('Item description','항목 설명')
 const details=line(tr('Item','항목'),name)+line(tr('Original name','영문명'),english&&english.toLowerCase()!==name.toLowerCase()?english:'')+
  line(tr('Source','출처'),source)+line('ID',(id?id+'  ·  ':'')+'#'+index,true)+line(tr('Context','세부 조건'),extra)+
  facts.map(([k,v])=>line(k,v,true)).join('')+line(tr('Scoring','점수 해석'),note)+line(tr('Split','분할 방식'),data)+line(tr('Samples','표본 수'),trainCount)+line(tr('Model','모델'),model)
 return '<div class="inside insight"><div class="digest"><div class="explanation"><section><h4>'+heading+'</h4><p class="meaning">'+safeText(meaning)+'</p></section><section><h4>'+tr('Interpretation','예측 결과 해석')+'</h4><p>'+safeText(interpret)+'</p></section></div>'+performance(meta,tr)+'</div><details><summary>'+tr('Model details','모델 상세 정보')+'</summary><dl>'+details+'</dl></details></div>'
}
function predictionMode(el,buttonId,examplesId,available,ready,full,trans,path){
 const expanded=available&&ready&&full
 const button=el(buttonId)
 button.hidden=!available||!ready
 button.setAttribute('aria-expanded',String(expanded))
 button.innerHTML=(expanded?trans('Collapse','접기'):trans('View all','전체 보기'))+path(expanded?'M4 13l6-6 6 6':'M4 7l6 6 6-6',14)
 el('basis').hidden=expanded
 el(examplesId).hidden=!expanded
 el('archive').hidden=!expanded
 el('inline').hidden=!available||expanded
 el('absent').hidden=available
}
function predictionList(el,id,attributes){
 const container=el('inline'),field=el('quick'),feed=el(id),range=el('range'),head=el('columns')
 const slider=el('scrollbar')
 const groupSize=32
 const number=n=>n.toLocaleString('en-US')
 let hits=[],ko=true,height=46,groups=[],active=new Set(),previousKey='',source=null,selected=null,saveTimer=0
 let lastSize=0
 const compact=()=>container.clientWidth<535
 const rowSize=()=>compact()?56:47
 function note(){
  const offset=feed.scrollTop,visibleBottom=offset+feed.clientHeight
  let first=Math.floor(offset/height),end=Math.ceil(visibleBottom/height)
  const open=feed.querySelector('.resultcell[aria-expanded="true"]')
  if(open){
   const index=Number(open.dataset.ordinal),body=open.nextElementSibling
   const extra=body?.offsetHeight||0
   if(first>index)first=Math.max(index,Math.floor((offset-extra)/height))
   if(end>index+1)end=Math.max(index+1,Math.ceil((visibleBottom-extra)/height))
  }
  first=Math.max(0,Math.min(first,hits.length-1));end=Math.min(hits.length,Math.max(first+1,end))
  const text=hits.length?number(first+1)+(end>first+1?'–'+number(end):'')+' / '+number(hits.length):ko?'검색 결과 없음':'No matches'
  if(range.textContent!==text)range.textContent=text
  const max=Math.max(0,feed.scrollHeight-feed.clientHeight)
  slider.hidden=max===0||!hits.length
  if(!slider.hidden){
   const handle=Math.min(feed.clientHeight,Math.max(38,feed.clientHeight**2/feed.scrollHeight))
   slider.style.setProperty('--handle',Math.round(handle)+'px')
   slider.max=String(max);slider.value=String(Math.round(offset))
   slider.setAttribute('aria-valuetext',text)
  }
  return first
 }
 function populate(i){
  const group=groups[i]
  if(!group||active.has(i))return
  const base=i*groupSize
  group.innerHTML=hits.slice(base,base+groupSize).map((row,k)=>attributes.row(row,base+k)).join('')
  active.add(i)
 }
 function move(){
  if(!feed.clientWidth||!hits.length)return
  const here=Math.min(groups.length-1,Math.floor(feed.scrollTop/(groupSize*height)))
  for(const i of active){
   if(Math.abs(i-here)>1&&!groups[i].contains(document.activeElement)&&!groups[i].querySelector('[aria-expanded=true]')){
    groups[i].replaceChildren();active.delete(i)
   }
  }
  populate(here-1);populate(here);populate(here+1)
  note()
 }
 function rebuild(top,open){
  active.clear()
  groups=[]
  if(!hits.length){
   const empty=document.createElement('div')
   empty.className='no-matches'
   empty.textContent=ko?'일치하는 예측 항목이 없습니다.':'No matching predictions.'
   feed.replaceChildren(empty)
  }else{
   const contents=document.createDocumentFragment()
   for(let i=0;i<hits.length;i+=groupSize){
    const group=document.createElement('div')
    group.className='resultset'
    group.style.setProperty('--items',Math.min(groupSize,hits.length-i))
    groups.push(group);contents.append(group)
   }
   feed.replaceChildren(contents)
   if(open!==null){
    const idx=hits.findIndex(row=>row[0]===open)
    if(idx>=0)populate(Math.floor(idx/groupSize))
   }
   followExpansion()
   feed.scrollTop=top
   move()
  }
  note()
 }
 function refresh(reset=false){
  const opts=attributes.read()
  ko=opts.ko
  if(field.value!==opts.q)field.value=opts.q
  field.setAttribute('aria-label',ko?'예측 항목, 출처 또는 ID 검색':'Search predictions, sources or IDs')
  labelSearch()
  const data=attributes.data(),newKey=JSON.stringify([opts.mol,opts.q])
  const fresh=reset||newKey!==previousKey||source!==data
  const top=fresh?0:feed.scrollTop
  if(fresh){
   const terms=queryTerms(opts.q)
   hits=terms.length?data.filter(row=>terms.every(q=>row.indexText.includes(q))):data
  }
  const next=attributes.selected()
  const languageChanged=container.lang!==(ko?'ko':'en')
  container.lang=ko?'ko':'en'
  container.classList.toggle('narrow',compact())
  head.innerHTML=attributes.head().map(t=>'<span>'+t+'</span>').join('')
  height=rowSize()
  container.style.setProperty('--rowpx',height+'px')
  if(fresh||languageChanged||next!==selected||!feed.childElementCount)rebuild(top,next)
  else move()
  slider.setAttribute('aria-label',ko?'예측 목록 스크롤':'Scroll predictions')
  if(next!==null&&selected!==next){
   const expanded=feed.querySelector('[aria-expanded=true]')
   if(expanded){
    const r=feed.getBoundingClientRect(),v=expanded.parentElement.getBoundingClientRect()
    if(v.bottom>r.bottom+1)feed.scrollTop+=Math.min(v.bottom-r.bottom,Math.max(0,v.top-r.top))
    else if(v.top<r.top-1)feed.scrollTop+=v.top-r.top
   }
  }
  previousKey=newKey;source=data;selected=next
 }
 function labelSearch(){
  field.placeholder=compact()?(ko?'예측 항목 검색':'Search predictions'):field.getAttribute('aria-label')
 }
 function sync(){
  if(!container.clientWidth||lastSize===container.clientWidth)return
  lastSize=container.clientWidth
  labelSearch()
  const first=feed.scrollTop/height
  container.classList.toggle('narrow',compact())
  height=rowSize()
  container.style.setProperty('--rowpx',height+'px')
  feed.scrollTop=first*height
  move()
 }
 const adjust=()=>{
  const panel=feed.querySelector('.insight')
  feed.style.setProperty('--extra',(panel?.offsetHeight||0)+'px')
  note()
 }
 const watch=new ResizeObserver(adjust)
 function followExpansion(){
  watch.disconnect()
  const panel=feed.querySelector('.insight')
  if(panel)watch.observe(panel)
  adjust()
 }
 feed.onscroll=move
 slider.oninput=()=>{
  const y=Number(slider.value)
  feed.scrollTop=selected===null?Math.round(y/height)*height:y
  move()
 }
 slider.onkeydown=e=>{
  const step={ArrowUp:-height,ArrowDown:height,PageUp:-feed.clientHeight,PageDown:feed.clientHeight,Home:-feed.scrollHeight,End:feed.scrollHeight}[e.key]
  if(step!==undefined){e.preventDefault();feed.scrollTop+=step;move()}
 }
 slider.addEventListener('wheel',e=>{
  if(e.ctrlKey)return
  const top=feed.scrollTop
  feed.scrollTop+=e.deltaY*(e.deltaMode===1?height:1)
  if(top!==feed.scrollTop)e.preventDefault()
 },{passive:false})
 field.addEventListener('input',()=>{
  attributes.query(field.value);refresh(true)
  clearTimeout(saveTimer);saveTimer=setTimeout(()=>hub.save(),180)
 })
 function goto(index){
  if(!hits.length)return
  const idx=Math.min(hits.length-1,Math.max(0,index))
  const group=Math.floor(idx/groupSize)
  populate(group)
  const b=groups[group].querySelector('[data-ordinal="'+idx+'"]')
  if(!b)return
  const r=feed.getBoundingClientRect(),v=b.getBoundingClientRect()
  if(v.top<r.top)feed.scrollTop+=v.top-r.top
  if(v.bottom>r.bottom)feed.scrollTop+=v.bottom-r.bottom
  b.focus({preventScroll:true});move()
 }
 field.onkeydown=e=>{
  if(e.isComposing)return
  if(e.key==='ArrowDown'||e.key==='Enter'){e.preventDefault();goto(0)}
  if(e.key==='Escape'&&field.value){e.preventDefault();field.value='';field.dispatchEvent(new Event('input'))}
 }
 feed.onkeydown=e=>{
  const b=e.target.closest('[data-ordinal]')
  if(!b)return
  const idx=Number(b.dataset.ordinal)
  const pageRows=Math.max(1,Math.floor(feed.clientHeight/height))
  const dest={ArrowDown:idx+1,ArrowUp:idx-1,Home:0,End:hits.length-1,PageDown:idx+pageRows,PageUp:idx-pageRows}[e.key]
  if(dest!==undefined){e.preventDefault();goto(dest)}
  if(e.key==='Escape'){e.preventDefault();field.focus({preventScroll:true})}
 }
 new ResizeObserver(sync).observe(container)
 return {refresh}
}
function emptyPlate(el){
 const box=document.createElement('div')
 box.className='placeholder';box.hidden=true;el('view').before(box)
 return box
}
function submitOnKey(e,form){
 if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();form.querySelector('.run').click()}
}
function positionFill(bar,i,count){
 bar.style.setProperty('--filled',(count>1?100*i/(count-1):0)+'%')
}
function positionButtons(el,arrows,go){
 const row=el('jump'),bar=el('cursor'),panel=el(row.id.startsWith('cm-')?'view':'structure')
 row.innerHTML=arrows('jump',0,1)
 const [prev,next]=row.querySelectorAll('button'),label=row.querySelector('span')
 const move=value=>{
  if(row.hidden||bar.disabled)return
  go(Math.max(0,Math.min(+bar.max-1,value)))
  hub.save()
 }
 row.onclick=e=>{
  const b=e.target.closest('button')
  if(!b||b.disabled)return
  move(+bar.value-1+Number(b.dataset.jump))
  if(b.disabled)bar.focus({preventScroll:true})
 }
 panel.addEventListener('keydown',e=>{
  if(row.hidden||e.target===bar||e.defaultPrevented||e.altKey||e.metaKey||e.ctrlKey||e.shiftKey)return
  const delta={ArrowLeft:-1,ArrowRight:1,ArrowDown:-1,ArrowUp:1,Home:-bar.max,End:+bar.max}[e.key]
  if(!delta)return
  e.preventDefault();move(+bar.value-1+delta)
 })
 bar.oninput=()=>go(+bar.value-1)
 bar.onchange=()=>hub.save()
 return (i,count,ko,kind)=>{
  positionFill(bar,i,count)
  row.hidden=!count
  if(!count)return
  const atom=kind==='atom',point=kind==='point'
  const noun=ko?(atom?'원자':point?'좌표':'잔기'):(atom?'atom':point?'point':'residue')
  label.textContent=(i+1)+' / '+count
  for(const b of [prev,next]){
   b.disabled=b===prev?i===0:i>=count-1
   b.setAttribute('aria-label',(ko?b===prev?'이전 ':'다음 ':b===prev?'Previous ':'Next ')+noun)
  }
 }
}
