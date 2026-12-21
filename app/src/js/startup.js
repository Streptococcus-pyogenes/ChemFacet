let dismiss=0,idle=0,hoverLocked=false,pointerKind='',keyboardNav=false
const expanded=()=>domains.classList.contains('expanded')
function fold(lock=false){
 clearTimeout(dismiss);dismiss=0
 clearTimeout(idle);idle=0
 domains.classList.remove('expanded')
 hoverLocked=lock
}
function unfold(){
 clearTimeout(dismiss);dismiss=0;hoverLocked=false
 clearTimeout(idle);idle=0
 domains.classList.add('expanded')
 // Embedded views can miss pointerleave on a direct jump outside the frame.
 if(!keyboardNav&&pointerKind==='mouse')idle=setTimeout(()=>fold(),6000)
}
function leaveSoon(){
 if(!dismiss&&expanded()&&!keyboardNav) dismiss=setTimeout(()=>fold(),105)
}
const glyph=domains.querySelector('.glyph')
app.addEventListener('pointermove',e=>{
 if(activeViewer)return
 if(e.pointerType==='touch'||e.buttons)return
 pointerKind=e.pointerType
 const r=glyph.getBoundingClientRect()
 const inRange=e.clientY>=r.top-11&&e.clientY<=r.top+domains.offsetHeight+11&&e.clientX>=r.left-16
 const close=inRange&&e.clientX<=r.right+12
 if(!close)hoverLocked=false
 if(keyboardNav&&domains.contains(document.activeElement))return
 if(close&&!hoverLocked){unfold();return}
 if(expanded()&&inRange&&e.clientX<=domains.getBoundingClientRect().right+8){unfold();return}
 leaveSoon()
},{passive:true})
app.addEventListener('pointerleave',e=>{
 hoverLocked=false
 if(e.pointerType!=='touch')leaveSoon()
})
window.addEventListener('blur',()=>{keyboardNav=false;fold()})
document.addEventListener('visibilitychange',()=>{if(document.hidden)fold()})
document.addEventListener('pointerout',e=>{
 if(!e.relatedTarget&&e.pointerType==='mouse')leaveSoon()
})
document.addEventListener('pointerdown',e=>{
 clearTimeout(idle);idle=0
 pointerKind=e.pointerType;keyboardNav=false
 if(!domains.contains(e.target))fold()
},true)
domains.addEventListener('focusin',e=>{
 if(e.target.matches(':focus-visible')){keyboardNav=true;unfold()}
})
domains.addEventListener('focusout',e=>{
 if(!domains.contains(e.relatedTarget)){
  keyboardNav=false
  if(!hoverLocked)fold()
 }
})
domains.addEventListener('keydown',e=>{
 if(!['ArrowDown','ArrowUp','Home','End','ArrowLeft','ArrowRight'].includes(e.key))return
 e.preventDefault()
 const current=choices.indexOf(document.activeElement)
 const next=e.key==='Home'?0:e.key==='End'?choices.length-1:(current+choices.length+(['ArrowUp','ArrowLeft'].includes(e.key)?-1:1))%choices.length
 keyboardNav=true;unfold()
 choices[next]?.focus({preventScroll:true})
})
app.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&expanded()){
  e.preventDefault();keyboardNav=false;fold(true)
 }
})
domains.addEventListener('click',e=>{
 const button=e.target.closest('[data-domain]')
 if(!button)return
 e.stopPropagation()
 if(e.detail!==0&&(e.pointerType||pointerKind)==='touch'&&!expanded()){unfold();return}
 const next=Number(button.dataset.domain),fromKeyboard=e.detail===0
 const current=hub.pages[hub.active].read()
 fold(true)
 const at=hub.active===0?0:current.input==='xyz'?2:1
 if(at!==next)hub.open(next,current.ko)
 if(fromKeyboard){
  hub.pages[hub.active].root.querySelector('.sourcebox textarea').focus({preventScroll:true})
 }
})
let storedView
try{storedView=JSON.parse(localStorage.getItem(storageKey))}catch{}
try{hub.restore({privateContent:storedView})}catch{hub.restore(null)}
})()
