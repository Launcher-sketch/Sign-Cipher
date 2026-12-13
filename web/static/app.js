const letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const $=id=>document.getElementById(id);

const themeToggle=$("themeToggle");
function applySiteTheme(theme,persist=false){
 const active=theme==="light"?"light":"dark",next=active==="dark"?"light":"dark";
 document.documentElement.dataset.theme=active;
 if(themeToggle){
  themeToggle.setAttribute("aria-label","Switch to "+next+" mode");
  themeToggle.title="Switch to "+next+" mode";
  const label=themeToggle.querySelector(".theme-toggle-text"),icon=themeToggle.querySelector(".theme-icon");
  if(label)label.textContent=next==="light"?"Light":"Dark";
  if(icon)icon.textContent=active==="dark"?"☼":"☾";
 }
 const meta=document.querySelector('meta[name="theme-color"]');
 if(meta)meta.content=active==="dark"?"#080b13":"#f5f7fc";
 if(persist){try{localStorage.setItem("signcipher-theme",active)}catch(_){}}
}
let initialTheme="light";
try{if(localStorage.getItem("signcipher-theme")==="light")initialTheme="light"}catch(_){}
applySiteTheme(initialTheme);
themeToggle?.addEventListener("click",()=>applySiteTheme(document.documentElement.dataset.theme==="light"?"dark":"light",true));


// Alphabet guide: load the original A–Z images stored with this project.
const picker=$("alphabetPicker"),letterImage=$("letterImage");
if(picker&&letterImage){
 const selected=$("selectedLetter"),hint=$("selectedHint"),idx=$("previewIndex");
 let activeIndex=0;
 function choose(letter){
  const n=letters.indexOf(letter);if(n<0)return;activeIndex=n;
  picker.querySelectorAll("button").forEach(b=>{const active=b.dataset.letter===letter;b.classList.toggle("active",active);b.setAttribute("aria-pressed",String(active))});
  selected.textContent=letter;if(hint)hint.textContent="Alphabet reference for "+letter;
  if(idx)idx.textContent=String(n+1).padStart(2,"0")+" / 26";
  letterImage.src="/api/signs/"+letter;
  letterImage.alt="Alphabet sign reference for letter "+letter;
 }
 letters.forEach(letter=>{const b=document.createElement("button");b.type="button";b.className="letter-button";b.textContent=letter;b.dataset.letter=letter;b.setAttribute("aria-label","Show letter "+letter);b.setAttribute("aria-pressed","false");b.addEventListener("click",()=>choose(letter));picker.appendChild(b)});
 $("previousLetter")?.addEventListener("click",()=>choose(letters[(activeIndex+25)%26]));
 $("nextLetter")?.addEventListener("click",()=>choose(letters[(activeIndex+1)%26]));
 choose("A");
}

// Text-to-sign: render only A-Z and spaces; all output images come from the site's API.
const signInput=$("signInput"),sequence=$("signSequence");
function renderSigns(value){
 if(!sequence)return;
 const chars=value.toUpperCase().replace(/[^A-Z ]/g,"").slice(0,120);
 sequence.replaceChildren();
 const count=$("sequenceCount");
 if(count)count.textContent=chars.replace(/ /g,"").length+" signs";
 if(!chars.trim()){const empty=document.createElement("span");empty.className="sequence-empty";empty.textContent="Enter letters A–Z to see their reference images.";sequence.appendChild(empty);return}
 for(const c of chars){
  if(c===" "){const gap=document.createElement("span");gap.className="sequence-space";gap.setAttribute("aria-hidden","true");sequence.appendChild(gap);continue}
  const fig=document.createElement("figure"),img=document.createElement("img"),cap=document.createElement("figcaption");
  fig.className="sequence-item";img.src="/api/signs/"+c;img.alt="Alphabet sign reference "+c;img.loading="lazy";cap.textContent=c;fig.append(img,cap);sequence.appendChild(fig);
 }
}
$("showSigns")?.addEventListener("click",()=>renderSigns(signInput?.value||""));
$("speakText")?.addEventListener("click",()=>{
 const value=signInput?.value.trim();const message=$("speechMessage");
 if(!("speechSynthesis"in window)){if(message)message.textContent="Text-to-speech is not supported in this browser.";return}
 if(!value){if(message)message.textContent="Type a message first.";return}
 window.speechSynthesis.cancel();window.speechSynthesis.speak(new SpeechSynthesisUtterance(value));
 if(message)message.textContent="Reading your message aloud.";
});
const speechMessage=$("speechMessage"),speechButton=$("startSpeech"),SR=window.SpeechRecognition||window.webkitSpeechRecognition;
if(speechButton&&speechMessage){
 if(!SR){speechButton.disabled=true;speechMessage.textContent="Speech recognition is not supported in this browser. You can still type your message."}
 else{
  const rec=new SR();rec.lang="en-IN";rec.interimResults=false;rec.maxAlternatives=1;
  rec.onstart=()=>{speechButton.disabled=true;speechMessage.textContent="Listening… Speak now."};
  rec.onresult=e=>{const spoken=e.results[0][0].transcript;signInput.value=spoken;renderSigns(spoken);speechMessage.textContent="Heard: "+spoken};
  rec.onerror=e=>{speechMessage.textContent="Speech input error: "+e.error};
  rec.onend=()=>{speechButton.disabled=false};
  speechButton.addEventListener("click",()=>{try{rec.start()}catch(_){speechMessage.textContent="Microphone is already starting. Please wait."}});
 }
}

// Camera and experimental nearest-sample matching.
const video=$("cameraVideo"),start=$("startCamera"),stop=$("stopCamera");
if(video&&start&&stop){
 const placeholder=$("cameraPlaceholder"),message=$("cameraMessage"),state=$("cameraState"),prediction=$("currentPrediction"),confidence=$("predictionConfidence"),recognized=$("recognizedText"),outputCount=$("outputCount"),overlay=$("landmarkOverlay"),showMarkers=$("showMarkers");
 const handConnections=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
 let latestResult=null,smoothedHands=new Map(),lastDrawAt=0;
 let stream=null,landmarker=null,raf=null,lastTime=-1,lastInfer=0,lastPrediction=0,candidate="",stable=0,lastAdded=0,sentence="",predictionBusy=false;
 function drawMarkers(result){
  if(!overlay)return;
  const rect=overlay.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
  if(!rect.width||!rect.height)return;
  const pixelWidth=Math.round(rect.width*dpr),pixelHeight=Math.round(rect.height*dpr);
  if(overlay.width!==pixelWidth||overlay.height!==pixelHeight){overlay.width=pixelWidth;overlay.height=pixelHeight}
  const ctx=overlay.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,rect.width,rect.height);
  if(!showMarkers?.checked||!result?.landmarks?.length){smoothedHands.clear();lastDrawAt=0;return}
  const sourceWidth=video.videoWidth||rect.width,sourceHeight=video.videoHeight||rect.height;
  const scale=Math.max(rect.width/sourceWidth,rect.height/sourceHeight),imageWidth=sourceWidth*scale,imageHeight=sourceHeight*scale;
  const offsetX=(rect.width-imageWidth)/2,offsetY=(rect.height-imageHeight)/2;
  const point=p=>({x:rect.width-(offsetX+p.x*imageWidth),y:offsetY+p.y*imageHeight});
  const now=performance.now(),elapsed=lastDrawAt?Math.min(80,now-lastDrawAt):16,alpha=1-Math.exp(-elapsed/55);
  lastDrawAt=now;
  const currentHands=new Map(),lineWidth=Math.max(1.8,rect.width/230);
  result.landmarks.forEach((hand,index)=>{
   const key=result.handedness?.[index]?.[0]?.categoryName||"hand-"+index;
   const previous=smoothedHands.get(key);
   const pts=hand.map((p,i)=>{
    const old=previous?.[i];
    return point(old?{x:old.x+(p.x-old.x)*alpha,y:old.y+(p.y-old.y)*alpha}:p);
   });
   currentHands.set(key,hand.map((p,i)=>{const old=previous?.[i];return{x:old?old.x+(p.x-old.x)*alpha:p.x,y:old?old.y+(p.y-old.y)*alpha:p.y}}));
   ctx.lineWidth=lineWidth;ctx.lineCap="round";ctx.lineJoin="round";ctx.strokeStyle="#ff3048";ctx.shadowColor="rgba(255,48,72,.9)";ctx.shadowBlur=8;
   ctx.beginPath();
   handConnections.forEach(([a,b])=>{if(pts[a]&&pts[b]){ctx.moveTo(pts[a].x,pts[a].y);ctx.lineTo(pts[b].x,pts[b].y)}});
   ctx.stroke();
   pts.forEach((p,i)=>{ctx.beginPath();ctx.arc(p.x,p.y,i===4||i===8||i===12||i===16||i===20?4.5:3.4,0,Math.PI*2);ctx.fillStyle="#ff3048";ctx.strokeStyle="#fff";ctx.lineWidth=1.3;ctx.shadowBlur=7;ctx.fill();ctx.stroke()});
  });
  smoothedHands=currentHands;
 }
 showMarkers?.addEventListener("change",()=>drawMarkers(latestResult));
 function updateOutput(){if(recognized)recognized.textContent=sentence||"Your recognized letters will appear here.";if(outputCount)outputCount.textContent=sentence.length+" letters"}
 function normalize(points){
  const p=points.map(v=>[1-v.x,v.y,v.z]),origin=p[0],m=p.map(v=>[v[0]-origin[0],v[1]-origin[1],v[2]-origin[2]]);
  const scale=Math.max(...m.map(v=>Math.max(Math.abs(v[0]),Math.abs(v[1]))));
  if(scale>0)m.forEach(v=>{v[0]/=scale;v[1]/=scale;v[2]/=scale});
  return m.flat();
 }
 function features(result){
  const left=Array(63).fill(0),right=Array(63).fill(0);
  (result.landmarks||[]).forEach((points,i)=>{
   const side=result.handedness?.[i]?.[0]?.categoryName?.toLowerCase(),v=normalize(points);
   if(side==="left")right.splice(0,63,...v);else if(side==="right")left.splice(0,63,...v);
  });
  return [...left,...right];
 }
 async function loadModel(){
  if(landmarker)return landmarker;
  message.textContent="Loading hand-tracking model…";
  const bases=["https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22","https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision","https://unpkg.com/@mediapipe/tasks-vision@0.10.22"];let err;
  for(const base of bases){
   try{
    const vision=await import(base+"/vision_bundle.mjs");
    const files=await vision.FilesetResolver.forVisionTasks(base+"/wasm");
    landmarker=await vision.HandLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"},runningMode:"VIDEO",numHands:2,minHandDetectionConfidence:.55,minHandPresenceConfidence:.55,minTrackingConfidence:.55});
    return landmarker;
   }catch(e){err=e}
  }
  throw new Error("Could not load hand tracking. Check your internet connection. "+(err?.message||""));
 }
 async function requestPrediction(result,requestedAt){
  if(predictionBusy||requestedAt-lastPrediction<250)return;
  predictionBusy=true;lastPrediction=requestedAt;
  try{
   const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({features:features(result)})});
   const data=await response.json();if(!response.ok)throw new Error(data.detail||"Recognition service error");
   if(!stream||performance.now()-requestedAt>1000||!latestResult?.landmarks?.length)return;
   const label=data.label||"UNKNOWN";prediction.textContent=label;
   confidence.textContent=data.confidence!=null?"Match confidence: "+Math.round(data.confidence*100)+"% · "+data.samples+" samples":"No confident match";
   if(label==="UNKNOWN")message.textContent="No close trained match. Try another sign.";
   if(label!=="UNKNOWN"&&label!=="NO DATA"&&label===candidate)stable++;else{candidate=label;stable=0}
   if(label!=="UNKNOWN"&&label!=="NO DATA"&&stable>=8&&Date.now()-lastAdded>1400){sentence+=label;lastAdded=Date.now();stable=0;updateOutput()}
  }catch(e){if(stream)message.textContent=e.message}
  finally{predictionBusy=false}
 }
 function frame(){
  if(!stream||!landmarker)return;
  const now=performance.now();
  if(video.readyState>=2&&video.currentTime!==lastTime&&now-lastInfer>=70){
   lastTime=video.currentTime;lastInfer=now;
   try{
    const result=landmarker.detectForVideo(video,now),count=result.landmarks?.length||0;
    latestResult=result;
    if(count===1){
     message.textContent="One hand detected. Hold a trained alphabet sign steadily.";
     void requestPrediction(result,now);
    }else if(count>1){
     prediction.textContent="—";confidence.textContent="Show one hand at a time";message.textContent="This alphabet model recognizes one hand at a time.";candidate="";stable=0;
    }else{
     prediction.textContent="—";confidence.textContent="Show one hand";message.textContent="No hands detected.";candidate="";stable=0;
    }
   }catch(e){latestResult=null;message.textContent="Hand tracking error: "+e.message}
  }
  drawMarkers(latestResult);
  raf=requestAnimationFrame(frame);
 }
 async function startCamera(){
  start.disabled=true;message.textContent="Requesting camera permission…";
  try{
   if(!navigator.mediaDevices?.getUserMedia)throw new Error("Camera requires HTTPS and a supported browser.");
   stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:960},height:{ideal:720}},audio:false});
   video.srcObject=stream;await video.play();placeholder.hidden=true;
   if(state){state.textContent="CAMERA ON";state.classList.add("active")}
   stop.disabled=false;message.textContent="Camera connected. Preparing hand tracking…";
   await loadModel();message.textContent="Camera running. Hold a trained alphabet sign in view.";raf=requestAnimationFrame(frame);
  }catch(e){
   message.textContent=e.name==="NotAllowedError"?"Camera permission blocked. Allow camera access in your browser's site settings.":e.message;
   if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;placeholder.hidden=false;
   if(state){state.textContent="CAMERA OFF";state.classList.remove("active")}
   start.disabled=false;stop.disabled=true;
  }
 }
 function stopCamera(){
  if(raf)cancelAnimationFrame(raf);raf=null;latestResult=null;drawMarkers(null);
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;placeholder.hidden=false;
  if(state){state.textContent="CAMERA OFF";state.classList.remove("active")}
  start.disabled=false;stop.disabled=true;message.textContent="Camera stopped.";prediction.textContent="—";confidence.textContent="Waiting for a hand";candidate="";stable=0;
 }
 start.addEventListener("click",startCamera);stop.addEventListener("click",stopCamera);
 $("clearRecognized")?.addEventListener("click",()=>{sentence="";updateOutput();message.textContent="Recognized text cleared."});
 $("copyRecognized")?.addEventListener("click",async()=>{
  if(!sentence){message.textContent="There is no recognized text to copy yet.";return}
  try{await navigator.clipboard.writeText(sentence);message.textContent="Recognized text copied."}
  catch(_){message.textContent="Clipboard access is unavailable in this browser."}
 });
 window.addEventListener("pagehide",stopCamera);
}
