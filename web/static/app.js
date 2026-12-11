const letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const $=id=>document.getElementById(id);

// Public-domain ASL manual-alphabet chart, cropped to each handshape in the preview.
const picker=$("alphabetPicker"),letterImage=$("letterImage");
if(picker&&letterImage){
 const selected=$("selectedLetter"),hint=$("selectedHint"),idx=$("previewIndex");
 const chart="https://www.urdupure.com/signatlas-universal-sign-language-asl/assets/img/asl-alphabet.png";
 const centers={
  A:[33,78],B:[115,78],C:[199,80],D:[291,78],E:[382,85],F:[458,78],G:[545,75],
  H:[45,245],I:[160,240],J:[270,240],K:[360,245],L:[445,245],M:[540,245],
  N:[35,480],O:[150,480],P:[255,485],Q:[370,480],R:[470,480],S:[550,480],
  T:[32,670],U:[125,665],V:[210,665],W:[295,665],X:[380,665],Y:[470,665],Z:[555,680]
 };
 const zoom=2.15;
 let activeIndex=0;
 function choose(letter){
  const n=letters.indexOf(letter);if(n<0)return;activeIndex=n;
  picker.querySelectorAll("button").forEach(b=>{const active=b.dataset.letter===letter;b.classList.toggle("active",active);b.setAttribute("aria-pressed",String(active))});
  selected.textContent=letter;
  if(hint)hint.textContent=(letter==="J"||letter==="Z")?"ASL handshape for "+letter+" · includes movement":"ASL handshape for "+letter;
  if(idx)idx.textContent=String(n+1).padStart(2,"0")+" / 26";
  const [x,y]=centers[letter];
  letterImage.style.backgroundImage="url('"+chart+"')";
  letterImage.style.backgroundSize=(612*zoom)+"px "+(1024*zoom)+"px";
  letterImage.style.backgroundPosition="calc(50% - "+(x*zoom)+"px) calc(50% - "+(y*zoom)+"px)";
  letterImage.setAttribute("aria-label","ASL handshape for letter "+letter);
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
 const placeholder=$("cameraPlaceholder"),message=$("cameraMessage"),state=$("cameraState"),prediction=$("currentPrediction"),confidence=$("predictionConfidence"),recognized=$("recognizedText"),outputCount=$("outputCount");
 let stream=null,landmarker=null,raf=null,lastTime=-1,lastInfer=0,candidate="",stable=0,lastAdded=0,sentence="",busy=false;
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
 async function frame(){
  if(!stream||!landmarker)return;
  if(video.readyState>=2&&video.currentTime!==lastTime&&performance.now()-lastInfer>220&&!busy){
   lastTime=video.currentTime;lastInfer=performance.now();
   const result=landmarker.detectForVideo(video,lastInfer),count=result.landmarks?.length||0;
   if(count){
    message.textContent=count+" hand(s) detected. Hold a trained alphabet sign steadily.";
    busy=true;
    try{
     const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({features:features(result)})});
     const data=await response.json();if(!response.ok)throw new Error(data.detail||"Recognition service error");
     const label=data.label||"UNKNOWN";prediction.textContent=label;
     confidence.textContent=data.confidence!=null?"Match confidence: "+Math.round(data.confidence*100)+"% · "+data.samples+" samples":"No confident match";
     if(label==="UNKNOWN")message.textContent="No close trained match. Try another sign.";
     if(label!=="UNKNOWN"&&label!=="NO DATA"&&label===candidate)stable++;else{candidate=label;stable=0}
     if(label!=="UNKNOWN"&&label!=="NO DATA"&&stable>=8&&Date.now()-lastAdded>1400){sentence+=label;lastAdded=Date.now();stable=0;updateOutput()}
    }catch(e){message.textContent=e.message}
    finally{busy=false}
   }else{prediction.textContent="—";confidence.textContent="Show one or two hands";message.textContent="No hands detected.";candidate="";stable=0}
  }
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
  if(raf)cancelAnimationFrame(raf);raf=null;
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
