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
 if(meta)meta.content=active==="dark"?"#090A0F":"#F5F7F4";
 if(persist){try{localStorage.setItem("signcipher-theme",active)}catch(_){}}
}
let initialTheme="light";
try{
 const savedTheme=localStorage.getItem("signcipher-theme");
 if(savedTheme==="dark"||savedTheme==="light")initialTheme=savedTheme;
}catch(_){}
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
 const placeholder=$("cameraPlaceholder"),message=$("cameraMessage"),state=$("cameraState"),prediction=$("currentPrediction"),confidence=$("predictionConfidence"),recognized=$("recognizedText"),outputCount=$("outputCount"),overlay=$("landmarkOverlay"),showMarkers=$("showMarkers"),alphabetModeButton=$("alphabetMode"),commonSignsModeButton=$("commonSignsMode"),modeDescription=$("modeDescription"),supportedSigns=$("supportedSigns");
 const handConnections=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
 let latestResult=null,smoothedHands=new Map(),lastDrawAt=0,mirrorPreview=true,predictionHistory=[];
 let stream=null,landmarker=null,raf=null,lastTime=-1,lastInfer=0,lastPrediction=0,candidate="",stable=0,lastAdded=0,sentence="",predictionBusy=false,recognitionMode=document.body?.dataset?.recognitionMode==="words"?"words":"alphabet",wordSentence="",wordSequence=[],lastWordPrediction=0,wordPredictionBusy=false,wordCandidate="",wordStable=0,wordUncertainCount=0,wordLatched=false;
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
  const point=p=>({x:mirrorPreview?rect.width-(offsetX+p.x*imageWidth):offsetX+p.x*imageWidth,y:offsetY+p.y*imageHeight});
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
 function updateOutput(){
  const activeOutput=recognitionMode==="words"?wordSentence:sentence;
  if(recognized)recognized.textContent=activeOutput||(recognitionMode==="words"?"Recognized signs will appear here.":"Your recognized letters will appear here.");
  if(outputCount){
   const count=recognitionMode==="words"?(wordSentence?wordSentence.split(" · ").length:0):sentence.length;
   outputCount.textContent=count+(recognitionMode==="words"?" signs":" letters");
  }
 }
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
  // Use independent module and WASM hosts. Some mobile networks block Unpkg,
  // while others block jsDelivr; esm.sh provides a third module route.
  const sources=[
   {module:"https://esm.sh/@mediapipe/tasks-vision@0.10.22?bundle",wasm:"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm"},
   {module:"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/vision_bundle.mjs",wasm:"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm"},
   {module:"https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/vision_bundle.mjs",wasm:"https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm"},
   {module:"https://gcore.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/vision_bundle.mjs",wasm:"https://gcore.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm"}
  ];
  let errors=[];
  for(const source of sources){
   try{
    message.textContent="Connecting to hand-tracking service…";
    const vision=await import(source.module);
    const files=await vision.FilesetResolver.forVisionTasks(source.wasm);
    landmarker=await vision.HandLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"},runningMode:"VIDEO",numHands:2,minHandDetectionConfidence:.55,minHandPresenceConfidence:.55,minTrackingConfidence:.55});
    return landmarker;
   }catch(e){errors.push((new URL(source.module)).hostname+": "+(e?.message||String(e)))}
  }
  throw new Error("Hand tracking could not be downloaded from the available providers. Check your connection or try another network. "+errors.join(" | "));
 }
 async function requestWordPrediction(sequence,requestedAt){
  if(wordPredictionBusy||requestedAt-lastWordPrediction<350||sequence.length!==30)return;
  wordPredictionBusy=true;lastWordPrediction=requestedAt;
  const submitted=sequence.map(frame=>frame.slice());
  try{
   const response=await fetch("/api/predict-common-sign",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sequence:submitted})});
   const data=await response.json();if(!response.ok)throw new Error(data.detail||"Common-sign service error");
   if(!stream||recognitionMode!=="words"||performance.now()-requestedAt>1200||!latestResult?.landmarks?.length)return;
   const label=data.label||"UNCERTAIN";
   if(label==="UNCERTAIN"){
    prediction.textContent="No close match";
    confidence.textContent="Try the trained sign again";
    wordUncertainCount++;
    if(wordUncertainCount>=2){wordLatched=false;wordCandidate="";wordStable=0}
    return;
   }
   wordUncertainCount=0;
   const display=label.toLowerCase().split(" ").map(part=>part?part[0].toUpperCase()+part.slice(1):"").join(" ");
   prediction.textContent=display;
   confidence.textContent="Motion match: "+Math.round((data.confidence||0)*100)+"% · "+data.samples+" samples";
   if(label===wordCandidate)wordStable++;else{wordCandidate=label;wordStable=1}
   if(wordStable>=2&&!wordLatched){
    wordSentence+=wordSentence?" · "+display:display;
    wordLatched=true;updateOutput();
   }
  }catch(e){if(stream&&recognitionMode==="words")message.textContent=e.message}
  finally{wordPredictionBusy=false}
 }
 async function requestPrediction(result,requestedAt){
  if(predictionBusy||requestedAt-lastPrediction<250)return;
  predictionBusy=true;lastPrediction=requestedAt;
  try{
   const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({features:features(result)})});
   const data=await response.json();if(!response.ok)throw new Error(data.detail||"Recognition service error");
   if(!stream||recognitionMode!=="alphabet"||performance.now()-requestedAt>1000||!latestResult?.landmarks?.length)return;
   const label=data.label||"UNKNOWN";
   predictionHistory.push(label);if(predictionHistory.length>7)predictionHistory.shift();
   const votes=new Map();predictionHistory.forEach(value=>votes.set(value,(votes.get(value)||0)+1));
   const [stableLabel,stableVotes]=[...votes.entries()].sort((a,b)=>b[1]-a[1])[0]||[label,0];
   prediction.textContent=stableLabel;
   confidence.textContent=data.confidence!=null?"Match confidence: "+Math.round(data.confidence*100)+"% · "+data.samples+" samples · "+stableVotes+"/7 stable":"No confident match";
   if(stableLabel==="UNKNOWN"||stableLabel==="NO DATA"){
    message.textContent="No close trained match. Try another sign.";
    candidate="";stable=0;
   }else if(predictionHistory.length>=7&&stableVotes>=5){
    if(stableLabel===candidate)stable++;else{candidate=stableLabel;stable=1}
    if(stable>=2&&Date.now()-lastAdded>1400){sentence+=stableLabel;lastAdded=Date.now();stable=0;updateOutput()}
   }
  }catch(e){if(stream)message.textContent=e.message}
  finally{predictionBusy=false}
 }
 function frame(){
  if(!stream||!landmarker)return;
  const now=performance.now();
  const detectInterval=recognitionMode==="words"?33:70;
  if(video.readyState>=2&&video.currentTime!==lastTime&&now-lastInfer>=detectInterval){
   lastTime=video.currentTime;lastInfer=now;
   try{
    const result=landmarker.detectForVideo(video,now),count=result.landmarks?.length||0;
    latestResult=result;
    if(count===1){
     if(recognitionMode==="alphabet"){
      message.textContent="One hand detected. Hold a trained alphabet sign steadily.";
      void requestPrediction(result,now);
     }else{
      wordSequence.push(normalize(result.landmarks[0]));
      if(wordSequence.length>30)wordSequence.shift();
      if(wordSequence.length<30){
       prediction.textContent="Collecting sign motion";
       confidence.textContent="Frame "+wordSequence.length+" of 30";
       message.textContent="Perform one trained common sign with one hand.";
      }else{
       message.textContent="Checking the sign movement…";
       void requestWordPrediction(wordSequence,now);
      }
     }
    }else if(count>1){
     prediction.textContent="—";confidence.textContent="Show one hand at a time";message.textContent="Common signs and letters are recognized one hand at a time.";candidate="";stable=0;predictionHistory=[];wordSequence=[];wordCandidate="";wordStable=0;wordUncertainCount=0;wordLatched=false;
    }else{
     prediction.textContent="—";confidence.textContent="Show one hand";message.textContent="No hands detected.";candidate="";stable=0;predictionHistory=[];wordSequence=[];wordCandidate="";wordStable=0;wordUncertainCount=0;wordLatched=false;
    }
   }catch(e){latestResult=null;message.textContent="Hand tracking error: "+e.message}
  }
  drawMarkers(latestResult);
  raf=requestAnimationFrame(frame);
 }
 const userAgent=navigator.userAgent||"";
 const platform=(navigator.userAgentData?.platform||navigator.platform||"")+" "+userAgent;
 const isAndroidDevice=/Android/i.test(platform);
 async function acquireCamera(){
  if(!navigator.mediaDevices?.getUserMedia)throw new Error("Camera requires HTTPS and a supported browser.");
  const quality={width:{ideal:960},height:{ideal:720}};
  if(!isAndroidDevice){
   return navigator.mediaDevices.getUserMedia({video:{...quality,facingMode:{ideal:"user"}},audio:false});
  }
  try{
   return await navigator.mediaDevices.getUserMedia({video:{...quality,facingMode:{exact:"environment"}},audio:false});
  }catch(rearError){
   if(["NotAllowedError","SecurityError","NotReadableError"].includes(rearError.name))throw rearError;
   let permissionStream;
   try{
    permissionStream=await navigator.mediaDevices.getUserMedia({video:{...quality,facingMode:{ideal:"user"}},audio:false});
   }catch(permissionError){throw permissionError}
   const track=permissionStream.getVideoTracks()[0],settings=track?.getSettings?.()||{};
   if(settings.facingMode==="environment"||/back|rear|environment|world/i.test(track?.label||""))return permissionStream;
   permissionStream.getTracks().forEach(item=>item.stop());
   const devices=await navigator.mediaDevices.enumerateDevices();
   const rearCamera=devices.find(device=>device.kind==="videoinput"&&/back|rear|environment|world/i.test(device.label));
   if(!rearCamera)throw new Error("No rear camera was found. Check that your Android browser has camera permission and that the rear camera is available.");
   return navigator.mediaDevices.getUserMedia({video:{...quality,deviceId:{exact:rearCamera.deviceId}},audio:false});
  }
 }
 async function startCamera(){
  start.disabled=true;message.textContent="Requesting camera permission…";
  try{
   stream=await acquireCamera();
   mirrorPreview=!isAndroidDevice;
   video.classList.toggle("is-mirrored",mirrorPreview);
   video.srcObject=stream;await video.play();placeholder.hidden=true;
   if(state){state.textContent="CAMERA ON";state.classList.add("active")}
   stop.disabled=false;
   message.textContent=(isAndroidDevice?"Rear camera":"Front camera")+" connected. Preparing hand tracking…";
   await loadModel();message.textContent=recognitionMode==="words"?"Camera running. Perform a trained common sign.":"Camera running. Hold a trained alphabet sign in view.";raf=requestAnimationFrame(frame);
  }catch(e){
   message.textContent=e.name==="NotAllowedError"?"Camera permission blocked. Allow camera access in your browser's site settings.":e.message;
   if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;video.classList.remove("is-mirrored");placeholder.hidden=false;
   if(state){state.textContent="CAMERA OFF";state.classList.remove("active")}
   start.disabled=false;stop.disabled=true;
  }
 }
 function stopCamera(){
  if(raf)cancelAnimationFrame(raf);raf=null;latestResult=null;wordSequence=[];wordCandidate="";wordStable=0;wordUncertainCount=0;wordLatched=false;predictionHistory=[];drawMarkers(null);
  if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;video.classList.remove("is-mirrored");placeholder.hidden=false;
  if(state){state.textContent="CAMERA OFF";state.classList.remove("active")}
  start.disabled=false;stop.disabled=true;message.textContent="Camera stopped.";prediction.textContent="—";confidence.textContent="Waiting for a hand";candidate="";stable=0;
 }
 function setRecognitionMode(mode){
  recognitionMode=mode==="words"?"words":"alphabet";
  wordSequence=[];lastWordPrediction=0;wordCandidate="";wordStable=0;wordUncertainCount=0;wordLatched=false;candidate="";stable=0;predictionHistory=[];
  const words=recognitionMode==="words";
  alphabetModeButton?.setAttribute("aria-pressed",String(!words));
  commonSignsModeButton?.setAttribute("aria-pressed",String(words));
  if(modeDescription)modeDescription.textContent=words?"Perform one trained common sign with one hand. Hold or repeat the movement for a moment.":"Hold one hand steady to recognize a letter.";
  if(supportedSigns)supportedSigns.hidden=!words;
  prediction.textContent="—";confidence.textContent=words?"Collecting sign motion":"Show one hand";
  updateOutput();
  if(stream)message.textContent=words?"Common-sign mode selected. Perform one trained sign.":"Alphabet mode selected. Hold one letter steady.";
 }
 alphabetModeButton?.addEventListener("click",()=>setRecognitionMode("alphabet"));
 commonSignsModeButton?.addEventListener("click",()=>setRecognitionMode("words"));
 start.addEventListener("click",startCamera);stop.addEventListener("click",stopCamera);
 $("clearRecognized")?.addEventListener("click",()=>{sentence="";wordSentence="";updateOutput();message.textContent="Recognized text cleared."});
 $("copyRecognized")?.addEventListener("click",async()=>{
  const activeOutput=recognitionMode==="words"?wordSentence:sentence;
  if(!activeOutput){message.textContent="There is no recognized text to copy yet.";return}
  try{await navigator.clipboard.writeText(activeOutput);message.textContent="Recognized text copied."}
  catch(_){message.textContent="Clipboard access is unavailable in this browser."}
 });
 window.addEventListener("pagehide",stopCamera);
}

 
// Homepage quick-practice quiz.
const practiceImage=$("practiceImage"),practiceOptions=$("practiceOptions");
if(practiceImage&&practiceOptions){
 const practiceFeedback=$("practiceFeedback"),practiceStreak=$("practiceStreak"),nextPractice=$("nextPractice"),resetPractice=$("resetPractice");
 let answer="",lastAnswer="",streak=0,question=0,answered=false;
 function shuffled(items){
  const result=items.slice();
  for(let i=result.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[result[i],result[j]]=[result[j],result[i]]}
  return result;
 }
 function loadPracticeQuestion(){
  const pool=letters.filter(letter=>letter!==lastAnswer);
  answer=pool[Math.floor(Math.random()*pool.length)];
  lastAnswer=answer;question++;answered=false;
  practiceFeedback.classList.remove("is-correct","is-wrong");
  practiceImage.src="/api/signs/"+answer;
  practiceImage.alt="Hand sign quiz question "+question+". Choose the matching letter.";
  practiceFeedback.textContent="Pick the letter that matches the sign.";
  nextPractice.disabled=true;
  const options=shuffled([answer,...shuffled(letters.filter(letter=>letter!==answer)).slice(0,3)]);
  practiceOptions.replaceChildren();
  options.forEach(letter=>{
   const button=document.createElement("button");button.type="button";button.className="practice-option";button.textContent=letter;
   button.setAttribute("aria-label","Choose letter "+letter);
   button.addEventListener("click",()=>{
    if(answered)return;answered=true;
    practiceOptions.querySelectorAll("button").forEach(option=>{
     option.disabled=true;
     if(option.textContent===answer)option.classList.add("is-correct");
     else if(option===button)option.classList.add("is-wrong");
    });
    if(letter===answer){streak++;practiceFeedback.textContent="That’s right — it’s "+answer+".";practiceFeedback.classList.add("is-correct")}
    else{streak=0;practiceFeedback.textContent="Good try — this sign is "+answer+".";practiceFeedback.classList.add("is-wrong")}
    practiceStreak.textContent=String(streak);nextPractice.disabled=false;
   });
   practiceOptions.appendChild(button);
  });
 }
 nextPractice.addEventListener("click",()=>{loadPracticeQuestion();practiceOptions.querySelector("button")?.focus()});
 resetPractice?.addEventListener("click",()=>{streak=0;question=0;lastAnswer="";practiceStreak.textContent="0";loadPracticeQuestion();practiceOptions.querySelector("button")?.focus()});
 loadPracticeQuestion();
}



/* Cinematic homepage logo reveal; respects the active light/dark theme. */
(function(){
 const intro=document.getElementById("brandIntro");
 if(!intro)return;
 let seen=false;
 try{seen=sessionStorage.getItem("signcipher-intro-seen")==="1";sessionStorage.setItem("signcipher-intro-seen","1")}catch(_){}
 if(seen||window.matchMedia("(prefers-reduced-motion: reduce)").matches){intro.remove();return}
 window.setTimeout(()=>{intro.classList.add("is-leaving");window.setTimeout(()=>intro.remove(),450)},2500);
})();


/* Branded transitions without delaying the start of page navigation. */
(function(){
 if(window.matchMedia("(prefers-reduced-motion: reduce)").matches)return;
 let busy=false;
 const duration=1200,pendingKey="signcipher-pending-transition";
 const messages=[
  [/camera/i,"Preparing your sign studio…"],
  [/common-signs/i,"Getting your signs ready…"],
  [/text/i,"Translating words into signs…"],
  [/learn/i,"Opening your learning space…"],
  [/about/i,"A little more about Sign Cipher…"],
  [/.*/,"Taking you to your next space…"]
 ];
 function messageFor(url){const path=new URL(url,location.href).pathname;return (messages.find(([re])=>re.test(path))||messages[messages.length-1])[1]}
 function getOverlay(){
  let overlay=document.getElementById("pageTransition");
  if(!overlay){
   overlay=document.createElement("div");overlay.id="pageTransition";overlay.className="page-transition";
   overlay.innerHTML='<div class="transition-glow"></div><div class="transition-content"><div class="transition-logo-wrap"><span class="transition-ring ring-a"></span><span class="transition-ring ring-b"></span><img class="transition-logo" src="/static/sign-cipher-mark.svg" alt="Sign Cipher"></div><div class="transition-title">Sign <span>Cipher</span></div><p class="transition-message"></p><div class="transition-progress"><i></i></div></div>';
   document.body.appendChild(overlay);
  }
  return overlay;
 }
 function displayOverlay(message,returning=false){
  const overlay=getOverlay();
  overlay.classList.remove("is-returning");
  overlay.querySelector(".transition-message").textContent=message;
  if(returning)overlay.classList.add("is-returning");
  overlay.classList.add("is-active");
  window.setTimeout(()=>{overlay.classList.remove("is-active","is-returning");window.setTimeout(()=>overlay.remove(),260)},duration);
 }
 function show(url){
  if(busy)return;busy=true;
  try{sessionStorage.setItem(pendingKey,JSON.stringify({message:messageFor(url),time:Date.now()}))}catch(_){}
  location.href=url;
 }
 window.addEventListener("pageshow",event=>{
  busy=false;
  const old=document.getElementById("pageTransition");
  if(old){old.classList.remove("is-active","is-returning");old.remove()}
  let pending=null;
  try{pending=JSON.parse(sessionStorage.getItem(pendingKey)||"null");sessionStorage.removeItem(pendingKey)}catch(_){}
  if(pending&&Date.now()-pending.time<10000){displayOverlay(pending.message);return}
  const nav=performance.getEntriesByType("navigation")[0];
  if(event.persisted||nav?.type==="back_forward")displayOverlay("Returning to your previous page…",true);
 });
 window.addEventListener("pagehide",()=>{busy=false});
 document.addEventListener("click",event=>{
  if(event.defaultPrevented||event.button!==0||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
  const link=event.target.closest("a[href]");
  if(!link||link.target&&link.target!=="_self"||link.hasAttribute("download"))return;
  const url=new URL(link.href,location.href);
  if(url.origin!==location.origin||url.href===location.href||url.pathname===location.pathname&&url.search===location.search&&url.hash)return;
  if(url.pathname===location.pathname&&url.search===location.search)return;
  event.preventDefault();show(url.href);
 });
})();