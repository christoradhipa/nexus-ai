const API_BASE="https://nexus-ai-api.onrender.com";
const form=document.querySelector("#form");
const input=document.querySelector("#message");
const chat=document.querySelector("#chat");
const send=document.querySelector("#send");
const statusEl=document.querySelector("#model-status");

function bubble(text,role){
  const el=document.createElement("div");
  el.className="bubble "+role;
  el.textContent=text;
  chat.appendChild(el);
  chat.scrollTop=chat.scrollHeight;
  return el;
}

async function checkHealth(){
  statusEl.textContent="CONNECTING…";
  statusEl.classList.remove("online");
  try{
    const response=await fetch(API_BASE+"/api/health",{signal:AbortSignal.timeout(12000)});
    if(!response.ok)throw new Error("HTTP "+response.status);
    const data=await response.json();
    statusEl.textContent=data.trained_checkpoint_available?"NEXUS MODEL READY":"STARTER MODE";
    statusEl.classList.toggle("online",!!data.trained_checkpoint_available);
  }catch(error){
    statusEl.textContent="SERVER OFFLINE";
    statusEl.classList.remove("online");
  }
}

form.addEventListener("submit",async event=>{
  event.preventDefault();
  const message=input.value.trim();
  if(!message)return;
  document.querySelector(".welcome")?.remove();
  bubble(message,"user");
  input.value="";
  send.disabled=true;
  const pending=bubble("Menghubungkan ke NEXUS…","assistant");
  try{
    const response=await fetch(API_BASE+"/api/chat",{
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({message,max_new_tokens:160}),
      signal:AbortSignal.timeout(90000)
    });
    const data=await response.json();
    if(!response.ok)throw new Error(data.detail||"Server error "+response.status);
    pending.textContent=data.answer||"Model belum memberikan jawaban.";
    if(data.trained===false){
      pending.textContent+="\n\nCatatan: respons ini dari starter assistant, bukan model hasil training.";
    }
    statusEl.textContent=data.trained===false?"STARTER MODE":"NEXUS MODEL READY";
    statusEl.classList.toggle("online",data.trained!==false);
  }catch(error){
    pending.textContent="Tidak dapat menghubungi server NEXUS: "+error.message+"\nCoba lagi beberapa saat. Server gratis Render dapat tidur saat tidak digunakan.";
    statusEl.textContent="SERVER OFFLINE";
    statusEl.classList.remove("online");
  }finally{
    send.disabled=false;
    input.focus();
  }
});

checkHealth();
