const form=document.querySelector("#form");
const input=document.querySelector("#message");
const chat=document.querySelector("#chat");
const send=document.querySelector("#send");
const statusEl=document.querySelector("#model-status");

statusEl.textContent="MODEL NOT CONNECTED";

function bubble(text,role){
  const el=document.createElement("div");
  el.className="bubble "+role;
  el.textContent=text;
  chat.appendChild(el);
  chat.scrollTop=chat.scrollHeight;
  return el;
}

form.addEventListener("submit",event=>{
  event.preventDefault();
  const message=input.value.trim();
  if(!message)return;
  document.querySelector(".welcome")?.remove();
  bubble(message,"user");
  input.value="";
  bubble("Model Velnex belum memiliki server untuk menjalankan inferensi. Preview ini berjalan mandiri di GitHub Pages dan belum terhubung ke model.", "assistant");
  input.focus();
});
