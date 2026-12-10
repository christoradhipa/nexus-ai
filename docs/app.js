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
  bubble("NEXUS AI belum memiliki server untuk menjalankan model. Saat ini website berjalan mandiri di GitHub Pages tanpa layanan tambahan atau kartu pembayaran.","assistant");
  input.focus();
});
