const form=document.querySelector("#form");
const input=document.querySelector("#message");
const chat=document.querySelector("#chat");
const send=document.querySelector("#send");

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
  bubble("Model NEXUS belum terhubung ke mesin inference. Saya tidak akan memberikan jawaban palsu seolah-olah berasal dari model yang sudah dilatih.","assistant");
  input.focus();
});
