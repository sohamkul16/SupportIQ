document.getElementById("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = document.getElementById("query").value.trim();
  if (!query) return;

  const chatBox = document.getElementById("chatBox");
  const userMsg = document.createElement("div");
  userMsg.className = "message user";
  userMsg.textContent = query;
  chatBox.appendChild(userMsg);
  chatBox.scrollTop = chatBox.scrollHeight;

  const formData = new FormData();
  formData.append("query", query);
  const res = await fetch("/ask", { method: "POST", body: formData });
  const data = await res.json();

  const botMsg = document.createElement("div");
  botMsg.className = "message ai";
  botMsg.innerHTML = `<strong>SupportIQ:</strong><br>${data.answer}<br><small><em>Predicted Level: ${data.level}</em></small>`;
  chatBox.appendChild(botMsg);
  chatBox.scrollTop = chatBox.scrollHeight;

  document.getElementById("query").value = "";
});
