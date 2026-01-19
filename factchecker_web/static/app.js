const chatEl = document.getElementById("chat");
const statusEl = document.getElementById("status");
const inputEl = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const resetBtn = document.getElementById("resetBtn");

function renderMarkdown(md) {
  // marked + DOMPurify
  const raw = window.marked.parse(md || "", {
    gfm: true,
    breaks: true,
  });
  return window.DOMPurify.sanitize(raw, { USE_PROFILES: { html: true } });
}

function addMsg(role, text, sources = null) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  if (role === "assistant") {
    wrap.innerHTML = `<div class="md">${renderMarkdown(text)}</div>`;
  } else {
    // user: plain text (no markdown)
    wrap.textContent = text;
  }

  if (sources && Array.isArray(sources) && sources.length > 0) {
    const s = document.createElement("div");
    s.className = "sources";
    s.innerHTML = `<div><strong>Sources</strong></div>`;
    const ul = document.createElement("ul");
    ul.style.margin = "8px 0 0 18px";
    for (const item of sources) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = item.source;
      a.target = "_blank";
      a.rel = "noreferrer";
      a.textContent = item.title || item.source;
      li.appendChild(a);
      ul.appendChild(li);
    }
    s.appendChild(ul);
    wrap.appendChild(s);
  }

  chatEl.appendChild(wrap);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function setStatus(msg) {
  statusEl.textContent = msg || "";
}

async function sendMessage() {
  const message = (inputEl.value || "").trim();
  if (!message) return;

  inputEl.value = "";
  addMsg("user", message);
  setStatus("생각 중...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Request failed");
    }
    const action = data.did_web_search
      ? `Tavily 검색/적재 수행 (reason=${data.search_reason})`
      : "기존 벡터DB만 조회";
    setStatus(action);
    addMsg("assistant", data.answer_md || "", data.sources || []);
  } catch (e) {
    setStatus("오류");
    addMsg("assistant", `에러: ${e.message || e}`);
  }
}

async function resetChat() {
  try {
    await fetch("/api/reset", { method: "POST" });
    chatEl.innerHTML = "";
    setStatus("초기화됨");
  } catch (e) {
    setStatus("초기화 실패");
  }
}

sendBtn.addEventListener("click", sendMessage);
resetBtn.addEventListener("click", resetChat);
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendMessage();
});

// welcome
addMsg("assistant", "안녕하세요. 이슈/밈 관련 주장에 대해 근거 기반으로 설명해드릴게요. 질문을 입력해 주세요.");


