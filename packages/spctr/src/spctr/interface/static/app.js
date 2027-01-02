/* spctr phone PWA — vanilla JS, no build toolchain (FR-7, dec-1393).
 *
 * Talks to the same origin it is served from. Token and session key live
 * in localStorage under distinct keys, read on load and written on save;
 * the settings form appears when either is missing. Every API call
 * carries the bearer token; the token never appears in a URL or in the
 * public /app/config.json presentation strings.
 */
"use strict";

const TOKEN_KEY = "spctr.token";
const SESSION_KEY = "spctr.sessionKey";

// The shell embeds the configured public strings as JSON. No user-facing
// fallback prose lives in this file; /app/config.json can refresh them.
const bootConfig = JSON.parse(
  document.getElementById("pwa-config").textContent
);
let strings = bootConfig;
let defaultSession = bootConfig.default_session;
let modelName = bootConfig.model_name;

const els = {
  settings: document.getElementById("settings"),
  token: document.getElementById("token"),
  sessionKey: document.getElementById("session-key"),
  save: document.getElementById("save-settings"),
  settingsError: document.getElementById("settings-error"),
  stream: document.getElementById("stream-view"),
  connection: document.getElementById("connection"),
  form: document.getElementById("chat-form"),
  input: document.getElementById("chat-input"),
  send: document.getElementById("send"),
  interrupt: document.getElementById("interrupt"),
};

let token = localStorage.getItem(TOKEN_KEY) || "";
let sessionKey = localStorage.getItem(SESSION_KEY) || "";
let stream = null;
let running = false;

function text(key) {
  return strings["pwa_" + key];
}

function format(key, values) {
  let result = text(key);
  for (const [name, value] of Object.entries(values)) {
    result = result.split("{" + name + "}").join(value);
  }
  return result;
}

function setStatus(key, cls) {
  els.connection.textContent = text(key);
  els.connection.className = "status " + (cls || "");
}

function setRunning(value) {
  running = value;
  els.interrupt.disabled = !value;
  els.send.disabled = value;
}

function addLine(kind, value) {
  if (!value) return;
  const line = document.createElement("div");
  line.className = "line " + kind;
  line.textContent = value;
  els.stream.appendChild(line);
  els.stream.scrollTop = els.stream.scrollHeight;
}

function addHistory(messages) {
  for (const message of messages || []) {
    addLine(message.role === "user" ? "user" : "assistant", message.text);
  }
}

function handleEvent(event) {
  switch (event.type) {
    case "history":
      addHistory(event.messages);
      break;
    case "user_message":
      addLine("user", event.text);
      break;
    case "text_delta":
      addLine("assistant", event.text);
      break;
    case "thinking":
      addLine("thinking", event.text);
      break;
    case "tool_start":
      addLine("tool", format("tool_start_format", { name: event.name }));
      break;
    case "tool_result":
      addLine("tool", format("tool_result_format", {
        name: event.name,
        summary: event.summary || "",
      }));
      break;
    case "turn_start":
      setRunning(true);
      break;
    case "turn_end":
      setRunning(false);
      setStatus("status_idle", "online");
      break;
    case "error":
      addLine("error", event.message || text("error_turn_failed"));
      setRunning(false);
      break;
  }
}

function connect() {
  if (stream) stream.close();
  els.stream.textContent = "";
  if (!token || !sessionKey) {
    setStatus("status_settings_needed", "offline");
    return;
  }
  setStatus("status_connecting", "online");
  const url = "/v1/sessions/" + encodeURIComponent(sessionKey) + "/stream";
  // EventSource cannot set headers, so the stream is opened with fetch:
  // the Authorization bearer header rides along and the SSE body is read
  // incrementally below.
  openAuthorizedStream(url);
}

async function openAuthorizedStream(url) {
  try {
    const response = await fetch(url, {
      headers: { Authorization: "Bearer " + token },
      cache: "no-cache",
    });
    if (!response.ok || !response.body) {
      setStatus("status_auth_failed", "offline");
      return;
    }
    setStatus("status_live", "online");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const dataLine = frame.split("\n").find((l) => l.startsWith("data: "));
        if (!dataLine) continue;
        try {
          handleEvent(JSON.parse(dataLine.slice(6)));
        } catch (_) {
          /* ignore a malformed frame */
        }
      }
    }
    setStatus("status_disconnected", "offline");
  } catch (_) {
    setStatus("status_disconnected", "offline");
  }
}

function showSettings(message) {
  els.settings.hidden = false;
  els.token.value = token;
  els.sessionKey.value = sessionKey;
  els.settingsError.hidden = !message;
  els.settingsError.textContent = message || "";
}

els.save.addEventListener("click", () => {
  const nextToken = els.token.value.trim();
  const nextSession = els.sessionKey.value.trim() || defaultSession;
  if (!nextToken) {
    showSettings(text("error_token_required"));
    return;
  }
  token = nextToken;
  sessionKey = nextSession;
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(SESSION_KEY, sessionKey);
  els.settings.hidden = true;
  connect();
});

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = els.input.value.trim();
  if (!value || !token || running) return;
  els.input.value = "";
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: {
        Authorization: "Bearer " + token,
        "Content-Type": "application/json",
        "X-Session-Id": sessionKey,
      },
      body: JSON.stringify({
        model: modelName,
        messages: [{ role: "user", content: value }],
      }),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      const message =
        (body.error && body.error.message) ||
        format("error_send_failed", { status: response.status });
      addLine("error", message);
    }
  } catch (_) {
    addLine("error", text("error_send_network"));
  }
});

els.interrupt.addEventListener("click", async () => {
  if (!token) return;
  try {
    await fetch("/v1/sessions/" + encodeURIComponent(sessionKey) + "/interrupt", {
      method: "POST",
      headers: { Authorization: "Bearer " + token },
    });
  } catch (_) {
    addLine("error", text("error_interrupt_network"));
  }
});

async function start() {
  setStatus("status_offline", "offline");
  // The public config contains presentation strings only. Fetch it before
  // the first settings render or connection attempt; the shell itself
  // already carries the server-rendered default strings.
  try {
    const response = await fetch("/app/config.json", { cache: "no-cache" });
    if (response.ok) {
      const configured = await response.json();
      strings = configured;
      defaultSession = configured.default_session || defaultSession;
      modelName = configured.model_name || modelName;
    }
  } catch (_) {
    /* server-rendered defaults remain usable offline */
  }

  // Read persisted credentials on load; ask for them when either is missing.
  if (token && sessionKey) {
    connect();
  } else {
    showSettings(text("prompt_settings"));
  }
}

start();
