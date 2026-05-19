require("dotenv").config();
const express = require("express");
const cors = require("cors");
const http = require("http");
const { WebSocketServer, WebSocket } = require("ws");
const { GoogleGenerativeAI } = require("@google/generative-ai");

const app = express();
const PORT = process.env.PORT || 5000;

app.use(cors());
app.use(express.json());

// ── Gemini key pool ─────────────────────────────────────────────────────────
// Loads every GEMINI_API_KEY_1, GEMINI_API_KEY_2, … GEMINI_API_KEY_N found in
// the environment — add as many as you like in .env without touching the code.
const apiKeys = Object.keys(process.env)
  .filter((k) => /^GEMINI_API_KEY_\d+$/.test(k))
  .sort()
  .map((k) => process.env[k])
  .filter(Boolean);

if (apiKeys.length === 0) {
  console.error(
    "[Gemini] No API keys found. Set GEMINI_API_KEY_1, GEMINI_API_KEY_2, … in .env",
  );
}
console.log(`[Gemini] Loaded ${apiKeys.length} API key(s).`);

// Round-robin cursor
let currentKeyIndex = 0;

// Maps key → timestamp when the cool-down expires (ms since epoch)
const rateLimitedUntil = new Map();
const COOLDOWN_MS = 60_000; // 1 minute before retrying a rate-limited key

/** True if a 429 / quota error is detected in any error shape the SDK may emit */
function isRateLimitError(err) {
  const msg = (err?.message || "").toLowerCase();
  return (
    err?.status === 429 ||
    msg.includes("429") ||
    msg.includes("resource_exhausted") ||
    msg.includes("quota") ||
    msg.includes("rate limit") ||
    msg.includes("too many requests")
  );
}

/** Mark a key as unavailable for COOLDOWN_MS */
function markRateLimited(key) {
  rateLimitedUntil.set(key, Date.now() + COOLDOWN_MS);
  console.warn(
    `[Gemini] Key …${key.slice(-6)} hit rate-limit. Cooling down for ${COOLDOWN_MS / 1000}s.`,
  );
}

/** Return true if the key is currently usable */
function isAvailable(key) {
  if (!rateLimitedUntil.has(key)) return true;
  if (Date.now() > rateLimitedUntil.get(key)) {
    rateLimitedUntil.delete(key);
    console.log(
      `[Gemini] Key …${key.slice(-6)} cooldown expired — back in rotation.`,
    );
    return true;
  }
  return false;
}

/**
 * Pick the next available key in round-robin order.
 * Advances the cursor so successive calls distribute load evenly.
 * Returns null when every key is currently rate-limited.
 */
function getAvailableKey() {
  const total = apiKeys.length;
  for (let i = 0; i < total; i++) {
    const idx = (currentKeyIndex + i) % total;
    if (isAvailable(apiKeys[idx])) {
      currentKeyIndex = (idx + 1) % total; // advance cursor
      return { key: apiKeys[idx], idx };
    }
  }
  return null; // all keys exhausted
}

/**
 * Call `fn(key)` with automatic key rotation on rate-limit errors.
 * Tries every available key before giving up.
 */
async function withKeyRotation(fn) {
  const total = apiKeys.length;
  let lastError = null;

  for (let attempt = 0; attempt < total; attempt++) {
    const pick = getAvailableKey();
    if (!pick) break; // all keys are rate-limited right now

    try {
      return await fn(pick.key);
    } catch (err) {
      lastError = err;
      if (isRateLimitError(err)) {
        markRateLimited(pick.key);
        console.log(
          `[Gemini] Retrying with next key (attempt ${attempt + 2}/${total})…`,
        );
        // loop continues with next available key
      } else {
        throw err; // non-quota error — propagate immediately
      }
    }
  }

  throw (
    lastError || new Error("All Gemini API keys are currently rate-limited.")
  );
}

app.get("/", (req, res) => {
  res.json({ message: "Hello from backend" });
});

app.post("/api/generate", async (req, res) => {
  try {
    const { prompt } = req.body;
    const text = await withKeyRotation(async (key) => {
      const genAI = new GoogleGenerativeAI(key);
      const model = genAI.getGenerativeModel({ model: "gemini-2.5-flash" });
      const result = await model.generateContent(prompt);
      return result.response.text();
    });
    res.json({ text });
  } catch (error) {
    console.error("[/api/generate] error:", error.message);
    const isRateLimit = isRateLimitError(error);
    res.status(isRateLimit ? 429 : 500).json({
      error: isRateLimit
        ? "All API keys are currently rate-limited. Please try again shortly."
        : error.message,
    });
  }
});

app.post("/api/chat", async (req, res) => {
  try {
    const { message, history = [] } = req.body;
    const text = await withKeyRotation(async (key) => {
      const genAI = new GoogleGenerativeAI(key);
      const model = genAI.getGenerativeModel({ model: "gemini-2.5-flash" });
      const chat = model.startChat({
        history: history.map((h) => ({
          role: h.role,
          parts: [{ text: h.content }],
        })),
      });
      const result = await chat.sendMessage(message);
      return result.response.text();
    });
    res.json({ text });
  } catch (error) {
    console.error("[/api/chat] error:", error.message);
    const isRateLimit = isRateLimitError(error);
    res.status(isRateLimit ? 429 : 500).json({
      error: isRateLimit
        ? "All API keys are currently rate-limited. Please try again shortly."
        : error.message,
    });
  }
});

// Aviation Stack API endpoints
app.get("/api/flights/search", async (req, res) => {
  try {
    const { airport_iata } = req.query;
    const apiKey = process.env.AVIATION_STACK_API_KEY;

    const url = `http://api.aviationstack.com/v1/flights?access_key=${apiKey}&arr_iata=${airport_iata}&limit=20`;
    const response = await fetch(url);
    const data = await response.json();

    res.json(data);
  } catch (error) {
    console.error("Aviation Stack error:", error.message);
    res.status(500).json({ error: error.message });
  }
});

app.get("/api/airports/search", async (req, res) => {
  try {
    const { query } = req.query;
    const apiKey = process.env.AVIATION_STACK_API_KEY;

    const url = `http://api.aviationstack.com/v1/airports?access_key=${apiKey}&search=${query}&limit=10`;
    const response = await fetch(url);
    const data = await response.json();

    res.json(data);
  } catch (error) {
    console.error("Aviation Stack error:", error.message);
    res.status(500).json({ error: error.message });
  }
});

// WebSocket proxy — browser connects here, we forward to AssemblyAI with auth header
const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: "/stream" });

wss.on("connection", (browserSocket) => {
  console.log("Browser connected to /stream proxy");

  const ASSEMBLY_URL =
    "wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&speech_model=u3-rt-pro";

  const assemblySocket = new WebSocket(ASSEMBLY_URL, {
    headers: { Authorization: process.env.ASSEMBLY_AI_API_KEY },
  });

  assemblySocket.on("open", () => {
    console.log("Connected to AssemblyAI streaming");
  });

  // Forward messages from AssemblyAI → browser
  assemblySocket.on("message", (data) => {
    if (browserSocket.readyState === WebSocket.OPEN) {
      browserSocket.send(data);
    }
  });

  assemblySocket.on("error", (err) => {
    console.error("AssemblyAI socket error:", err.message);
    browserSocket.close();
  });

  assemblySocket.on("close", () => {
    console.log("AssemblyAI socket closed");
    if (browserSocket.readyState === WebSocket.OPEN) {
      browserSocket.close();
    }
  });

  // Forward audio bytes and control messages from browser → AssemblyAI
  browserSocket.on("message", (data) => {
    if (assemblySocket.readyState === WebSocket.OPEN) {
      assemblySocket.send(data);
    }
  });

  browserSocket.on("close", () => {
    console.log("Browser disconnected");
    if (assemblySocket.readyState === WebSocket.OPEN) {
      assemblySocket.send(JSON.stringify({ type: "Terminate" }));
      assemblySocket.close();
    }
  });

  browserSocket.on("error", (err) => {
    console.error("Browser socket error:", err.message);
    assemblySocket.close();
  });
});

server.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
