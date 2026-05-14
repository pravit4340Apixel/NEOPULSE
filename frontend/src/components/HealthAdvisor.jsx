import { useState, useEffect, useRef, useCallback } from "react";
import { useVoiceInput, VoiceMic } from "./useVoiceInput";

/**
 * HealthAdvisor.jsx — MindGuide Chat Interface
 *
 * Aesthetic: "Bioluminescent Depths"
 *   - Deep navy/midnight base, not black
 *   - Teal bioluminescent accents (thinking of deep-sea organisms)
 *   - Soft amber warmth for user messages (human warmth vs AI cool)
 *   - DM Serif Display for the header (editorial, trustworthy)
 *   - IBM Plex Mono for source citations (clinical precision)
 *   - Soft blur halos, no hard borders
 *
 * Features:
 *   - Token-by-token streaming (ReadableStream from /mindguide/chat/stream)
 *   - Mode selector: Mental Health | Medication | General Health
 *   - Health context panel (pulled from DuckDB via existing sessions)
 *   - RAG source cards shown after each response
 *   - Crisis detection intercept with hotline display
 *   - PQ-verified badge on sourced responses
 */

const API = import.meta?.env?.VITE_API_URL ?? "";   // relative → Vite proxy → :8020

const MODES = [
  { key: "mental_health",  label: "Mind",       icon: "\u25ce", color: "#7c3aed" },
  { key: "medication",     label: "Medication",  icon: "\u2b21", color: "#c1440e" },
  { key: "general_health", label: "Health",      icon: "\u25c6", color: "#F97316" },
];

const STARTERS = {
  mental_health: ["I've been feeling anxious lately", "Help me with a breathing exercise", "I can't sleep due to stress", "How can I improve my mood?"],
  medication: ["What are common side effects of SSRIs?", "Can I take ibuprofen with my prescription?", "How do I improve medication adherence?", "Explain my drug interaction alert"],
  general_health: ["How does exercise affect my mood?", "What do my stress scores mean?", "Explain my emotion trends", "Tips for better sleep hygiene"],
};

const LANGS = [
  { key: "english", label: "EN", name: "English" },
  { key: "hindi", label: "HI", name: "Hindi" },
  { key: "marathi", label: "MR", name: "Marathi" },
  { key: "telugu", label: "TE", name: "Telugu" },
  { key: "tamil", label: "TA", name: "Tamil" },
  { key: "kannada", label: "KN", name: "Kannada" },
  { key: "bengali", label: "BN", name: "Bengali" },
  { key: "gujarati", label: "GU", name: "Gujarati" },
  { key: "punjabi", label: "PA", name: "Punjabi" },
];

// ── Markdown-lite renderer ────────────────────────────────────────
function renderContent(text) {
  return text
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.*?)\*/g, '<em>$1</em>')
    .replace(/\[Source (\d+)\]/g,
      '<span style="font-family:\'IBM Plex Mono\',monospace;font-size:10px;padding:1px 5px;background:rgba(249,115,22,0.1);border:1px solid rgba(249,115,22,0.3);border-radius:3px;color:#EA580C">⧖ Src $1</span>')
    .replace(/\[Verified Source (\d+)\]/g,
      '<span style="font-family:\'IBM Plex Mono\',monospace;font-size:10px;padding:1px 5px;background:rgba(249,115,22,0.15);border:1px solid #F97316;border-radius:3px;color:#EA580C">\u2713 Src $1</span>')
    .replace(/\n\n/g, '<br/><br/>')
    .replace(/\n/g, '<br/>');
}


// ── Crisis banner ─────────────────────────────────────────────────
function CrisisBanner({ onDismiss }) {
  return (
    <div style={{
      background: "linear-gradient(135deg, rgba(239,68,68,0.15), rgba(239,68,68,0.08))",
      border: "1px solid rgba(239,68,68,0.4)",
      borderRadius: 12, padding: "16px 20px", marginBottom: 16,
      animation: "fadeUp 0.3s ease",
    }}>
      <div style={{ fontSize: 13, fontWeight: 600, color: "#f87171", marginBottom: 8 }}>
        If you're in crisis, help is available right now
      </div>
      <div style={{ fontSize: 12, color: "rgba(0,0,0,0.65)", lineHeight: 1.8 }}>
        <strong style={{ color: "#c62828" }}>iCall India:</strong> 9152987821&nbsp;&nbsp;
        <strong style={{ color: "#c62828" }}>Vandrevala:</strong> 1860-2662-345&nbsp;&nbsp;
        <strong style={{ color: "#c62828" }}>Emergency:</strong> 112
      </div>
      <button onClick={onDismiss} style={{
        marginTop: 10, padding: "5px 14px",
        background: "rgba(239,68,68,0.2)", border: "1px solid rgba(239,68,68,0.4)",
        borderRadius: 6, cursor: "pointer", color: "#f87171", fontSize: 11,
      }}>
        I'm safe, continue
      </button>
    </div>
  );
}


// ── RAG source card ───────────────────────────────────────────────
function SourceCard({ doc, index, pqVerified }) {
  const [expanded, setExpanded] = useState(false);
  const isVerified = doc.pq_signature_valid;

  return (
    <div style={{
      background: "rgba(249,115,22,0.05)",
      border: `1px solid ${isVerified ? "rgba(249,115,22,0.35)" : "rgba(0,0,0,0.09)"}`,
      borderRadius: 8, padding: "8px 12px",
      cursor: "pointer",
      transition: "all 0.2s",
    }} onClick={() => setExpanded(e => !e)}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{
            fontFamily: "'IBM Plex Mono', monospace", fontSize: 9,
            color: isVerified ? "#EA580C" : "rgba(0,0,0,0.35)",
            padding: "1px 6px", borderRadius: 3,
            background: isVerified ? "rgba(249,115,22,0.1)" : "rgba(0,0,0,0.04)",
            border: `1px solid ${isVerified ? "rgba(249,115,22,0.4)" : "rgba(0,0,0,0.1)"}`,
          }}>
            {isVerified ? "✓ VERIFIED" : "SOURCE"} {index}
          </span>
          <span style={{ fontSize: 11, color: "rgba(0,0,0,0.65)" }}>
            {doc.title || doc.source || "Health Document"}
          </span>
        </div>
        {doc.score && (
          <span style={{ fontSize: 9, color: "rgba(0,0,0,0.35)", fontFamily: "'IBM Plex Mono', monospace" }}>
            {Math.round(doc.score * 100)}%
          </span>
        )}
      </div>
      {expanded && (
        <div style={{
          marginTop: 8, fontSize: 11, color: "rgba(0,0,0,0.5)",
          lineHeight: 1.6, borderTop: "1px solid rgba(0,0,0,0.07)", paddingTop: 8,
        }}>
          {(doc.content || doc.text || "").slice(0, 300)}
          {(doc.content || doc.text || "").length > 300 ? "…" : ""}
        </div>
      )}
    </div>
  );
}


// ── Message bubble ────────────────────────────────────────────────
function MessageBubble({ message, isStreaming }) {
  const isUser = message.role === "user";

  return (
    <div style={{
      display: "flex",
      justifyContent: isUser ? "flex-end" : "flex-start",
      marginBottom: 16,
      animation: "fadeUp 0.25s ease",
    }}>
      {!isUser && (
        <div style={{
          width: 28, height: 28, borderRadius: "50%",
          background: "linear-gradient(135deg, #F97316, #EA580C)",
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 11, flexShrink: 0, marginRight: 10, marginTop: 2,
          boxShadow: "0 0 10px rgba(249,115,22,0.3)",
          color: "#fff",
        }}>
          ◎
        </div>
      )}

      <div style={{ maxWidth: "72%", display: "flex", flexDirection: "column", gap: 8 }}>
        {/* Bubble */}
        <div style={{
          padding: "12px 16px",
          background: isUser
            ? "linear-gradient(135deg, rgba(249,115,22,0.12), rgba(234,88,12,0.07))"
            : "#ffffff",
          border: isUser
            ? "1px solid rgba(249,115,22,0.25)"
            : "1px solid rgba(0,0,0,0.08)",
          borderRadius: isUser ? "16px 4px 16px 16px" : "4px 16px 16px 16px",
          fontSize: 13.5, lineHeight: 1.65,
          color: "#0A0A0A",
          boxShadow: isUser ? "none" : "0 1px 6px rgba(0,0,0,0.06)",
        }}>
          {isStreaming ? (
            <span>
              {message.content}
              <span style={{
                display: "inline-block", width: 2, height: 14,
                background: "#F97316", marginLeft: 2,
                animation: "blink 0.8s step-end infinite",
                verticalAlign: "middle",
              }} />
            </span>
          ) : (
            <span dangerouslySetInnerHTML={{ __html: renderContent(message.content) }} />
          )}
        </div>

        {/* PQ verified badge */}
        {!isUser && message.pqVerified && (
          <div style={{
            display: "flex", alignItems: "center", gap: 6,
            fontSize: 9, color: "#EA580C",
            fontFamily: "'IBM Plex Mono', monospace", letterSpacing: 1,
          }}>
            <span style={{ opacity: 0.6 }}>✓</span>
            PQ-VERIFIED SOURCES
          </div>
        )}

        {/* RAG source cards */}
        {!isUser && message.sources?.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {message.sources.map((doc, i) => (
              <SourceCard key={i} doc={doc} index={i + 1} pqVerified={message.pqVerified} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}


// ── Health context sidebar ────────────────────────────────────────
function HealthContextPanel({ context, visible }) {
  if (!visible || !context || Object.keys(context).length === 0) return null;

  const items = [
    { key: "recent_emotion", label: "Emotion", icon: "◎" },
    { key: "stress_score", label: "Stress", icon: "◉", fmt: v => `${Math.round(v * 100)}%` },
    { key: "sleep_hours", label: "Sleep", icon: "◑", fmt: v => `${v}h avg` },
    { key: "medication_adherence", label: "Adherence", icon: "⬡", fmt: v => `${Math.round(v * 100)}%` },
    { key: "last_activity", label: "Activity", icon: "◆" },
    { key: "mood_trend", label: "Trend", icon: "↗" },
  ];

  return (
    <div style={{
      position: "absolute", right: 0, top: 0, bottom: 0,
      width: 200,
      background: "#ffffff",
      borderLeft: "1px solid rgba(249,115,22,0.15)",
      padding: "20px 14px",
      display: "flex", flexDirection: "column", gap: 14,
      animation: "slideIn 0.25s ease",
      overflowY: "auto",
    }}>
      <div style={{ fontSize: 9, color: "rgba(0,0,0,0.35)", letterSpacing: 2, fontFamily: "'IBM Plex Mono', monospace" }}>
        YOUR CONTEXT
      </div>
      {items.map(item => {
        const val = context[item.key];
        if (val === undefined || val === null) return null;
        const display = item.fmt ? item.fmt(val) : String(val);
        return (
          <div key={item.key}>
            <div style={{ fontSize: 9, color: "rgba(0,0,0,0.38)", marginBottom: 2, letterSpacing: 1 }}>
              {item.icon} {item.label.toUpperCase()}
            </div>
            <div style={{ fontSize: 12, color: "#0A0A0A" }}>
              {display}
            </div>
          </div>
        );
      })}
      <div style={{ marginTop: "auto", fontSize: 8, color: "rgba(0,0,0,0.28)", lineHeight: 1.6 }}>
        Context auto-loaded from your NeoPulse sessions. Shared only with local Ollama.
      </div>
    </div>
  );
}


// ═══════════════════════════════════════════════════════════════════
// Main component
// ═══════════════════════════════════════════════════════════════════

export default function HealthAdvisor({ token, language: langProp }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState("general_health");
  const [streaming, setStreaming] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState(null);
  const [healthCtx, setHealthCtx] = useState(null);
  const [showCtx, setShowCtx] = useState(false);
  const [showCrisis, setShowCrisis] = useState(false);
  const [ragDocs, setRagDocs] = useState([]);
  const [language, setLanguage] = useState(langProp || "english");
  const [showLang, setShowLang] = useState(false);

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);
  const abortRef = useRef(null);

  // Stable ref so voice callbacks never capture a stale sendMessage
  const sendMessageRef = useRef(null);

  const headers = token ? { Authorization: `Bearer ${token}` } : {};

  // ── Voice layer ─────────────────────────────────────────────────
  const voice = useVoiceInput({
    onTranscript: (text, detectedMode) => {
      if (detectedMode) setMode(detectedMode);
      setInput(text);
      // Use the ref so we always call the latest sendMessage
      sendMessageRef.current?.(text);
    },
    onInterim: (text) => setInput(text),
    onCrisis: () => setShowCrisis(true),
    apiBase: API,
    token,
  });

  // ── Init ────────────────────────────────────────────────────────
  useEffect(() => {
    checkOllamaStatus();
    loadHealthContext();
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const checkOllamaStatus = async () => {
    try {
      const r = await fetch(`${API}/mindguide/status`, { headers });
      const d = await r.json();
      setOllamaStatus(d);
    } catch {
      setOllamaStatus({ online: false });
    }
  };

  const loadHealthContext = async () => {
    try {
      // Health context comes from DuckDB via the router's auto-load
      // We fetch it separately to show in the sidebar
      const r = await fetch(`${API}/mindguide/status`, { headers });
      const d = await r.json();
      if (d.health_context) setHealthCtx(d.health_context);
    } catch { }
  };

  // ── Send message ────────────────────────────────────────────────
  const sendMessage = useCallback(async (text = input.trim()) => {
    if (!text || streaming) return;

    const userMsg = { role: "user", content: text, id: Date.now() };
    const history = [...messages, userMsg];
    setMessages(history);
    setInput("");

    // Crisis fast-path
    const crisisWords = ["want to die", "kill myself", "suicide", "self harm", "end my life"];
    if (crisisWords.some(w => text.toLowerCase().includes(w))) {
      setShowCrisis(true);
    }

    // Placeholder assistant message
    const assistantId = Date.now() + 1;
    setMessages(prev => [...prev, {
      id: assistantId, role: "assistant", content: "", streaming: true
    }]);
    setStreaming(true);

    try {
      abortRef.current = new AbortController();

      const body = {
        messages: history.map(m => ({ role: m.role, content: m.content })),
        mode,
        rag_context: ragDocs.length > 0 ? ragDocs : undefined,
        pq_verified: ragDocs.some(d => d.pq_signature_valid),
        health_context: healthCtx || undefined,
        language: language,
      };

      const resp = await fetch(`${API}/mindguide/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...headers },
        body: JSON.stringify(body),
        signal: abortRef.current.signal,
      });

      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || ""; // Keep any incomplete chunk in the buffer

        for (const part of parts) {
          if (part.startsWith("data: ")) {
            accumulated += part.slice(6);
          }
        }

        setMessages(prev => prev.map(m =>
          m.id === assistantId
            ? { ...m, content: accumulated }
            : m
        ));
      }

      // Finalise
      setMessages(prev => prev.map(m =>
        m.id === assistantId
          ? {
            ...m, content: accumulated, streaming: false,
            sources: ragDocs,
            pqVerified: ragDocs.some(d => d.pq_signature_valid)
          }
          : m
      ));

    } catch (err) {
      if (err.name === "AbortError") return;
      setMessages(prev => prev.map(m =>
        m.id === assistantId
          ? { ...m, content: `[Error: ${err.message}. Is Ollama running?]`, streaming: false }
          : m
      ));
    } finally {
      setStreaming(false);
    }
  }, [input, messages, mode, streaming, ragDocs, healthCtx, headers]);

  // Keep the ref in sync with the latest sendMessage
  useEffect(() => { sendMessageRef.current = sendMessage; }, [sendMessage]);

  const stopStreaming = () => {
    abortRef.current?.abort();
    setStreaming(false);
  };

  const modeColor = MODES.find(m => m.key === mode)?.color || "#7ecec4";
  const currentMode = MODES.find(m => m.key === mode);

  return (
    <div style={{
      height: "100vh",
      background: "#FAFAF9",
      display: "flex", flexDirection: "column",
      fontFamily: "'DM Serif Display', 'Georgia', serif",
      position: "relative", overflow: "hidden",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=IBM+Plex+Mono:wght@300;400&family=DM+Sans:wght@300;400;500&display=swap');
        @keyframes fadeUp    { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:none} }
        @keyframes blink     { 0%,100%{opacity:1} 50%{opacity:0} }
        @keyframes pulse     { 0%,100%{opacity:0.6} 50%{opacity:1} }
        @keyframes slideIn   { from{transform:translateX(20px);opacity:0} to{transform:none;opacity:1} }
        @keyframes glow      { 0%,100%{box-shadow:0 0 12px rgba(249,115,22,0.2)} 50%{box-shadow:0 0 24px rgba(249,115,22,0.45)} }
        @keyframes spin      { to { transform: rotate(360deg); } }
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(249,115,22,0.25); border-radius: 2px; }
        textarea { font-family: 'DM Sans', sans-serif !important; resize: none; }
      `}</style>

      {/* Ambient glow */}
      <div style={{
        position: "absolute", top: -100, left: "30%",
        width: 400, height: 400,
        background: "radial-gradient(circle, rgba(249,115,22,0.06) 0%, transparent 70%)",
        pointerEvents: "none",
      }} />

      {/* ── Header ─────────────────────────────────────────────── */}
      <div style={{
        padding: "16px 24px",
        borderBottom: "1px solid rgba(0,0,0,0.08)",
        display: "flex", justifyContent: "space-between", alignItems: "center",
        background: "rgba(255,255,255,0.92)", backdropFilter: "blur(10px)",
        flexShrink: 0,
      }}>
        <div>
          <div style={{ fontSize: 20, color: "#0A0A0A", letterSpacing: "-0.3px" }}>
            MindGuide
          </div>
          <div style={{
            fontSize: 10, color: "rgba(0,0,0,0.38)",
            letterSpacing: 3, marginTop: 1,
            fontFamily: "'IBM Plex Mono', monospace",
          }}>
            {ollamaStatus?.primary_model?.toUpperCase() || "INITIALISING..."} · LOCAL
          </div>
          <div style={{
            fontSize: 12, color: "rgba(0,0,0,0.42)",
            fontFamily: "'Inter', sans-serif",
            marginTop: 5, letterSpacing: 0.2, fontWeight: 400,
          }}>
            Your private AI health companion — powered by local LLMs, never the cloud
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          {/* Mode pills */}
          <div style={{ display: "flex", gap: 4 }}>
            {MODES.map(m => (
              <button key={m.key} onClick={() => setMode(m.key)} style={{
                padding: "5px 12px",
                background: mode === m.key
                  ? `${m.color}15`
                  : "rgba(0,0,0,0.03)",
                border: `1px solid ${mode === m.key ? m.color + "55" : "rgba(0,0,0,0.09)"}`,
                borderRadius: 20, cursor: "pointer",
                color: mode === m.key ? m.color : "rgba(0,0,0,0.45)",
                fontSize: 11, fontFamily: "'DM Sans', sans-serif",
                transition: "all 0.2s",
              }}>
                {m.icon} {m.label}
              </button>
            ))}
          </div>

          {/* Language toggle */}
          <div style={{ position: "relative" }}>
            <button onClick={() => setShowLang(s => !s)} style={{
              height: 32, padding: "0 12px",
              background: showLang ? "rgba(249,115,22,0.1)" : "rgba(0,0,0,0.03)",
              border: `1px solid ${showLang ? "rgba(249,115,22,0.35)" : "rgba(0,0,0,0.09)"}`,
              borderRadius: 16, cursor: "pointer",
              color: showLang ? "#F97316" : "rgba(0,0,0,0.45)",
              fontSize: 11, fontFamily: "'DM Sans', sans-serif",
              display: "flex", alignItems: "center", gap: 6,
            }}>
              <span>🌐</span> {LANGS.find(l => l.key === language)?.label || "EN"}
            </button>

            {showLang && (
              <div style={{
                position: "absolute", top: "100%", right: 0, marginTop: 8,
                background: "rgba(255,255,255,0.98)", border: "1px solid rgba(249,115,22,0.2)",
                borderRadius: 12, padding: 8, zIndex: 100,
                display: "flex", flexDirection: "column", gap: 2, minWidth: 120,
                backdropFilter: "blur(10px)",
                animation: "fadeUp 0.15s ease"
              }}>
                {LANGS.map(l => (
                  <button key={l.key} onClick={() => { setLanguage(l.key); setShowLang(false); }} style={{
                    padding: "8px 12px", background: language === l.key ? "rgba(249,115,22,0.1)" : "transparent",
                    border: "none", borderRadius: 6, cursor: "pointer", textAlign: "left",
                    color: language === l.key ? "#F97316" : "rgba(0,0,0,0.65)",
                    fontSize: 11, fontFamily: "'DM Sans', sans-serif"
                  }}>
                    {l.name}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Context toggle */}
          <button onClick={() => setShowCtx(s => !s)} style={{
            width: 32, height: 32,
            background: showCtx ? "rgba(249,115,22,0.1)" : "rgba(0,0,0,0.03)",
            border: `1px solid ${showCtx ? "rgba(249,115,22,0.35)" : "rgba(0,0,0,0.09)"}`,
            borderRadius: "50%", cursor: "pointer",
            color: showCtx ? "#F97316" : "rgba(0,0,0,0.35)",
            fontSize: 14, display: "flex", alignItems: "center", justifyContent: "center",
          }}>
            ◑
          </button>

          {/* Ollama status dot */}
          <div style={{
            width: 8, height: 8, borderRadius: "50%",
            background: ollamaStatus?.online ? "#F97316" : "#ef4444",
            animation: ollamaStatus?.online ? "glow 2s ease infinite" : "none",
            title: ollamaStatus?.online ? "Ollama connected" : "Ollama offline",
          }} />
        </div>
      </div>

      {/* ── Content area (messages + optional sidebar) ─────────── */}
      <div style={{ flex: 1, display: "flex", position: "relative", overflow: "hidden" }}>

        {/* Messages */}
        <div style={{
          flex: 1,
          overflowY: "auto",
          padding: "20px 24px",
          paddingRight: showCtx ? 232 : 24,
          transition: "padding-right 0.25s ease",
        }}>
          {/* Crisis banner */}
          {showCrisis && <CrisisBanner onDismiss={() => setShowCrisis(false)} />}

          {/* Ollama offline warning */}
          {ollamaStatus && !ollamaStatus.online && (
            <div style={{
              background: "rgba(239,68,68,0.06)", border: "1px solid rgba(239,68,68,0.2)",
              borderRadius: 10, padding: "10px 14px", marginBottom: 16,
              fontSize: 11, color: "rgba(0,0,0,0.55)",
              fontFamily: "'IBM Plex Mono', monospace",
            }}>
              ⚠ Ollama offline — run: <strong style={{ color: "#f87171" }}>ollama serve</strong>
            </div>
          )}

          {/* Empty state */}
          {messages.length === 0 && (
            <div style={{
              display: "flex", flexDirection: "column", alignItems: "center",
              justifyContent: "center", minHeight: "60vh", gap: 24,
              animation: "fadeUp 0.5s ease",
            }}>
              <div style={{
                width: 64, height: 64, borderRadius: "50%",
                background: "radial-gradient(circle, rgba(249,115,22,0.18), rgba(249,115,22,0.04))",
                border: "1px solid rgba(249,115,22,0.25)",
                display: "flex", alignItems: "center", justifyContent: "center",
                fontSize: 24, color: "#F97316",
                animation: "glow 3s ease infinite",
              }}>
                ◎
              </div>
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: 22, color: "#0A0A0A", marginBottom: 6 }}>
                  How can I support you today?
                </div>
                <div style={{
                  fontSize: 12, color: "rgba(0,0,0,0.38)",
                  fontFamily: "'DM Sans', sans-serif",
                  fontStyle: "italic",
                }}>
                  Powered by {ollamaStatus?.primary_model || "qwen3:30b"} · running locally · private
                </div>
              </div>

              {/* Starter prompts */}
              <div style={{
                display: "flex", flexWrap: "wrap", gap: 8,
                justifyContent: "center", maxWidth: 540,
              }}>
                {(STARTERS[mode] || []).map((s, i) => (
                  <button key={i} onClick={() => sendMessage(s)} style={{
                    padding: "8px 14px",
                    background: "rgba(0,0,0,0.04)",
                    border: "1px solid rgba(0,0,0,0.09)",
                    borderRadius: 20, cursor: "pointer",
                    color: "rgba(0,0,0,0.5)",
                    fontSize: 12, fontFamily: "'DM Sans', sans-serif",
                    transition: "all 0.2s",
                  }}
                    onMouseEnter={e => {
                      e.currentTarget.style.borderColor = modeColor + "55";
                      e.currentTarget.style.color = "#0A0A0A";
                    }}
                    onMouseLeave={e => {
                      e.currentTarget.style.borderColor = "rgba(0,0,0,0.09)";
                      e.currentTarget.style.color = "rgba(0,0,0,0.5)";
                    }}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Message list */}
          {messages.map(msg => (
            <MessageBubble
              key={msg.id}
              message={msg}
              isStreaming={msg.streaming}
            />
          ))}
          <div ref={messagesEndRef} />
        </div>

        {/* Health context sidebar */}
        <HealthContextPanel context={healthCtx} visible={showCtx} />
      </div>

      {/* ── Input bar ──────────────────────────────────────────── */}
      <div style={{
        padding: "14px 20px",
        borderTop: "1px solid rgba(0,0,0,0.08)",
        background: "rgba(255,255,255,0.95)", backdropFilter: "blur(10px)",
        flexShrink: 0,
      }}>
        <div style={{
          display: "flex", gap: 10, alignItems: "flex-end",
          background: "rgba(0,0,0,0.03)",
          border: `1px solid ${streaming ? modeColor + "55" : "rgba(0,0,0,0.1)"}`,
          borderRadius: 14, padding: "10px 14px",
          transition: "border-color 0.3s",
        }}>
          <textarea
            ref={inputRef}
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
              }
            }}
            placeholder={`Ask MindGuide about ${currentMode?.label.toLowerCase() || "your health"}... (Enter to send)`}
            rows={1}
            style={{
              flex: 1, background: "none", border: "none", outline: "none",
              color: "#0A0A0A", fontSize: 13.5,
              lineHeight: 1.5, maxHeight: 120, overflowY: "auto",
              fontFamily: "'DM Sans', sans-serif",
              caretColor: modeColor,
            }}
            onInput={e => {
              e.target.style.height = "auto";
              e.target.style.height = Math.min(e.target.scrollHeight, 120) + "px";
            }}
          />

          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <VoiceMic voice={voice} accentColor={modeColor} compact={true} />
            {streaming ? (
              <button onClick={stopStreaming} style={{
                width: 32, height: 32, flexShrink: 0,
                background: "rgba(239,68,68,0.15)",
                border: "1px solid rgba(239,68,68,0.3)",
                borderRadius: "50%", cursor: "pointer", color: "#f87171",
                fontSize: 14, display: "flex", alignItems: "center", justifyContent: "center",
              }}>
                ■
              </button>
            ) : (
              <button
                onClick={() => sendMessage()}
                disabled={!input.trim()}
                style={{
                  width: 32, height: 32, flexShrink: 0,
                  background: input.trim() ? `${modeColor}20` : "rgba(255,255,255,0.03)",
                  border: `1px solid ${input.trim() ? modeColor + "40" : "rgba(255,255,255,0.07)"}`,
                  borderRadius: "50%", cursor: input.trim() ? "pointer" : "default",
                  color: input.trim() ? modeColor : "rgba(255,255,255,0.2)",
                  fontSize: 14, display: "flex", alignItems: "center", justifyContent: "center",
                  transition: "all 0.2s",
                }}
              >
                ↑
              </button>
            )}
          </div>
        </div>

        <div style={{
          display: "flex", justifyContent: "space-between", marginTop: 6,
          fontSize: 9, color: "rgba(0,0,0,0.28)",
          fontFamily: "'IBM Plex Mono', monospace", letterSpacing: 1,
        }}>
          <span>SHIFT+ENTER for newline</span>
          <span>LOCAL · NOT SENT TO CLOUD</span>
        </div>
      </div>
    </div>
  );
}
