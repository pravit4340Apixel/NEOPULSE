import { useState, useEffect, useCallback, useRef, Component } from "react";

// ── Error Boundary — prevents one broken route from blanking the whole app ──
class ErrorBoundary extends Component {
  constructor(props) { super(props); this.state = { hasError: false, error: null }; }
  static getDerivedStateFromError(error) { return { hasError: true, error }; }
  componentDidCatch(error, info) { console.error("[NeoPulse] Route error:", error, info); }
  render() {
    if (this.state.hasError) {
      return (
        <div style={{
          display: "flex", flexDirection: "column", alignItems: "center",
          justifyContent: "center", height: "100vh",
          background: "#050508", color: "rgba(255,255,255,0.4)",
          fontFamily: "'JetBrains Mono', monospace", gap: 12,
        }}>
          <div style={{ fontSize: 28, opacity: 0.2 }}>◈</div>
          <div style={{ fontSize: 12, letterSpacing: 2 }}>SECTION UNAVAILABLE</div>
          <div style={{ fontSize: 10, opacity: 0.5, maxWidth: 340, textAlign: "center", lineHeight: 1.6 }}>
            {this.state.error?.message || "An unexpected error occurred."}
          </div>
          <button
            onClick={() => this.setState({ hasError: false, error: null })}
            style={{
              marginTop: 8, padding: "7px 20px",
              background: "rgba(99,102,241,0.1)",
              border: "1px solid rgba(99,102,241,0.3)",
              borderRadius: 8, cursor: "pointer",
              color: "#6366f1", fontSize: 10, letterSpacing: 2,
            }}
          >
            GO BACK
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
import EmotionDetector from "./components/EmotionDetector";
import DrugInteractionGraph from "./components/DrugInteractionGraph";
import HealthOrbit from "./components/HealthOrbit";
import BreathingExercise from "./components/BreathingExercise";
import HealthTimeline from "./components/HealthTimeline";
import ActivityDashboard from "./components/ActivityDashboard";
import HealthAdvisor from "./components/HealthAdvisor";
import { getTranslation, LANGS } from "./i18n";
import JournalPage from "./JournalPage";
import MedicationPage from "./MedicationPage";
import CirclesFeed from "./components/CirclesFeed";
import LandingPage from "./components/LandingPage";
import WellnessReport from "./components/WellnessReport";
import CTAPage from "./components/CTAPage";
import {
  OrbitIcon, DashboardIcon, MindScanIcon, CirclesIcon,
  BreatheIcon, DrugGNNIcon, TimelineIcon, ActivityIcon,
  JournalIcon, MedsIcon, RAGIcon, LanguageIcon, LogoutIcon,
} from "./NavIcons";

const API = import.meta?.env?.VITE_API_URL ?? "";   // empty = relative → Vite proxy → :8020

// ── Google Fonts Injection ─────────────────────────────────────────────
const FONTS = `@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,700;0,9..144,800;0,9..144,900;1,9..144,700&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');`;

// ── Design Tokens ──────────────────────────────────────────────────────
const T = {
  bg: "#FAFAF9",
  surface: "#FFFFFF",
  border: "rgba(0,0,0,0.07)",
  accent: "#F97316",          // Orange
  accentGlow: "rgba(249,115,22,0.25)",
  cyan: "#00f5d4",
  rose: "#f472b6",
  success: "#22c55e",
  warn: "#eab308",
  danger: "#ef4444",
  txt: "#0A0A0A",
  muted: "rgba(0,0,0,0.45)",
  font: "'Inter', sans-serif",
  mono: "'JetBrains Mono', monospace",
};

// ── Reusable glass card ────────────────────────────────────────────────
const Glass = ({ children, style = {} }) => (
  <div style={{
    background: T.surface,
    border: `1px solid ${T.border}`,
    borderRadius: 16,
    backdropFilter: "blur(16px)",
    ...style,
  }}>{children}</div>
);

// ── Backend Status Light ───────────────────────────────────────────────
function StatusLight({ light = false }) {
  const [status, setStatus] = useState("checking"); // checking | online | offline
  useEffect(() => {
    fetch(`${API}/health`)
      .then(r => r.ok ? setStatus("online") : setStatus("offline"))
      .catch(() => setStatus("offline"));
  }, []);
  const color = { checking: T.warn, online: T.success, offline: T.danger }[status];
  const label = { checking: "Checking…", online: "API Online", offline: "API Offline" }[status];
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 9, color: light ? "rgba(0,0,0,0.4)" : T.muted, letterSpacing: 1.5 }}>
      <div style={{
        width: 6, height: 6, borderRadius: "50%", background: color,
        boxShadow: `0 0 6px ${color}`
      }} />
      {label.toUpperCase()}
    </div>
  );
}

// ── Auth hook ─────────────────────────────────────────────────────────
function useAuth() {
  const [token, setToken] = useState(localStorage.getItem("token") || null);
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!token) { setLoading(false); return; }
    fetch(`${API}/auth/me`, { headers: { Authorization: `Bearer ${token}` } })
      .then(r => {
        if (!r.ok) {
          // Token expired or invalid — force logout so user goes back to login
          localStorage.removeItem("token");
          setToken(null);
          setUser(null);
          setLoading(false);
          return null;
        }
        return r.json();
      })
      .then(u => { if (u) { setUser(u); setLoading(false); } })
      .catch(() => { setToken(null); setLoading(false); });
  }, [token]);

  const login = useCallback(async (email, password) => {
    const fd = new FormData();
    fd.append("username", email);
    fd.append("password", password);
    const r = await fetch(`${API}/auth/login`, { method: "POST", body: fd });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || "Login failed"); }
    const data = await r.json();
    localStorage.setItem("token", data.access_token);
    setToken(data.access_token);
    setUser(data.user);
  }, []);

  const register = useCallback(async (fields) => {
    const r = await fetch(`${API}/auth/register`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fields),
    });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || "Registration failed"); }
    const data = await r.json();
    localStorage.setItem("token", data.access_token);
    setToken(data.access_token);
    setUser(data.user);
  }, []);

  const logout = useCallback(() => {
    localStorage.removeItem("token");
    setToken(null);
    setUser(null);
  }, []);

  return { token, user, loading, login, register, logout };
}

// ── Auth Screen — Welcome Hero + Tabs ─────────────────────────────────
function AuthScreen({ onLogin, onRegister, t, appLanguage, setAppLanguage }) {
  const [tab, setTab] = useState("login");
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  // Login fields
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  // Register extra fields
  const [name, setName] = useState("");
  const [phone, setPhone] = useState("");
  const [state, setState] = useState("");
  const [district, setDistrict] = useState("");
  const [language, setLanguage] = useState("en");

  const submit = async () => {
    setLoading(true); setError(null);
    try {
      if (tab === "login") {
        await onLogin(email, password);
      } else {
        if (!name) throw new Error("Name is required");
        if (password.length < 6) throw new Error("Password must be at least 6 characters");
        await onRegister({
          email, password, display_name: name, phone: phone || null,
          state: state || null, district: district || null, language
        });
      }
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  };

  const inp = (label, value, set, opts = {}) => (
    <div style={{ marginBottom: 20 }}>
      <div style={{ fontSize: 11, color: "rgba(0,0,0,0.45)", letterSpacing: 2, marginBottom: 7, fontWeight: 600 }}>{label}</div>
      {opts.select ? (
        <select value={value} onChange={e => set(e.target.value)} style={inputStyle}>
          {opts.options.map(o => <option key={o.v} value={o.v}>{o.l}</option>)}
        </select>
      ) : (
        <input type={opts.type || "text"} value={value}
          onChange={e => set(e.target.value)}
          onKeyDown={e => e.key === "Enter" && submit()}
          placeholder={opts.placeholder || ""}
          style={inputStyle}
        />
      )}
    </div>
  );

  const inputStyle = {
    width: "100%", padding: "14px 18px",
    background: "#FAFAF9",
    border: "1px solid rgba(0,0,0,0.14)",
    borderRadius: 11, color: "#0A0A0A",
    fontFamily: T.font, fontSize: 14,
    outline: "none", boxSizing: "border-box",
  };

  return (
    <div style={{
      minHeight: "100vh", background: "#FAFAF9", display: "flex",
      alignItems: "center", justifyContent: "center", fontFamily: T.font
    }}>
      <style>{FONTS}</style>

      {/* Background glow */}
      <div style={{
        position: "fixed", width: 600, height: 600, borderRadius: "50%",
        background: "radial-gradient(circle, rgba(249,115,22,0.09) 0%, transparent 70%)",
        top: "50%", left: "50%", transform: "translate(-50%,-50%)", pointerEvents: "none"
      }} />

      <div style={{ width: 560, position: "relative" }}>
        {/* Logo */}
        <div style={{ textAlign: "center", marginBottom: 32 }}>
          <div style={{
            fontFamily: "'Fraunces', Georgia, serif", fontSize: 42, fontWeight: 800, color: "#0A0A0A",
            letterSpacing: -1, marginBottom: 6
          }}>NeoPulse <span style={{ color: "#F97316" }}>⬡</span></div>
          <div style={{ fontSize: 11, color: "rgba(0,0,0,0.38)", letterSpacing: 4 }}>HOLISTIC HEALTH PLATFORM</div>
        </div>

        {/* Welcome Hero */}
        <div style={{ background: "#ffffff", border: "1px solid rgba(0,0,0,0.07)", borderRadius: 18, padding: "26px 30px", marginBottom: 24 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
            {[
              { icon: "⬡", label: "3 AI Models", sub: "Active" },
              { icon: "◎", label: "Emotion", sub: "Real-time" },
              { icon: "◉", label: "Drug Safety", sub: "GNN" },
              { icon: "━", label: "MindCast", sub: "TFT" },
            ].map(f => (
              <div key={f.label} style={{
                display: "flex", alignItems: "center", gap: 14,
                padding: "14px 16px", background: "rgba(249,115,22,0.05)", borderRadius: 12
              }}>
                <div style={{ fontSize: 26, color: "#F97316" }}>{f.icon}</div>
                <div>
                  <div style={{ fontSize: 13, fontWeight: 600, color: "#0A0A0A" }}>{f.label}</div>
                  <div style={{ fontSize: 10, color: "rgba(0,0,0,0.38)", letterSpacing: 1 }}>{f.sub.toUpperCase()}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div style={{ background: "#ffffff", border: "1px solid rgba(0,0,0,0.07)", borderRadius: 18, padding: "32px 36px" }}>
          {/* Tab Toggle */}
          <div style={{
            display: "flex", gap: 4, background: "rgba(0,0,0,0.04)",
            borderRadius: 12, padding: 5, marginBottom: 28
          }}>
            {["login", "register"].map(t => (
              <button key={t} onClick={() => { setTab(t); setError(null); }} style={{
                flex: 1, padding: "12px 0",
                background: tab === t ? "#F97316" : "transparent",
                border: "none", borderRadius: 10,
                color: tab === t ? "#fff" : "rgba(0,0,0,0.38)",
                fontFamily: T.font, fontSize: 12, letterSpacing: 2,
                cursor: "pointer", transition: "all 0.2s",
              }}>{t === "login" ? "SIGN IN" : "REGISTER"}</button>
            ))}
          </div>

          {/* Fields */}
          {tab === "register" && inp("FULL NAME", name, setName, { placeholder: "Dr. Jane Smith" })}
          {inp(t("auth_email"), email, setEmail, { type: "email", placeholder: "hello@example.com" })}
          {tab === "register" && inp("PHONE (optional)", phone, setPhone, { placeholder: "10-digit mobile" })}
          {inp(t("auth_password"), password, setPassword, { type: "password", placeholder: tab === "login" ? "Your password" : "Min 6 characters" })}
          {tab === "register" && (
            <>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                <div>{inp("STATE", state, setState, { placeholder: "e.g. Maharashtra" })}</div>
                <div>{inp("DISTRICT", district, setDistrict, { placeholder: "Your district" })}</div>
              </div>
            </>
          )}

          {error && (
            <div style={{
              fontSize: 10, color: T.danger, marginBottom: 12,
              padding: "8px 12px", background: "rgba(239,68,68,0.1)",
              borderRadius: 7, border: "1px solid rgba(239,68,68,0.2)"
            }}>{error}</div>
          )}

          <button onClick={submit} disabled={loading} style={{
            width: "100%", padding: "16px 0", marginTop: 6,
            background: "linear-gradient(135deg, #F97316, #EA580C)",
            border: "none", borderRadius: 12, color: "#fff",
            fontFamily: T.font, fontSize: 13, letterSpacing: 3,
            cursor: loading ? "not-allowed" : "pointer",
            opacity: loading ? 0.6 : 1, boxShadow: "0 4px 24px rgba(249,115,22,0.35)",
            transition: "all 0.2s",
          }}>
            {loading ? "PLEASE WAIT..." : tab === "login" ? t("auth_enter") : t("auth_register")}
          </button>

          {/* Security badge */}
          <div style={{
            display: "flex", alignItems: "center", justifyContent: "center",
            gap: 6, marginTop: 18, fontSize: 11, color: "rgba(0,0,0,0.38)", letterSpacing: 1
          }}>
            <span>🔒</span> JWT + bcrypt · Encrypted at rest
          </div>
        </div>

        <div style={{ textAlign: "center", marginTop: 16 }}>
          <StatusLight light={true} />
        </div>
      </div>
    </div>
  );
}

// ── Navigation ─────────────────────────────────────────────────────────
const NAV = [
  // Section: Core
  { route: "/",          icon: <OrbitIcon size={18} />,    label: "Orbit",    desc: "Health command centre",          section: "core" },
  { route: "/mindguide", icon: <RAGIcon size={18} />,      label: "MindGuide",desc: "AI health advisor & RAG",        section: "core" },
  { route: "/emotion",   icon: <MindScanIcon size={18} />, label: "MindScan", desc: "Real-time emotion detection",    section: "core" },
  // Section: Wellness
  { route: "/circles",   icon: <CirclesIcon size={18} />,  label: "Circles",  desc: "Community & peer support",       section: "wellness" },
  { route: "/breathing", icon: <BreatheIcon size={18} />,  label: "Breathe",  desc: "Box breathing exercise",         section: "wellness" },
  { route: "/drugs",     icon: <DrugGNNIcon size={18} />,  label: "Drug GNN", desc: "Drug interaction checker",       section: "wellness" },
  // Section: Tracking
  { route: "/timeline",  icon: <TimelineIcon size={18} />, label: "Timeline", desc: "Your health history",            section: "track" },
  { route: "/activity",  icon: <ActivityIcon size={18} />, label: "Activity", desc: "Fitness & activity tracking",    section: "track" },
  { route: "/journal",   icon: <JournalIcon size={18} />,  label: "Journal",  desc: "Daily reflections & mood",       section: "track" },
  { route: "/meds",      icon: <MedsIcon size={18} />,     label: "Meds",     desc: "Medication tracker",             section: "track" },
  { route: "/reports",   icon: <DashboardIcon size={18} />,label: "Reports",  desc: "AI wellness PDF reports",        section: "track" },
];

// Route order for prev/next navigation
const ROUTE_ORDER = ["/", "/mindguide", "/emotion", "/circles", "/breathing", "/drugs", "/timeline", "/activity", "/journal", "/meds", "/reports"];

function Sidebar({ route, onNavigate, onLogout, user, t, language, setLanguage, open, onToggle }) {
  const [showLang, setShowLang] = useState(false);
  const [langMenuPos, setLangMenuPos] = useState({ top: 0, left: 0 });
  const [hoveredRoute, setHoveredRoute] = useState(null);
  const sidebarRef = useRef(null);
  const langBtnRef = useRef(null);
  const langMenuRef = useRef(null);
  const W = open ? 220 : 64;

  // Map route → i18n key for nav labels
  const NAV_KEY = {
    "/":          "nav_orbit",
    "/mindguide": "nav_mindguide",
    "/emotion":   "nav_mindscan",
    "/circles":   "nav_circles",
    "/breathing": "nav_breathe",
    "/drugs":     "nav_drugs",
    "/timeline":  "nav_timeline",
    "/activity":  "nav_activity",
    "/journal":   "nav_journal",
    "/meds":      "nav_meds",
    "/reports":   "nav_reports",
  };

  const activeLangLabel = LANGS.find(l => l.key === language)?.label || "EN";

  useEffect(() => {
    if (!showLang) return;
    const updateLangMenuPosition = () => {
      const btn = langBtnRef.current;
      if (!btn) return;
      const r = btn.getBoundingClientRect();
      const desiredLeft = open ? r.left : r.right + 8;
      const menuWidth = 180;
      const left = Math.max(8, Math.min(desiredLeft, window.innerWidth - menuWidth - 8));
      const top = Math.min(r.bottom + 6, window.innerHeight - 240);
      setLangMenuPos({ top, left });
    };

    updateLangMenuPosition();
    const onPointerDown = (e) => {
      const tNode = e.target;
      if (langBtnRef.current?.contains(tNode)) return;
      if (langMenuRef.current?.contains(tNode)) return;
      setShowLang(false);
    };
    const onKeyDown = (e) => {
      if (e.key === "Escape") setShowLang(false);
    };
    window.addEventListener("resize", updateLangMenuPosition);
    window.addEventListener("scroll", updateLangMenuPosition, true);
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("resize", updateLangMenuPosition);
      window.removeEventListener("scroll", updateLangMenuPosition, true);
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [showLang, open]);

  useEffect(() => {
    // Keep menu state stable whenever layout/route changes.
    setShowLang(false);
  }, [route, open]);

  const navItemStyle = (isActive) => ({
    width: open ? "100%" : 44,
    height: 40,
    background: isActive ? `rgba(249,115,22,0.18)` : "transparent",
    border: isActive ? `1px solid rgba(249,115,22,0.3)` : "1px solid transparent",
    borderRadius: 10,
    color: isActive ? T.accent : "rgba(0,0,0,0.35)",
    cursor: "pointer",
    transition: "all 0.2s",
    display: "flex", alignItems: "center",
    justifyContent: open ? "flex-start" : "center",
    gap: 10, padding: open ? "0 12px" : 0,
    fontFamily: T.font,
    boxShadow: isActive ? `0 0 12px ${T.accentGlow}` : "none",
  });

  return (
    <nav ref={sidebarRef} style={{
      position: "fixed", left: 0, top: 0, bottom: 0, width: W,
      background: "rgba(250,250,249,0.97)",
      borderRight: `1px solid ${T.border}`,
      display: "flex", flexDirection: "column",
      alignItems: open ? "flex-start" : "center",
      paddingTop: 14, paddingBottom: 16,
      zIndex: 100, backdropFilter: "blur(16px)",
      transition: "width 0.25s ease",
      overflowX: "visible",
      overflowY: "auto",
    }}>
      <style>{`
        .nav-btn:hover { background: rgba(249,115,22,0.08) !important; color: ${T.accent} !important; }
        @keyframes fadeUp { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:none} }
        @keyframes tooltipIn { from{opacity:0;transform:translateY(-50%) translateX(-4px)} to{opacity:1;transform:translateY(-50%) translateX(0)} }
        .nav-tooltip {
          position: absolute; left: 58px; top: 50%; transform: translateY(-50%);
          background: #0A0A0A; color: #fff; border-radius: 10px;
          padding: 9px 13px; white-space: nowrap; font-size: 12px; z-index: 400;
          pointer-events: none; border: 1px solid rgba(249,115,22,0.25);
          box-shadow: 0 8px 24px rgba(0,0,0,0.22);
          animation: tooltipIn 0.15s ease both;
          font-family: 'Inter', sans-serif;
        }
        .nav-tooltip::before {
          content: '';
          position: absolute; left: -6px; top: 50%; transform: translateY(-50%);
          border-top: 5px solid transparent; border-bottom: 5px solid transparent;
          border-right: 6px solid #0A0A0A;
        }
      `}</style>

      {/* ── Top row: Logo + Hamburger toggle ── */}
      <div style={{
        display: "flex", alignItems: "center",
        justifyContent: open ? "space-between" : "center",
        width: "100%", padding: open ? "0 12px 12px" : "0 0 12px",
        flexShrink: 0,
      }}>
        {open ? (
          <div style={{
            fontFamily: "'Fraunces', Georgia, serif",
            fontSize: 17, fontWeight: 800, color: T.txt, letterSpacing: -0.5,
          }}>
            Neo<span style={{ color: T.accent }}>Pulse</span>
          </div>
        ) : (
          <div style={{
            width: 32, height: 32, borderRadius: "50%",
            background: `linear-gradient(135deg, ${T.accent}, #EA580C)`,
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 14, color: "#fff", flexShrink: 0,
            boxShadow: `0 0 12px ${T.accentGlow}`,
          }}>⬡</div>
        )}
        <button
          onClick={onToggle}
          title={open ? "Collapse sidebar" : "Expand sidebar"}
          style={{
            width: 30, height: 30, borderRadius: 8,
            background: "transparent",
            border: "1px solid rgba(0,0,0,0.09)",
            cursor: "pointer",
            display: "flex", alignItems: "center", justifyContent: "center",
            color: "rgba(0,0,0,0.4)", flexShrink: 0,
            transition: "all 0.2s", marginLeft: open ? 0 : 0,
          }}>
          {open ? (
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
              <path d="M18 6 6 18M6 6l12 12"/>
            </svg>
          ) : (
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
              <line x1="3" y1="7" x2="21" y2="7"/>
              <line x1="3" y1="12" x2="21" y2="12"/>
              <line x1="3" y1="17" x2="21" y2="17"/>
            </svg>
          )}
        </button>
      </div>

      {/* ── Language Selector — moved to top ── */}
      <div style={{
        position: "relative",
        width: open ? "100%" : "auto",
        padding: open ? "0 8px" : 0,
        marginBottom: 4, flexShrink: 0,
      }}>
        <button
          ref={langBtnRef}
          className="nav-btn"
          onClick={() => setShowLang(v => !v)}
          style={{
            width: open ? "100%" : 44, height: 40,
            display: "flex", alignItems: "center",
            justifyContent: open ? "flex-start" : "center",
            gap: 10, padding: open ? "0 12px" : 0,
            background: showLang ? "rgba(249,115,22,0.08)" : "transparent",
            border: showLang ? "1px solid rgba(249,115,22,0.3)" : "1px solid transparent",
            borderRadius: 10,
            color: showLang ? T.accent : "rgba(0,0,0,0.35)",
            cursor: "pointer", transition: "all 0.2s", flexShrink: 0,
          }}>
          <LanguageIcon size={18} color="currentColor" />
          {open
            ? <span style={{ fontSize: 11, letterSpacing: 1, fontFamily: T.font }}>{t("nav_language")}</span>
            : <span style={{ fontSize: 8, fontWeight: 700, fontFamily: T.mono, letterSpacing: 0.5 }}>{activeLangLabel}</span>
          }
        </button>
        {showLang && (
          <div ref={langMenuRef} style={{
            position: "fixed",
            top: langMenuPos.top,
            left: langMenuPos.left,
            background: "rgba(10,18,30,0.97)",
            border: "1px solid rgba(255,255,255,0.12)",
            borderRadius: 12, padding: 8, zIndex: 9999,
            display: "flex", flexDirection: "column", gap: 2, minWidth: 160,
            backdropFilter: "blur(14px)", animation: "fadeUp 0.15s ease",
            boxShadow: "0 12px 36px rgba(0,0,0,0.35)",
          }}>
            <div style={{ fontSize: 8, color: "rgba(255,255,255,0.3)", letterSpacing: 2, padding: "4px 12px 8px", borderBottom: "1px solid rgba(255,255,255,0.07)", marginBottom: 2 }}>
              SELECT LANGUAGE
            </div>
            {LANGS.map(l => (
              <button key={l.key} onClick={() => { setLanguage(l.key); setShowLang(false); }} style={{
                padding: "8px 12px",
                background: language === l.key ? "rgba(249,115,22,0.15)" : "transparent",
                border: "none", borderRadius: 6, cursor: "pointer", textAlign: "left",
                color: language === l.key ? "#F97316" : "rgba(255,255,255,0.55)",
                fontSize: 12, fontFamily: T.font,
                transition: "all 0.15s",
              }}>{l.name}</button>
            ))}
          </div>
        )}
      </div>

      {/* Divider below language */}
      <div style={{
        width: open ? "calc(100% - 24px)" : 28, height: 1,
        background: "rgba(0,0,0,0.08)",
        margin: open ? "2px 12px 6px" : "2px 0 6px",
        borderRadius: 1, flexShrink: 0,
      }} />

      {/* ── CORE section ── */}
      {open && <div style={{ fontSize: 8, color: T.muted, letterSpacing: 2.5, padding: "0 20px 4px", flexShrink: 0 }}>{t("nav_sec_core")}</div>}
      {NAV.filter(i => i.section === "core").map(item => (
        <div key={item.route} style={{ position: "relative", width: open ? "100%" : "auto", padding: open ? "0 8px" : 0 }}
          onMouseEnter={() => !open && setHoveredRoute(item.route)}
          onMouseLeave={() => !open && setHoveredRoute(null)}>
          <button className="nav-btn" onClick={() => onNavigate(item.route)} style={navItemStyle(route === item.route)}>
            <span style={{ flexShrink: 0 }}>{item.icon}</span>
            {open && <span style={{ fontSize: 12, fontWeight: route === item.route ? 600 : 400, letterSpacing: 0.3, whiteSpace: "nowrap" }}>{t(NAV_KEY[item.route]) || item.label}</span>}
          </button>
          {!open && hoveredRoute === item.route && (
            <div className="nav-tooltip">
              <div style={{ fontWeight: 600, fontSize: 12 }}>{t(NAV_KEY[item.route]) || item.label}</div>
              <div style={{ fontSize: 10, color: "rgba(255,255,255,0.55)", marginTop: 2 }}>{item.desc}</div>
            </div>
          )}
        </div>
      ))}

      {/* Section divider */}
      <div style={{ width: open ? "calc(100% - 24px)" : 28, height: 1, background: "rgba(0,0,0,0.08)", margin: open ? "4px 12px" : "4px 0", borderRadius: 1, flexShrink: 0 }} />

      {/* ── WELLNESS section ── */}
      {open && <div style={{ fontSize: 8, color: T.muted, letterSpacing: 2.5, padding: "0 20px 4px", flexShrink: 0 }}>{t("nav_sec_wellness")}</div>}
      {NAV.filter(i => i.section === "wellness").map(item => (
        <div key={item.route} style={{ position: "relative", width: open ? "100%" : "auto", padding: open ? "0 8px" : 0 }}
          onMouseEnter={() => !open && setHoveredRoute(item.route)}
          onMouseLeave={() => !open && setHoveredRoute(null)}>
          <button className="nav-btn" onClick={() => onNavigate(item.route)} style={navItemStyle(route === item.route)}>
            <span style={{ flexShrink: 0 }}>{item.icon}</span>
            {open && <span style={{ fontSize: 12, fontWeight: route === item.route ? 600 : 400, letterSpacing: 0.3, whiteSpace: "nowrap" }}>{t(NAV_KEY[item.route]) || item.label}</span>}
          </button>
          {!open && hoveredRoute === item.route && (
            <div className="nav-tooltip">
              <div style={{ fontWeight: 600, fontSize: 12 }}>{t(NAV_KEY[item.route]) || item.label}</div>
              <div style={{ fontSize: 10, color: "rgba(255,255,255,0.55)", marginTop: 2 }}>{item.desc}</div>
            </div>
          )}
        </div>
      ))}

      {/* Section divider */}
      <div style={{ width: open ? "calc(100% - 24px)" : 28, height: 1, background: "rgba(0,0,0,0.08)", margin: open ? "4px 12px" : "4px 0", borderRadius: 1, flexShrink: 0 }} />

      {/* ── TRACKING section ── */}
      {open && <div style={{ fontSize: 8, color: T.muted, letterSpacing: 2.5, padding: "0 20px 4px", flexShrink: 0 }}>{t("nav_sec_track")}</div>}
      {NAV.filter(i => i.section === "track").map(item => (
        <div key={item.route} style={{ position: "relative", width: open ? "100%" : "auto", padding: open ? "0 8px" : 0 }}
          onMouseEnter={() => !open && setHoveredRoute(item.route)}
          onMouseLeave={() => !open && setHoveredRoute(null)}>
          <button className="nav-btn" onClick={() => onNavigate(item.route)} style={navItemStyle(route === item.route)}>
            <span style={{ flexShrink: 0 }}>{item.icon}</span>
            {open && <span style={{ fontSize: 12, fontWeight: route === item.route ? 600 : 400, letterSpacing: 0.3, whiteSpace: "nowrap" }}>{t(NAV_KEY[item.route]) || item.label}</span>}
          </button>
          {!open && hoveredRoute === item.route && (
            <div className="nav-tooltip">
              <div style={{ fontWeight: 600, fontSize: 12 }}>{t(NAV_KEY[item.route]) || item.label}</div>
              <div style={{ fontSize: 10, color: "rgba(255,255,255,0.55)", marginTop: 2 }}>{item.desc}</div>
            </div>
          )}
        </div>
      ))}

      <div style={{ flex: 1 }} />

      {/* User name */}
      <div style={{
        fontSize: 9, color: T.muted, letterSpacing: 1,
        textAlign: open ? "left" : "center",
        maxWidth: open ? "100%" : 48,
        overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
        marginBottom: 4, padding: open ? "0 20px" : 0,
        flexShrink: 0,
      }}>
        {user?.display_name?.split(" ")[0] || user?.email?.split("@")[0] || "You"}
      </div>

      {/* Logout */}
      <div style={{ position: "relative", width: open ? "100%" : "auto", padding: open ? "0 8px" : 0, flexShrink: 0 }}
        onMouseEnter={() => !open && setHoveredRoute("__logout")}
        onMouseLeave={() => !open && setHoveredRoute(null)}>
        <button className="nav-btn" onClick={onLogout} style={{
          width: open ? "100%" : 44, height: 40,
          display: "flex", alignItems: "center",
          justifyContent: open ? "flex-start" : "center",
          gap: 10, padding: open ? "0 12px" : 0,
          background: "transparent", border: "1px solid transparent", borderRadius: 10,
          color: "rgba(0,0,0,0.35)", cursor: "pointer", transition: "all 0.2s",
        }}>
          <LogoutIcon size={18} color="currentColor" />
          {open && <span style={{ fontSize: 12, letterSpacing: 0.3, fontFamily: T.font }}>Sign Out</span>}
        </button>
        {!open && hoveredRoute === "__logout" && (
          <div className="nav-tooltip" style={{ color: "#ef4444" }}>
            <div style={{ fontWeight: 600, fontSize: 12, color: "#ef4444" }}>Sign Out</div>
            <div style={{ fontSize: 10, color: "rgba(239,68,68,0.55)", marginTop: 2 }}>Log out of NeoPulse</div>
          </div>
        )}
      </div>
    </nav>
  );
}

// ── Page Navigation Bar (prev / breadcrumb / next) ────────────────────
const PAGE_NAV_KEY = {
  "/":          "nav_orbit",
  "/mindguide": "nav_mindguide",
  "/emotion":   "nav_mindscan",
  "/circles":   "nav_circles",
  "/breathing": "nav_breathe",
  "/drugs":     "nav_drugs",
  "/timeline":  "nav_timeline",
  "/activity":  "nav_activity",
  "/journal":   "nav_journal",
  "/meds":      "nav_meds",
  "/reports":   "nav_reports",
};
function PageNavBar({ route, onNavigate, t }) {
  const idx = ROUTE_ORDER.indexOf(route);
  const prevRoute = idx > 0 ? ROUTE_ORDER[idx - 1] : null;
  const nextRoute = idx >= 0 && idx < ROUTE_ORDER.length - 1 ? ROUTE_ORDER[idx + 1] : null;
  const current = NAV.find(n => n.route === route);
  const prevItem = NAV.find(n => n.route === prevRoute);
  const nextItem = NAV.find(n => n.route === nextRoute);
  const tLabel = (item) => item ? (t(PAGE_NAV_KEY[item.route]) || item.label) : "";

  return (
    <div style={{
      display: "flex", alignItems: "center", justifyContent: "space-between",
      padding: "8px 20px",
      background: "rgba(255,255,255,0.85)",
      borderBottom: "1px solid rgba(0,0,0,0.06)",
      backdropFilter: "blur(12px)",
      position: "sticky", top: 0, zIndex: 90,
      fontFamily: T.font,
    }}>
      {/* Back / Prev */}
      {prevItem ? (
        <button onClick={() => onNavigate(prevRoute)} style={{
          display: "flex", alignItems: "center", gap: 5,
          padding: "5px 12px", background: "transparent",
          border: "1px solid rgba(0,0,0,0.09)", borderRadius: 20,
          cursor: "pointer", color: "rgba(0,0,0,0.5)",
          fontSize: 11, letterSpacing: 0.5,
          transition: "all 0.15s",
        }}
          onMouseEnter={e => { e.currentTarget.style.background = "rgba(249,115,22,0.06)"; e.currentTarget.style.borderColor = "rgba(249,115,22,0.25)"; e.currentTarget.style.color = T.accent; }}
          onMouseLeave={e => { e.currentTarget.style.background = "transparent"; e.currentTarget.style.borderColor = "rgba(0,0,0,0.09)"; e.currentTarget.style.color = "rgba(0,0,0,0.5)"; }}
        >
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="15 18 9 12 15 6"/>
          </svg>
          {tLabel(prevItem)}
        </button>
      ) : <div style={{ width: 80 }} />}

      {/* Current page */}
      <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
        <span style={{ color: T.accent, fontSize: 14 }}>{current?.icon || "⬡"}</span>
        <span style={{ fontSize: 12, fontWeight: 600, color: T.txt, letterSpacing: 0.3 }}>{tLabel(current) || "Home"}</span>
        <span style={{ fontSize: 9, color: T.muted, letterSpacing: 1.5, background: "rgba(249,115,22,0.07)", padding: "2px 8px", borderRadius: 10 }}>
          {idx + 1}/{ROUTE_ORDER.length}
        </span>
      </div>

      {/* Next */}
      {nextItem ? (
        <button onClick={() => onNavigate(nextRoute)} style={{
          display: "flex", alignItems: "center", gap: 5,
          padding: "5px 12px", background: "transparent",
          border: "1px solid rgba(0,0,0,0.09)", borderRadius: 20,
          cursor: "pointer", color: "rgba(0,0,0,0.5)",
          fontSize: 11, letterSpacing: 0.5,
          transition: "all 0.15s",
        }}
          onMouseEnter={e => { e.currentTarget.style.background = "rgba(249,115,22,0.06)"; e.currentTarget.style.borderColor = "rgba(249,115,22,0.25)"; e.currentTarget.style.color = T.accent; }}
          onMouseLeave={e => { e.currentTarget.style.background = "transparent"; e.currentTarget.style.borderColor = "rgba(0,0,0,0.09)"; e.currentTarget.style.color = "rgba(0,0,0,0.5)"; }}
        >
          {tLabel(nextItem)}
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="9 18 15 12 9 6"/>
          </svg>
        </button>
      ) : <div style={{ width: 80 }} />}
    </div>
  );
}

// ── Action Card (glass, hover lift) ───────────────────────────────────
function ActionCard({ icon, label, sub, color = T.accent, onClick }) {
  const [hov, setHov] = useState(false);
  return (
    <button onClick={onClick}
      onMouseEnter={() => setHov(true)} onMouseLeave={() => setHov(false)}
      style={{
        background: hov ? "#FFFBF5" : T.surface,
        border: `1px solid ${hov ? color + "55" : T.border}`,
        borderRadius: 14, padding: "18px 16px",
        display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 8,
        cursor: "pointer", textAlign: "left", width: "100%",
        transform: hov ? "translateY(-2px)" : "none",
        boxShadow: hov ? `0 8px 32px rgba(249,115,22,0.1)` : "none",
        transition: "all 0.15s ease",
      }}>
      <div style={{ fontSize: 24, color }}>{icon}</div>
      <div>
        <div style={{ fontSize: 13, fontWeight: 600, color: T.txt, fontFamily: T.font }}>{label}</div>
        <div style={{ fontSize: 9, color: T.muted, letterSpacing: 1.5, marginTop: 2 }}>{sub.toUpperCase()}</div>
      </div>
    </button>
  );
}

// ── Dashboard hub ──────────────────────────────────────────────────────
function Dashboard({ onNavigate, user, t }) {
  const greeting = () => {
    const h = new Date().getHours();
    if (h < 12) return t("greeting_morning");
    if (h < 18) return t("greeting_afternoon");
    return t("greeting_evening");
  };

  const cards = [
    { icon: "◎", label: t("card_emotion"), sub: t("card_emotion_sub"), route: "/emotion", color: T.cyan },
    { icon: "◌", label: t("card_breathe"), sub: t("card_breathe_sub"), route: "/breathing", color: "#a78bfa" },
    { icon: "━", label: t("card_timeline"), sub: t("card_timeline_sub"), route: "/timeline", color: T.accent },
    { icon: "⬟", label: t("card_drugs"), sub: t("card_drugs_sub"), route: "/drugs", color: T.rose },
    { icon: "◆", label: t("card_activity"), sub: t("card_activity_sub"), route: "/activity", color: T.cyan },
    { icon: "✍", label: t("card_journal"), sub: t("card_journal_sub"), route: "/journal", color: "#fbbf24" },
    { icon: "●", label: t("card_meds"), sub: t("card_meds_sub"), route: "/meds", color: T.success },
    { icon: "⬡", label: t("card_rag"), sub: t("card_rag_sub"), route: "/rag", color: "#7ecec4" },
    { icon: "📋", label: "Wellness Reports", sub: "AI-assisted PDF export", route: "/reports", color: "#a78bfa" },
  ];

  return (
    <div style={{ padding: "36px 32px", fontFamily: T.font }}>
      <style>{FONTS}</style>
      <div style={{ marginBottom: 32 }}>
        <div style={{ fontSize: 28, fontWeight: 700, color: T.txt, letterSpacing: -0.5, fontFamily: "'Fraunces', Georgia, serif" }}>
          {greeting()}, {user?.display_name?.split(" ")[0] || "there"} 👋
        </div>
        <div style={{ fontSize: 12, color: T.muted, marginTop: 4 }}>
          {t("subtitle")}
        </div>
      </div>

      {/* Quick stats strip */}
      <div style={{ display: "flex", gap: 12, marginBottom: 32 }}>
        {[
          { label: t("stats_models"), value: "3", color: T.success },
          { label: t("stats_gpu"), value: "ON", color: T.cyan },
          { label: t("stats_privacy"), value: "E2E", color: T.accent },
        ].map(s => (
          <Glass key={s.label} style={{ padding: "12px 18px", flex: 1 }}>
            <div style={{ fontSize: 22, fontWeight: 700, color: s.color, fontFamily: "'JetBrains Mono', monospace" }}>{s.value}</div>
            <div style={{ fontSize: 9, color: T.muted, letterSpacing: 1.5, marginTop: 2 }}>
              {s.label.toUpperCase()}
            </div>
          </Glass>
        ))}
      </div>

      {/* Action Cards Grid */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 14 }}>
        {cards.map(c => (
          <ActionCard key={c.route} icon={c.icon} label={c.label} sub={c.sub}
            color={c.color} onClick={() => onNavigate(c.route)} />
        ))}
      </div>
    </div>
  );
}

// ── Placeholder ────────────────────────────────────────────────────────
function Placeholder({ title }) {
  return (
    <div style={{
      display: "flex", alignItems: "center", justifyContent: "center",
      height: "100vh", color: T.muted, fontFamily: T.font, fontSize: 10, letterSpacing: 4
    }}>
      {title.toUpperCase()} — COMING SOON
    </div>
  );
}

// ── App ────────────────────────────────────────────────────────────────
export default function App() {
  const { token, user, loading, login, register, logout } = useAuth();
  const [showLanding, setShowLanding] = useState(true);
  const [showCTA, setShowCTA] = useState(false);
  const [route, setRoute] = useState("/");
  const [emotionState, setEmotionState] = useState({ emotion: "calm", stressScore: 0.3 });
  const [showBreath, setShowBreath] = useState(false);
  const [appLanguage, setAppLanguage] = useState("english");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [healthScores, setHealthScores] = useState({ mental: 50, physical: 50, medication: 50, social: 50 });

  // ── Fetch live health scores ──────────────────────────────────────────
  useEffect(() => {
    if (!token) return;
    const headers = { Authorization: `Bearer ${token}` };
    const toScore = (val, max) => Math.max(10, Math.min(100, Math.round((val / max) * 100)));
    Promise.allSettled([
      fetch(`${API}/journal/stats`, { headers }).then(r => r.ok ? r.json() : null),
      fetch(`${API}/medication/adherence?days=30`, { headers }).then(r => r.ok ? r.json() : null),
      fetch(`${API}/circles/stats`).then(r => r.ok ? r.json() : null),
      fetch(`${API}/activity/feed?limit=20`, { headers }).then(r => r.ok ? r.json() : null),
    ]).then(([jR, mR, cR, aR]) => {
      setHealthScores(prev => {
        const next = { ...prev };
        // Mental: avg_sentiment (-1..1) → 0-85, streak bonus up to 15
        if (jR.status === "fulfilled" && jR.value) {
          const s = jR.value;
          const sentScore = Math.round(((s.avg_sentiment || 0) + 1) / 2 * 85);
          const streakBonus = Math.min(15, (s.current_streak || 0) * 2);
          next.mental = Math.max(10, Math.min(100, sentScore + streakBonus));
        }
        // Medication: already 0-100 adherence pct
        if (mR.status === "fulfilled" && mR.value) {
          next.medication = Math.max(10, Math.min(100, mR.value.overall_pct ?? 50));
        }
        // Social: avg_streak (0-30) → 0-80, posts bonus up to 20
        if (cR.status === "fulfilled" && cR.value) {
          const cs = cR.value;
          const ss = Math.round(Math.min((cs.avg_streak || 0) / 30, 1) * 80);
          const pb = Math.min(20, cs.total_posts || 0);
          next.social = Math.max(10, Math.min(100, ss + pb || 45));
        }
        // Physical: total activities (0-20 = 0-100)
        if (aR.status === "fulfilled" && aR.value) {
          next.physical = toScore(aR.value.total || 0, 20);
        }
        return next;
      });
    });
  }, [token]);

  const t = useCallback((key) => getTranslation(appLanguage, key), [appLanguage]);

  const handleEmotionUpdate = useCallback((data) => {
    setEmotionState({ emotion: data.emotion, stressScore: data.stress_score });
    if (data.stress_score > 0.75 && !showBreath) setShowBreath(true);
  }, [showBreath]);

  if (loading) return (
    <div style={{
      minHeight: "100vh", background: T.bg, display: "flex",
      alignItems: "center", justifyContent: "center", color: T.muted,
      fontFamily: T.font, fontSize: 9, letterSpacing: 4
    }}>
      <style>{FONTS}</style>LOADING...
    </div>
  );

  if (!token) {
    if (showLanding) return <LandingPage onEnterApp={() => { setShowLanding(false); setShowCTA(true); }} />;
    if (showCTA) return <CTAPage onGetStarted={() => setShowCTA(false)} onBack={() => { setShowCTA(false); setShowLanding(true); }} />;
    return <AuthScreen onLogin={login} onRegister={register} t={t} appLanguage={appLanguage} setAppLanguage={setAppLanguage} />;
  }

  const renderPage = () => {
    switch (route) {
      case "/": return <HealthOrbit onNavigate={setRoute} scores={healthScores} riskScore={emotionState.stressScore * 100 || 30} />
      case "/dashboard": return <Dashboard onNavigate={setRoute} user={user} t={t} />;
      case "/emotion": return <EmotionDetector token={token} userId={user?.id} onEmotionUpdate={handleEmotionUpdate} />;
      case "/breathing": return <BreathingExercise emotion={emotionState.emotion} stressScore={emotionState.stressScore}
        onComplete={() => { setShowBreath(false); setRoute("/"); }} />;
      case "/drugs": return <DrugInteractionGraph token={token} />;
      case "/timeline": return <HealthTimeline token={token} />;
      case "/activity": return <ActivityDashboard token={token} />;
      case "/journal": return <JournalPage token={token} />;
      case "/circles": return <CirclesFeed token={token} onNavigate={setRoute} />;
      case "/meds": return <MedicationPage token={token} />;
      case "/rag":
      case "/mindguide": return <HealthAdvisor token={token} language={appLanguage} />;
      case "/reports": return <WellnessReport token={token} />;
      default: return <Placeholder title="Page not found" />;
    }
  };

  return (
    <div style={{ display: "flex", minHeight: "100vh", background: T.bg }}>
      <style>{`* { box-sizing:border-box; margin:0; padding:0; } body { overflow:hidden; } ${FONTS}`}</style>

      <Sidebar route={route} onNavigate={setRoute} onLogout={logout} user={user} t={t} language={appLanguage} setLanguage={setAppLanguage} open={sidebarOpen} onToggle={() => setSidebarOpen(v => !v)} />

      <main style={{ flex: 1, marginLeft: sidebarOpen ? 220 : 64, height: "100vh", overflow: "auto", transition: "margin-left 0.25s ease" }}>
        <PageNavBar route={route} onNavigate={setRoute} t={t} />
        <ErrorBoundary key={route}>
          {renderPage()}
        </ErrorBoundary>
      </main>

      {/* Stress Banner */}
      {showBreath && route !== "/breathing" && (
        <div style={{
          position: "fixed", bottom: 24, right: 24,
          background: "rgba(239,68,68,0.1)", border: "1px solid rgba(239,68,68,0.3)",
          borderRadius: 14, padding: "14px 18px", fontFamily: T.font,
          zIndex: 200, maxWidth: 260, animation: "fadeUp 0.4s ease",
        }}>
          <div style={{ fontSize: 9, color: T.danger, letterSpacing: 2, marginBottom: 6 }}>● HIGH STRESS DETECTED</div>
          <div style={{ fontSize: 10, color: T.muted, marginBottom: 12, lineHeight: 1.5 }}>
            Your stress index is elevated. Try a breathing session?
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button onClick={() => { setRoute("/breathing"); setShowBreath(false); }} style={{
              flex: 1, padding: "7px 0",
              background: "rgba(239,68,68,0.15)", border: "1px solid rgba(239,68,68,0.3)",
              borderRadius: 8, color: T.danger, fontFamily: T.font,
              fontSize: 9, letterSpacing: 2, cursor: "pointer",
            }}>BREATHE NOW</button>
            <button onClick={() => setShowBreath(false)} style={{
              padding: "7px 12px", background: "none",
              border: `1px solid ${T.border}`, borderRadius: 8,
              color: T.muted, fontFamily: T.font, fontSize: 9, cursor: "pointer",
            }}>✕</button>
          </div>
        </div>
      )}
    </div>
  );
}
