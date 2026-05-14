import { useState } from "react";

const LINKS = {
  Platform: ["Features", "Pricing", "Changelog", "Roadmap"],
  Health:   ["AI Models", "Privacy Policy", "Data Security", "HIPAA"],
  Docs:     ["Quick Start", "API Reference", "GitHub", "Community"],
  Company:  ["About", "Careers", "Press", "Contact"],
};

export default function LandingFooter({ onEnterApp }) {
  return (
    <footer style={{
      background: "#0A0A0A",
      color: "#aaa",
      fontFamily: "'Inter', sans-serif",
      padding: "64px 80px 40px",
      borderTop: "1px solid rgba(255,255,255,0.06)",
    }}>
      {/* Top row: logo + tagline + cta */}
      <div style={{
        display: "flex", justifyContent: "space-between", alignItems: "flex-start",
        marginBottom: 56,
        flexWrap: "wrap", gap: 32,
      }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
            <div style={{
              width: 36, height: 36, borderRadius: "50%",
              background: "linear-gradient(135deg, #F97316, #EA580C)",
              display: "flex", alignItems: "center", justifyContent: "center",
              boxShadow: "0 0 20px rgba(249,115,22,0.4)",
            }}>
              <span style={{ color: "#fff", fontSize: 16, fontWeight: 700 }}>N</span>
            </div>
            <span style={{
              fontSize: 22, fontWeight: 800, color: "#fff", letterSpacing: -0.5,
              fontFamily: "'Fraunces', Georgia, serif",
            }}>NeoPulse</span>
          </div>
          <p style={{ fontSize: 13, color: "#666", maxWidth: 280, lineHeight: 1.7 }}>
            Your intelligent health companion. Private, powerful, and beautifully designed.
          </p>
        </div>
        <button
          onClick={onEnterApp}
          style={{
            padding: "12px 32px",
            background: "linear-gradient(135deg, #F97316, #EA580C)",
            border: "none", borderRadius: 30, color: "#fff",
            fontFamily: "'Barlow Condensed', sans-serif",
            fontSize: 12, letterSpacing: 2, fontWeight: 700,
            cursor: "pointer",
            boxShadow: "0 4px 24px rgba(249,115,22,0.35)",
            transition: "transform 0.15s, box-shadow 0.15s",
          }}
          onMouseEnter={e => {
            e.currentTarget.style.transform = "translateY(-2px)";
            e.currentTarget.style.boxShadow = "0 8px 32px rgba(249,115,22,0.55)";
          }}
          onMouseLeave={e => {
            e.currentTarget.style.transform = "none";
            e.currentTarget.style.boxShadow = "0 4px 24px rgba(249,115,22,0.35)";
          }}
        >
          LAUNCH APP →
        </button>
      </div>

      {/* Link columns */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(4, 1fr)",
        gap: 32,
        marginBottom: 56,
        borderTop: "1px solid rgba(255,255,255,0.06)",
        paddingTop: 40,
      }}>
        {Object.entries(LINKS).map(([heading, links]) => (
          <div key={heading}>
            <div style={{
              fontSize: 9, letterSpacing: 3, color: "#F97316",
              fontFamily: "'Barlow Condensed', sans-serif", fontWeight: 700,
              marginBottom: 18,
            }}>
              {heading.toUpperCase()}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {links.map(link => (
                <FooterLink key={link} text={link} />
              ))}
            </div>
          </div>
        ))}
      </div>

      {/* Bottom bar */}
      <div style={{
        borderTop: "1px solid rgba(255,255,255,0.06)",
        paddingTop: 24,
        display: "flex", justifyContent: "space-between",
        alignItems: "center", flexWrap: "wrap", gap: 12,
      }}>
        <span style={{ fontSize: 11, color: "#444" }}>
          © 2025 NeoPulse. Built with ♥ for your wellbeing.
        </span>
        <div style={{ display: "flex", gap: 20 }}>
          {["Privacy", "Terms", "Cookies"].map(item => (
            <FooterLink key={item} text={item} small />
          ))}
        </div>
      </div>
    </footer>
  );
}

function FooterLink({ text, small }) {
  const [hov, setHov] = useState(false);

  return (
    <a
      href="#"
      onClick={e => e.preventDefault()}
      onMouseEnter={() => setHov(true)}
      onMouseLeave={() => setHov(false)}
      style={{
        fontSize: small ? 10 : 12, color: hov ? "#F97316" : "#555",
        textDecoration: "none", letterSpacing: 0.3,
        transition: "color 0.2s",
        fontFamily: "'Inter', sans-serif",
      }}
    >
      {text}
    </a>
  );
}

