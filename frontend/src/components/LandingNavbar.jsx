import { useState, useEffect } from "react";

const CAROUSEL_ITEMS = [
  { id: "fitness",     label: "FITNESS" },
  { id: "medicines",   label: "MEDICINES" },
  { id: "mood",        label: "MOOD" },
  { id: "consistency", label: "CONSISTENCY" },
];

export default function LandingNavbar({ activeCarouselItem, onCarouselSwitch, onEnterApp }) {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 20);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <nav style={{
      position: "fixed", top: 0, left: 0, right: 0, zIndex: 1000,
      padding: "0 40px",
      height: 60,
      background: scrolled
        ? "rgba(250,250,249,0.94)"
        : "rgba(250,250,249,0.0)",
      backdropFilter: scrolled ? "blur(20px)" : "none",
      borderBottom: scrolled ? "1px solid rgba(0,0,0,0.06)" : "none",
      display: "flex", alignItems: "center", justifyContent: "space-between",
      transition: "background 0.35s ease, backdrop-filter 0.35s ease, border 0.35s ease",
      fontFamily: "'Inter', sans-serif",
    }}>
      {/* Logo */}
      <div style={{
        display: "flex", alignItems: "center", gap: 10, cursor: "pointer",
      }} onClick={() => onCarouselSwitch?.(null)}>
        <div style={{
          width: 30, height: 30, borderRadius: "50%",
          background: "linear-gradient(135deg, #F97316, #EA580C)",
          display: "flex", alignItems: "center", justifyContent: "center",
          boxShadow: "0 2px 12px rgba(249,115,22,0.35)",
        }}>
          <span style={{ color: "#fff", fontSize: 14, fontWeight: 700 }}>N</span>
        </div>
        <span style={{
          fontSize: 17, fontWeight: 700, letterSpacing: 0.5, color: "#0A0A0A",
          fontFamily: "'Fraunces', Georgia, serif",
        }}>NeoPulse</span>
      </div>

      {/* Image switcher buttons */}
      <div style={{ display: "flex", alignItems: "center", gap: 2 }}>
        {CAROUSEL_ITEMS.map(item => {
          const isActive = activeCarouselItem === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onCarouselSwitch?.(item.id)}
              style={{
                background: isActive ? "rgba(249,115,22,0.08)" : "none",
                border: "none",
                cursor: "pointer",
                padding: "7px 16px",
                borderRadius: 20,
                fontSize: 10,
                letterSpacing: 2,
                fontWeight: isActive ? 700 : 500,
                fontFamily: "'Inter', sans-serif",
                color: isActive ? "#F97316" : "#777",
                transition: "color 0.2s, background 0.2s, font-weight 0.2s",
              }}
              onMouseEnter={e => {
                if (!isActive) e.currentTarget.style.color = "#EA580C";
              }}
              onMouseLeave={e => {
                if (!isActive) e.currentTarget.style.color = "#777";
              }}
            >
              {item.label}
            </button>
          );
        })}
      </div>

      {/* CTA */}
      <button
        onClick={onEnterApp}
        style={{
          padding: "9px 22px",
          background: "linear-gradient(135deg, #F97316, #EA580C)",
          border: "none", borderRadius: 30,
          color: "#fff", fontFamily: "'Inter', sans-serif",
          fontSize: 11, letterSpacing: 2, fontWeight: 700,
          cursor: "pointer",
          boxShadow: "0 4px 20px rgba(249,115,22,0.38)",
          transition: "transform 0.15s, box-shadow 0.15s",
        }}
        onMouseEnter={e => {
          e.currentTarget.style.transform = "translateY(-1px)";
          e.currentTarget.style.boxShadow = "0 6px 28px rgba(249,115,22,0.55)";
        }}
        onMouseLeave={e => {
          e.currentTarget.style.transform = "none";
          e.currentTarget.style.boxShadow = "0 4px 20px rgba(249,115,22,0.38)";
        }}
      >
        ENTER APP →
      </button>
    </nav>
  );
}