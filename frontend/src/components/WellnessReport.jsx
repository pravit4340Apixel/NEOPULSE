import { useMemo, useState } from "react";
import jsPDF from "jspdf";

const API = import.meta?.env?.VITE_API_URL ?? "";

const T = {
  bg: "#FAFAF9",
  surface: "#FFFFFF",
  border: "rgba(0,0,0,0.08)",
  txt: "#0A0A0A",
  muted: "rgba(0,0,0,0.5)",
  accent: "#F97316",
  cyan: "#0891b2",
  danger: "#dc2626",
  success: "#16a34a",
  warn: "#ca8a04",
  font: "'Inter', sans-serif",
};

function Glass({ children, style = {} }) {
  return (
    <div
      style={{
        background: T.surface,
        border: `1px solid ${T.border}`,
        borderRadius: 14,
        boxShadow: "0 2px 20px rgba(0,0,0,0.05)",
        ...style,
      }}
    >
      {children}
    </div>
  );
}

function Pill({ label, tone = "ok" }) {
  const color = tone === "ok" ? T.success : tone === "warn" ? T.warn : T.danger;
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 6,
        padding: "4px 10px",
        borderRadius: 999,
        fontSize: 10,
        color,
        background: `${color}16`,
        border: `1px solid ${color}44`,
        letterSpacing: 1,
      }}
    >
      <span style={{ width: 6, height: 6, borderRadius: "50%", background: color }} />
      {label}
    </span>
  );
}

function Spinner() {
  return (
    <span
      style={{
        width: 14,
        height: 14,
        borderRadius: "50%",
        border: `2px solid ${T.accent}44`,
        borderTopColor: T.accent,
        display: "inline-block",
        animation: "spin 0.8s linear infinite",
      }}
    />
  );
}

function makeDemoPdf(title, subtitle, filename) {
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const date = new Date().toLocaleString();

  doc.setFillColor(15, 20, 30);
  doc.rect(0, 0, 210, 30, "F");
  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(18);
  doc.text("NeoPulse", 12, 16);

  doc.setTextColor(0, 0, 0);
  doc.setFontSize(15);
  doc.text(title, 12, 42);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(10);
  doc.text(subtitle, 12, 49);
  doc.text(`Generated: ${date}`, 12, 56);

  const body = [
    "This is a local demo report generated in-browser.",
    "Backend report generation was unavailable, so fallback mode was used.",
    "For production reports, use /reports/weekly and /reports/doctor endpoints.",
  ];

  let y = 72;
  body.forEach((line) => {
    doc.text(line, 12, y);
    y += 8;
  });

  doc.setTextColor(90, 90, 90);
  doc.setFontSize(9);
  doc.text("Not medical advice. Generated for demo/testing only.", 12, 286);

  doc.save(filename);
}

function ReportCard({ title, subtitle, bullets, tone, loading, done, error, onRun }) {
  return (
    <Glass style={{ padding: 22 }}>
      <div style={{ fontSize: 16, fontWeight: 700, color: T.txt, marginBottom: 5 }}>{title}</div>
      <div style={{ fontSize: 11, color: tone, letterSpacing: 1.2, marginBottom: 16 }}>{subtitle}</div>

      <div style={{ marginBottom: 16 }}>
        {bullets.map((b) => (
          <div key={b} style={{ fontSize: 12, color: T.muted, marginBottom: 7, lineHeight: 1.5 }}>
            - {b}
          </div>
        ))}
      </div>

      {error && (
        <div style={{ marginBottom: 12, fontSize: 11, color: T.danger, background: `${T.danger}12`, border: `1px solid ${T.danger}33`, borderRadius: 8, padding: "8px 10px" }}>
          {error}
        </div>
      )}

      {done && !error && (
        <div style={{ marginBottom: 12, fontSize: 11, color: T.success, background: `${T.success}12`, border: `1px solid ${T.success}33`, borderRadius: 8, padding: "8px 10px" }}>
          Report downloaded successfully.
        </div>
      )}

      <button
        onClick={onRun}
        disabled={loading}
        style={{
          width: "100%",
          borderRadius: 10,
          border: `1px solid ${tone}66`,
          background: `${tone}14`,
          color: tone,
          padding: "11px 12px",
          cursor: loading ? "wait" : "pointer",
          letterSpacing: 1,
          fontSize: 11,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          gap: 8,
        }}
      >
        {loading ? (
          <>
            <Spinner />
            GENERATING...
          </>
        ) : (
          "GENERATE AND DOWNLOAD"
        )}
      </button>
    </Glass>
  );
}

export default function WellnessReport({ token }) {
  const [weeklyLoading, setWeeklyLoading] = useState(false);
  const [weeklyDone, setWeeklyDone] = useState(false);
  const [weeklyError, setWeeklyError] = useState(null);

  const [doctorLoading, setDoctorLoading] = useState(false);
  const [doctorDone, setDoctorDone] = useState(false);
  const [doctorError, setDoctorError] = useState(null);

  const commonHeaders = useMemo(
    () => ({ Authorization: `Bearer ${token}` }),
    [token]
  );

  const triggerDownload = (blob, name) => {
    const href = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = href;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(href);
  };

  const runBackendReport = async (type, setLoading, setDone, setError) => {
    setLoading(true);
    setDone(false);
    setError(null);
    try {
      if (!token) throw new Error("You are not authenticated. Please sign in again.");

      const route = type === "weekly" ? "/reports/weekly" : "/reports/doctor";
      const r = await fetch(`${API}${route}?lang=english`, { headers: commonHeaders });

      if (!r.ok) {
        let msg = `Report API failed (${r.status})`;
        try {
          const data = await r.json();
          if (data?.detail) msg = data.detail;
        } catch {
          const txt = await r.text().catch(() => "");
          if (txt) msg = txt;
        }
        throw new Error(msg);
      }

      const ctype = r.headers.get("content-type") || "";
      if (!ctype.toLowerCase().includes("application/pdf")) {
        const body = await r.text().catch(() => "");
        throw new Error(body || "Report API returned a non-PDF response.");
      }

      const blob = await r.blob();
      if (!blob.size) throw new Error("Report API returned an empty PDF.");

      const cd = r.headers.get("content-disposition") || "";
      const fileFromHeader = /filename=\"?([^\";]+)\"?/i.exec(cd)?.[1];
      const file = type === "weekly"
        ? (fileFromHeader || `neopulse_weekly_${new Date().toISOString().slice(0, 10)}.pdf`)
        : (fileFromHeader || `neopulse_clinical_${new Date().toISOString().slice(0, 10)}.pdf`);
      triggerDownload(blob, file);
      setDone(true);
    } catch (e) {
      setError(e?.message || "Failed to generate report.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        padding: "34px 26px",
        background: "radial-gradient(circle at 70% 0%, #FFF0E6 0%, #FAFAF9 58%)",
        fontFamily: T.font,
      }}
    >
      <style>{`@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&family=Inter:wght@300;400;500;600;700&display=swap'); @keyframes spin { to { transform: rotate(360deg); } }`}</style>

      <div style={{ marginBottom: 22 }}>
        <div style={{ fontFamily: "'Fraunces', serif", fontSize: 30, color: T.txt, marginBottom: 6 }}>AI Wellness Reports</div>
        <div style={{ fontSize: 13, color: T.muted, maxWidth: 700, lineHeight: 1.6 }}>
          Backend-first PDF reports are generated from authenticated endpoints. If backend generation is unavailable, local demo PDF fallback is available.
        </div>
      </div>

      <Glass style={{ padding: "12px 16px", marginBottom: 20, display: "flex", flexWrap: "wrap", alignItems: "center", gap: 10 }}>
        <Pill label="Reports API" tone="ok" />
        <Pill label="JWT Protected" tone="ok" />
        <Pill label="Demo Fallback" tone="warn" />
      </Glass>

      <div style={{ display: "grid", gap: 16, gridTemplateColumns: "repeat(auto-fit,minmax(320px,1fr))", marginBottom: 18 }}>
        <ReportCard
          title="Weekly Wellness Report"
          subtitle="Backend /reports/weekly"
          tone={T.accent}
          bullets={[
            "Uses live backend aggregates and AI narrative.",
            "Returns authenticated PDF binary download.",
            "Shows API errors explicitly when generation fails.",
          ]}
          loading={weeklyLoading}
          done={weeklyDone}
          error={weeklyError}
          onRun={() => runBackendReport("weekly", setWeeklyLoading, setWeeklyDone, setWeeklyError)}
        />

        <ReportCard
          title="Doctor / Therapist Report"
          subtitle="Backend /reports/doctor"
          tone={T.cyan}
          bullets={[
            "30-day clinical style summary from backend.",
            "AI-assisted narrative with reportlab output.",
            "Authenticated binary PDF download.",
          ]}
          loading={doctorLoading}
          done={doctorDone}
          error={doctorError}
          onRun={() => runBackendReport("doctor", setDoctorLoading, setDoctorDone, setDoctorError)}
        />
      </div>

      <Glass style={{ padding: 16, borderColor: "rgba(202,138,4,0.35)", background: "rgba(250,204,21,0.08)", marginBottom: 20 }}>
        <div style={{ fontSize: 10, letterSpacing: 1.4, color: "#78350f", marginBottom: 8 }}>FALLBACK MODE</div>
        <div style={{ fontSize: 12, color: "#78350f", marginBottom: 12, lineHeight: 1.6 }}>
          Use local demo generation when backend reports are unavailable.
        </div>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          <button
            onClick={() => makeDemoPdf("Weekly Wellness Report", "Local fallback demo PDF", `neopulse_weekly_demo_${new Date().toISOString().slice(0, 10)}.pdf`)}
            style={{ border: "1px solid rgba(120,53,15,0.35)", background: "rgba(251,191,36,0.18)", color: "#78350f", borderRadius: 8, padding: "8px 10px", cursor: "pointer", fontSize: 11 }}
          >
            GENERATE DEMO WEEKLY PDF
          </button>
          <button
            onClick={() => makeDemoPdf("Clinical Health Summary", "Local fallback demo PDF", `neopulse_clinical_demo_${new Date().toISOString().slice(0, 10)}.pdf`)}
            style={{ border: "1px solid rgba(120,53,15,0.35)", background: "rgba(251,191,36,0.18)", color: "#78350f", borderRadius: 8, padding: "8px 10px", cursor: "pointer", fontSize: 11 }}
          >
            GENERATE DEMO CLINICAL PDF
          </button>
        </div>
      </Glass>
    </div>
  );
}
