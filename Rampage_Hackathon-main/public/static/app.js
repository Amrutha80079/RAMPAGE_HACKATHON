function setStatus(msg) {
  const el = document.getElementById("status");
  if (el) el.innerText = msg || "";
}

function setLoading(isLoading) {
  const btn = document.getElementById("predictBtn");
  const sp = document.getElementById("btnSpinner");
  if (btn) btn.disabled = isLoading;
  if (sp) sp.classList.toggle("d-none", !isLoading);
}

function fillExample(kind) {
  const box = document.getElementById("ticketText");
  const examples = {
    billing: "INVOICE PAYMENT BILLING: charged twice for invoice #1234. Need refund for duplicate payment. Please confirm billing status.",
    returns: "RETURN EXCHANGE: received wrong item. Need return label and replacement. Product arrived damaged. Please process exchange.",
    outage: "SERVICE OUTAGE: app cannot connect on any device since morning. Is there an outage or maintenance? Need ETA.",
    security: "URGENT: Possible account takeover. Customer reports unauthorized logins and password was changed. Suspicious transactions seen. Please lock the account and escalate to security.",
    vague: "Not working. Please help asap."
  };
  if (box) box.value = examples[kind] || "";
}

function clearText() {
  const box = document.getElementById("ticketText");
  if (box) box.value = "";
}

function escapeHtml(s) {
  return (s || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll("\"", "&quot;")
    .replaceAll("'", "&#039;");
}

/* ---------- Chart defaults for dark UI ---------- */
function applyChartDefaults() {
  if (typeof Chart === "undefined") return;

  // Chart.js supports global defaults like Chart.defaults.color [web:888]
  Chart.defaults.color = "#e8eefc";
  Chart.defaults.borderColor = "rgba(255,255,255,0.10)";
  Chart.defaults.font.family = "Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif";
}

/* ---------- Dashboard state ---------- */
const state = {
  processed: 0,
  confSum: 0,
  critical: 0,
  teamCounts: {},
  urgencyCounts: { Critical: 0, High: 0, Medium: 0, Low: 0 },
  confHistory: []
};

let urgencyChart, teamChart, confChart;

function initCharts() {
  const u = document.getElementById("urgencyChart");
  const t = document.getElementById("teamChart");
  const c = document.getElementById("confChart");
  if (!u || !t || !c || typeof Chart === "undefined") return;

  urgencyChart = new Chart(u, {
    type: "doughnut",
    data: {
      labels: ["Critical", "High", "Medium", "Low"],
      datasets: [{
        data: [0, 0, 0, 0],
        backgroundColor: [
          "rgba(255,70,70,0.75)",
          "rgba(255,191,71,0.75)",
          "rgba(70,200,255,0.72)",
          "rgba(29,214,143,0.68)"
        ],
        borderColor: "rgba(255,255,255,0.10)",
        borderWidth: 1
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: "#e8eefc" } // legend.labels.color is supported [web:886]
        }
      },
      cutout: "70%"
    }
  });

  teamChart = new Chart(t, {
    type: "bar",
    data: { labels: [], datasets: [{ label: "Tickets", data: [], backgroundColor: "rgba(109,94,252,0.55)" }] },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#e8eefc" } }
      },
      scales: {
        x: { ticks: { color: "#e8eefc" }, grid: { color: "rgba(255,255,255,0.10)" } },
        y: { ticks: { color: "#e8eefc" }, grid: { color: "rgba(255,255,255,0.10)" }, beginAtZero: true }
      }
    }
  });

  confChart = new Chart(c, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Avg confidence",
        data: [],
        borderColor: "rgba(45,212,191,0.85)",
        backgroundColor: "rgba(45,212,191,0.12)",
        tension: 0.35,
        fill: true,
        pointRadius: 2
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#e8eefc" } } },
      scales: {
        x: { ticks: { color: "#e8eefc" }, grid: { color: "rgba(255,255,255,0.10)" } },
        y: { ticks: { color: "#e8eefc" }, grid: { color: "rgba(255,255,255,0.10)" }, suggestedMin: 0, suggestedMax: 1 }
      }
    }
  });
}

function showResult(out) {
  document.getElementById("emptyState")?.classList.add("d-none");
  document.getElementById("result")?.classList.remove("d-none");

  const team = out.team ?? "—";
  const pri = out.priority ?? "—";

  const teamC = Number(out.team_confidence ?? 0);
  const priC = Number(out.priority_confidence ?? 0);

  document.getElementById("team").innerText = team;
  document.getElementById("priority").innerText = pri;

  document.getElementById("teamConf").innerText = teamC.toFixed(3);
  document.getElementById("priConf").innerText = priC.toFixed(3);

  document.getElementById("teamBar").style.width = Math.round(teamC * 100) + "%";
  document.getElementById("priBar").style.width = Math.round(priC * 100) + "%";

  document.getElementById("decision").innerText = out.decision ?? "—";
  document.getElementById("latency").innerText = Number(out.latency_ms ?? 0).toFixed(2);

  const banner = document.getElementById("decisionBanner");
  banner.classList.remove("good", "warn");
  banner.classList.add((out.decision === "AUTO_ROUTE") ? "good" : "warn");

  document.getElementById("raw").innerText = JSON.stringify(out, null, 2);
}

function updateDashboard(out, originalText) {
  const pri = out.priority || "Medium";
  const team = out.team || "Unknown";

  const teamC = Number(out.team_confidence ?? 0);
  const priC = Number(out.priority_confidence ?? 0);
  const avgC = (teamC + priC) / 2;

  state.processed += 1;
  state.confSum += avgC;

  if (state.urgencyCounts[pri] !== undefined) state.urgencyCounts[pri] += 1;
  if (pri === "Critical") state.critical += 1;

  state.teamCounts[team] = (state.teamCounts[team] || 0) + 1;

  state.confHistory.push(avgC);
  if (state.confHistory.length > 20) state.confHistory.shift();

  document.getElementById("kpiProcessed").innerText = state.processed;
  document.getElementById("kpiAvgConf").innerText = Math.round((state.confSum / state.processed) * 100) + "%";
  document.getElementById("kpiCritical").innerText = state.critical;

  const topTeam = Object.entries(state.teamCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || "—";
  document.getElementById("kpiTopTeam").innerText = topTeam;

  // Queue
  const q = document.getElementById("queue");
  const empty = document.getElementById("queueEmpty");
  empty?.classList.add("d-none");

  const badgeClass =
    pri === "Critical" ? "badge-critical" :
    pri === "High" ? "badge-high" :
    pri === "Low" ? "badge-low" : "badge-medium";

  const item = document.createElement("div");
  item.className = "queue-item";
  item.innerHTML = `
    <div class="queue-top">
      <div class="badge-pill ${badgeClass}">${pri}</div>
      <div class="badge-pill">${team}</div>
      <div class="badge-pill">${Math.round(avgC * 100)}%</div>
      <div class="badge-pill">${out.decision || "—"}</div>
    </div>
    <div class="small mt-2">${escapeHtml(originalText).slice(0, 170)}${originalText.length > 170 ? "..." : ""}</div>
  `;
  q?.prepend(item);

  // Charts
  if (urgencyChart) {
    urgencyChart.data.datasets[0].data = [
      state.urgencyCounts.Critical,
      state.urgencyCounts.High,
      state.urgencyCounts.Medium,
      state.urgencyCounts.Low
    ];
    urgencyChart.update();
  }

  if (teamChart) {
    const labels = Object.keys(state.teamCounts);
    teamChart.data.labels = labels;
    teamChart.data.datasets[0].data = labels.map(l => state.teamCounts[l]);
    teamChart.update();
  }

  if (confChart) {
    confChart.data.labels = state.confHistory.map((_, i) => String(i + 1));
    confChart.data.datasets[0].data = state.confHistory;
    confChart.update();
  }
}

async function runPredict() {
  const text = document.getElementById("ticketText").value.trim();
  if (!text) { alert("Please paste ticket text."); return; }

  setLoading(true);
  setStatus("Running model inference...");

  try {
    const API_BASE = "https://rampage-hackathon-1.onrender.com";
    const resp = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });

    const out = await resp.json();
    if (!resp.ok) throw new Error(JSON.stringify(out));

    showResult(out);
    updateDashboard(out, text);
    setStatus("Done.");
  } catch (e) {
    setStatus("Error: " + e.toString());
  } finally {
    setLoading(false);
  }
}

async function simulateBurst() {
  const samples = ["billing", "returns", "outage", "security", "vague"];
  for (let i = 0; i < 6; i++) {
    fillExample(samples[Math.floor(Math.random() * samples.length)]);
    await runPredict();
    await new Promise(r => setTimeout(r, 250));
  }
}

window.addEventListener("DOMContentLoaded", () => {
  applyChartDefaults();
  initCharts();
});
