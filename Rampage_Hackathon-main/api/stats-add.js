import { kv } from "@vercel/kv";

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ ok: false, error: "POST only" });

  try {
    const { item } = req.body || {};
    if (!item) return res.status(400).json({ ok: false, error: "Missing item" });

    const key = "autoroute:stats";
    const existing = (await kv.get(key)) || {
      processed: 0,
      confSum: 0,
      critical: 0,
      teamCounts: {},
      urgencyCounts: { Critical: 0, High: 0, Medium: 0, Low: 0 },
      confHistory: [],
      queue: []
    };

    // Update aggregates
    const pri = item.priority || "Medium";
    const team = item.team || "Unknown";
    const avgC = Number(item.avgC ?? 0);

    existing.processed += 1;
    existing.confSum += avgC;

    if (existing.urgencyCounts?.[pri] !== undefined) existing.urgencyCounts[pri] += 1;
    if (pri === "Critical") existing.critical += 1;

    existing.teamCounts[team] = (existing.teamCounts[team] || 0) + 1;

    existing.confHistory = Array.isArray(existing.confHistory) ? existing.confHistory : [];
    existing.confHistory.push(avgC);
    if (existing.confHistory.length > 20) existing.confHistory.shift();

    existing.queue = Array.isArray(existing.queue) ? existing.queue : [];
    existing.queue.unshift({
      priority: pri,
      team,
      decision: item.decision || "—",
      confPct: Number(item.confPct ?? 0),
      preview: item.preview || ""
    });
    if (existing.queue.length > 15) existing.queue.pop();

    await kv.set(key, existing);

    res.status(200).json({ ok: true, stats: existing });
  } catch (e) {
    res.status(500).json({ ok: false, error: String(e) });
  }
}
