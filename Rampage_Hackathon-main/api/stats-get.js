import { kv } from "@vercel/kv";

export default async function handler(req, res) {
  try {
    const stats = (await kv.get("autoroute:stats")) || null;
    res.status(200).json({ ok: true, stats });
  } catch (e) {
    res.status(500).json({ ok: false, error: String(e) });
  }
}
