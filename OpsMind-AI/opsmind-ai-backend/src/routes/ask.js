const express = require("express");
const router = express.Router();

const { embedText } = require("../services/embedder");
const { getDB } = require("../config/db");

const Groq = require("groq-sdk");
require("dotenv").config();

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

// ✅ Stop words
const stopWords = new Set([
  "what", "is", "the", "of", "a", "an", "are", "were", "was",
  "in", "to", "for", "how", "who", "which", "where", "when",
  "do", "does", "did", "has", "have", "had", "be", "been",
  "can", "could", "will", "would", "should", "may", "might",
  "me", "my", "his", "her", "its", "their", "our", "your",
  "this", "that", "these", "those", "give", "tell", "list",
  "explain", "describe", "show", "find", "get", "please"
]);

// ✅ Synonyms
const synonyms = {
  "conclusion":   "conclusion summary findings results key takeaways outcome",
  "authors":      "submitted by student name roll number author written by",
  "phone":        "mobile contact number telephone",
  "objective":    "objective goal aim purpose sub-objective",
  "introduction": "introduction overview background context",
  "limitations":  "limitations challenges drawbacks problems issues",
  "applications": "applications use cases real world examples",
  "methodology":  "methodology method approach process steps",
  "references":   "references bibliography citations sources",
  "abstract":     "abstract summary overview brief",
  "results":      "results findings outcomes evaluation performance",
  "future":       "future work directions scope recommendations",
  "refund":       "refund return money back payment reversal policy",
  "leave":        "leave absence vacation holiday time off policy",
  "onboarding":   "onboarding joining process new employee steps",
  "salary":       "salary compensation payment CTC benefits",
  "complaint":    "complaint grievance issue report problem escalation",
  "policy":       "policy rule guideline procedure regulation",
  "approval":     "approval authorization permission sign off",
  "escalation":   "escalation escalate manager senior contact",
  "resignation":  "resignation quit leaving exit notice period",
  "expense":      "expense reimbursement claim bill receipt"
};

function expandQuery(query) {
  const lower = query.toLowerCase();
  let expanded = lower;
  Object.entries(synonyms).forEach(([key, value]) => {
    if (lower.includes(key)) expanded += " " + value;
  });
  return expanded;
}

// ✅ Reranker
function rerankResults(results, query) {
  const expandedQuery = expandQuery(query);
  const queryWords = expandedQuery.toLowerCase().split(" ")
    .filter(w => !stopWords.has(w) && w.length > 2);

  return results
    .map(r => {
      const text = r.text.toLowerCase();
      const keywordScore = queryWords.length > 0
        ? queryWords.filter(word => text.includes(word)).length / queryWords.length
        : 0;
      const combinedScore = (r.score * 0.7) + (keywordScore * 0.3);
      return { ...r, combinedScore };
    })
    .sort((a, b) => b.combinedScore - a.combinedScore);
}

router.post("/", async (req, res) => {
  try {
    const { query, chatHistory = [], file } = req.body;

    if (!query) {
      return res.status(400).json({ error: "Query required" });
    }

    const cleanQuery = query.trim().slice(0, 500);
    console.log("🔍 Original Query:", cleanQuery);

    // ✅ SSE Headers — streaming shuru
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders();

    // ✅ SSE helper
    const send = (data) => {
      res.write(`data: ${JSON.stringify(data)}\n\n`);
    };

    // 1️⃣ Query Enhancement
    let enhancedQuery = cleanQuery;
    try {
      const enhancedQueryResponse = await groq.chat.completions.create({
        model: "llama-3.1-8b-instant",
        messages: [{
          role: "user",
          content: `You are a document search expert. Rewrite this query to find the most relevant section in an academic/research document.

Important rules:
- Expand abbreviations and add synonyms
- Add related technical terms
- Keep it under 20 words

Examples:
- "conclusion" → "conclusion summary findings results key takeaways"
- "authors" → "submitted by student name roll number"
- "phone number" → "mobile contact number"
- "limitations" → "limitations challenges drawbacks problems issues"

Original Query: ${cleanQuery}
Return only the rewritten query, nothing else.`
        }],
        temperature: 0.1
      });
      enhancedQuery = enhancedQueryResponse.choices[0].message.content.trim();
    } catch (e) {
      console.warn("⚠️ Query enhancement failed");
      enhancedQuery = expandQuery(cleanQuery);
    }

    console.log("🔄 Enhanced Query:", enhancedQuery);

    // 2️⃣ Embed
    const queryEmbedding = await embedText(enhancedQuery);
    const db = getDB();

    // 3️⃣ Vector Search
    const pipeline = [
      {
        $vectorSearch: {
          index: "vector_index",
          path: "embedding",
          queryVector: queryEmbedding,
          numCandidates: 800,
          limit: 25
        }
      },
      {
        $project: {
          text: 1,
          filename: 1,
          page: 1,
          score: { $meta: "vectorSearchScore" },
          _id: 0
        }
      }
    ];

    if (file) pipeline.push({ $match: { filename: file } });

    const results = await db.collection("documents").aggregate(pipeline).toArray();

    if (!results.length) {
      send({ type: "token", token: "I don't know. This is not covered in the available documents." });
      send({ type: "done", sources: [] });
      return res.end();
    }

    // 4️⃣ Filter
    const filtered = results.filter(r => r.score > 0.35);
    const usable = filtered.length ? filtered : results.slice(0, 5);

    // 5️⃣ Keyword filter
    const expandedForFilter = expandQuery(cleanQuery);
    const meaningfulWords = expandedForFilter.toLowerCase().split(" ")
      .filter(w => !stopWords.has(w) && w.length > 2);

    let relevantChunks = usable.filter(r =>
      meaningfulWords.some(word => r.text.toLowerCase().includes(word))
    );

    if (relevantChunks.length === 0) {
      relevantChunks = usable.slice(0, 7);
    }

    // 6️⃣ Rerank
    const reranked = rerankResults(relevantChunks, cleanQuery);

    // 7️⃣ Dedup
    const map = new Map();
    reranked.forEach(r => {
      const key = r.text.trim().toLowerCase().slice(0, 120);
      if (!map.has(key)) {
        map.set(key, {
          text: r.text,
          sources: [{ filename: r.filename, page: r.page }],
          score: r.combinedScore
        });
      } else {
        map.get(key).sources.push({ filename: r.filename, page: r.page });
      }
    });

    const deduped = Array.from(map.values());
    deduped.sort((a, b) => b.score - a.score);
    const finalChunks = deduped.slice(0, 7);

    // 8️⃣ Context
    const context = finalChunks.map((r, i) => {
      const src = r.sources.map(s => `${s.filename} Page ${s.page}`).join(", ");
      return `[Source ${i + 1}: ${src}]\n${r.text}`;
    }).join("\n\n---\n\n");

    // 9️⃣ Sources
    const sources = finalChunks.map((r, i) => ({
      index: i + 1,
      source: r.sources.map(s => `${s.filename} Page ${s.page}`),
      score: r.score.toFixed(3),
      snippet: r.text?.substring(0, 150) + "..."
    }));

    // 🔥 Prompt
    const systemPrompt = `
You are OpsMind AI, an enterprise knowledge assistant.

STRICT RULES:
- Answer ONLY using the provided context below
- If the exact answer is not present → say EXACTLY:
  "I don't know. This is not covered in the available documents."
- Do NOT generate assumptions or guesses
- Do NOT use knowledge outside the context
- Always cite sources like: "According to [filename], Page X..."
- For lists/tables → use bullet points
- For summaries → be concise and structured
`;

    const llmMessages = [
      { role: "system", content: systemPrompt },
      ...chatHistory.slice(-6),
      { role: "user", content: `Context:\n${context}\n\nQuestion: ${cleanQuery}\n\nImportant: Answer strictly from context only. Cite every claim.` }
    ];

    // ✅ Streaming LLM Call
    const stream = await groq.chat.completions.create({
      model: "llama-3.1-8b-instant",
      messages: llmMessages,
      temperature: 0.05,
      stream: true   // ✅ Streaming ON
    });

    // ✅ Token by token bhejo
    for await (const chunk of stream) {
      const token = chunk.choices[0]?.delta?.content || "";
      if (token) {
        send({ type: "token", token });
      }
    }

    // ✅ Done — sources bhejo
    send({ type: "done", sources });
    res.end();

  } catch (err) {
    console.error("❌ ERROR:", err.message);
    try {
      res.write(`data: ${JSON.stringify({ type: "error", error: err.message })}\n\n`);
      res.end();
    } catch {}
  }
});

module.exports = router;