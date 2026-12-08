import type {
  FunctionTool,
  Response,
  ResponseCreateParamsNonStreaming,
  ResponseInputContent,
  ResponseInputItem,
} from "openai/resources/responses/responses";

const statsTool: FunctionTool = {
  description: "Read the invoking player's own synced Rocket League totals in this Discord server.",
  name: "get_my_rocket_league_stats",
  parameters: { additionalProperties: false, properties: {}, type: "object" },
  strict: true,
  type: "function",
};

// A short follow-up can refer to this player's recent stats question. Never cache questions, answers or totals.
type StatsTopic = "stats" | "clarification";
const recentStats = new Map<string, { until: number; topic: StatsTopic }>();
const followUpWindow = 10 * 60_000;
const maxRecentPlayers = 1_000;

export function rememberStatsTopic(key: string, topic?: StatsTopic): void {
  recentStats.delete(key);
  if (topic) {
    if (recentStats.size >= maxRecentPlayers) recentStats.delete(recentStats.keys().next().value!);
    recentStats.set(key, { topic, until: Date.now() + followUpWindow });
  }
}

export function statsSelectionRequest(model: string, key: string, prompt: string): ResponseCreateParamsNonStreaming {
  const previous = recentStats.get(key);
  const recent = previous && previous.until > Date.now() ? previous.topic : undefined;
  return {
    include: ["reasoning.encrypted_content"],
    input: [{ content: prompt, role: "user" }],
    instructions: [
      "Choose whether this Discord question needs the speaker's own synced Rocket League data. Do not answer it yet.",
      "Call get_my_rocket_league_stats for questions about the speaker's recorded games, totals or performance.",
      "Assume 'my stats' means their synced Rocket League stats unless they specify another game or source.",
      "Available totals are recorded games, games with a recorded finish, goals, shots, assists and saves.",
      "Call even for an unavailable personal metric so Norm can explain what was recorded.",
      "Return exactly CHAT for ordinary conversation, general game knowledge, or questions about other players.",
      "Also return CHAT for calculations that only need numbers the speaker provided.",
      "Return exactly CLARIFY if you need to ask whether they mean their synced Rocket League stats.",
      recent === "clarification"
        ? "Norm recently asked if this speaker meant their own synced stats. If they confirm, look up their totals."
        : "",
      recent === "stats"
        ? "This speaker recently asked about their own recorded stats. Use that context for related follow-ups only."
        : "",
    ]
      .filter(Boolean)
      .join(" "),
    max_output_tokens: 384,
    model,
    parallel_tool_calls: false,
    reasoning: { effort: "low" },
    service_tier: "default",
    store: false,
    stream: false,
    tool_choice: "auto",
    tools: [statsTool],
  };
}

export function statsSelection(
  response: Response
): "chat" | "clarify" | { callId: string; items: ResponseInputItem[] } {
  if (response.status && response.status !== "completed") throw new Error("Incomplete stats selection");
  const output = response.output ?? [];
  const calls = output.filter((item) => item.type === "function_call");
  if (calls.length === 0) {
    const decision = response.output_text?.trim();
    if (decision === "CHAT") return "chat";
    if (decision === "CLARIFY") return "clarify";
  }
  const call = calls[0];
  if (calls.length !== 1 || call.name !== statsTool.name || !call.call_id || call.status === "incomplete") {
    throw new Error("Unexpected stats selection");
  }
  const args: unknown = JSON.parse(call.arguments);
  if (!args || typeof args !== "object" || Array.isArray(args) || Object.keys(args).length) {
    throw new Error("Unexpected stats lookup arguments");
  }
  // With store:false, reasoning models need their encrypted reasoning and function call replayed in the continuation.
  return {
    callId: call.call_id,
    items: output.filter(
      (item) => item.type === "reasoning" || item.type === "function_call" || item.type === "message"
    ),
  };
}

export function statsAnswerRequest(
  model: string,
  persona: string,
  prompt: string,
  attachments: ResponseInputContent[],
  selected: { callId: string; items: ResponseInputItem[] },
  totals: string
): ResponseCreateParamsNonStreaming {
  return {
    input: [
      { content: prompt, role: "user" },
      ...selected.items,
      { call_id: selected.callId, output: totals, type: "function_call_output" },
      ...(attachments.length ? [{ content: attachments, role: "user" as const }] : []),
    ],
    instructions: [
      persona,
      "Your answer will appear in the Discord channel. Address the player who asked in the second person.",
      "Use the returned Rocket League totals. Explain when a requested metric is unavailable.",
      "Never infer a win from a recorded finish.",
    ].join(" "),
    max_output_tokens: 1200,
    model,
    service_tier: "default",
    store: false,
    stream: false,
    tool_choice: "none",
    tools: [statsTool],
  };
}
