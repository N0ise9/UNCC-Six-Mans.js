export const DEFAULT_NORM_COST_LIMIT_MICROS = 50_000_000;

interface TokenCounts {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
}

interface TextUsage extends TokenCounts {
  input_tokens_details?: {
    cached_tokens?: number;
    cache_write_tokens?: number;
    cache_write_tokens_details?: { ttl_30m_tokens?: number; ttl_12h_tokens?: number };
  };
}

interface ImageUsage extends TokenCounts {
  input_tokens_details?: { image_tokens?: number; text_tokens?: number };
  cached_tokens?: number;
  cached_tokens_details?: { cached_image_tokens?: number; cached_text_tokens?: number };
}

interface ToolOutput {
  type?: string;
  status?: string | null;
  action?: unknown;
  result?: unknown;
  size?: string | null;
  quality?: string | null;
}

// Usage can be incomplete. Keep the fields optional so known costs can still be counted.
export interface NormUsageResponse {
  usage?: TextUsage | null;
  tool_usage?: { image_gen?: ImageUsage | null; web_search?: { num_requests?: number } | null } | null;
  output?: readonly ToolOutput[] | null;
}

function count(value?: number): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function tokenCounts(usage?: TokenCounts | null, detailedInput?: number) {
  const total = count(usage?.total_tokens);
  let input = count(usage?.input_tokens) ?? detailedInput;
  let output = count(usage?.output_tokens);
  if (total === 0 && input === undefined && output === undefined) return { input: 0, output: 0, total: 0 };
  if (total !== undefined) {
    if (input === undefined && output !== undefined) input = Math.max(0, total - output);
    if (output === undefined && input !== undefined) output = Math.max(0, total - input);
  }
  return { input, output, total: total ?? (input ?? 0) + (output ?? 0) };
}

// Standard GPT-6.2 Astra rates from https://developers.openai.com/api/docs/models/gpt-6.2-astra.
// One dollar per million tokens equals one microdollar per token.
function textUsage(usage?: TextUsage | null) {
  const tokens = tokenCounts(usage);
  const input = tokens.input ?? 0;
  const details = usage?.input_tokens_details;
  const writeDetails = details?.cache_write_tokens_details;
  const longWrites = count(writeDetails?.ttl_12h_tokens) ?? 0;
  const writes = Math.min(
    input,
    count(details?.cache_write_tokens) ?? longWrites + (count(writeDetails?.ttl_30m_tokens) ?? 0)
  );
  const long = Math.min(writes, longWrites);
  const reads = Math.min(input - writes, count(details?.cached_tokens) ?? 0);
  const longContext = input > 272_000;
  const inputMicros = (input - writes - reads) * 8 + reads * 0.4 + (writes - long) * 10 + long * 20;
  const cost = inputMicros * (longContext ? 2 : 1) + (tokens.output ?? 0) * (longContext ? 60 : 40);
  return { cost, tokens: tokens.total, unpriced: tokens.input === undefined || tokens.output === undefined };
}

// Output-token estimate used by the calculator at https://developers.openai.com/api/docs/guides/image-generation.
const highImageQuality = { multiplier: 1, patches: 48 };
const imageQuality = new Map([
  ["low", { multiplier: 4.2, patches: 16 }],
  ["medium", { multiplier: 3.3, patches: 24 }],
  ["high", highImageQuality],
  ["xhigh", { multiplier: 1, patches: 64 }],
  ["max", { multiplier: 1, patches: 96 }],
]);

function estimateImageOutputTokens(item: ToolOutput, allowDefaults: boolean) {
  const dimensions = /^([1-9]\d{0,3})x([1-9]\d{0,3})$/.exec(item.size ?? "");
  const quality = imageQuality.get(item.quality ?? "");
  if (!allowDefaults && (!quality || !dimensions)) return undefined;
  const width = Number(dimensions?.[1]) || 1024;
  const height = Number(dimensions?.[2]) || 1024;
  const { patches, multiplier } = quality ?? highImageQuality;
  const shorter = (patches * Math.min(width, height)) / Math.max(width, height);
  const floor = Math.floor(shorter);
  const shortPatches = shorter - floor === 0.5 ? floor + (floor % 2) : Math.round(shorter);
  const imageTokens = Math.ceil((patches * shortPatches * (2_000_000 + width * height)) / 4_000_000);
  return Math.ceil(imageTokens * multiplier);
}

function imageOutputForPricing(reported: number, items: readonly ToolOutput[]) {
  const images = items.filter((item) => {
    const hasResult = typeof item.result === "string" && item.result.length > 0;
    return item.type === "image_generation_call" && (item.status === "completed" || (!item.status && hasResult));
  });
  if (reported > 0 && images.length <= 1) return reported;
  // A positive aggregate can omit individual calls. Compare only when every image has known size and quality.
  let estimated = 0;
  for (const image of images) {
    const tokens = estimateImageOutputTokens(image, reported === 0);
    if (tokens === undefined) return reported;
    estimated += tokens;
  }
  return Math.max(reported, estimated);
}

// https://developers.openai.com/api/docs/models/gpt-image-2.6-sunburst
function imageUsage(usage: ImageUsage | null | undefined, items: readonly ToolOutput[]) {
  const image = count(usage?.input_tokens_details?.image_tokens);
  const text = count(usage?.input_tokens_details?.text_tokens);
  const detailedInput = image === undefined && text === undefined ? undefined : (image ?? 0) + (text ?? 0);
  const tokens = tokenCounts(usage, detailedInput);
  const input = tokens.input ?? 0;
  // Treat unclassified inputs as image tokens, which carry the higher rate.
  const textInput = Math.min(input, text ?? (image === undefined ? 0 : Math.max(0, input - image)));
  const imageInput = input - textInput;
  const cachedText = Math.min(textInput, count(usage?.cached_tokens_details?.cached_text_tokens) ?? 0);
  const cachedImage = Math.min(imageInput, count(usage?.cached_tokens_details?.cached_image_tokens) ?? 0);
  const remainingCache = Math.max(0, (count(usage?.cached_tokens) ?? 0) - cachedText - cachedImage);
  const textReads = cachedText + Math.min(textInput - cachedText, remainingCache);
  const imageReads = Math.min(imageInput, cachedImage + remainingCache - (textReads - cachedText));
  const inputCost = (textInput - textReads) * 5 + textReads * 1.25 + (imageInput - imageReads) * 8 + imageReads * 2;
  const output = imageOutputForPricing(tokens.output ?? 0, items);
  return { cost: inputCost + output * 30, tokens: tokens.total };
}

function reportedSearchAction(item: ToolOutput): boolean {
  if (item.type !== "web_search_call" || (item.status && item.status !== "completed")) return false;
  if (item.action === undefined) return item.status === "completed";
  return (
    typeof item.action === "object" && item.action !== null && "type" in item.action && item.action.type === "search"
  );
}

export function estimateNormResponseUsage(response: NormUsageResponse): {
  tokens: number;
  costMicros: number;
  unpriced?: true;
} {
  const items = response.output ?? [];
  const text = textUsage(response.usage);
  const image = imageUsage(response.tool_usage?.image_gen, items);
  const searches = count(response.tool_usage?.web_search?.num_requests) ?? items.filter(reportedSearchAction).length;
  return {
    costMicros: Math.ceil(text.cost + image.cost + searches * 10_000),
    tokens: text.tokens + image.tokens,
    ...(text.unpriced && { unpriced: true }),
  };
}
