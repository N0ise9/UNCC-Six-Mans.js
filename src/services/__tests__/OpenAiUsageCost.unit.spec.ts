import { DEFAULT_NORM_COST_LIMIT_MICROS, estimateNormResponseUsage } from "../OpenAiUsageCost";

const zero = { input_tokens: 0, output_tokens: 0, total_tokens: 0 };

describe("estimateNormResponseUsage", () => {
  it("prices normal input, reads, both write durations and output exactly once", () => {
    const usage = {
      input_tokens: 1000,
      input_tokens_details: {
        cached_tokens: 300,
        cache_write_tokens: 200,
        cache_write_tokens_details: { ttl_30m_tokens: 150, ttl_12h_tokens: 50 },
      },
      output_tokens: 100,
      output_tokens_details: { reasoning_tokens: 25 },
      total_tokens: 1100,
    };
    expect(estimateNormResponseUsage({ usage })).toEqual({ tokens: 1100, costMicros: 10_620 });
    expect(DEFAULT_NORM_COST_LIMIT_MICROS).toBe(50_000_000);
  });

  it.each([
    [272_000, 8, 0.4, 10, 40],
    [272_001, 16, 0.8, 20, 60],
  ])("uses the full-request pricing tier for %s text-model input tokens", (input, ordinary, read, write, output) => {
    expect(
      estimateNormResponseUsage({
        usage: {
          input_tokens: input,
          input_tokens_details: { cached_tokens: 500, cache_write_tokens: 100 },
          output_tokens: 10_000,
        },
        tool_usage: { image_gen: { input_tokens: 5, output_tokens: 10 } },
      })
    ).toEqual({
      tokens: input + 10_015,
      costMicros: (input - 600) * ordinary + 500 * read + 100 * write + 10_000 * output + 340,
    });
  });

  it("prices the aggregate Sunburst usage separately without adding the returned images again", () => {
    const image = {
      input_tokens: 200,
      input_tokens_details: { image_tokens: 120, text_tokens: 80 },
      cached_tokens: 50,
      cached_tokens_details: { cached_image_tokens: 40, cached_text_tokens: 10 },
      output_tokens: 51,
      output_tokens_details: { image_tokens: 51, text_tokens: 0 },
      total_tokens: 251,
    };
    expect(
      estimateNormResponseUsage({
        usage: { input_tokens: 20, total_tokens: 30 },
        tool_usage: { image_gen: image },
        output: [
          { type: "image_generation_call", status: "completed" },
          { type: "image_generation_call", result: "image" },
        ],
      })
    ).toEqual({ tokens: 281, costMicros: 3173 });
  });

  it("uses known image modality counts and accounts for cache hits with no supplied modality split", () => {
    expect(
      estimateNormResponseUsage({
        usage: zero,
        tool_usage: {
          image_gen: {
            input_tokens_details: { text_tokens: 10, image_tokens: 20 },
            cached_tokens: 12,
            total_tokens: 35,
          },
        },
      })
    ).toEqual({ tokens: 35, costMicros: 311 });
  });

  it("prices a partially reported image batch once when every returned size and quality is known", () => {
    const completed = { type: "image_generation_call", status: "completed", size: "1024x1024", quality: "high" };
    const output = [completed, { ...completed, size: "1536x1024", quality: "low" }, { ...completed, status: "failed" }];
    const calculate = (output_tokens: number, items = output) =>
      estimateNormResponseUsage({
        usage: zero,
        output: items,
        tool_usage: { image_gen: { input_tokens: 1, output_tokens } },
      });
    expect(calculate(1756)).toEqual({ tokens: 1757, costMicros: 8 + (1756 + 664) * 30 });
    expect(calculate(3000)).toEqual({ tokens: 3001, costMicros: 8 + 3000 * 30 });
    expect(calculate(1756, [completed, { ...completed, quality: "auto" }])).toEqual({
      tokens: 1757,
      costMicros: 8 + 1756 * 30,
    });
    expect(calculate(1756, [completed, { ...completed, size: "auto" }])).toEqual({
      tokens: 1757,
      costMicros: 8 + 1756 * 30,
    });
  });

  it("prefers the billable web-search aggregate, including zero", () => {
    const output = [{ type: "web_search_call", status: "completed", action: { type: "search" } }];
    for (const requests of [0, 3]) {
      expect(
        estimateNormResponseUsage({ usage: zero, tool_usage: { web_search: { num_requests: requests } }, output })
      ).toEqual({ tokens: 0, costMicros: 10_000 * requests });
    }
  });

  it("falls back to completed searches when the billable count is absent", () => {
    const actions = ["search", "open_page", "find_in_page"].map((action) => ({
      type: "web_search_call",
      status: "completed",
      action: { type: action },
    }));
    expect(
      estimateNormResponseUsage({
        usage: zero,
        output: [...actions, { type: "web_search_call", status: "failed", action: { type: "search" } }],
      })
    ).toEqual({ tokens: 0, costMicros: 10_000 });
  });

  it("estimates only returned image output when tool counts are missing, without inflating recorded tokens", () => {
    const output = [
      { type: "image_generation_call", result: "image" },
      { type: "image_generation_call", status: "completed", size: "1536x1024", quality: "low" },
      { type: "image_generation_call", status: "failed" },
    ];
    for (const image_gen of [undefined, zero]) {
      expect(
        estimateNormResponseUsage({ usage: { input_tokens: 1, output_tokens: 0 }, tool_usage: { image_gen }, output })
      ).toEqual({ tokens: 1, costMicros: 8 + (1756 + 664) * 30 });
    }
  });

  it("retains known charges and raw counts when the text-model usage is unavailable", () => {
    expect(estimateNormResponseUsage({ usage: null, tool_usage: { web_search: { num_requests: 1 } } })).toEqual({
      tokens: 0,
      costMicros: 10_000,
      unpriced: true,
    });
    expect(estimateNormResponseUsage({ usage: { total_tokens: 25 } })).toEqual({
      tokens: 25,
      costMicros: 0,
      unpriced: true,
    });
    expect(estimateNormResponseUsage({ usage: { input_tokens: 10 } })).toEqual({
      tokens: 10,
      costMicros: 80,
      unpriced: true,
    });
    expect(estimateNormResponseUsage({ usage: { output_tokens: 2 } })).toEqual({
      tokens: 2,
      costMicros: 80,
      unpriced: true,
    });
    expect(estimateNormResponseUsage({ usage: { output_tokens: 0, total_tokens: 0 } })).toEqual({
      tokens: 0,
      costMicros: 0,
    });
  });
});
