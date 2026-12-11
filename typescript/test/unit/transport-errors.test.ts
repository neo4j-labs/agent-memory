import { afterEach, describe, expect, it, vi } from "vitest";
import { NotFoundError } from "../../src/errors.js";
import { BridgeTransport } from "../../src/transport/bridge.js";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("BridgeTransport — error handling", () => {
  it("maps HTTP 404 to NotFoundError and preserves response details", async () => {
    const logger = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ error: "entity not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json", "x-request-id": "req-123" },
        }),
      ),
    );
    const transport = new BridgeTransport({ endpoint: "http://localhost:8000", logger });

    const request = transport.request("get_entity", { entity_id: "missing" });
    await expect(request).rejects.toBeInstanceOf(NotFoundError);
    await expect(request).rejects.toMatchObject({
      message: "entity not found",
      requestId: "req-123",
    });
    expect(logger).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: "error",
        method: "get_entity",
        status: 404,
        requestId: "req-123",
        message: "entity not found",
      }),
    );
  });
});
