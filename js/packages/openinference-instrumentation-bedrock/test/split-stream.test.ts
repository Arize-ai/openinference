import { describe, expect, it } from "vitest";

import { safelySplitStream } from "../src/attributes/invoke-model-streaming-response-attributes";

/**
 * Yields the given items, then throws `error` if one is given.
 *
 * @param items - The items to yield.
 * @param error - An error to throw after the last item.
 */
async function* source<T>(items: T[], error?: Error): AsyncGenerator<T> {
  for (const item of items) {
    yield item;
  }
  if (error) {
    throw error;
  }
}

/**
 * Reads an async iterable to the end.
 *
 * @param iterable - The iterable to read.
 * @returns Every item, in order.
 */
async function readAll<T>(iterable: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of iterable) {
    items.push(item);
  }
  return items;
}

describe("safelySplitStream", () => {
  it("gives every chunk, in order, to both streams read at the same time", async () => {
    const { instrumentationStream, userStream } = safelySplitStream({
      originalStream: source([1, 2, 3]),
    });

    expect(instrumentationStream).toBeDefined();
    const [instrumentationChunks, userChunks] = await Promise.all([
      readAll(instrumentationStream!),
      readAll(userStream),
    ]);
    expect(instrumentationChunks).toEqual([1, 2, 3]);
    expect(userChunks).toEqual([1, 2, 3]);
  });

  it("keeps the chunks for the user stream when the instrumentation reads first", async () => {
    const { instrumentationStream, userStream } = safelySplitStream({
      originalStream: source(["a", "b"]),
    });

    expect(await readAll(instrumentationStream!)).toEqual(["a", "b"]);
    expect(await readAll(userStream)).toEqual(["a", "b"]);
  });

  it("throws the source error from both streams after their chunks", async () => {
    const error = new Error("stream failed");
    const { instrumentationStream, userStream } = safelySplitStream({
      originalStream: source([1], error),
    });

    for (const stream of [instrumentationStream!, userStream]) {
      const chunks: number[] = [];
      await expect(
        (async () => {
          for await (const chunk of stream) {
            chunks.push(chunk as number);
          }
        })(),
      ).rejects.toBe(error);
      expect(chunks).toEqual([1]);
    }
  });
});
