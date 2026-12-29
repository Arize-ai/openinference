import type { RetrieveAndGenerateStreamResponseOutput } from "@aws-sdk/client-bedrock-agent-runtime";
import { diag } from "@opentelemetry/api";

import { isObjectWithStringKeys } from "@arizeai/openinference-core";

import type { CallbackHandler, RagCallbackHandler } from "./callbackHandler";
import { getObjectDataFromUnknown } from "./utils/jsonUtils";

/**
 * Intercepts a streaming agent response and invokes the provided CallbackHandler.
 *
 * - Each output chunk is passed to callback.consumeResponse and each trace event to callback.consumeTrace.
 * - After the stream completes, callback.onComplete is called.
 * - If an error occurs, callback.onError is called and the error is re-thrown.
 * - If the caller stops reading early (`break` or `return` in a `for await` loop),
 *   callback.onEarlyExit is called, so the span still ends.
 *
 * @template T The type of the items in the agent response stream
 * @param originalStream The original async iterable stream of agent response items.
 * @param callback The CallbackHandler instance to receive output and trace events.
 * @returns An async iterable that yields the same items as the original stream, while invoking the callback.
 */
export function interceptAgentResponse<
  T extends { chunk?: { bytes?: Uint8Array }; trace?: object },
>(originalStream: AsyncIterable<T>, callback: CallbackHandler): AsyncIterable<T> {
  return {
    async *[Symbol.asyncIterator]() {
      // Set once the stream has ended or failed, so the finally block only handles an early exit
      let isSettled = false;
      try {
        for await (const item of originalStream) {
          try {
            if (item.chunk?.bytes) {
              callback.consumeResponse(item.chunk.bytes);
            } else if (isObjectWithStringKeys(item.trace)) {
              callback.consumeTrace(item.trace);
            }
          } catch (err: unknown) {
            diag.debug("Error in interceptAgentResponse Stream:", err);
          }
          yield item;
        }
        isSettled = true;
        try {
          callback.onComplete();
        } catch (err: unknown) {
          diag.debug("Error in interceptAgentResponse:", err);
        }
      } catch (err) {
        isSettled = true;
        callback.onError(err);
        throw err;
      } finally {
        // `break` or `return` in the caller's loop calls return() on this generator,
        // which skips both branches above
        if (!isSettled) {
          try {
            callback.onEarlyExit();
          } catch (err: unknown) {
            diag.debug("Error in interceptAgentResponse early exit:", err);
          }
        }
      }
    },
  };
}

/**
 * Intercepts a streaming RAG (Retrieve and Generate) response and invokes the provided RagCallbackHandler.
 *
 * This utility wraps an AsyncIterable stream of RetrieveAndGenerateStreamResponseOutput items,
 * forwarding output text and citation events to the callback as they are received.
 *
 * - For each streamed item, if output text is present, it is passed to callback.handleOutput.
 * - If a citation is present, it is extracted and passed to callback.handleCitation.
 * - After the stream completes, callback.onComplete is called.
 * - If an error occurs, callback.onError is called and the error is re-thrown.
 * - If the caller stops reading early (`break` or `return` in a `for await` loop),
 *   callback.onEarlyExit is called, so the span still ends.
 *
 * @template T Extends RetrieveAndGenerateStreamResponseOutput
 * @param originalStream The original async iterable stream of RAG response items.
 * @param callback The RagCallbackHandler instance to receive output and citation events.
 * @returns An async iterable that yields the same items as the original stream, while invoking the callback.
 */
export function interceptRagResponse<T extends RetrieveAndGenerateStreamResponseOutput>(
  originalStream: AsyncIterable<T>,
  callback: RagCallbackHandler,
): AsyncIterable<T> {
  return {
    async *[Symbol.asyncIterator]() {
      // Set once the stream has ended or failed, so the finally block only handles an early exit
      let isSettled = false;
      try {
        for await (const item of originalStream) {
          try {
            if (item.output?.text) {
              callback.handleOutput(item.output?.text);
            }
            if (item?.citation) {
              callback.handleCitation(
                getObjectDataFromUnknown({ data: item, key: "citation" }) || {},
              );
            }
          } catch (err: unknown) {
            diag.debug("Error in interceptRagResponse stream", err);
          }
          yield item;
        }
        isSettled = true;
        try {
          callback.onComplete();
        } catch (err: unknown) {
          diag.debug("Error in interceptRagResponse:", err);
        }
      } catch (err) {
        isSettled = true;
        callback.onError(err);
        throw err;
      } finally {
        // `break` or `return` in the caller's loop calls return() on this generator,
        // which skips both branches above
        if (!isSettled) {
          try {
            callback.onEarlyExit();
          } catch (err: unknown) {
            diag.debug("Error in interceptRagResponse early exit:", err);
          }
        }
      }
    },
  };
}
