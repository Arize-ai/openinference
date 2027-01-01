---
"@arizeai/openinference-instrumentation-anthropic": patch
---

Keep streamed content blocks in a map by index, so a huge block index from the server cannot stall the event loop, and look up only the stopped block's input on `content_block_stop`.
