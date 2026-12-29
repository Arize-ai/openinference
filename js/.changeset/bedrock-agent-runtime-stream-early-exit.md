---
"@arizeai/openinference-instrumentation-bedrock-agent-runtime": patch
---

End the `bedrock.invoke_agent` and `bedrock.retrieve_and_generate_stream` spans when the caller stops reading the response stream early, for example with `break` or `return` inside `for await`. Previously these spans were never ended, so the call was missing from the trace. The span keeps the output read so far, `invoke_agent` also exports the agent trace spans received so far, and the status is left unset because the output may be incomplete. A stream read to its end still ends with status OK, and a failed stream with status ERROR.
