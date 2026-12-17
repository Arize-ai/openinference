/** The instrumentation scope name, also the default tracer name. */
export const INSTRUMENTATION_NAME = "@arizeai/openinference-tanstack-ai";

/** The name of the AGENT span that covers one `chat()` run. */
export const AGENT_SPAN_NAME = "ai.chat";

/** The prefix of TOOL span names. The tool name follows. */
export const TOOL_SPAN_PREFIX = "ai.tool ";

/** The prefix of LLM span names. The 1-based model call number follows. */
export const LLM_SPAN_PREFIX = "ai.llm ";
