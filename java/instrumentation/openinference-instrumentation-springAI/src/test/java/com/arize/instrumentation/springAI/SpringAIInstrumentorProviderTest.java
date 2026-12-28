package com.arize.instrumentation.springAI;

import static org.assertj.core.api.Assertions.assertThat;

import com.arize.instrumentation.OITracer;
import com.arize.instrumentation.TraceConfig;
import com.arize.semconv.trace.SemanticConventions;
import io.opentelemetry.api.common.AttributeKey;
import io.opentelemetry.sdk.testing.exporter.InMemorySpanExporter;
import io.opentelemetry.sdk.trace.SdkTracerProvider;
import io.opentelemetry.sdk.trace.export.SimpleSpanProcessor;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.springframework.ai.chat.observation.ChatModelObservationContext;
import org.springframework.ai.chat.prompt.Prompt;

class SpringAIInstrumentorProviderTest {

    @ParameterizedTest
    @CsvSource({
        "openai, openai",
        "openai_sdk, openai",
        "anthropic, anthropic",
        "azure-openai, azure",
        "bedrock_converse, aws",
        "google_genai, google",
        "mistral_ai, mistralai",
        "oci_genai, oracle",
        "vertex_ai, google",
        "zhipuai, zai",
        "deepseek, deepseek",
        "ollama, ollama",
    })
    void recordsTheProviderOfTheModel(String springProvider, String expected) {
        InMemorySpanExporter exporter = InMemorySpanExporter.create();
        try (SdkTracerProvider provider = SdkTracerProvider.builder()
                .addSpanProcessor(SimpleSpanProcessor.create(exporter))
                .build()) {
            SpringAIInstrumentor instrumentor =
                    new SpringAIInstrumentor(new OITracer(provider.get("test"), TraceConfig.getDefault()));
            ChatModelObservationContext context = ChatModelObservationContext.builder()
                    .prompt(new Prompt("hi"))
                    .provider(springProvider)
                    .build();
            instrumentor.onStart(context);
            instrumentor.onStop(context);

            assertThat(exporter.getFinishedSpanItems()
                            .get(0)
                            .getAttributes()
                            .get(AttributeKey.stringKey(SemanticConventions.LLM_PROVIDER)))
                    .isEqualTo(expected);
        }
    }
}
