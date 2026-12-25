package com.arize.instrumentation.annotation;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.tuple;

import com.arize.instrumentation.OITracer;
import com.arize.instrumentation.OpenInferenceAgent;
import com.arize.semconv.trace.SemanticConventions;
import io.opentelemetry.api.common.AttributeKey;
import io.opentelemetry.api.trace.StatusCode;
import io.opentelemetry.sdk.testing.exporter.InMemorySpanExporter;
import io.opentelemetry.sdk.trace.SdkTracerProvider;
import io.opentelemetry.sdk.trace.data.SpanData;
import io.opentelemetry.sdk.trace.export.SimpleSpanProcessor;
import net.bytebuddy.dynamic.ClassFileLocator;
import net.bytebuddy.dynamic.loading.ByteArrayClassLoader;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class OpenInferenceAgentInstallerTest {

    private InMemorySpanExporter exporter;

    @BeforeAll
    static void installAgent() {
        OpenInferenceAgentInstaller.install();
    }

    @BeforeEach
    void setUp() {
        exporter = InMemorySpanExporter.create();
        SdkTracerProvider provider = SdkTracerProvider.builder()
                .addSpanProcessor(SimpleSpanProcessor.create(exporter))
                .build();
        OpenInferenceAgent.register(new OITracer(provider.get("test")));
    }

    @AfterEach
    void tearDown() {
        OpenInferenceAgent.unregister();
    }

    @Test
    void tracesClassWithVoidMethod() throws Exception {
        Class<?> type = loadAfterInstall(Assistant.class);
        Object assistant = type.getConstructor().newInstance();

        type.getMethod("ask", String.class).invoke(assistant, "What is the capital of France?");
        type.getMethod("save", String.class).invoke(assistant, "Paris");
        type.getMethod("count", String.class).invoke(assistant, "How many?");

        AttributeKey<String> output = AttributeKey.stringKey(SemanticConventions.OUTPUT_VALUE);
        assertThat(exporter.getFinishedSpanItems())
                .extracting(SpanData::getName, span -> span.getAttributes().get(output))
                .containsExactly(tuple("ask", "Paris"), tuple("save", null), tuple("count", "3"));

        AttributeKey<String> outputMimeType = AttributeKey.stringKey(SemanticConventions.OUTPUT_MIME_TYPE);
        assertThat(exporter.getFinishedSpanItems().get(1).getAttributes().get(outputMimeType))
                .isNull();
    }

    @Test
    void recordsErrorFromVoidMethod() throws Exception {
        Class<?> type = loadAfterInstall(Assistant.class);
        Object assistant = type.getConstructor().newInstance();

        assertThatThrownBy(() -> type.getMethod("fail").invoke(assistant)).hasRootCauseMessage("disk full");

        assertThat(exporter.getFinishedSpanItems())
                .singleElement()
                .satisfies(span -> assertThat(span.getStatus().getStatusCode()).isEqualTo(StatusCode.ERROR));
    }

    /** Loads a fresh copy, because Gradle loads all test classes before the agent is installed. */
    private static Class<?> loadAfterInstall(Class<?> type) throws ClassNotFoundException {
        return new ByteArrayClassLoader.ChildFirst(
                        type.getClassLoader(), ClassFileLocator.ForClassLoader.readToNames(type))
                .loadClass(type.getName());
    }

    public static class Assistant {
        @Chain
        public String ask(String question) {
            return "Paris";
        }

        @Chain
        public int count(String question) {
            return 3;
        }

        @Tool
        public void save(String answer) {}

        @Tool
        public void fail() {
            throw new IllegalStateException("disk full");
        }
    }
}
