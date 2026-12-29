package openai_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"testing/iotest"

	openaisdk "github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/Arize-ai/openinference/go/openinference-instrumentation"
	openaiotel "github.com/Arize-ai/openinference/go/openinference-instrumentation-openai-go"
	"github.com/Arize-ai/openinference/go/openinference-semantic-conventions"
)

const responsesSpanName = "openai.responses.create"

// textResponse is a Responses API body with a single assistant message.
const textResponse = `{
	"id":"resp_123","object":"response","created_at":0,"status":"completed",
	"model":"gpt-6.1-sol-2026-09-01",
	"output":[{
		"type":"message","id":"msg_1","status":"completed","role":"assistant",
		"content":[{"type":"output_text","text":"Observability is seeing inside a system.","annotations":[]}]
	}],
	"usage":{
		"input_tokens":20,"output_tokens":12,"total_tokens":32,
		"input_tokens_details":{"cached_tokens":4},
		"output_tokens_details":{"reasoning_tokens":7}
	}
}`

// serveJSON starts a server that answers every request with body. When
// gotReq is non-nil it receives the last request body, so tests can
// compare input.value with what went over the wire.
func serveJSON(t *testing.T, status int, body string, gotReq *[]byte) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if gotReq != nil {
			*gotReq, _ = io.ReadAll(r.Body)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(server.Close)
	return server
}

// contentKey returns the key of a message_content child, e.g.
// llm.output_messages.0.message.contents.1.message_content.text.
func contentKey(messages string, i, k int, child string) string {
	return messages + "." + strconv.Itoa(i) + "." + semconv.MessageContents + "." + strconv.Itoa(k) + "." + child
}

// assertExactAttrs fails the test unless attrs holds exactly the keys
// in want, with equal values. It is the Go equivalent of the pop-style
// assertions in the Python tests: unexpected extras fail as well as
// missing or wrong values.
func assertExactAttrs(t *testing.T, attrs, want map[string]any) {
	t.Helper()
	for k, v := range want {
		got, present := attrs[k]
		if !present {
			t.Errorf("missing attr %s (want %v)", k, v)
		} else if !reflect.DeepEqual(got, v) {
			t.Errorf("attr %s: got %v want %v", k, got, v)
		}
	}
	for k, v := range attrs {
		if _, expected := want[k]; !expected {
			t.Errorf("unexpected attr %s = %v", k, v)
		}
	}
}

// compactJSON returns the compacted form of a JSON fragment from a
// request body, for comparing llm.tools.* values.
func compactJSON(t *testing.T, raw json.RawMessage) string {
	t.Helper()
	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err != nil {
		t.Fatalf("compact: %v", err)
	}
	return buf.String()
}

func TestResponses_TextResponse(t *testing.T) {
	var upstreamReq []byte
	server := serveJSON(t, http.StatusOK, textResponse, &upstreamReq)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	resp, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
		Model:           "gpt-6.1-sol",
		Instructions:    openaisdk.String("Answer in one sentence."),
		Input:           responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("What is observability?")},
		MaxOutputTokens: openaisdk.Int(200),
	})
	if err != nil {
		t.Fatalf("Responses.New: %v", err)
	}
	if got := resp.OutputText(); got != "Observability is seeing inside a system." {
		t.Fatalf("unexpected output text: %q", got)
	}

	_ = tp.ForceFlush(context.Background())
	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(spans))
	}
	if got := spans[0].Name(); got != responsesSpanName {
		t.Errorf("span name: got %q want %q", got, responsesSpanName)
	}
	// Successful Responses calls are marked OK, as in Python and JS.
	if got := spans[0].Status().Code; got != codes.Ok {
		t.Errorf("span status: got %s want Ok", got)
	}

	assertExactAttrs(t, attrMap(spans[0].Attributes()), map[string]any{
		semconv.OpenInferenceSpanKind:        semconv.SpanKindLLM,
		semconv.LLMSystem:                    semconv.LLMSystemOpenAI,
		semconv.LLMProvider:                  semconv.LLMProviderOpenAI,
		semconv.LLMModelName:                 "gpt-6.1-sol-2026-09-01", // response wins
		semconv.LLMInvocationParameters:      `{"max_output_tokens":200,"model":"gpt-6.1-sol"}`,
		semconv.LLMInputMessageRoleKey(0):    "system",
		semconv.LLMInputMessageContentKey(0): "Answer in one sentence.",
		semconv.LLMInputMessageRoleKey(1):    "user",
		semconv.LLMInputMessageContentKey(1): "What is observability?",
		semconv.InputValue:                   string(upstreamReq),
		semconv.InputMimeType:                semconv.MimeTypeJSON,
		semconv.LLMOutputMessageRoleKey(0):   "assistant",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentType): "text",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText): "Observability is seeing inside a system.",
		semconv.OutputValue:                             textResponse,
		semconv.OutputMimeType:                          semconv.MimeTypeJSON,
		semconv.LLMTokenCountPrompt:                     int64(20),
		semconv.LLMTokenCountCompletion:                 int64(12),
		semconv.LLMTokenCountTotal:                      int64(32),
		semconv.LLMTokenCountPromptDetailsCacheRead:     int64(4),
		semconv.LLMTokenCountCompletionDetailsReasoning: int64(7),
	})
}

func TestResponses_FunctionCallResponse(t *testing.T) {
	const body = `{
		"id":"resp_1","object":"response","created_at":0,"status":"completed","model":"gpt-6.1-sol",
		"output":[
			{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Need the weather."}],"encrypted_content":"enc=="},
			{"type":"function_call","id":"fc_1","call_id":"call_abc","name":"get_weather","arguments":"{\"city\":\"Paris\"}","status":"completed"}
		],
		"usage":{"input_tokens":50,"output_tokens":18,"total_tokens":68,
			"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},
			"output_tokens_details":{"reasoning_tokens":0}}
	}`
	var upstreamReq []byte
	server := serveJSON(t, http.StatusOK, body, &upstreamReq)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	resp, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
		Model: "gpt-6.1-sol",
		Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("Weather in Paris?")},
		Tools: []responses.ToolUnionParam{
			responses.ToolParamOfFunction("get_weather", map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
				"required":   []string{"city"},
			}, true),
		},
	})
	if err != nil {
		t.Fatalf("Responses.New: %v", err)
	}
	if len(resp.Output) != 2 {
		t.Fatalf("expected 2 output items, got %d", len(resp.Output))
	}

	var sent struct {
		Tools []json.RawMessage `json:"tools"`
	}
	if err := json.Unmarshal(upstreamReq, &sent); err != nil || len(sent.Tools) != 1 {
		t.Fatalf("upstream request tools: %v (%s)", err, upstreamReq)
	}

	_ = tp.ForceFlush(context.Background())
	assertExactAttrs(t, attrMap(recorder.Ended()[0].Attributes()), map[string]any{
		semconv.OpenInferenceSpanKind:   semconv.SpanKindLLM,
		semconv.LLMSystem:               semconv.LLMSystemOpenAI,
		semconv.LLMProvider:             semconv.LLMProviderOpenAI,
		semconv.LLMModelName:            "gpt-6.1-sol",
		semconv.LLMInvocationParameters: `{"model":"gpt-6.1-sol"}`,
		semconv.LLMToolKey(0):           compactJSON(t, sent.Tools[0]),
		// No instructions, so the string input is message 0.
		semconv.LLMInputMessageRoleKey(0):    "user",
		semconv.LLMInputMessageContentKey(0): "Weather in Paris?",
		semconv.InputValue:                   string(upstreamReq),
		semconv.InputMimeType:                semconv.MimeTypeJSON,
		semconv.LLMOutputMessageRoleKey(0):   "assistant",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentType):             "reasoning",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText):             "Need the weather.",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentEncryptedContent): "enc==",
		semconv.LLMOutputMessageRoleKey(1):                                                  "assistant",
		semconv.LLMOutputMessageToolCallKey(1, 0, semconv.ToolCallID):                       "call_abc",
		semconv.LLMOutputMessageToolCallKey(1, 0, semconv.ToolCallFunctionName):             "get_weather",
		semconv.LLMOutputMessageToolCallKey(1, 0, semconv.ToolCallFunctionArgumentsJSON):    `{"city":"Paris"}`,
		semconv.OutputValue:                             body,
		semconv.OutputMimeType:                          semconv.MimeTypeJSON,
		semconv.LLMTokenCountPrompt:                     int64(50),
		semconv.LLMTokenCountCompletion:                 int64(18),
		semconv.LLMTokenCountTotal:                      int64(68),
		semconv.LLMTokenCountPromptDetailsCacheRead:     int64(0), // reported zeros are kept
		semconv.LLMTokenCountPromptDetailsCacheWrite:    int64(0),
		semconv.LLMTokenCountCompletionDetailsReasoning: int64(0),
	})
}

func TestResponses_ToolOutputsInInput(t *testing.T) {
	var upstreamReq []byte
	server := serveJSON(t, http.StatusOK, textResponse, &upstreamReq)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	_, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
		Model:              "gpt-6.1-sol",
		PreviousResponseID: openaisdk.String("resp_1"),
		Input: responses.ResponseNewParamsInputUnion{OfInputItemList: responses.ResponseInputParam{
			responses.ResponseInputItemParamOfInputMessage(responses.ResponseInputMessageContentListParam{
				{OfInputText: &responses.ResponseInputTextParam{Text: "Weather in Paris?"}},
				{OfInputImage: &responses.ResponseInputImageParam{ImageURL: openaisdk.String("https://example.com/paris.png")}},
				{OfInputText: &responses.ResponseInputTextParam{Text: "Use Celsius."}},
			}, "user"),
			responses.ResponseInputItemParamOfFunctionCall(`{"city":"Paris"}`, "call_abc", "get_weather"),
			responses.ResponseInputItemParamOfFunctionCallOutput("call_abc", `{"temp_c":18}`),
		}},
	})
	if err != nil {
		t.Fatalf("Responses.New: %v", err)
	}

	_ = tp.ForceFlush(context.Background())
	assertExactAttrs(t, attrMap(recorder.Ended()[0].Attributes()), map[string]any{
		semconv.OpenInferenceSpanKind:     semconv.SpanKindLLM,
		semconv.LLMSystem:                 semconv.LLMSystemOpenAI,
		semconv.LLMProvider:               semconv.LLMProviderOpenAI,
		semconv.LLMModelName:              "gpt-6.1-sol-2026-09-01",
		semconv.LLMInvocationParameters:   `{"model":"gpt-6.1-sol","previous_response_id":"resp_1"}`,
		semconv.InputValue:                string(upstreamReq),
		semconv.InputMimeType:             semconv.MimeTypeJSON,
		semconv.LLMInputMessageRoleKey(0): "user",
		contentKey(semconv.LLMInputMessages, 0, 0, semconv.MessageContentType):                       "text",
		contentKey(semconv.LLMInputMessages, 0, 0, semconv.MessageContentText):                       "Weather in Paris?",
		contentKey(semconv.LLMInputMessages, 0, 1, semconv.MessageContentType):                       "image",
		contentKey(semconv.LLMInputMessages, 0, 1, semconv.MessageContentImage+"."+semconv.ImageURL): "https://example.com/paris.png",
		contentKey(semconv.LLMInputMessages, 0, 2, semconv.MessageContentType):                       "text",
		contentKey(semconv.LLMInputMessages, 0, 2, semconv.MessageContentText):                       "Use Celsius.",
		semconv.LLMInputMessageRoleKey(1):                                                            "assistant",
		semconv.LLMInputMessageToolCallKey(1, 0, semconv.ToolCallID):                                 "call_abc",
		semconv.LLMInputMessageToolCallKey(1, 0, semconv.ToolCallFunctionName):                       "get_weather",
		semconv.LLMInputMessageToolCallKey(1, 0, semconv.ToolCallFunctionArgumentsJSON):              `{"city":"Paris"}`,
		semconv.LLMInputMessageRoleKey(2):                                                            "tool",
		semconv.LLMInputMessageToolCallIDKey(2):                                                      "call_abc",
		semconv.LLMInputMessageContentKey(2):                                                         `{"temp_c":18}`,
		semconv.LLMOutputMessageRoleKey(0):                                                           "assistant",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentType):                      "text",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText):                      "Observability is seeing inside a system.",
		semconv.OutputValue:                             textResponse,
		semconv.OutputMimeType:                          semconv.MimeTypeJSON,
		semconv.LLMTokenCountPrompt:                     int64(20),
		semconv.LLMTokenCountCompletion:                 int64(12),
		semconv.LLMTokenCountTotal:                      int64(32),
		semconv.LLMTokenCountPromptDetailsCacheRead:     int64(4),
		semconv.LLMTokenCountCompletionDetailsReasoning: int64(7),
	})
}

func TestResponses_OtherItemTypes(t *testing.T) {
	// Drive the middleware with raw bodies to cover item shapes the
	// SDK's param helpers make awkward to build: an EasyInputMessage
	// without "type", custom tool calls, a function_call_output whose
	// output is a content list, computer use, hosted tool calls,
	// refusals, an item without a type that has no content (not a
	// message, as in Python), and an unknown item type. Skipped items
	// keep their index.
	reqBody := `{"model":"gpt-6.1-sol","input":[
		{"role":"developer","content":"Be terse."},
		{"type":"custom_tool_call","call_id":"call_c","name":"run_sql","input":"SELECT 1"},
		{"type":"custom_tool_call_output","call_id":"call_c","output":"1"},
		{"type":"item_reference","id":"msg_0"},
		{"type":"function_call_output","call_id":"call_f","output":[{"type":"input_text","text":"done"}]},
		{"type":"computer_call","id":"cu_1","call_id":"call_cu","action":{"type":"click","x":1,"y":2},"pending_safety_checks":[],"status":"completed"},
		{"type":"computer_call_output","call_id":"call_cu","output":{"type":"computer_screenshot","image_url":"data:image/png;base64,AAAA"}},
		{"role":"user"}
	]}`
	respBody := `{"id":"resp_1","object":"response","model":"gpt-6.1-sol","output":[
		{"type":"web_search_call","id":"ws_1","status":"completed"},
		{"type":"file_search_call","id":"fs_1","status":"completed","queries":["q"]},
		{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"I can't help with that."}]},
		{"type":"computer_call","id":"cu_2","call_id":"call_cu2","action":{"type":"screenshot"},"pending_safety_checks":[],"status":"completed"}
	]}`

	span := runResponses(t, reqBody, respBody)
	assertExactAttrs(t, attrMap(span.Attributes()), map[string]any{
		semconv.OpenInferenceSpanKind:                                semconv.SpanKindLLM,
		semconv.LLMSystem:                                            semconv.LLMSystemOpenAI,
		semconv.LLMProvider:                                          semconv.LLMProviderOpenAI,
		semconv.LLMModelName:                                         "gpt-6.1-sol",
		semconv.LLMInvocationParameters:                              `{"model":"gpt-6.1-sol"}`,
		semconv.InputValue:                                           reqBody,
		semconv.InputMimeType:                                        semconv.MimeTypeJSON,
		semconv.LLMInputMessageRoleKey(0):                            "developer",
		semconv.LLMInputMessageContentKey(0):                         "Be terse.",
		semconv.LLMInputMessageRoleKey(1):                            "assistant",
		semconv.LLMInputMessageToolCallKey(1, 0, semconv.ToolCallID): "call_c",
		semconv.LLMInputMessageToolCallKey(1, 0, semconv.ToolCallFunctionName):          "run_sql",
		semconv.LLMInputMessageToolCallKey(1, 0, semconv.ToolCallFunctionArgumentsJSON): `{"input":"SELECT 1"}`,
		semconv.LLMInputMessageRoleKey(2):                                               "tool",
		semconv.LLMInputMessageToolCallIDKey(2):                                         "call_c",
		semconv.LLMInputMessageContentKey(2):                                            "1",
		// item_reference (index 3) is skipped; the next item stays at 4.
		semconv.LLMInputMessageRoleKey(4):                                       "tool",
		semconv.LLMInputMessageToolCallIDKey(4):                                 "call_f",
		semconv.LLMInputMessageContentKey(4):                                    `[{"type":"input_text","text":"done"}]`,
		semconv.LLMOutputMessageRoleKey(0):                                      "assistant",
		semconv.LLMOutputMessageToolCallKey(0, 0, semconv.ToolCallID):           "ws_1",
		semconv.LLMOutputMessageToolCallKey(0, 0, semconv.ToolCallFunctionName): "web_search_call",
		semconv.LLMOutputMessageRoleKey(1):                                      "assistant",
		semconv.LLMOutputMessageToolCallKey(1, 0, semconv.ToolCallID):           "fs_1",
		semconv.LLMOutputMessageToolCallKey(1, 0, semconv.ToolCallFunctionName): "file_search_call",
		semconv.LLMOutputMessageRoleKey(2):                                      "assistant",
		contentKey(semconv.LLMOutputMessages, 2, 0, semconv.MessageContentType): "text",
		contentKey(semconv.LLMOutputMessages, 2, 0, semconv.MessageContentText): "I can't help with that.",
		// computer_call follows Python: an assistant tool call with only
		// the call id. computer_call_output is a tool message with no
		// content.
		semconv.LLMInputMessageRoleKey(5):                             "assistant",
		semconv.LLMInputMessageToolCallKey(5, 0, semconv.ToolCallID):  "call_cu",
		semconv.LLMInputMessageRoleKey(6):                             "tool",
		semconv.LLMInputMessageToolCallIDKey(6):                       "call_cu",
		semconv.LLMOutputMessageRoleKey(3):                            "assistant",
		semconv.LLMOutputMessageToolCallKey(3, 0, semconv.ToolCallID): "call_cu2",
		semconv.OutputValue:                                           respBody,
		semconv.OutputMimeType:                                        semconv.MimeTypeJSON,
	})
}

// responsesTextOutputAttrs returns the span-level and response-side
// attributes produced by textResponse.
func responsesTextOutputAttrs() map[string]any {
	return map[string]any{
		semconv.OpenInferenceSpanKind:      semconv.SpanKindLLM,
		semconv.LLMSystem:                  semconv.LLMSystemOpenAI,
		semconv.LLMProvider:                semconv.LLMProviderOpenAI,
		semconv.LLMOutputMessageRoleKey(0): "assistant",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentType): "text",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText): "Observability is seeing inside a system.",
		semconv.OutputValue:                             textResponse,
		semconv.OutputMimeType:                          semconv.MimeTypeJSON,
		semconv.LLMTokenCountPrompt:                     int64(20),
		semconv.LLMTokenCountCompletion:                 int64(12),
		semconv.LLMTokenCountTotal:                      int64(32),
		semconv.LLMTokenCountPromptDetailsCacheRead:     int64(4),
		semconv.LLMTokenCountCompletionDetailsReasoning: int64(7),
	}
}

// runResponses drives the middleware directly with a raw request body
// and a canned 200 JSON response, for item shapes the SDK's param
// helpers make awkward to build, and returns the ended span.
func runResponses(t *testing.T, reqBody, respBody string, opts ...openaiotel.Option) trace.ReadOnlySpan {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	mw := openaiotel.Middleware(tp.Tracer("test"), opts...)

	req, err := http.NewRequest(http.MethodPost, "https://api.openai.com/v1/responses", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	resp, err := mw(req, func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(respBody)),
		}, nil
	})
	if err != nil {
		t.Fatalf("middleware: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	_ = tp.ForceFlush(context.Background())

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(spans))
	}
	return spans[0]
}

func TestResponses_InputImages(t *testing.T) {
	big := "data:image/png;base64," + strings.Repeat("A", 32_001)
	reqBody := `{"model":"gpt-6.1-sol","input":[{"role":"user","content":[` +
		`{"type":"input_text","text":"What is in these?"},` +
		`{"type":"input_image","image_url":"https://example.com/cat.png","detail":"auto"},` +
		`{"type":"input_image","image_url":"` + big + `"},` +
		`{"type":"input_image","file_id":"file_1"}` +
		`]}]}`
	imageKey := func(k int) string {
		return contentKey(semconv.LLMInputMessages, 0, k, semconv.MessageContentImage+"."+semconv.ImageURL)
	}
	typeKey := func(k int) string { return contentKey(semconv.LLMInputMessages, 0, k, semconv.MessageContentType) }

	t.Run("recorded", func(t *testing.T) {
		span := runResponses(t, reqBody, textResponse)
		want := responsesTextOutputAttrs()
		for k, v := range map[string]any{
			semconv.LLMModelName:              "gpt-6.1-sol-2026-09-01",
			semconv.LLMInvocationParameters:   `{"model":"gpt-6.1-sol"}`,
			semconv.InputMimeType:             semconv.MimeTypeJSON,
			semconv.LLMInputMessageRoleKey(0): "user",
			typeKey(0):                        "text",
			contentKey(semconv.LLMInputMessages, 0, 0, semconv.MessageContentText): "What is in these?",
			typeKey(1):  "image",
			imageKey(1): "https://example.com/cat.png",
			// Base64 data URIs over Python's default 32,000-character
			// limit are redacted, in the attribute and in input.value.
			typeKey(2):  "image",
			imageKey(2): instrumentation.RedactedValue,
			// The file_id image (index 3) has no URL and is skipped, as
			// in Python. input.value is re-encoded only because an image
			// was redacted.
			semconv.InputValue: `{"input":[{"content":[` +
				`{"text":"What is in these?","type":"input_text"},` +
				`{"detail":"auto","image_url":"https://example.com/cat.png","type":"input_image"},` +
				`{"image_url":"__REDACTED__","type":"input_image"},` +
				`{"file_id":"file_1","type":"input_image"}` +
				`],"role":"user"}],"model":"gpt-6.1-sol"}`,
		} {
			want[k] = v
		}
		assertExactAttrs(t, attrMap(span.Attributes()), want)
	})

	t.Run("hidden", func(t *testing.T) {
		attrs := attrMap(runResponses(t, reqBody, textResponse,
			openaiotel.WithTraceConfig(instrumentation.TraceConfig{HideInputImages: true})).Attributes())
		// The URL is dropped but the part keeps its type, as Python's
		// TraceConfig.mask does; text parts are unaffected.
		for _, k := range []string{imageKey(1), imageKey(2)} {
			if v, present := attrs[k]; present {
				t.Errorf("%s should be hidden, got %v", k, v)
			}
		}
		if got := attrs[typeKey(1)]; got != "image" {
			t.Errorf("image part type: got %v", got)
		}
		if got := attrs[contentKey(semconv.LLMInputMessages, 0, 0, semconv.MessageContentText)]; got != "What is in these?" {
			t.Errorf("text part: got %v", got)
		}
		input, _ := attrs[semconv.InputValue].(string)
		if strings.Contains(input, "example.com/cat.png") || strings.Contains(input, big) {
			t.Errorf("input.value should redact every image URL, got %.200s", input)
		}
	})
}

func TestResponses_ResponseParseFailureRecordsError(t *testing.T) {
	span := runResponses(t, `{"model":"gpt-6.1-sol","input":"hi"}`, `{this is not valid json}`)

	var foundException bool
	for _, e := range span.Events() {
		if e.Name == "exception" {
			foundException = true
		}
	}
	if !foundException {
		t.Errorf("expected exception event for parse failure, got events: %+v", span.Events())
	}
	if got := span.Status().Code; got == codes.Ok {
		t.Error("an unparseable response must not be marked OK")
	}
	attrs := attrMap(span.Attributes())
	for _, k := range []string{semconv.OutputValue, semconv.OutputMimeType, semconv.LLMTokenCountTotal} {
		if v, present := attrs[k]; present {
			t.Errorf("unparseable response should not set %s, got %v", k, v)
		}
	}
}

func TestResponses_AzureHostMapsProviderToAzure(t *testing.T) {
	canned := func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(textResponse)),
		}, nil
	}
	for _, url := range []string{
		"https://my-resource.openai.azure.com/openai/v1/responses",
		// openai-go/azure sends Responses calls to /openai/responses
		// (no deployment rewrite) with an api-version query.
		"https://my-resource.openai.azure.com/openai/responses?api-version=2025-04-01-preview",
		"https://my-resource.services.ai.azure.com/openai/v1/responses",
		"https://my-resource.cognitiveservices.azure.com:443/openai/v1/responses",
	} {
		t.Run(url, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
			mw := openaiotel.Middleware(tp.Tracer("test"))

			req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(`{"model":"gpt-6.1-sol","input":"hi"}`))
			if err != nil {
				t.Fatalf("NewRequest: %v", err)
			}
			resp, err := mw(req, canned)
			if err != nil {
				t.Fatalf("middleware: %v", err)
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()

			_ = tp.ForceFlush(context.Background())
			spans := recorder.Ended()
			if len(spans) != 1 {
				t.Fatalf("expected 1 span, got %d", len(spans))
			}
			if got := spans[0].Name(); got != responsesSpanName {
				t.Errorf("span name: got %q", got)
			}
			attrs := attrMap(spans[0].Attributes())
			if got := attrs[semconv.LLMProvider]; got != semconv.LLMProviderAzure {
				t.Errorf("llm.provider: got %v want %q", got, semconv.LLMProviderAzure)
			}
			if got := attrs[semconv.LLMSystem]; got != semconv.LLMSystemOpenAI {
				t.Errorf("llm.system: got %v", got)
			}
		})
	}
}

func TestResponses_ErrorResponse(t *testing.T) {
	var upstreamReq []byte
	server := serveJSON(t, http.StatusBadRequest,
		`{"error":{"message":"Unsupported parameter","type":"invalid_request_error","param":"temperature","code":"unsupported_parameter"}}`, &upstreamReq)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := openaisdk.NewClient(
		option.WithBaseURL(server.URL),
		option.WithAPIKey("test-key"),
		option.WithMaxRetries(0),
		option.WithMiddleware(openaiotel.Middleware(tp.Tracer("test"))),
	)

	_, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
		Model: "gpt-6.1-sol",
		Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("hi")},
	})
	if err == nil {
		t.Fatal("expected an error from a 400 response")
	}
	_ = tp.ForceFlush(context.Background())

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(spans))
	}
	if got := spans[0].Status(); got.Code != codes.Error || got.Description != "Bad Request" {
		t.Errorf("span status: got %+v want Error/Bad Request", got)
	}
	// Only request-side attributes: no output, output messages, or
	// token counts parsed out of the error body.
	assertExactAttrs(t, attrMap(spans[0].Attributes()), map[string]any{
		semconv.OpenInferenceSpanKind:        semconv.SpanKindLLM,
		semconv.LLMSystem:                    semconv.LLMSystemOpenAI,
		semconv.LLMProvider:                  semconv.LLMProviderOpenAI,
		semconv.LLMModelName:                 "gpt-6.1-sol",
		semconv.LLMInvocationParameters:      `{"model":"gpt-6.1-sol"}`,
		semconv.InputValue:                   string(upstreamReq),
		semconv.InputMimeType:                semconv.MimeTypeJSON,
		semconv.LLMInputMessageRoleKey(0):    "user",
		semconv.LLMInputMessageContentKey(0): "hi",
	})
}

func TestResponses_TransportErrorRecordsException(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	mw := openaiotel.Middleware(tp.Tracer("test"))

	req, err := http.NewRequest(http.MethodPost, "https://api.openai.com/v1/responses", strings.NewReader(`{"model":"gpt-6.1-sol","input":"hi"}`))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	_, err = mw(req, func(*http.Request) (*http.Response, error) {
		return nil, errors.New("connection reset")
	})
	if err == nil {
		t.Fatal("expected the transport error to propagate")
	}
	_ = tp.ForceFlush(context.Background())

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(spans))
	}
	if got := spans[0].Status(); got.Code != codes.Error || got.Description != "connection reset" {
		t.Errorf("span status: got %+v", got)
	}
	var foundException bool
	for _, e := range spans[0].Events() {
		if e.Name == "exception" {
			foundException = true
		}
	}
	if !foundException {
		t.Errorf("expected exception event, got %+v", spans[0].Events())
	}
}

// completedResponse is the Response object carried by the
// response.completed event in the streaming tests.
const completedResponse = `{"id":"resp_s","object":"response","status":"completed","model":"gpt-6.1-sol-2026-09-01",` +
	`"output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed",` +
	`"content":[{"type":"output_text","text":"hi there","annotations":[]}]}],` +
	`"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7,` +
	`"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}}`

// responsesStream is a Responses SSE stream with a malformed event in
// the middle; the middleware must skip it without affecting the caller.
const responsesStream = "event: response.created\n" +
	"data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_s\",\"status\":\"in_progress\"}}\n\n" +
	"event: response.output_text.delta\n" +
	"data: {not json\n\n" +
	"event: response.output_text.delta\r\n" +
	"data: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi there\"}\r\n\r\n" +
	"event: response.completed\n" +
	"data: {\"type\":\"response.completed\",\"sequence_number\":2,\"response\":" + completedResponse + "}\n\n"

const streamRequest = `{"model":"gpt-6.1-sol","stream":true,"input":"hi"}`

// streamRequestAttrs are the request-side attributes of streamRequest.
func streamRequestAttrs() map[string]any {
	return map[string]any{
		semconv.OpenInferenceSpanKind:        semconv.SpanKindLLM,
		semconv.LLMSystem:                    semconv.LLMSystemOpenAI,
		semconv.LLMProvider:                  semconv.LLMProviderOpenAI,
		semconv.LLMModelName:                 "gpt-6.1-sol",
		semconv.LLMInvocationParameters:      `{"model":"gpt-6.1-sol","stream":true}`,
		semconv.InputValue:                   streamRequest,
		semconv.InputMimeType:                semconv.MimeTypeJSON,
		semconv.LLMInputMessageRoleKey(0):    "user",
		semconv.LLMInputMessageContentKey(0): "hi",
	}
}

// streamCompletedAttrs adds the attributes recorded from
// completedResponse to the request-side ones.
func streamCompletedAttrs() map[string]any {
	want := streamRequestAttrs()
	for k, v := range map[string]any{
		semconv.LLMModelName:               "gpt-6.1-sol-2026-09-01",
		semconv.LLMOutputMessageRoleKey(0): "assistant",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentType): "text",
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText): "hi there",
		semconv.OutputValue:                             completedResponse,
		semconv.OutputMimeType:                          semconv.MimeTypeJSON,
		semconv.LLMTokenCountPrompt:                     int64(5),
		semconv.LLMTokenCountCompletion:                 int64(2),
		semconv.LLMTokenCountTotal:                      int64(7),
		semconv.LLMTokenCountPromptDetailsCacheRead:     int64(0),
		semconv.LLMTokenCountCompletionDetailsReasoning: int64(0),
	} {
		want[k] = v
	}
	return want
}

// startStream sends streamRequest through the middleware with body as
// the SSE response body, and returns the wrapped response.
func startStream(t *testing.T, body io.Reader, opts ...openaiotel.Option) (*http.Response, *tracetest.SpanRecorder) {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	mw := openaiotel.Middleware(tp.Tracer("test"), opts...)

	req, err := http.NewRequest(http.MethodPost, "https://api.openai.com/v1/responses", strings.NewReader(streamRequest))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	resp, err := mw(req, func(*http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(body),
		}, nil
	})
	if err != nil {
		t.Fatalf("middleware: %v", err)
	}
	return resp, recorder
}

func TestResponses_StreamingRecordsCompletedResponse(t *testing.T) {
	// Read one byte at a time so events and lines split across reads.
	resp, recorder := startStream(t, iotest.OneByteReader(strings.NewReader(responsesStream)))

	if got := len(recorder.Ended()); got != 0 {
		t.Fatalf("span ended before the caller read the stream (%d ended)", got)
	}
	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("drain body: %v", err)
	}
	if string(got) != responsesStream {
		t.Errorf("stream bytes changed in transit:\ngot  %q\nwant %q", got, responsesStream)
	}
	_ = resp.Body.Close()

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 ended span, got %d", len(spans))
	}
	if name := spans[0].Name(); name != responsesSpanName {
		t.Errorf("span name: got %q", name)
	}
	if got := spans[0].Status().Code; got != codes.Ok {
		t.Errorf("span status: got %s want Ok", got)
	}
	assertExactAttrs(t, attrMap(spans[0].Attributes()), streamCompletedAttrs())
}

func TestResponses_StreamingThroughSDK(t *testing.T) {
	// The SDK's own SSE decoder consumes the stream while the
	// middleware parses alongside it. The SDK rejects malformed events,
	// so this stream leaves that one out.
	stream := strings.Replace(responsesStream, "event: response.output_text.delta\ndata: {not json\n\n", "", 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		for _, chunk := range strings.SplitAfter(stream, "\n") {
			_, _ = w.Write([]byte(chunk))
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
		}
	}))
	defer server.Close()

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	sdkStream := client.Responses.NewStreaming(context.Background(), responses.ResponseNewParams{
		Model: "gpt-6.1-sol",
		Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("hi")},
	})
	var deltas strings.Builder
	var completedID string
	for sdkStream.Next() {
		switch event := sdkStream.Current(); event.Type {
		case "response.output_text.delta":
			deltas.WriteString(event.Delta.OfString)
		case "response.completed":
			completedID = event.Response.ID
		}
	}
	if err := sdkStream.Err(); err != nil {
		t.Fatalf("SDK stream: %v", err)
	}
	_ = sdkStream.Close()
	if deltas.String() != "hi there" || completedID != "resp_s" {
		t.Errorf("SDK saw deltas %q and completed id %q", deltas.String(), completedID)
	}

	_ = tp.ForceFlush(context.Background())
	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 ended span, got %d", len(spans))
	}
	if got := spans[0].Status().Code; got != codes.Ok {
		t.Errorf("span status: got %s want Ok", got)
	}
	attrs := attrMap(spans[0].Attributes())
	for k, v := range streamCompletedAttrs() {
		// input.value and the invocation params are the SDK's own
		// serialization of the request; the rest must match.
		if k == semconv.InputValue || k == semconv.LLMInvocationParameters {
			continue
		}
		if got := attrs[k]; got != v {
			t.Errorf("%s: got %v want %v", k, got, v)
		}
	}
}

func TestResponses_StreamingClosedEarlyEndsSpanWithoutOutput(t *testing.T) {
	resp, recorder := startStream(t, strings.NewReader(responsesStream))

	// Read only part of the stream, before response.completed, then
	// close it.
	if _, err := io.ReadFull(resp.Body, make([]byte, 40)); err != nil {
		t.Fatalf("read: %v", err)
	}
	_ = resp.Body.Close()

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("closing the body should end the span, got %d ended", len(spans))
	}
	if got := spans[0].Status().Code; got != codes.Unset {
		t.Errorf("span status: got %s want Unset", got)
	}
	assertExactAttrs(t, attrMap(spans[0].Attributes()), streamRequestAttrs())
}

func TestResponses_StreamingMalformedCompletedEventIsIgnored(t *testing.T) {
	const stream = "event: response.output_text.delta\n" +
		"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n" +
		"event: response.completed\n" +
		"data: {\"type\":\"response.completed\",\"response\":null}\n\n" +
		"event: response.completed\n" +
		"data: {\"type\":\"response.completed\",\"response\":{truncated\n\n"
	resp, recorder := startStream(t, strings.NewReader(stream))

	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("drain body: %v", err)
	}
	if string(got) != stream {
		t.Errorf("stream bytes changed in transit: got %q", got)
	}
	_ = resp.Body.Close()

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 ended span, got %d", len(spans))
	}
	if len(spans[0].Events()) != 0 {
		t.Errorf("a malformed event should not record errors, got %+v", spans[0].Events())
	}
	assertExactAttrs(t, attrMap(spans[0].Attributes()), streamRequestAttrs())
}

func TestResponses_StreamingReadErrorIsNotMarkedOK(t *testing.T) {
	// The completed event arrives, then the connection breaks: output
	// attributes are recorded, but the Error status must stand.
	body := io.MultiReader(strings.NewReader(responsesStream), iotest.ErrReader(errors.New("connection reset")))
	resp, recorder := startStream(t, body)

	_, err := io.ReadAll(resp.Body)
	if err == nil {
		t.Fatal("expected the read error to reach the caller")
	}
	_ = resp.Body.Close()

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("expected 1 ended span, got %d", len(spans))
	}
	if got := spans[0].Status(); got.Code != codes.Error || got.Description != "connection reset" {
		t.Errorf("span status: got %+v want Error/connection reset", got)
	}
	assertExactAttrs(t, attrMap(spans[0].Attributes()), streamCompletedAttrs())
}

func TestResponses_StreamingRecordsIncompleteOrFailedResponse(t *testing.T) {
	// A stream can end with response.incomplete (here max_output_tokens
	// was reached) or response.failed instead of response.completed.
	// Both carry the partial output and the billed usage.
	const usage = `"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}`
	const output = `"output":[{"type":"message","id":"msg_1","role":"assistant","status":"incomplete",` +
		`"content":[{"type":"output_text","text":"hi there","annotations":[]}]}]`
	for _, tc := range []struct {
		event    string
		response string
		status   trace.Status
	}{
		{
			event: "response.incomplete",
			response: `{"id":"resp_s","object":"response","status":"incomplete","model":"gpt-6.1-sol-2026-09-01",` +
				`"incomplete_details":{"reason":"max_output_tokens"},` + output + `,` + usage + `}`,
			status: trace.Status{Code: codes.Ok},
		},
		{
			event: "response.failed",
			response: `{"id":"resp_s","object":"response","status":"failed","model":"gpt-6.1-sol-2026-09-01",` +
				`"error":{"code":"server_error","message":"The model failed to respond."},` + output + `,` + usage + `}`,
			status: trace.Status{Code: codes.Error, Description: "The model failed to respond."},
		},
	} {
		t.Run(tc.event, func(t *testing.T) {
			stream := "event: response.output_text.delta\n" +
				"data: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi there\"}\n\n" +
				"event: " + tc.event + "\n" +
				"data: {\"type\":\"" + tc.event + "\",\"sequence_number\":2,\"response\":" + tc.response + "}\n\n"
			resp, recorder := startStream(t, strings.NewReader(stream))
			if _, err := io.ReadAll(resp.Body); err != nil {
				t.Fatalf("drain body: %v", err)
			}
			_ = resp.Body.Close()

			spans := recorder.Ended()
			if len(spans) != 1 {
				t.Fatalf("expected 1 ended span, got %d", len(spans))
			}
			if got := spans[0].Status(); got != tc.status {
				t.Errorf("span status: got %+v want %+v", got, tc.status)
			}
			want := streamRequestAttrs()
			for k, v := range map[string]any{
				semconv.LLMModelName:               "gpt-6.1-sol-2026-09-01",
				semconv.LLMOutputMessageRoleKey(0): "assistant",
				contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentType): "text",
				contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText): "hi there",
				semconv.OutputValue:             tc.response,
				semconv.OutputMimeType:          semconv.MimeTypeJSON,
				semconv.LLMTokenCountPrompt:     int64(5),
				semconv.LLMTokenCountCompletion: int64(2),
				semconv.LLMTokenCountTotal:      int64(7),
			} {
				want[k] = v
			}
			assertExactAttrs(t, attrMap(spans[0].Attributes()), want)
		})
	}
}

func TestResponses_OtherResponsesEndpointsUntouched(t *testing.T) {
	server := serveJSON(t, http.StatusOK, textResponse, nil)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	// GET /responses/{id} and POST /responses/{id}/cancel are not model
	// calls and must not produce LLM spans.
	_, _ = client.Responses.Get(context.Background(), "resp_123", responses.ResponseGetParams{})
	_, _ = client.Responses.Cancel(context.Background(), "resp_123")

	_ = tp.ForceFlush(context.Background())
	if got := len(recorder.Ended()); got != 0 {
		t.Errorf("non-create responses endpoints should not produce spans, got %d", got)
	}
}

func TestResponses_SuppressedContextEmitsNoSpan(t *testing.T) {
	server := serveJSON(t, http.StatusOK, textResponse, nil)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	ctx := instrumentation.WithSuppression(context.Background())
	if _, err := client.Responses.New(ctx, responses.ResponseNewParams{
		Model: "gpt-6.1-sol",
		Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("hi")},
	}); err != nil {
		t.Fatalf("Responses.New: %v", err)
	}
	_ = tp.ForceFlush(context.Background())
	if got := len(recorder.Ended()); got != 0 {
		t.Errorf("suppressed context should produce no span, got %d", got)
	}
}

func TestResponses_ContextAttributesPropagateToSpan(t *testing.T) {
	server := serveJSON(t, http.StatusOK, textResponse, nil)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	ctx := context.Background()
	ctx = instrumentation.WithSession(ctx, "session-abc")
	ctx = instrumentation.WithUser(ctx, "user-xyz")
	ctx = instrumentation.WithMetadata(ctx, `{"team":"platform"}`)
	ctx = instrumentation.WithTags(ctx, "prod", "canary")

	if _, err := client.Responses.New(ctx, responses.ResponseNewParams{
		Model: "gpt-6.1-sol",
		Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("hi")},
	}); err != nil {
		t.Fatalf("Responses.New: %v", err)
	}
	_ = tp.ForceFlush(context.Background())

	attrs := attrMap(recorder.Ended()[0].Attributes())
	want := map[string]any{
		"session.id": "session-abc",
		"user.id":    "user-xyz",
		"metadata":   `{"team":"platform"}`,
		"tag.tags":   []string{"prod", "canary"},
	}
	for k, v := range want {
		if got := attrs[k]; !reflect.DeepEqual(got, v) {
			t.Errorf("%s: got %v want %v", k, got, v)
		}
	}
}

func TestResponses_HideTextRedactsMessageContent(t *testing.T) {
	server := serveJSON(t, http.StatusOK, `{"id":"resp_1","object":"response","model":"gpt-6.1-sol","output":[
		{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"secret reasoning"}]},
		{"type":"message","role":"assistant","content":[{"type":"output_text","text":"secret answer"}]}
	]}`, nil)

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp, openaiotel.WithTraceConfig(instrumentation.TraceConfig{
		HideInputText:  true,
		HideOutputText: true,
	}))

	_, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
		Model:        "gpt-6.1-sol",
		Instructions: openaisdk.String("secret instructions"),
		Input: responses.ResponseNewParamsInputUnion{OfInputItemList: responses.ResponseInputParam{
			responses.ResponseInputItemParamOfMessage("the secret password is 12345", responses.EasyInputMessageRoleUser),
			responses.ResponseInputItemParamOfFunctionCallOutput("call_abc", "secret tool output"),
		}},
	})
	if err != nil {
		t.Fatalf("Responses.New: %v", err)
	}
	_ = tp.ForceFlush(context.Background())

	attrs := attrMap(recorder.Ended()[0].Attributes())
	for _, k := range []string{
		semconv.LLMInputMessageContentKey(0),
		semconv.LLMInputMessageContentKey(1),
		semconv.LLMInputMessageContentKey(2),
		contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText),
		contentKey(semconv.LLMOutputMessages, 1, 0, semconv.MessageContentText),
	} {
		if got := attrs[k]; got != instrumentation.RedactedValue {
			t.Errorf("%s: got %v want %s", k, got, instrumentation.RedactedValue)
		}
	}
	// Structure stays: roles, content types, and the tool call id are
	// not text.
	want := map[string]any{
		semconv.LLMInputMessageRoleKey(2):                                       "tool",
		semconv.LLMInputMessageToolCallIDKey(2):                                 "call_abc",
		contentKey(semconv.LLMOutputMessages, 1, 0, semconv.MessageContentType): "text",
	}
	for k, v := range want {
		if got := attrs[k]; got != v {
			t.Errorf("%s: got %v want %v", k, got, v)
		}
	}
}

func TestResponses_HideInputsAndOutputs(t *testing.T) {
	server := serveJSON(t, http.StatusOK, textResponse, nil)

	t.Setenv(instrumentation.EnvHideInputs, "true")
	t.Setenv(instrumentation.EnvHideOutputs, "true")

	recorder := tracetest.NewSpanRecorder()
	tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
	client := newClient(t, server.URL, tp)

	_, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
		Model:        "gpt-6.1-sol",
		Instructions: openaisdk.String("secret instructions"),
		Input:        responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("secret input")},
		Tools:        []responses.ToolUnionParam{responses.ToolParamOfFunction("get_weather", nil, false)},
	})
	if err != nil {
		t.Fatalf("Responses.New: %v", err)
	}
	_ = tp.ForceFlush(context.Background())

	// Values are redacted; the mime types, messages, and tools are
	// dropped. Token counts and the model are never hidden.
	assertExactAttrs(t, attrMap(recorder.Ended()[0].Attributes()), map[string]any{
		semconv.OpenInferenceSpanKind:                   semconv.SpanKindLLM,
		semconv.LLMSystem:                               semconv.LLMSystemOpenAI,
		semconv.LLMProvider:                             semconv.LLMProviderOpenAI,
		semconv.LLMModelName:                            "gpt-6.1-sol-2026-09-01",
		semconv.LLMInvocationParameters:                 `{"model":"gpt-6.1-sol"}`,
		semconv.InputValue:                              instrumentation.RedactedValue,
		semconv.OutputValue:                             instrumentation.RedactedValue,
		semconv.LLMTokenCountPrompt:                     int64(20),
		semconv.LLMTokenCountCompletion:                 int64(12),
		semconv.LLMTokenCountTotal:                      int64(32),
		semconv.LLMTokenCountPromptDetailsCacheRead:     int64(4),
		semconv.LLMTokenCountCompletionDetailsReasoning: int64(7),
	})
}

func TestResponses_TargetedHideFlags(t *testing.T) {
	cases := []struct {
		name    string
		cfg     instrumentation.TraceConfig
		absent  []string
		present []string
	}{
		{
			name:    "HideInputMessages",
			cfg:     instrumentation.TraceConfig{HideInputMessages: true},
			absent:  []string{semconv.LLMInputMessageRoleKey(0), semconv.LLMInputMessageContentKey(0)},
			present: []string{semconv.InputValue, semconv.LLMToolKey(0), semconv.LLMOutputMessageRoleKey(0)},
		},
		{
			name:    "HideOutputMessages",
			cfg:     instrumentation.TraceConfig{HideOutputMessages: true},
			absent:  []string{semconv.LLMOutputMessageRoleKey(0), contentKey(semconv.LLMOutputMessages, 0, 0, semconv.MessageContentText)},
			present: []string{semconv.OutputValue, semconv.OutputMimeType, semconv.LLMInputMessageRoleKey(0)},
		},
		{
			name:    "HideLLMInvocationParameters",
			cfg:     instrumentation.TraceConfig{HideLLMInvocationParameters: true},
			absent:  []string{semconv.LLMInvocationParameters},
			present: []string{semconv.LLMModelName, semconv.InputValue},
		},
		{
			name:    "HideLLMTools",
			cfg:     instrumentation.TraceConfig{HideLLMTools: true},
			absent:  []string{semconv.LLMToolKey(0)},
			present: []string{semconv.LLMInputMessageRoleKey(0), semconv.InputValue},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := serveJSON(t, http.StatusOK, textResponse, nil)
			recorder := tracetest.NewSpanRecorder()
			tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
			client := newClient(t, server.URL, tp, openaiotel.WithTraceConfig(tc.cfg))

			_, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
				Model: "gpt-6.1-sol",
				Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("weather?")},
				Tools: []responses.ToolUnionParam{responses.ToolParamOfFunction("get_weather", nil, false)},
			})
			if err != nil {
				t.Fatalf("Responses.New: %v", err)
			}
			_ = tp.ForceFlush(context.Background())

			attrs := attrMap(recorder.Ended()[0].Attributes())
			for _, k := range tc.absent {
				if v, present := attrs[k]; present {
					t.Errorf("%s should be hidden, got %v", k, v)
				}
			}
			for _, k := range tc.present {
				if _, present := attrs[k]; !present {
					t.Errorf("%s should still be set", k)
				}
			}
		})
	}
}

func TestResponses_HideInputImagesCoversScreenshotsToolsAndParams(t *testing.T) {
	const (
		userImg       = "data:image/png;base64,USER_IMAGE_SECRET"
		screenshotImg = "data:image/png;base64,SCREENSHOT_SECRET"
		funcOutImg    = "data:image/png;base64,FUNC_OUT_SECRET"
		customOutImg  = "data:image/png;base64,CUSTOM_OUT_SECRET"
		promptVarImg  = "data:image/png;base64,PROMPT_VAR_SECRET"
		maskImg       = "data:image/png;base64,TOOL_MASK_SECRET"
		genCallB64    = "IMAGE_GEN_CALL_RESULT_SECRET"
	)

	reqBody := `{"model":"computer-use-preview",` +
		`"prompt":{"id":"pmpt_1","variables":{"ref":{"type":"input_image","image_url":"` + promptVarImg + `"}}},` +
		`"tools":[` +
		`{"type":"image_generation","input_image_mask":{"image_url":"` + maskImg + `"}},` +
		`{"type":"function","name":"upload_photo","parameters":{"type":"object","properties":{"image_url":{"type":"string","description":"photo url"}}}}` +
		`],` +
		`"input":[` +
		`{"role":"user","content":[{"type":"input_text","text":"Click submit"},{"type":"input_image","image_url":"` + userImg + `"}]},` +
		`{"type":"computer_call_output","call_id":"call_cu","output":{"type":"computer_screenshot","image_url":"` + screenshotImg + `"}},` +
		`{"type":"function_call_output","call_id":"call_fn","output":[{"type":"input_text","text":"scan result"},{"type":"input_image","image_url":"` + funcOutImg + `"}]},` +
		`{"type":"custom_tool_call_output","call_id":"call_ct","output":[{"type":"input_image","image_url":"` + customOutImg + `"}]},` +
		`{"type":"image_generation_call","id":"ig_1","status":"completed","result":"` + genCallB64 + `"}` +
		`]}`

	secrets := []string{userImg, screenshotImg, funcOutImg, customOutImg, promptVarImg, maskImg, genCallB64}

	t.Run("HideInputImages", func(t *testing.T) {
		span := runResponses(t, reqBody, textResponse,
			openaiotel.WithTraceConfig(instrumentation.TraceConfig{HideInputImages: true}))
		attrs := attrMap(span.Attributes())

		for k, v := range attrs {
			s, ok := v.(string)
			if !ok {
				continue
			}
			for _, secret := range secrets {
				if strings.Contains(s, secret) {
					t.Errorf("attr %s leaked image secret %q: %s", k, secret, s)
				}
			}
		}

		// Non-image content and schema properties named "image_url" stay intact.
		if got, _ := attrs[semconv.LLMInputMessageContentKey(2)].(string); !strings.Contains(got, "scan result") || !strings.Contains(got, instrumentation.RedactedValue) {
			t.Errorf("function_call_output message.content: got %q", got)
		}
		if got, _ := attrs[semconv.LLMInputMessageContentKey(3)].(string); !strings.Contains(got, instrumentation.RedactedValue) {
			t.Errorf("custom_tool_call_output message.content: got %q", got)
		}
		if got, _ := attrs[semconv.LLMInvocationParameters].(string); !strings.Contains(got, "pmpt_1") || !strings.Contains(got, instrumentation.RedactedValue) {
			t.Errorf("llm.invocation_parameters: got %q", got)
		}
		if got, _ := attrs[semconv.LLMToolKey(0)].(string); !strings.Contains(got, instrumentation.RedactedValue) {
			t.Errorf("llm.tools.0 (image_generation mask): got %q", got)
		}
		if got, _ := attrs[semconv.LLMToolKey(1)].(string); !strings.Contains(got, `"photo url"`) {
			t.Errorf("llm.tools.1 (function schema property named image_url) was corrupted: got %q", got)
		}
	})

	t.Run("HideInputImages_ComputerScreenshotOnly", func(t *testing.T) {
		// Reproduces the bytes.Contains("input_image") fast-path bypass:
		// a computer-use turn with no input_image anywhere in the body.
		onlyScreenshot := `{"model":"computer-use-preview","input":[` +
			`{"type":"computer_call_output","call_id":"call_cu","output":{"type":"computer_screenshot","image_url":"` + screenshotImg + `"}}` +
			`]}`
		span := runResponses(t, onlyScreenshot, textResponse,
			openaiotel.WithTraceConfig(instrumentation.TraceConfig{HideInputImages: true}))
		input, _ := attrMap(span.Attributes())[semconv.InputValue].(string)
		if strings.Contains(input, screenshotImg) {
			t.Errorf("input.value leaked computer_screenshot: %s", input)
		}
		if !strings.Contains(input, instrumentation.RedactedValue) {
			t.Errorf("input.value missing redaction sentinel: %s", input)
		}
	})

	t.Run("HideInputs_RedactsPromptVariableImageInInvocationParams", func(t *testing.T) {
		span := runResponses(t, reqBody, textResponse,
			openaiotel.WithTraceConfig(instrumentation.TraceConfig{HideInputs: true}))
		attrs := attrMap(span.Attributes())
		if got := attrs[semconv.InputValue]; got != instrumentation.RedactedValue {
			t.Errorf("input.value: got %v want %s", got, instrumentation.RedactedValue)
		}
		if got, _ := attrs[semconv.LLMInvocationParameters].(string); strings.Contains(got, promptVarImg) {
			t.Errorf("llm.invocation_parameters leaked prompt variable image under HideInputs: %s", got)
		}
	})

	t.Run("PositiveControl_SmallImagesRecordedWhenNotHidden", func(t *testing.T) {
		span := runResponses(t, reqBody, textResponse,
			openaiotel.WithTraceConfig(instrumentation.TraceConfig{}))
		attrs := attrMap(span.Attributes())
		input, _ := attrs[semconv.InputValue].(string)
		for _, secret := range secrets {
			if !strings.Contains(input, secret) {
				t.Errorf("input.value unexpectedly dropped small image %q when HideInputImages=false", secret)
			}
		}
		if got, _ := attrs[semconv.LLMInputMessageContentKey(2)].(string); !strings.Contains(got, funcOutImg) {
			t.Errorf("function_call_output message.content unexpectedly dropped small image: %s", got)
		}
		if got, _ := attrs[semconv.LLMInvocationParameters].(string); !strings.Contains(got, promptVarImg) {
			t.Errorf("llm.invocation_parameters unexpectedly dropped small image: %s", got)
		}
		if got, _ := attrs[semconv.LLMToolKey(0)].(string); !strings.Contains(got, maskImg) {
			t.Errorf("llm.tools.0 unexpectedly dropped small mask image: %s", got)
		}
	})

	t.Run("OversizedBase64RedactedEverywhereWithoutFlags", func(t *testing.T) {
		bigScreenshot := "data:image/png;base64," + strings.Repeat("S", 32_001)
		bigToolImg := "data:image/png;base64," + strings.Repeat("T", 32_001)
		bigPromptImg := "data:image/png;base64," + strings.Repeat("P", 32_001)
		bigMaskImg := "data:image/png;base64," + strings.Repeat("M", 32_001)
		bigGenResult := strings.Repeat("G", 32_001)

		bigReq := `{"model":"computer-use-preview",` +
			`"prompt":{"id":"pmpt_1","variables":{"ref":{"type":"input_image","image_url":"` + bigPromptImg + `"}}},` +
			`"tools":[{"type":"image_generation","input_image_mask":{"image_url":"` + bigMaskImg + `"}}],` +
			`"input":[` +
			`{"type":"computer_call_output","call_id":"call_cu","output":{"type":"computer_screenshot","image_url":"` + bigScreenshot + `"}},` +
			`{"type":"function_call_output","call_id":"call_fn","output":[{"type":"input_image","image_url":"` + bigToolImg + `"}]},` +
			`{"type":"image_generation_call","id":"ig_1","status":"completed","result":"` + bigGenResult + `"}` +
			`]}`

		span := runResponses(t, bigReq, textResponse,
			openaiotel.WithTraceConfig(instrumentation.TraceConfig{}))
		attrs := attrMap(span.Attributes())
		for _, oversized := range []string{bigScreenshot, bigToolImg, bigPromptImg, bigMaskImg, bigGenResult} {
			for k, v := range attrs {
				if s, ok := v.(string); ok && strings.Contains(s, oversized) {
					t.Errorf("attr %s leaked oversized base64 image", k)
				}
			}
		}
		if got, _ := attrs[semconv.LLMInputMessageContentKey(1)].(string); !strings.Contains(got, instrumentation.RedactedValue) {
			t.Errorf("function_call_output message.content did not redact oversized base64: %s", got)
		}
		if got, _ := attrs[semconv.LLMInvocationParameters].(string); !strings.Contains(got, instrumentation.RedactedValue) {
			t.Errorf("llm.invocation_parameters did not redact oversized base64: %s", got)
		}
		if got, _ := attrs[semconv.LLMToolKey(0)].(string); !strings.Contains(got, instrumentation.RedactedValue) {
			t.Errorf("llm.tools.0 did not redact oversized base64: %s", got)
		}
	})

	t.Run("SDK_EnvHideInputImages_ComputerScreenshotAndUserImage", func(t *testing.T) {
		t.Setenv(instrumentation.EnvHideInputImages, "true")
		server := serveJSON(t, http.StatusOK, textResponse, nil)
		recorder := tracetest.NewSpanRecorder()
		tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
		client := newClient(t, server.URL, tp)

		_, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
			Model: "computer-use-preview",
			Input: responses.ResponseNewParamsInputUnion{OfInputItemList: responses.ResponseInputParam{
				responses.ResponseInputItemParamOfInputMessage(responses.ResponseInputMessageContentListParam{
					{OfInputText: &responses.ResponseInputTextParam{Text: "What is on screen?"}},
					{OfInputImage: &responses.ResponseInputImageParam{ImageURL: openaisdk.String(userImg)}},
				}, "user"),
				responses.ResponseInputItemParamOfComputerCallOutput("call_cu", responses.ResponseComputerToolCallOutputScreenshotParam{
					ImageURL: openaisdk.String(screenshotImg),
				}),
			}},
		})
		if err != nil {
			t.Fatalf("Responses.New: %v", err)
		}
		_ = tp.ForceFlush(context.Background())

		spans := recorder.Ended()
		if len(spans) != 1 {
			t.Fatalf("expected 1 span, got %d", len(spans))
		}
		attrs := attrMap(spans[0].Attributes())
		for k, v := range attrs {
			if s, ok := v.(string); ok {
				if strings.Contains(s, userImg) || strings.Contains(s, screenshotImg) {
					t.Errorf("attr %s leaked image URL: %s", k, s)
				}
			}
		}
		input, _ := attrs[semconv.InputValue].(string)
		if strings.Count(input, instrumentation.RedactedValue) != 2 {
			t.Errorf("expected 2 redacted image URLs in input.value, got: %s", input)
		}
	})
}

func TestResponses_FailedStatusRedactedWhenHidingOutputsOrInputs(t *testing.T) {
	const (
		errMsg         = "The model produced invalid content: Patient Jane Roe, diagnosis CANARY-e219"
		failedResponse = `{"id":"resp_fail","object":"response","status":"failed","model":"gpt-6.1-sol",` +
			`"error":{"code":"server_error","message":"` + errMsg + `"},` +
			`"output":[],"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}`
		failedNoMsgResponse = `{"id":"resp_fail2","object":"response","status":"failed","model":"gpt-6.1-sol",` +
			`"output":[],"usage":{"input_tokens":5,"output_tokens":0,"total_tokens":5}}`
	)

	failedStream := "event: response.failed\n" +
		"data: {\"type\":\"response.failed\",\"sequence_number\":1,\"response\":" + failedResponse + "}\n\n"
	failedNoMsgStream := "event: response.failed\n" +
		"data: {\"type\":\"response.failed\",\"sequence_number\":1,\"response\":" + failedNoMsgResponse + "}\n\n"

	cases := []struct {
		name            string
		cfg             instrumentation.TraceConfig
		respBody        string
		streamBody      string
		wantDescription string
	}{
		{
			name:            "HideOutputs",
			cfg:             instrumentation.TraceConfig{HideOutputs: true},
			respBody:        failedResponse,
			streamBody:      failedStream,
			wantDescription: instrumentation.RedactedValue,
		},
		{
			name:            "HideInputs",
			cfg:             instrumentation.TraceConfig{HideInputs: true},
			respBody:        failedResponse,
			streamBody:      failedStream,
			wantDescription: instrumentation.RedactedValue,
		},
		{
			name:            "HideOutputs_EmptyErrorMessageStaysEmpty",
			cfg:             instrumentation.TraceConfig{HideOutputs: true},
			respBody:        failedNoMsgResponse,
			streamBody:      failedNoMsgStream,
			wantDescription: "",
		},
		{
			name:            "PositiveControl_NoHideFlags",
			cfg:             instrumentation.TraceConfig{},
			respBody:        failedResponse,
			streamBody:      failedStream,
			wantDescription: errMsg,
		},
	}

	for _, tc := range cases {
		t.Run("NonStreaming/"+tc.name, func(t *testing.T) {
			span := runResponses(t, `{"model":"gpt-6.1-sol","input":"hi"}`, tc.respBody,
				openaiotel.WithTraceConfig(tc.cfg))
			got := span.Status()
			if got.Code != codes.Error || got.Description != tc.wantDescription {
				t.Errorf("span status: got %+v want {Code:Error Description:%q}", got, tc.wantDescription)
			}
			if tc.cfg.HideOutputs {
				attrs := attrMap(span.Attributes())
				if attrs[semconv.OutputValue] != instrumentation.RedactedValue {
					t.Errorf("output.value: got %v want %s", attrs[semconv.OutputValue], instrumentation.RedactedValue)
				}
				if strings.Contains(got.Description, "CANARY-e219") {
					t.Errorf("span status description leaked canary: %q", got.Description)
				}
			}
		})

		t.Run("Streaming/"+tc.name, func(t *testing.T) {
			resp, recorder := startStream(t, strings.NewReader(tc.streamBody), openaiotel.WithTraceConfig(tc.cfg))
			if _, err := io.ReadAll(resp.Body); err != nil {
				t.Fatalf("drain body: %v", err)
			}
			_ = resp.Body.Close()

			spans := recorder.Ended()
			if len(spans) != 1 {
				t.Fatalf("expected 1 ended span, got %d", len(spans))
			}
			got := spans[0].Status()
			if got.Code != codes.Error || got.Description != tc.wantDescription {
				t.Errorf("span status: got %+v want {Code:Error Description:%q}", got, tc.wantDescription)
			}
			if tc.cfg.HideOutputs {
				attrs := attrMap(spans[0].Attributes())
				if attrs[semconv.OutputValue] != instrumentation.RedactedValue {
					t.Errorf("output.value: got %v want %s", attrs[semconv.OutputValue], instrumentation.RedactedValue)
				}
				if strings.Contains(got.Description, "CANARY-e219") {
					t.Errorf("span status description leaked canary: %q", got.Description)
				}
			}
		})
	}

	t.Run("SDK_EnvHideOutputs_NonStreamingAndStreaming", func(t *testing.T) {
		t.Setenv(instrumentation.EnvHideOutputs, "true")

		// Non-streaming via SDK.
		server := serveJSON(t, http.StatusOK, failedResponse, nil)
		recorder := tracetest.NewSpanRecorder()
		tp := trace.NewTracerProvider(trace.WithSpanProcessor(recorder))
		client := newClient(t, server.URL, tp)

		if _, err := client.Responses.New(context.Background(), responses.ResponseNewParams{
			Model: "gpt-6.1-sol",
			Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("hi")},
		}); err != nil {
			t.Fatalf("Responses.New: %v", err)
		}
		_ = tp.ForceFlush(context.Background())

		spans := recorder.Ended()
		if len(spans) != 1 {
			t.Fatalf("expected 1 span, got %d", len(spans))
		}
		if got := spans[0].Status(); got.Code != codes.Error || got.Description != instrumentation.RedactedValue {
			t.Errorf("non-streaming status: got %+v want Error/%s", got, instrumentation.RedactedValue)
		}

		// Streaming via SDK.
		streamServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(failedStream))
		}))
		defer streamServer.Close()

		streamRecorder := tracetest.NewSpanRecorder()
		streamTP := trace.NewTracerProvider(trace.WithSpanProcessor(streamRecorder))
		streamClient := newClient(t, streamServer.URL, streamTP)

		sdkStream := streamClient.Responses.NewStreaming(context.Background(), responses.ResponseNewParams{
			Model: "gpt-6.1-sol",
			Input: responses.ResponseNewParamsInputUnion{OfString: openaisdk.String("hi")},
		})
		for sdkStream.Next() {
		}
		if err := sdkStream.Err(); err != nil {
			t.Fatalf("SDK stream: %v", err)
		}
		_ = sdkStream.Close()
		_ = streamTP.ForceFlush(context.Background())

		streamSpans := streamRecorder.Ended()
		if len(streamSpans) != 1 {
			t.Fatalf("expected 1 streaming span, got %d", len(streamSpans))
		}
		if got := streamSpans[0].Status(); got.Code != codes.Error || got.Description != instrumentation.RedactedValue {
			t.Errorf("streaming status: got %+v want Error/%s", got, instrumentation.RedactedValue)
		}
	})
}
