from openinference.instrumentation.anthropic._content import (
    _get_message_contents_attributes,
)


def test_string_content_is_one_block() -> None:
    attributes = dict(_get_message_contents_attributes("llm.output_messages.0", "abc"))

    # A plain string is a single text block, not one block per character.
    assert (
        attributes["llm.output_messages.0.message.contents.0.message_content.type"] == "text"
    )
    assert (
        attributes["llm.output_messages.0.message.contents.0.message_content.text"] == "abc"
    )
    assert not any(".contents.1." in key for key in attributes)


def test_block_list_is_unchanged() -> None:
    attributes = dict(
        _get_message_contents_attributes(
            "llm.output_messages.0", [{"type": "text", "text": "hello"}]
        )
    )

    assert (
        attributes["llm.output_messages.0.message.contents.0.message_content.text"] == "hello"
    )
