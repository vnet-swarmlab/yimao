from sn_agent.runtime.context_item import (
    CONTEXT_ITEM_SCHEMA_VERSION,
    messages_to_context_items,
)
from sn_agent.runtime.message_origin import human_message, runtime_notice_message


def test_legacy_messages_are_classified_without_reordering():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
        {"role": "user", "content": "[RUNTIME OBSERVATIONS]\nstate\n[/RUNTIME OBSERVATIONS]"},
        {"role": "tool", "name": "read_file", "content": "result"},
    ]

    items = messages_to_context_items(messages, task_epoch=3)

    assert [item.kind for item in items] == [
        "system",
        "user_input",
        "user_input",
        "tool_result",
    ]
    assert [item.content for item in items] == [message["content"] for message in messages]
    assert all(item.task_epoch == 3 for item in items)
    assert all(item.schema_version == CONTEXT_ITEM_SCHEMA_VERSION for item in items)


def test_context_item_manifest_can_omit_raw_content():
    item = messages_to_context_items([{"role": "user", "content": "secret"}])[0]

    payload = item.to_dict(include_content=False)

    assert "content" not in payload
    assert payload["content_hash"]
    assert payload["estimated_tokens"] > 0


def test_runtime_notice_is_advisory_but_same_prefix_human_input_is_required():
    notice = runtime_notice_message(
        "[计划进度停滞检查点] generated",
        "plan_stagnation",
    )
    human = human_message("[计划进度停滞检查点] user-authored constraint")

    notice_item, human_item = messages_to_context_items([notice, human])

    assert notice_item.kind == "runtime_notice"
    assert notice_item.source == "runtime.notice.plan_stagnation"
    assert notice_item.required is False
    assert human_item.kind == "user_input"
    assert human_item.required is True
