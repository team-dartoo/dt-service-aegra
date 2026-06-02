from react_agent.tools import get_project_overview, lookup_stack_details


def test_get_project_overview_returns_key_sections():
    result = get_project_overview.invoke({})

    assert "frontend/" in result
    assert "aegra-service/" in result


def test_lookup_stack_details_handles_known_and_unknown_topics():
    assert "Aegra" in lookup_stack_details.invoke({"topic": "aegra"})
    assert "Available topics" in lookup_stack_details.invoke({"topic": "unknown"})
