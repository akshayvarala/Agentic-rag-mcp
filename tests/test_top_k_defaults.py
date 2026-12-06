"""The public retrieval defaults use the measured k=5 operating point."""

import inspect

import pytest

from rag.agent.adapter import RAGAgent
from rag.calibration import calibrate_threshold
from rag.evaluation import evaluate
from rag.mcp.server import TOOLS
from rag.mcp.tools import RAGTools
from rag.pipeline import RAGPipeline
from rag.retrieval.retriever import Retriever


@pytest.mark.parametrize(
    "function",
    [
        RAGAgent.search,
        RAGPipeline.search,
        Retriever.retrieve,
        RAGTools.search,
        RAGTools.evaluate,
        evaluate,
        calibrate_threshold,
    ],
)
def test_public_python_api_defaults_to_five(function):
    assert inspect.signature(function).parameters["top_k"].default == 5


def test_mcp_tool_schemas_default_to_five():
    defaults = {
        tool.name: tool.input_schema["properties"]["top_k"]["default"]
        for tool in TOOLS
        if tool.name in {"rag.search", "rag.evaluate"}
    }
    assert defaults == {"rag.search": 5, "rag.evaluate": 5}


@pytest.mark.parametrize(
    ("argv", "handler"),
    [
        (["rag", "search", "example query"], "cmd_search"),
        (["rag", "evaluate", "fixture.json"], "cmd_evaluate"),
        (["rag", "calibrate-threshold", "fixture.json"], "cmd_calibrate"),
        (["rag", "compare", "fixture.json"], "cmd_compare"),
    ],
)
def test_cli_retrieval_commands_default_to_five(monkeypatch, argv, handler):
    from rag import cli

    captured = {}
    monkeypatch.setattr(cli.sys, "argv", argv)
    monkeypatch.setattr(cli, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli,
        handler,
        lambda args: captured.update(vars(args)),
    )

    cli.main()

    assert captured["top_k"] == 5
