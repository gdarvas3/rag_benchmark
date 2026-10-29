import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompt_values import StringPromptValue

from ragbench.eval.judge import reasoning_free_llm


def test_judge_llm_strips_reasoning_before_ragas_parses():
    raw = '<think>let me weigh this</think>\n{"verdict": 1}'
    llm = reasoning_free_llm(FakeListChatModel(responses=[raw, raw]))
    prompt = StringPromptValue(text="judge this")
    sync = llm.generate_text(prompt)
    async_ = asyncio.run(llm.agenerate_text(prompt))
    for result in (sync, async_):
        g = result.generations[0][0]
        assert g.text == '{"verdict": 1}'
        assert g.message.content == '{"verdict": 1}'
