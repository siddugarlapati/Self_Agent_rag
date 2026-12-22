from types import SimpleNamespace
from langchain_core.documents import Document
from self_rag_agent import build_graph, ABSTAIN
import pytest

class Stub:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0
    def invoke(self, arg):
        self.calls += 1
        return self.fn(arg)

def decision(yes=True):
    return Stub(lambda _: SimpleNamespace(binary_score="yes" if yes else "no"))

def error(_):
    raise RuntimeError("provider error")

def components():
    return [Stub(lambda _: [Document(page_content="Fact A")]), decision(), decision(), decision(),
            Stub(lambda _: "Fact A")]

def test_verified_and_cache():
    a=components()
    agent=build_graph(*a, enable_cache=True)
    first=agent.invoke({"question":"What?"})
    second=agent.invoke({"question":"What?"})
    assert first["status"]=="verified" and second["cached"] and a[-1].calls==1
    b=components()
    b[-1]=Stub(lambda _: "Fact B")
    other=build_graph(*b,enable_cache=True)
    assert other.invoke({"question":"What?"})["generation"]=="Fact B"

@pytest.mark.parametrize("index",[1,2,3,4])
def test_failure_abstains(index):
    a=components();a[index]=Stub(error)
    result=build_graph(*a,max_retries=1).invoke({"question":"What?"})
    assert result["generation"]==ABSTAIN and result["status"]=="abstained"
    assert a[-1].calls<=2

def test_hallucination_loop_is_bounded():
    a=components();a[2]=decision(False)
    result=build_graph(*a,max_retries=2).invoke({"question":"What?"})
    assert result["status"]=="abstained"
    assert a[-1].calls==3

def test_answer_quality_rejection_is_bounded():
    a=components();a[3]=decision(False)
    result=build_graph(*a,max_retries=0).invoke({"question":"What?"})
    assert result["status"]=="abstained" and a[-1].calls==1

def test_no_evidence_does_not_generate():
    a=components();a[0]=Stub(lambda _: [])
    assert build_graph(*a).invoke({"question":"What?"})["status"]=="abstained"
    assert a[-1].calls==0

def test_opt_in_search_is_graded():
    a=components();a[0]=Stub(lambda _:[])
    found=build_graph(*a, search=lambda _: [Document(page_content="Fact A")])
    assert found.invoke({"question":"What?"})["status"]=="verified"
    a[1]=decision(False)
    rejected=build_graph(*a,search=lambda _: [Document(page_content="Off-topic")]).invoke({"question":"What?"})
    assert rejected["generation"]==ABSTAIN

def test_invalid_input():
    with pytest.raises(ValueError):
        build_graph(*components(),max_retries=6)
    with pytest.raises(ValueError):
        build_graph(*components()).invoke({"question":" "})
