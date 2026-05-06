"""
Grading functions - these check if docs/answers are good or not.

Using structured outputs so the LLM returns yes/no instead of rambling.
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import Literal


# Models for getting structured yes/no responses
class GradeDocuments(BaseModel):
    """Is the document relevant?"""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if relevant, 'no' if not"
    )


class GradeHallucinations(BaseModel):
    """Is the answer making stuff up?"""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if grounded in docs, 'no' if hallucinating"
    )


class GradeAnswer(BaseModel):
    """Does the answer actually answer the question?"""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if it answers the question, 'no' if not"
    )


def create_retrieval_grader():
    """Grades if a document is relevant to the question"""
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(GradeDocuments)
    
    # Prompt for relevance checking - made less strict
    system_prompt = """You're checking if a document is relevant to a question.
    
    Be somewhat lenient - if the document has keywords, concepts, or context that could 
    help answer the question, mark it as relevant. Only mark as 'no' if it's clearly unrelated.
    Just return 'yes' or 'no'."""
    
    grade_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ])
    
    retrieval_grader = grade_prompt | structured_llm
    
    return retrieval_grader


def create_hallucination_grader():
    """Checks if the answer is making stuff up or is based on the docs"""
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(GradeHallucinations)
    
    # This one is important - catches when the model invents facts
    # Made less strict based on testing
    system_prompt = """Check if the answer is actually supported by the documents.
    
    Be reasonable - the answer doesn't need to quote the docs word-for-word. 
    If the core facts and claims are supported by the documents, that's good enough.
    
    'yes' = answer is based on the docs (even if paraphrased)
    'no' = answer has clearly made up info or unsupported claims"""
    
    hallucination_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ])
    
    hallucination_grader = hallucination_prompt | structured_llm
    
    return hallucination_grader


def create_answer_grader():
    """Checks if the answer actually answers what was asked"""
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(GradeAnswer)
    
    system_prompt = """Does the answer actually address the question?
    
    'yes' = it answers the question
    'no' = it doesn't really answer it"""
    
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ])
    
    answer_grader = answer_prompt | structured_llm
    
    return answer_grader
