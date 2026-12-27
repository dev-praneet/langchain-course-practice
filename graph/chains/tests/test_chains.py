from dotenv import load_dotenv

load_dotenv()

from ingestion import retriever
from graph.chains.retrieval_grader import GradedDocument, retrieval_grader





def test_retrieval_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_text = docs[1].page_content

    res: GradedDocument = retrieval_grader.invoke({"question": question, "document": doc_text})

    assert res.binary_score == "yes"


def test_retrieval_grader_answer_no() -> None:
    question = "how to make pizza"
    docs = retriever.invoke(question)
    doc_text = docs[1].page_content

    res: GradedDocument = retrieval_grader.invoke({
        "question": question,
        "document": doc_text
    })

    assert res.binary_score == "no"
