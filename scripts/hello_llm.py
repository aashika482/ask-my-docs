"""First LLM calls through LangChain: invoke, batch and stream (4 model calls)."""

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

from askdocs.config import load_settings


def demo_invoke(model):
    print("\n=== invoke: one request, one complete response ===")
    response = model.invoke(
        [
            SystemMessage(
                "You are a concise assistant for questions about AI research papers."
            ),
            HumanMessage("In two sentences, what is retrieval-augmented generation?"),
        ]
    )
    print("class:", type(response).__name__)
    print("content:", response.content)
    print("text:", response.text)
    print("response_metadata:", response.response_metadata)
    print("usage_metadata:", response.usage_metadata)


def demo_batch(model):
    print("\n=== batch: two questions, two responses ===")
    questions = [
        "In one sentence, what is a vector embedding?",
        "In one sentence, what is BM25?",
    ]
    responses = model.batch(questions)
    for question, response in zip(questions, responses, strict=True):
        print("Q:", question)
        print("A:", response.text)


def demo_stream(model):
    print("\n=== stream: one response, arriving in chunks ===")
    count = 0
    for chunk in model.stream("In three sentences, what does a reranker do in search?"):
        print(chunk.text, end="", flush=True)
        count += 1
    print("\nchunks received:", count)


def main():
    load_dotenv()
    llm = load_settings()["llm"]
    model = init_chat_model(llm["model"], model_provider=llm["provider"])

    demo_invoke(model)
    demo_batch(model)
    demo_stream(model)


if __name__ == "__main__":
    main()
