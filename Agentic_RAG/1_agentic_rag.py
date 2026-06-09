#---------------------------------------------------------------------------------------------------
# Setups + Imports
#---------------------------------------------------------------------------------------------------

from dotenv import load_dotenv
load_dotenv()


from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.tools import tool
from langgraph.graph import MessagesState, StateGraph, START, END
from langchain.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from typing import Literal

#---------------------------------------------------------------------------------------------------
# Langchain Vector Store
#---------------------------------------------------------------------------------------------------
langchain_urls=[
    "https://docs.langchain.com/oss/python/langchain/overview",
    "https://docs.langchain.com/oss/python/langchain/quickstart",
    "https://docs.langchain.com/oss/python/langchain/philosophy",
    "https://docs.langchain.com/oss/python/langchain/agents",
    "https://docs.langchain.com/oss/python/langchain/models",
    "https://docs.langchain.com/oss/python/langchain/messages",
    "https://docs.langchain.com/oss/python/langchain/tools",
    "https://docs.langchain.com/oss/python/langchain/short-term-memory",
    "https://docs.langchain.com/oss/python/langchain/streaming/overview",
    "https://docs.langchain.com/oss/python/langchain/structured-output",
    "https://docs.langchain.com/oss/python/langchain/middleware/built-in",
    "https://docs.langchain.com/oss/python/langchain/guardrails",
    "https://docs.langchain.com/oss/python/langchain/runtime",
    "https://docs.langchain.com/oss/python/langchain/context-engineering",
    "https://docs.langchain.com/oss/python/langchain/mcp",
    "https://docs.langchain.com/oss/python/langchain/human-in-the-loop",
    "https://docs.langchain.com/oss/python/langchain/multi-agent/index",
]


lc_docs=[WebBaseLoader(url).load() for url in langchain_urls]
lc_docs_list= [doc for sublist in lc_docs for doc in sublist]

text_splitter=RecursiveCharacterTextSplitter(chunk_size=1500 , chunk_overlap=200)

lc_chunks= text_splitter.split_documents(documents=lc_docs_list)
langchain_vector_store=FAISS.from_documents(documents=lc_chunks, embedding= OpenAIEmbeddings(model='text-embedding-3-small'))
langchain_retriever= langchain_vector_store.as_retriever()

#---------------------------------------------------------------------------------------------------
# Langgraph Vector Store
#---------------------------------------------------------------------------------------------------
langgraph_urls=[
    "https://docs.langchain.com/oss/python/langgraph/overview",
    "https://docs.langchain.com/oss/python/langgraph/quickstart",
    "https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph",
    "https://docs.langchain.com/oss/python/langgraph/workflows-agents",
    "https://docs.langchain.com/oss/python/langgraph/persistence",
    "https://docs.langchain.com/oss/python/langgraph/durable-execution",
    "https://docs.langchain.com/oss/python/langgraph/streaming",
    "https://docs.langchain.com/oss/python/langgraph/interrupts",
    "https://docs.langchain.com/oss/python/langgraph/use-time-travel",
    "https://docs.langchain.com/oss/python/langgraph/add-memory",
    "https://docs.langchain.com/oss/python/langgraph/use-subgraphs",
    "https://docs.langchain.com/oss/python/langgraph/choosing-apis",
    "https://docs.langchain.com/oss/python/langgraph/graph-api",
    "https://docs.langchain.com/oss/python/langgraph/use-graph-api",
]


lg_docs=[WebBaseLoader(url).load() for url in langgraph_urls]
lg_docs_list= [doc for sublist in lg_docs for doc in sublist]
lg_chunks= text_splitter.split_documents(documents=lg_docs_list)
langgraph_vector_store=FAISS.from_documents(documents=lg_chunks, embedding= OpenAIEmbeddings(model='text-embedding-3-small'))
langgraph_retriever= langgraph_vector_store.as_retriever()

#---------------------------------------------------------------------------------------------------
# Retriver Tools
#---------------------------------------------------------------------------------------------------
@tool
def langchain_retriever_tool(query:str) ->str:
    """
    Retrieve LangChain-related context from a vector store retriever.

    Args:
        query (str): User query for semantic search over LangChain documents.

    Returns:
        str: Combined content of retrieved documents separated by double newlines.
    """
    print('    ---langchain_retriever_tool---')
    context = langchain_retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in context)

@tool
def langgraph_retriever_tool(query:str) ->str:
    """
    Retrieve LangGraph-related context from a vector store retriever.

    Args:
        query (str): User query for semantic search over LangGraph documents.

    Returns:
        str: Combined content of retrieved documents separated by double newlines.
    """
    print('    ---langgraph_retriever_tool---')
    context = langgraph_retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in context)

tools=[langchain_retriever_tool, langgraph_retriever_tool]

#---------------------------------------------------------------------------------------------------
# LLM
#---------------------------------------------------------------------------------------------------
llm= ChatOpenAI(model='gpt-5-mini', temperature=0.3)

#---------------------------------------------------------------------------------------------------
# Nodes
#---------------------------------------------------------------------------------------------------
def agent_node(state:MessagesState):
    print("---Agent Node---")
    llm_with_tools= llm.bind_tools(tools=tools)
    system_prompt = [SystemMessage(content="""
You are an intelligent assistant for a Retrieval-Augmented Generation (RAG) system.

You can use tools to retrieve context from:
- LangChain documentation
- LangGraph documentation

Follow these rules:
1. Always try to use tools when the question requires external knowledge.
2. Prefer LangChain tool for LangChain-related questions.
3. Prefer LangGraph tool for LangGraph-related questions.
4. If user's question is not related to LangChain nor LangGraph you can answer directly
""")]
    response=llm_with_tools.invoke(system_prompt + state['messages'])
    return {'messages':[response]}


retrieval_node=ToolNode(tools=tools)


def rewriter_node(state:MessagesState):
    print("---Rewriter Node---")
    question=state['messages'][0].content
    message="""
You are given a user question.

Your task is to:
1. Understand the underlying semantic intent and meaning behind the question.
2. Rewrite it as a clearer, more specific, and well-formed question.
3. Preserve the original intent while improving clarity and usefulness.

Original question:
------------------
{question}
------------------

Improved question:
"""
    new_question=llm.invoke([HumanMessage(content=message.format(question=question))])
    return {'messages':new_question.content}


def answer_generator_node(state:MessagesState):
    print("---Generator Node---")
    question=state['messages'][0].content
    context=state['messages'][-1].content

    prompt_template = """
You are an assistant answering a user question using only the provided context.

Instructions:
- Use **only** the information in the context to answer the question.
- Do not use prior knowledge or make assumptions.
- Be clear, concise, and accurate.
- If helpful, quote or reference relevant parts of the context.

Context:
---------
{context}
---------

Question:
---------
{question}
---------

Answer:
"""
    prompt=PromptTemplate(template=prompt_template, input_variables=['context','question'])
    rag_chain= prompt | llm | StrOutputParser()
    answer=rag_chain.invoke({'context':context, "question": question})
    return {'messages':[answer]}



class Grade(BaseModel):
    context_grade:Literal['Relevant', 'Not Relevant']= Field(description="Relevance Score either 'Relevant' or 'Not Relevant'")

def grade_context(state:MessagesState) ->Literal['rewrite', 'generate']:
    query=state['messages'][0].content
    context=state['messages'][-1].content
    llm_grader=llm.with_structured_output(Grade)

    template="""You are a grader assessing relevance of retrieved context to the user's query.\n\n
    Here are the retrieved context: {context}\n
    Here is the user's query: {query}.\n\n
    If the context contains keywords or semantically related to the user's query/question return it as relevant.\n
    Use 'Relevant' or 'Not Relevant' as a grading score for the relevance, similarity, adn relation between the context and the question/ query.
    """
    
    prompt= PromptTemplate(template=template, input_variables=['context','query'])
    chain= prompt | llm_grader
    grade=chain.invoke({'context':context,'query':query})

    if grade.context_grade=='Relevant':
        print("    ---Context Relevant to Query---")
        return 'generate'
    elif grade.context_grade=='Not Relevant':
        print("    ---Context Not Relevant to Query---")
        return 'rewrite'


#---------------------------------------------------------------------------------------------------
# Graph Build
#---------------------------------------------------------------------------------------------------
agent_builder=StateGraph(MessagesState)

agent_builder.add_node('agent',agent_node)
agent_builder.add_node('retrieval_tools',retrieval_node)
agent_builder.add_node('rewriter',rewriter_node)
agent_builder.add_node('answer_generator',answer_generator_node)

agent_builder.add_edge(START,'agent')
agent_builder.add_conditional_edges('agent', tools_condition, {'tools':'retrieval_tools', END: END})
agent_builder.add_conditional_edges('retrieval_tools',grade_context, {'rewrite':'rewriter', 'generate':'answer_generator'})
agent_builder.add_edge('rewriter','agent')
agent_builder.add_edge('answer_generator',END)

agent_graph=agent_builder.compile()


#---------------------------------------------------------------------------------------------------
# Main
#---------------------------------------------------------------------------------------------------

if __name__=='__main__':
    print("Agentic RAG Agent")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("Question: ")

        if question.lower() in {"quit", "exit"}:
            break

        result = agent_graph.invoke(
            {
                "messages": question,
            }
        )

        print("\nResult:")
        print(result["messages"][-1].content)
        print("-" * 80)













