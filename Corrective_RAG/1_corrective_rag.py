#---------------------------------------------------------------------------------------------------
# Setup + Imports
#---------------------------------------------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()


from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from typing import TypedDict, Literal, Annotated
import operator
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_tavily import TavilySearch
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END

#---------------------------------------------------------------------------------------------------
# Vector Store + Retriever
#---------------------------------------------------------------------------------------------------

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]



docs=[WebBaseLoader(url).load() for url in urls]
doc_list= [doc for subdoc in docs for doc in subdoc]
text_splitter= RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
chunks= text_splitter.split_documents(documents=doc_list)
vector_store= FAISS.from_documents(documents=chunks, embedding=OpenAIEmbeddings(model="text-embedding-3-small"))
retriever=vector_store.as_retriever()



#---------------------------------------------------------------------------------------------------
# LLM Model (OpenAI)
#---------------------------------------------------------------------------------------------------

llm=ChatOpenAI(model='gpt-5-mini')

#---------------------------------------------------------------------------------------------------
# Graph STATE
#---------------------------------------------------------------------------------------------------
class State(TypedDict):
    question:str
    retrieved_context:list[Document]
    generated_answer:str
    count:int
    should_web_search: Literal['yes', 'no']

#---------------------------------------------------------------------------------------------------
# Nodes + pydantic classes
#---------------------------------------------------------------------------------------------------

class Grade(BaseModel):
    grade:Literal['Relevant', 'Irrelevant']=Field(description="Grading each document in the context list by 'Relevant' or 'Irrelevant' to the user's question")



def retriever_node(state:State):
    """
    Retrieves relevant documents from the vector store using the user question.

    Inputs:
        state['question'] (str): User query

    Returns:
        dict:
            retrieved_context (list[Document]): Retrieved documents from vector store
    """
    print('---Retriever_Node---')
    question=state['question']
    context=retriever.invoke(question)
    return {'retrieved_context':context}



def grader_node(state:State):
    """
    Grades retrieved documents for relevance to the user question.

    Each document is classified as 'Relevant' or 'Irrelevant'.
    Irrelevant results may trigger web search.

    Inputs:
        state['question'] (str): User query
        state['retrieved_context'] (list[Document]): Retrieved documents

    Returns:
        dict:
            retrieved_context (list[Document]): Filtered relevant documents
            should_web_search (str): 'yes' if any irrelevent documents, else 'no'
            count (int): Number of irrelevant documents
    """
    print('---Grading_Node---')
    llm_grader=llm.with_structured_output(Grade)

    question=state['question']
    retrieved_context=state['retrieved_context']

    count=0
    relevant_documents = []
    web_search='no'

    template = """
You are a grader assessing relevance of retrieved context to the user's query.

Retrieved context:
{context}

User query:
{query}

Return only one word:
- Relevant
- Irrelevant
"""
    prompt = PromptTemplate(template=template,input_variables=["context", "query"])
    chain = prompt | llm_grader

    for doc in retrieved_context:
        grade=chain.invoke({'context':doc.page_content,'query':question})
        if grade.grade == 'Irrelevant':
            print('    ---Grading_Node: Irrelevant---')
            count+=1
            web_search='yes'
        elif grade.grade == 'Relevant':
            print('    ---Grading_Node: Relevant---')
            relevant_documents.append(doc)
    
    return {
        'retrieved_context':relevant_documents,
        'should_web_search':web_search,
        'count':count
    }



def query_rewriter_node(state:State):
    """
    Rewrites the user question into a web-search optimized query.

    The goal is to make the query clearer, shorter, and more suitable for search engines.

    Inputs:
        state['question'] (str): Original user question

    Returns:
        dict:
            question (str): Rewritten search-friendly query
    """
    print('---Query_Rewriter---')
    question=state['question']

    system_prompt = """
        Act as a question rewriter for web search.
        Rewrite the given question into ONE clear, concise, and search-optimized version.
        Do NOT explain your reasoning.
        Do NOT list multiple interpretations.
        Do NOT add extra commentary.
        Output ONLY the rewritten question.
    """

    human_prompt='Rewrite this question to make better suited for web search: {question}'

    prompt=ChatPromptTemplate.from_messages(
        [
            ('system',system_prompt),
            ('human',human_prompt)
        ]
    )
    chain= prompt | llm | StrOutputParser()
    new_rewrited_question=chain.invoke({'question':question})

    return {'question':new_rewrited_question}



def web_search_node(state:State):
    """
    Performs web search using Tavily and expands the context with external results.

    Used when vector store retrieval is insufficient.

    Inputs:
        state['question'] (str): Search query
        state['retrieved_context'] (list[Document]): Existing retrieved documents
        state.get('count') (int, optional): Number of irrelevant docs from grading

    Returns:
        dict:
            retrieved_context (list[Document]): Updated context including web results
    """
    print('---Tavily_Web_Search_Node---')
    question=state['question']
    documents=state['retrieved_context']
    count=state.get('count',3)

    tavily=TavilySearch(max_results=count)
    print('    ---Tavily Search Created---')
    search_result=tavily.invoke({'query':question})
    print('    ---Search Done---')
    for result in search_result['results']:
        print('            ---Appending Documents to list---')
        document=Document(page_content=result['content'])
        documents.append(document)
    
    return {'retrieved_context':documents}



def generate_answer_node(state: State):
    """
    Generates the final answer using only retrieved context.

    The model is restricted to:
    - Use only provided context
    - Avoid hallucination
    - Produce a concise and accurate response

    Inputs:
        state['question'] (str): User question
        state['retrieved_context'] (list[Document]): Final context

    Returns:
        dict:
            generated_answer (str): Final generated response
    """
    print('---Generating_Answer_Node---')
    question = state['question']
    context_docs = state['retrieved_context']

    # Prompt template for the LLM
    prompt_template = """
You are an assistant answering a user question using only the provided context.

Instructions:
- Use **only** the information in the context to answer the question.
- Do not use prior knowledge or assumptions.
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

    prompt = PromptTemplate(template=prompt_template, input_variables=['question', 'context'])
    context_joined = "\n".join(doc.page_content for doc in context_docs)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({'question': question, 'context': context_joined})

    return {'generated_answer': answer}



def should_generate(state:State)-> Literal['generate_answer', 'rewrite']:
    """
    Decides whether to generate an answer directly or trigger web search.

    Logic:
        - 'no' → generate_answer
        - 'yes' → rewrite (then web search)

    Inputs:
        state['should_web_search'] (str): Decision from grader node

    Returns:
        str:
            'generate_answer' → go to answer generation node
            'rewrite' → go to query rewriting node
    """
    should_web_search=state['should_web_search']
    if should_web_search=='yes':
        print('    ---Should Rewrite and Web Search---')
        return 'rewrite'
    elif should_web_search=='no':
        print('    ---Generate_Answer---')
        return 'generate_answer'
    
#---------------------------------------------------------------------------------------------------
# Building Graph
#---------------------------------------------------------------------------------------------------
graph_builder= StateGraph(State)

graph_builder.add_node('retriever',retriever_node)
graph_builder.add_node('grader',grader_node)
graph_builder.add_node('rewriter',query_rewriter_node)
graph_builder.add_node('web_searcher',web_search_node)
graph_builder.add_node('answer_generator', generate_answer_node)

graph_builder.add_edge(START,'retriever')
graph_builder.add_edge('retriever','grader')
graph_builder.add_conditional_edges('grader',should_generate,{'generate_answer':'answer_generator','rewrite':'rewriter'})
graph_builder.add_edge('rewriter','web_searcher')
graph_builder.add_edge('web_searcher','answer_generator')

graph=graph_builder.compile()


#---------------------------------------------------------------------------------------------------
# Main
#---------------------------------------------------------------------------------------------------

if __name__=='__main__':
    print("Corrective RAG Agent")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("Question: ")

        if question.lower() in {"quit", "exit"}:
            break

        result = graph.invoke(
            {
                "question": question,
            }
        )

        print("\nResult:")
        print(result['generated_answer'])
        print("-" * 80)