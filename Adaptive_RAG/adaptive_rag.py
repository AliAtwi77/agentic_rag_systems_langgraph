#---------------------------------------------------------------------------------------------------
# Setup + Imports
#---------------------------------------------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()


from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from typing import TypedDict, Literal
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_tavily import TavilySearch
from langchain_core.output_parsers import StrOutputParser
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
doc_list=[doc for sublist in docs for doc in sublist]
text_splitter= RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
chunks=text_splitter.split_documents(documents=doc_list)
vector_store=FAISS.from_documents(documents=chunks, embedding=OpenAIEmbeddings(model='text-embedding-3-small'))
retriever=vector_store.as_retriever()

#---------------------------------------------------------------------------------------------------
# LLM (Anthropic)
#---------------------------------------------------------------------------------------------------
llm= ChatAnthropic(model='claude-opus-4-8')

#---------------------------------------------------------------------------------------------------
# State
#---------------------------------------------------------------------------------------------------
class State(TypedDict):
    question:str
    generated_answer:str
    context:list[Document]


#---------------------------------------------------------------------------------------------------
# Nodes + pydantic classes
#---------------------------------------------------------------------------------------------------
class Route_To_Select(BaseModel):
    route_decision:Literal['web_search','vs_retriever']=Field(description='Given a user question choose to route it to web search or to vector store retriever.')


class Grade_Context(BaseModel):
    context_grade:Literal['Relevant', 'Irrelevant']= Field( description= 'Evaluation grade either relevant context or irrelevant')


class Grade_Answer(BaseModel):
    grade:Literal['yes', 'no']=Field(description='Determine if the answer is based on retrieved context or not')


class Hallucination_Grading(BaseModel):
    grade:Literal['hallucinate', 'not_hallucinated']=Field(description='Determine if the answer is hallucinated or not')




def router_conditional_edge(state:State) -> Literal['web_search', 'vs_retriever']:
    """Node decides which route to select either web seacrh or RAG"""
    question=state['question']

    llm_router=llm.with_structured_output(Route_To_Select)

    system_prompt = """You are an expert query router responsible for directing user questions to the most appropriate information source.

You have access to two sources:
- **Vector Store**: Contains documents on agents, prompt engineering, and adversarial attacks.
- **Web Search**: Covers all other topics requiring up-to-date or external information.

Respond exclusively with one of the following:
- `vs_retriever` — to route the query to the vector store
- `web_search` — to route the query to web search
"""

    prompt=ChatPromptTemplate.from_messages(
        [
            ('system',system_prompt),
            ('human',"User's question: {question}")
        ]
    )

    rounting_chain= prompt | llm_router
    route= rounting_chain.invoke({'question':question})
    if route.route_decision == 'web_search':
        print('---ROUTE: WEB SEARCH ---')
        return 'web_search'
    elif route.route_decision == 'vs_retriever':
        print('---ROUTE: VECTOR STORE RETRIEVER ---')
        return 'vs_retriever'
    



def web_search_node(state:State):
    print('---WEB SEARCH NODE---')
    question=state['question']
    tavily=TavilySearch(max_results=3)
    search_result=tavily.invoke(question)
    foramtted_result='\n'.join(r['content'] for r in search_result['results'])
    document= Document(page_content=foramtted_result)
    return {'context':foramtted_result}




def vs_retriever_node(state:State):
    print('---Vector Store RETRIEVER NODE---')
    retrieved_context=retriever.invoke(state['question'])
    return {'context':retrieved_context}




def grade_retrieved_context_node(state:State):
    question=state['question']
    context=state['context']
    relevant_documents=[]
    llm_context_grader=llm.with_structured_output(Grade_Context)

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
    
    prompt=PromptTemplate(template=template,input_variables=['context','query'])
    chain= prompt | llm_context_grader
    
    for document in context:
        grade= chain.invoke({'context':document,'query':question})
        if grade.context_grade=='Relevant':
            print('    ---Grade: RELEVANT CONTEXT---')
            relevant_documents.append(document)
        else:
            print('    ---Grade: IRRELEVANT CONTEXT---')
            continue
    
    return {'context':relevant_documents}




def rewrite_question_node(state:State):
    print('---REWRITE QUESTION NODE---')
    system_prompt = """
Act as a question rewriter that converts an input question to a better version that is optimized for vectorstore retrieval.
Rewrite the given question into ONE clear, concise.
Do NOT explain your reasoning.
Do NOT list multiple interpretations.
Do NOT add extra commentary.
Output ONLY the rewritten question.
"""
    prompt=ChatPromptTemplate.from_messages([
        ('system',system_prompt),
        ('human','{question}')
    ])
    chain= prompt | llm | StrOutputParser()
    new_question=chain.invoke({'question':state['question']})

    return {'question':new_question}




def should_generate_conditional_edge(state:State) -> Literal['rewrite','generate']:
    if not state['context']:
        print('    ---DECISION : SHOULD REWRITE THE QUESTION')
        return 'rewrite'
    else:
        print('    ---DECISION : CAN GENERATE ANSWER')
        return 'generate'




def generate_answer_node(state:State):
    print('---GENERATING NODE---')
    question=state['question']
    documents=state['context'] 
    formatted_context= "\n".join(doc.page_content for doc in documents)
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
    chain= prompt | llm | StrOutputParser()
    answer=chain.invoke({'context':formatted_context,'question':question})
    return {'generated_answer':answer}
    



def answer_grading_conditional_edge(state:State):
    llm_answer_grader=llm.with_structured_output(Grade_Answer)
    llm_hallucination_grader=llm.with_structured_output(Hallucination_Grading)

    system_prompt_hallucination="""You are an evaluator tasked with determining whether an LLM's generated response is supported by a provided set of retrieved facts. 
    Assign a judgment: 'hallucinated' or 'not_hallucinated'. 
    Answer 'not_hallucinated' if the response is fully grounded in and supported by the given facts; otherwise, answer 'hallucinated'."""
    prompt_hallucination=ChatPromptTemplate.from_messages([
        ('system',system_prompt_hallucination),
        ('human',"User's question: {question}, retrieved context/facts: {context}")
    ])

    system_prompt_answer="""You are an evaluator determining whether an answer adequately addresses the given question.
Return a binary judgment: 'yes' or 'no'. Return 'yes' only if the answer resolves the question."""
    prompt_answer=ChatPromptTemplate.from_messages([
        ('system',system_prompt_answer),
        ('human',"User's question: {question}, LLM generated answer: {answer}")
    ])

    chain_h= prompt_hallucination | llm_hallucination_grader
    chain_a= prompt_answer | llm_answer_grader

    hallucinate_grading_result=chain_h.invoke({'question':state['question'], 'context':state['context']})
    answer_grading_result=chain_a.invoke({'question':state['question'],'answer':state['generated_answer']})

    if hallucinate_grading_result.grade=='not_hallucinated':
        print('    ---ANSWER HALLUCINATION GRADING: NOT_HALLUCINATED---')
        if answer_grading_result.grade=='yes':
            print("        ---DECISION: GENERATION ADDRESSES QUESTION---")
            return 'useful'
        else:
            print("        ---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return 'not_useful'
    else:
        print('    ---ANSWER HALLUCINATION GRADING: HALLUCINATED---')
        return 'not_supported'




#---------------------------------------------------------------------------------------------------
# Graph Build
#---------------------------------------------------------------------------------------------------
agent_builder=StateGraph(State)

agent_builder.add_node('web_searcher',web_search_node)
agent_builder.add_node('vs_retriever',vs_retriever_node)
agent_builder.add_node('retrieved_context_grader',grade_retrieved_context_node)
agent_builder.add_node('question_rewriter',rewrite_question_node)
agent_builder.add_node('answer_generator',generate_answer_node)

agent_builder.add_conditional_edges(START, router_conditional_edge, {'web_search':'web_searcher', 'vs_retriever':'vs_retriever'})
agent_builder.add_edge('web_searcher','answer_generator')
agent_builder.add_edge('vs_retriever','retrieved_context_grader')
agent_builder.add_conditional_edges('retrieved_context_grader', should_generate_conditional_edge, {'rewrite':'question_rewriter', 'generate':'answer_generator'})
agent_builder.add_edge('question_rewriter', 'vs_retriever')
agent_builder.add_conditional_edges('answer_generator',answer_grading_conditional_edge,{'useful':END, 'not_useful':'question_rewriter', 'not_supported':'answer_generator'})

graph=agent_builder.compile()

#---------------------------------------------------------------------------------------------------
# Main
#---------------------------------------------------------------------------------------------------
if __name__=='__main__':
    print("Adaptive RAG Agent")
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

        print("\nAnswer:")
        print(result["generated_answer"])
        print("-" * 80)