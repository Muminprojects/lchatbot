from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END, add_messages
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

llm = ChatAnthropic(model="claude-3-5-sonnet-latest")

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

def chatbot(state: State) -> State:
    # Get the last user message
    last_message = state["messages"][-1]
    
    # Invoke the LLM with the message
    response = llm.invoke([last_message])
    
    # Add the AI response to messages
    return add_messages(state, [response])                               

graph_builder.add_node("chatbot", chatbot)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

graph = graph_builder.compile()

user_input = input("Enter your message: ")
state = graph.invoke({"messages": [HumanMessage(content=user_input)]})

print(state["messages"][-1].content)


