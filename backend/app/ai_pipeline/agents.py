import os
import json
import re
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage

from app.core.prompts import SCORER_SYSTEM_PROMPT, SUMMARY_SYSTEM_PROMPT

load_dotenv()

class EvaluationState(TypedDict):
    job_description: str
    candidate_payload: Dict[str, Any]
    scores: Dict[str, int]
    explanation: str


class HiringIntelligenceJudge:
    def __init__(self):
        llm = HuggingFaceEndpoint(
        model="Qwen/Qwen2.5-7B-Instruct",
        task="text-generation",
        max_new_tokens=512,
        temperature=0.1,
        huggingfacehub_api_token=os.getenv("HF_TOKEN")
    )
        self.chat_model = ChatHuggingFace(llm=llm)
        self.workflow = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(EvaluationState)
        workflow.add_node("scorer", self.score_node)
        workflow.add_node("explainer", self.explain_node)
        workflow.add_edge(START, "scorer")
        workflow.add_edge("scorer", "explainer")
        workflow.add_edge("explainer", END)
        return workflow.compile()

    @staticmethod
    def _extract_json(text: str) -> dict | None:
        """Strip markdown fences then find the first JSON object."""
        text = re.sub(r"```(?:json)?", "", text).strip("`").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return None

    def score_node(self, state: EvaluationState) -> dict:
        """Node 1: Evaluates the candidate and extracts quantitative scores."""
        candidate_context = (
            f"Job Description: {state['job_description']}\n"
            f"Candidate Profile Data: {json.dumps(state['candidate_payload'])}"
        )
        messages = [
            SystemMessage(content=SCORER_SYSTEM_PROMPT),
            HumanMessage(content=f"Evaluate this context:\n{candidate_context}")
        ]
        try:
            response = self.chat_model.invoke(messages)
            scores = self._extract_json(str(response.content)) or {}
        except Exception as e:
            print(f"Graph Warning - Scoring failed: {e}")
            scores = {"technical_score":00, "experience_score": 00}

        return {"scores": scores}

    def explain_node(self, state: EvaluationState) -> dict:
        """Node 2: Takes the scores and writes a human-readable summary."""
        candidate_context = (
            f"Job Description: {state['job_description']}\n"
            f"Candidate Profile Data: {json.dumps(state['candidate_payload'])}"
        )
        messages = [
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Candidate Context: {candidate_context}\n"
                f"Assigned Scores: {json.dumps(state['scores'])}"
            ))
        ]
        try:
            # Pass temperature via bind instead of mutating llm state directly
            response = self.chat_model.bind(temperature=0.3).invoke(messages)
            explanation = str(response.content).strip()
        except Exception as e:
            print(f"Graph Warning - Explanation failed: {e}")
            explanation = "Candidate matches base criteria, but AI summary generation failed."

        return {"explanation": explanation}

    def judge_candidate(self, job_description: str, candidate_payload: dict) -> dict:
        initial_state: EvaluationState = {
            "job_description": job_description,
            "candidate_payload": candidate_payload,
            "scores": {},
            "explanation": ""
        }
        final_state = self.workflow.invoke(initial_state)
        return {
            "scores": final_state["scores"],
            "explanation": final_state["explanation"]
        }