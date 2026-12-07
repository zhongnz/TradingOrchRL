"""Optional LangGraph runtime with local SQLite checkpoints and explicit approvals.

Only fresh launches. No replay, time travel or cross-process paid resume.
Interrupt node is side-effect-free before interrupt; only the apply node
executes delegated operations. No automatic retries or parallel paid work.
"""
from pathlib import Path
from typing import TypedDict, Annotated
import operator

class GraphState(TypedDict):
    investigation: dict
    batch_results: Annotated[list,operator.add]

def build(runtime,checkpointer,*,review_executions=False):
    from langgraph.graph import StateGraph,START,END
    from langgraph.types import interrupt,Send

    def propose(state):
        return {"investigation":runtime.propose(state["investigation"])}
    def gate(state):
        return {"investigation":runtime.validate(state["investigation"])}
    def approval(state):
        s=state["investigation"]
        request=runtime.approval_request(s)
        # No side effects before interrupt; on resume this node restarts.
        response=interrupt(request)
        return {"investigation":runtime.review(s,response is True)}
    def apply(state):
        return {"investigation":runtime.apply(state["investigation"])}
    def prepare_batch(state):
        return {"investigation":runtime.prepare_batch(state["investigation"])}
    def dispatch(state):
        s=state["investigation"]
        if s["status"]!="in_progress":
            return END
        return [Send("local_worker",{"task":t,"decision":s["trace"][-1]["decision"]}) for t in runtime.batch_tasks(s)]
    def local_worker(state):
        return {"batch_results":[runtime.local_worker(state["task"],state["decision"])]}
    def merge_batch(state):
        return {"investigation":runtime.merge_batch(state["investigation"],state["batch_results"])}
    def execute_route(state):
        return "prepare_batch" if state["investigation"]["trace"][-1]["action"]["action"]=="execute_batch" else "apply"
    def after_proposal(state):
        return "gate" if state["investigation"]["status"]=="in_progress" else END
    def after_gate(state):
        s=state["investigation"]
        if s["status"]!="in_progress":
            return END
        row=s["trace"][-1]
        if row["status"]=="rejected":
            return "propose"
        return "approval" if review_executions and row["action"]["action"] in ("execute","execute_batch") else execute_route(state)
    def after_approval(state):
        return execute_route(state) if state["investigation"]["status"]=="in_progress" else END
    def after_apply(state):
        return "propose" if state["investigation"]["status"]=="in_progress" else END

    g=StateGraph(GraphState)
    g.add_node("propose",propose);g.add_node("gate",gate);g.add_node("approval",approval);g.add_node("apply",apply)
    g.add_node("prepare_batch",prepare_batch);g.add_node("local_worker",local_worker);g.add_node("merge_batch",merge_batch)
    g.add_edge(START,"propose")
    g.add_conditional_edges("propose",after_proposal,{"gate":"gate",END:END})
    g.add_conditional_edges("gate",after_gate,{"propose":"propose","approval":"approval","apply":"apply","prepare_batch":"prepare_batch",END:END})
    g.add_conditional_edges("approval",after_approval,{"apply":"apply","prepare_batch":"prepare_batch",END:END})
    g.add_conditional_edges("apply",after_apply,{"propose":"propose",END:END})
    g.add_conditional_edges("prepare_batch",dispatch,["local_worker",END])
    g.add_edge("local_worker","merge_batch")
    g.add_conditional_edges("merge_batch",after_apply,{"propose":"propose",END:END})
    return g.compile(checkpointer=checkpointer)

def run_graph(runtime,checkpoint_path,*,approve=None):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command
    path=Path(checkpoint_path)
    if path.exists():
        raise ValueError("existing graph checkpoint forbidden; use a fresh run")
    # One locked run directory, one thread. No externally supplied thread or checkpoint ID.
    config={"configurable":{"thread_id":"investigation"},"recursion_limit":7*runtime.m.max_decisions+8}
    with SqliteSaver.from_conn_string(str(path)) as saver:
        graph=build(runtime,saver,review_executions=approve is not None)
        initial=runtime.initial();runtime.save(initial)
        result=graph.invoke({"investigation":initial,"batch_results":[]},config)
        while result.get("__interrupt__"):
            if approve is None or len(result["__interrupt__"])!=1:
                raise RuntimeError("unexpected graph interrupt")
            request=result["__interrupt__"][0].value
            try:
                approved=approve(request) is True
            except (EOFError,KeyboardInterrupt):
                approved=False
            # Only this explicit in-process human response may resume the graph.
            result=graph.invoke(Command(resume=approved),config)
        s=result["investigation"]
        if s["status"]=="in_progress":
            raise RuntimeError("graph stopped without terminal status")
        runtime.save(s)
        return runtime.snapshot(s)
